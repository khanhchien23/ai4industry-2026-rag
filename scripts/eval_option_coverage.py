"""
Đo TRƯỚC / SAU cho tính năng "tìm theo từng phương án" (retrieval.per_option) trên cùng một hệ thống.

Chế độ đo:
  * Mặc định (chỉ tìm kiếm, không cần LLM):
      - Độ phủ bằng chứng: phương án nào có ít nhất 1 tài liệu trong ngữ cảnh chứa ĐỦ từ khóa bằng chứng
        của nó (trường "evidence" trong file câu hỏi).
      - Trang kỳ vọng (với câu có "expected_pages", vd benchmark_40q): ngữ cảnh có chạm trang đúng không.
      - Số token ngữ cảnh và thời gian tìm kiếm.
  * --with-llm: chạy cả pipeline trả lời thật (đúng model trong config) để đo độ chính xác + thời gian.

Ví dụ:
  python scripts/eval_option_coverage.py --config configs/rag_kaggle_qwen35.yaml
  python scripts/eval_option_coverage.py --config configs/rag_kaggle_qwen35.yaml --with-llm
  python scripts/eval_option_coverage.py --questions data/eval/benchmark_40q.jsonl   # kiểm tra không làm hỏng câu thường
  # Đo tốc độ (chỉ cấu hình hiện tại, chế độ auto), in thời gian theo loại câu + từng lượt gọi model:
  python scripts/eval_option_coverage.py --with-llm --toggle none --think auto \
      --questions data/eval/calc_figure_hard_39q.jsonl data/eval/multi_topic_20q.jsonl data/eval/benchmark_40q.jsonl
  # So sánh tắt/bật ngữ cảnh ngắn cho câu tra cứu dễ:
  python scripts/eval_option_coverage.py --toggle fast_lookup --questions data/eval/benchmark_40q.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_QUESTIONS = ["data/eval/multi_topic_20q.jsonl"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def load_cases(paths: list[str]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for p in paths:
        fp = Path(p) if Path(p).is_absolute() else PROJECT_ROOT / p
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(json.loads(line))
    return cases


def coverage(case: dict[str, Any], contexts: list[dict[str, Any]]) -> dict[str, bool]:
    blocks = [_norm(c["llm_text"]) for c in contexts]
    return {
        k: any(all(w.lower() in b for w in kws) for b in blocks)
        for k, kws in (case.get("evidence") or {}).items()
    }


def is_correct(pred: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        pl = sorted(pred) if isinstance(pred, list) else [str(pred)]
        return pl == sorted(expected)
    if isinstance(pred, list):
        pred = pred[0] if len(pred) == 1 else ",".join(pred)
    return str(pred).strip().lower() == str(expected).strip().lower()


def category_of(c: dict[str, Any]) -> str:
    return str(c.get("category") or c.get("answer_format") or "khac")


def apply_toggle(retriever: Any, toggle: str, enabled: bool) -> None:
    if toggle == "per_option":
        retriever.per_option_cfg["enabled"] = enabled
    elif toggle == "fast_lookup":
        retriever.fast_lookup_cfg["enabled"] = enabled


def run_mode(engine: Any, retriever: Any, cases: list[dict[str, Any]], enabled: bool, with_llm: bool,
             toggle: str = "per_option", think: str = "fast") -> list[dict[str, Any]]:
    apply_toggle(retriever, toggle, enabled)
    rows: list[dict[str, Any]] = []
    for c in cases:
        fmt = c.get("answer_format")
        t0 = time.perf_counter()
        ret = retriever.retrieve(c["question"], c.get("options") or {}, fmt)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        cov = coverage(c, ret.selected_contexts)
        pages = {p for ctx in ret.selected_contexts for p in ctx.get("book_pages", [])}
        row: dict[str, Any] = {
            "id": c.get("id"),
            "category": category_of(c),
            "reasoning_mode": ret.analysis.reasoning_mode,
            "top1_rerank_score": ret.timings_ms.get("top1_rerank_score"),
            "short_context": bool(ret.timings_ms.get("short_context")),
            "per_option": ret.per_option,
            "coverage": cov,
            "covered": sum(cov.values()),
            "with_evidence": len(cov),
            "page_hit": (bool(pages & set(c["expected_pages"])) if c.get("expected_pages") else None),
            "ctx_tokens": ret.context_tokens_est,
            "n_contexts": len(ret.selected_contexts),
            "retrieval_ms": round(ret_ms, 1),
        }
        if with_llm:
            t1 = time.perf_counter()
            ans = engine.answer(c["question"], c.get("options") or {}, fmt, thinking=think)
            row["answer"] = ans.final_answer
            row["correct"] = is_correct(ans.final_answer, c.get("expected"))
            row["e2e_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
            row["answer_mode"] = ans.answer_mode
            row["think_escalated"] = ans.think_escalated
            row["stages"] = getattr(ans, "stages", [])
            row["engine_retrieval_ms"] = ans.timings_ms.get("total_retrieval_ms")
        rows.append(row)
        mark = f"{row['covered']}/{row['with_evidence']}" if row["with_evidence"] else "-"
        extra = ""
        if with_llm:
            st = " + ".join(f"{x['stage'].split(' ')[0]}={x['ms'] / 1000:.1f}s" + ("(full!)" if str(x.get("method", "")).startswith("full_fallback") else "") for x in row["stages"])
            extra = (f" | trả lời {row['answer']} ({'ĐÚNG' if row['correct'] else 'sai'}) {row['e2e_ms'] / 1000:.1f}s"
                     f" [{row['reasoning_mode'][:5]}/{row['answer_mode']}] {st}")
        print(
            f"  [{'BẬT' if enabled else 'TẮT'}] {row['id']}: phủ {mark}  per_option={row['per_option']}  "
            f"top1={row['top1_rerank_score']} {'NGẮN ' if row['short_context'] else ''}"
            f"{row['ctx_tokens']} tok  {row['retrieval_ms']:.0f} ms{extra}",
            flush=True,
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_opt = sum(r["with_evidence"] for r in rows)
    n_cov = sum(r["covered"] for r in rows)
    with_ev = [r for r in rows if r["with_evidence"]]
    full = sum(1 for r in with_ev if r["covered"] == r["with_evidence"])
    page_rows = [r for r in rows if r["page_hit"] is not None]
    times = sorted(r["retrieval_ms"] for r in rows)
    s: dict[str, Any] = {
        "options_covered": f"{n_cov}/{n_opt}",
        "options_covered_pct": round(100.0 * n_cov / n_opt, 1) if n_opt else None,
        "questions_fully_covered": f"{full}/{len(with_ev)}",
        "page_hit": f"{sum(r['page_hit'] for r in page_rows)}/{len(page_rows)}" if page_rows else None,
        "avg_ctx_tokens": round(sum(r["ctx_tokens"] for r in rows) / len(rows)),
        "avg_retrieval_ms": round(sum(times) / len(times), 1),
        "p50_retrieval_ms": times[len(times) // 2],
        "max_retrieval_ms": times[-1],
    }
    if rows and "correct" in rows[0]:
        s["accuracy"] = f"{sum(r['correct'] for r in rows)}/{len(rows)}"
        s["avg_e2e_s"] = round(sum(r["e2e_ms"] for r in rows) / len(rows) / 1000.0, 2)
    return s


def print_latency_by_category(rows: list[dict[str, Any]]) -> None:
    """Thời gian trả lời theo loại câu + thời gian trung bình từng lượt gọi model."""
    if not rows or "e2e_ms" not in rows[0]:
        return
    cats: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    print(f"\n{'Loại câu':<28}{'Số câu':>7}{'Đúng':>7}{'Trung vị (s)':>14}{'Chậm nhất (s)':>15}")
    for cat, rs in sorted(cats.items()):
        t = sorted(r["e2e_ms"] / 1000 for r in rs)
        print(f"{cat[:27]:<28}{len(rs):>7}{sum(r['correct'] for r in rs):>7}{t[len(t) // 2]:>14.1f}{t[-1]:>15.1f}")
    stage_ms: dict[str, list[float]] = {}
    for r in rows:
        for st in r.get("stages", []):
            stage_ms.setdefault(st["stage"], []).append(st["ms"])
    if stage_ms:
        print(f"\n{'Lượt gọi model':<40}{'Số lần':>8}{'TB (s)':>9}{'Max (s)':>9}")
        for name, v in sorted(stage_ms.items(), key=lambda x: -sum(x[1])):
            print(f"{name[:39]:<40}{len(v):>8}{sum(v) / len(v) / 1000:>9.2f}{max(v) / 1000:>9.2f}")
    slow = sorted(rows, key=lambda r: -r["e2e_ms"])[:5]
    print("\n5 câu chậm nhất:", ", ".join(f"{r['id']} {r['e2e_ms'] / 1000:.1f}s" for r in slow))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rag_kaggle_qwen35.yaml")
    ap.add_argument("--questions", nargs="+", default=DEFAULT_QUESTIONS)
    ap.add_argument("--with-llm", action="store_true", help="chạy cả LLM để đo độ chính xác (chậm hơn)")
    ap.add_argument("--out", default="data/eval/option_coverage_report.json")
    ap.add_argument("--toggle", choices=["per_option", "fast_lookup", "none"], default="per_option",
                    help="tính năng so sánh TẮT/BẬT; none = chỉ chạy cấu hình hiện tại 1 lần")
    ap.add_argument("--think", choices=["fast", "auto", "think"], default="fast", help="chế độ suy luận khi --with-llm")
    args = ap.parse_args()

    cases = load_cases(args.questions)
    print(f"Số câu: {len(cases)}  | config: {args.config}  | LLM: {'có' if args.with_llm else 'không'}", flush=True)

    engine = None
    if args.with_llm:
        from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline

        engine = AI4IndustryRAGPipeline(args.config)
        retriever = engine.retriever
    else:
        from src.retrieval.retriever import HybridRetriever

        retriever = HybridRetriever(args.config)

    # Làm nóng (nạp CUDA kernel) để không tính vào câu đầu
    retriever.retrieve(cases[0]["question"], cases[0].get("options") or {}, cases[0].get("answer_format"))

    results: dict[str, Any] = {}
    if args.toggle == "none":
        print("\n=== CẤU HÌNH HIỆN TẠI ===", flush=True)
        rows = run_mode(engine, retriever, cases, True, args.with_llm, "none", args.think)
        results["hien_tai"] = {"summary": summarize(rows), "rows": rows}
        print(json.dumps(results["hien_tai"]["summary"], ensure_ascii=False, indent=2))
        print_latency_by_category(rows)
        out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"\nĐã ghi báo cáo: {out}")
        return
    for label, enabled in (("truoc_TAT", False), ("sau_BAT", True)):
        print(f"\n=== {'TRƯỚC' if not enabled else 'SAU'} ({'tắt' if not enabled else 'bật'} {args.toggle}) ===", flush=True)
        rows = run_mode(engine, retriever, cases, enabled, args.with_llm, args.toggle, args.think)
        results[label] = {"summary": summarize(rows), "rows": rows}
        print_latency_by_category(rows)

    print("\n" + "=" * 72)
    print(f"{'Chỉ số':<28}{'TRƯỚC (tắt)':>20}{'SAU (bật)':>20}")
    print("-" * 72)
    a, b = results["truoc_TAT"]["summary"], results["sau_BAT"]["summary"]
    for key, name in [
        ("options_covered", "Phương án có bằng chứng"),
        ("options_covered_pct", "  (%)"),
        ("questions_fully_covered", "Câu đủ bằng chứng mọi PA"),
        ("page_hit", "Chạm trang kỳ vọng"),
        ("accuracy", "Trả lời đúng"),
        ("avg_e2e_s", "Thời gian trả lời TB (s)"),
        ("avg_ctx_tokens", "Token ngữ cảnh TB"),
        ("avg_retrieval_ms", "Tìm kiếm TB (ms)"),
        ("max_retrieval_ms", "Tìm kiếm chậm nhất (ms)"),
    ]:
        if a.get(key) is None and b.get(key) is None:
            continue
        print(f"{name:<28}{str(a.get(key)):>20}{str(b.get(key)):>20}")
    print("=" * 72)

    # Câu thay đổi
    changed = []
    for ra, rb in zip(results["truoc_TAT"]["rows"], results["sau_BAT"]["rows"]):
        if ra["covered"] != rb["covered"] or ra.get("correct") != rb.get("correct"):
            changed.append((ra["id"], f"{ra['covered']}->{rb['covered']}", ra.get("correct"), rb.get("correct")))
    if changed:
        print("Câu thay đổi (id, phủ trước->sau, đúng trước, đúng sau):")
        for c in changed:
            print("  ", c)

    out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nĐã ghi báo cáo: {out}")


if __name__ == "__main__":
    main()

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


def run_mode(engine: Any, retriever: Any, cases: list[dict[str, Any]], enabled: bool, with_llm: bool) -> list[dict[str, Any]]:
    retriever.per_option_cfg["enabled"] = enabled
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
            ans = engine.answer(c["question"], c.get("options") or {}, fmt, thinking="fast")
            row["answer"] = ans.final_answer
            row["correct"] = is_correct(ans.final_answer, c.get("expected"))
            row["e2e_ms"] = round((time.perf_counter() - t1) * 1000.0, 1)
        rows.append(row)
        mark = f"{row['covered']}/{row['with_evidence']}" if row["with_evidence"] else "-"
        extra = f" | trả lời {row['answer']} ({'ĐÚNG' if row['correct'] else 'sai'}) {row['e2e_ms'] / 1000:.1f}s" if with_llm else ""
        print(
            f"  [{'BẬT' if enabled else 'TẮT'}] {row['id']}: phủ {mark}  per_option={row['per_option']}  "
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rag_kaggle_qwen35.yaml")
    ap.add_argument("--questions", nargs="+", default=DEFAULT_QUESTIONS)
    ap.add_argument("--with-llm", action="store_true", help="chạy cả LLM để đo độ chính xác (chậm hơn)")
    ap.add_argument("--out", default="data/eval/option_coverage_report.json")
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
    for label, enabled in (("truoc_TAT", False), ("sau_BAT", True)):
        print(f"\n=== {'TRƯỚC (tắt per_option)' if not enabled else 'SAU (bật per_option)'} ===", flush=True)
        rows = run_mode(engine, retriever, cases, enabled, args.with_llm)
        results[label] = {"summary": summarize(rows), "rows": rows}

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

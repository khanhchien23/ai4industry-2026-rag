"""
Benchmark đối kháng A/B trên cùng 40 câu chuẩn thi đấu (`data/eval/benchmark_40q.jsonl`):
    Model A: Qwen/Qwen3-4B-Instruct-2507
    Model B: Qwen/Qwen3.5-4B (enable_thinking=False)

Thiết kế thí nghiệm công bằng 100%:
1. Chạy `HybridRetriever` (AITeamVN/Vietnamese_Embedding_v2 + BM25 + AITeamVN/Vietnamese_Reranker)
   DUY NHẤT 1 LẦN cho toàn bộ 40 câu -> lưu bộ context truy xuất giống hệt nhau cho cả 2 model,
   sau đó giải phóng VRAM của Embedding + Reranker.
2. Nạp lần lượt từng model 4B trên GPU (tự dùng native float16 trên T4/P100, bfloat16 trên Ampere+),
   chạy đủ Dual-Path Reasoning (Path A + Path B Python Sandbox) trên 40 câu, giải phóng VRAM hoàn toàn
   trước khi nạp model thứ 2.
3. Xuất báo cáo so sánh đối kháng JSON + Markdown (`ab_comparison_40q.json`, `ab_comparison_40q.md`)
   kèm bảng từng dạng câu hỏi và bảng sai khác từng câu giữa 2 model.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reasoning.llm_client import LLMClient
from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline, RAGAnswer
from src.retrieval.retriever import HybridRetriever, RetrievalResult

DEFAULT_MODELS = [
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3.5-4B",
]


def is_answer_correct(pred: str | list[str], expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        pred_list = sorted(pred) if isinstance(pred, list) else [str(pred)]
        return pred_list == sorted(expected)
    return str(pred).strip().lower() == str(expected).strip().lower()


def eval_single_model(
    model_name: str,
    base_cfg: dict[str, Any],
    cases: list[dict[str, Any]],
    cached_retrievals: list[RetrievalResult],
) -> dict[str, Any]:
    print(f"\n{'=' * 74}", flush=True)
    print(f"=== ĐÁNH GIÁ MODEL: {model_name} (40 câu, enable_thinking=False) ===", flush=True)
    print(f"{'=' * 74}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    llm_cfg = dict(base_cfg["llm"])
    llm_cfg["backend"] = "hf_local"
    llm_cfg["model_name"] = model_name
    llm_cfg["enable_thinking"] = False
    llm_cfg["temperature"] = 0.0
    llm_cfg["max_new_tokens"] = 512

    t_load = time.perf_counter()
    llm = LLMClient(llm_cfg)
    load_sec = round(time.perf_counter() - t_load, 2)
    rt = llm.get_runtime_info()
    print(
        f"Loaded {model_name} in {load_sec}s | precision={rt['active_precision']} | "
        f"GPU={rt['gpu_name']} ({rt['gpu_vram_total_gb']} GB)",
        flush=True,
    )

    # Dùng lại chính logic suy luận của AI4IndustryRAGPipeline mà không nạp lại Retriever
    runner = object.__new__(AI4IndustryRAGPipeline)
    runner.cfg = base_cfg
    runner.llm = llm
    runner.reasoning_cfg = base_cfg.get("reasoning", {})
    runner.enable_sandbox = bool(runner.reasoning_cfg.get("enable_python_sandbox", True))
    runner.python_timeout = float(runner.reasoning_cfg.get("python_timeout_seconds", 2.0))
    runner.hard_watchdog = float(runner.reasoning_cfg.get("hard_watchdog_seconds", 75.0))
    runner.answer_mode = str(runner.reasoning_cfg.get("answer_mode", "generate")).lower()
    runner.logprob_reasoning_tokens = int(runner.reasoning_cfg.get("logprob_reasoning_tokens", 0))
    print(f"answer_mode={runner.answer_mode} (logprob active: {runner.use_logprob})", flush=True)

    results: list[dict[str, Any]] = []
    n_correct = 0
    n_page_hit = 0
    n_calc_total = 0
    n_calc_sandbox_ok = 0
    n_parse_warn = 0
    llm_latencies: list[float] = []
    e2e_latencies: list[float] = []
    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0})

    for idx, (tc, ret) in enumerate(zip(cases, cached_retrievals), 1):
        t_q = time.perf_counter()
        retrieved_pages = sorted(
            {p for ctx in ret.selected_contexts for p in ctx.get("book_pages", [])}
        )
        effective_format = tc.get("answer_format") or ret.analysis.answer_format
        use_path_b = runner.enable_sandbox and ret.analysis.reasoning_mode == "CALCULATION"

        if use_path_b:
            ans: RAGAnswer = runner._run_path_b_calculation(
                question=tc["question"],
                options=tc["options"],
                answer_format=effective_format,
                ret=ret,
                retrieved_pages=retrieved_pages,
                t_start=t_q,
            )
            n_calc_total += 1
            if ans.python_output and ans.python_output.startswith("THÀNH CÔNG"):
                n_calc_sandbox_ok += 1
        elif runner.use_logprob:
            ans = runner._run_path_a_logprob(
                question=tc["question"],
                options=tc["options"],
                answer_format=effective_format,
                ret=ret,
                retrieved_pages=retrieved_pages,
                t_start=t_q,
            )
        else:
            ans = runner._run_path_a_analytical(
                question=tc["question"],
                options=tc["options"],
                answer_format=effective_format,
                ret=ret,
                retrieved_pages=retrieved_pages,
                t_start=t_q,
            )

        ret_ms = ret.timings_ms.get("total_retrieval_ms", 0.0)
        llm_ms = ans.timings_ms.get("llm_ms", 0.0)
        py_ms = ans.timings_ms.get("python_sandbox_ms", 0.0)
        e2e_ms = round(ret_ms + llm_ms + py_ms, 1)
        ans.timings_ms["total_e2e_ms"] = e2e_ms

        ok = is_answer_correct(ans.final_answer, tc["expected"])
        page_hit = bool(set(retrieved_pages) & set(tc["expected_pages"]))
        n_correct += int(ok)
        n_page_hit += int(page_hit)
        if ans.parse_warning:
            n_parse_warn += 1

        cat = tc["category"]
        cat_stats[cat]["total"] += 1
        cat_stats[cat]["correct"] += int(ok)
        llm_latencies.append(llm_ms)
        e2e_latencies.append(e2e_ms)

        tag = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/{len(cases)}] [{tag}] {tc['id']} ({cat}) | "
            f"Pred={ans.final_answer} vs Exp={tc['expected']} | "
            f"LLM={llm_ms:.0f}ms E2E={e2e_ms:.0f}ms",
            flush=True,
        )
        if not ok:
            print(f"    -> Evidence: {ans.evidence[:160]}", flush=True)
            if ans.python_output:
                print(f"    -> Python: {ans.python_output[:160]}", flush=True)

        results.append(
            {
                "id": tc["id"],
                "chapter": tc.get("chapter", ""),
                "category": cat,
                "expected": tc["expected"],
                "predicted": ans.final_answer,
                "correct": ok,
                "page_hit": page_hit,
                "reasoning_mode": ans.reasoning_mode,
                "confidence": ans.confidence,
                "evidence": ans.evidence,
                "option_analysis": ans.option_analysis,
                "python_code": ans.python_code,
                "python_output": ans.python_output,
                "timings_ms": ans.timings_ms,
                "parse_warning": ans.parse_warning,
            }
        )

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Giải phóng hoàn toàn VRAM trước khi sang model kế tiếp
    del llm._hf_model
    del llm._hf_tokenizer
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = len(cases)
    s_e2e = sorted(e2e_latencies)
    s_llm = sorted(llm_latencies)
    return {
        "model_name": model_name,
        "runtime": rt,
        "load_seconds": load_sec,
        "peak_vram_gb": peak_vram_gb,
        "total_questions": n,
        "correct": n_correct,
        "accuracy_pct": round(100.0 * n_correct / n, 1),
        "retrieval_recall_pct": round(100.0 * n_page_hit / n, 1),
        "calc_sandbox_ok": f"{n_calc_sandbox_ok}/{n_calc_total}",
        "parse_warnings": n_parse_warn,
        "avg_llm_ms": round(sum(llm_latencies) / n, 1),
        "p50_llm_ms": round(s_llm[n // 2], 1),
        "avg_e2e_ms": round(sum(e2e_latencies) / n, 1),
        "p50_e2e_ms": round(s_e2e[n // 2], 1),
        "p95_e2e_ms": round(s_e2e[min(n - 1, int(n * 0.95))], 1),
        "max_e2e_ms": round(max(s_e2e), 1),
        "by_category": {
            k: {**v, "accuracy_pct": round(100.0 * v["correct"] / v["total"], 1)}
            for k, v in sorted(cat_stats.items())
        },
        "results": results,
    }


def build_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    m1, m2 = reports[0], reports[1]
    n = m1["total_questions"]

    lines = [
        "# So sánh Đối kháng A/B trên 40 Câu Thi Đấu AI4Industry 2026",
        "",
        f"- **Cùng hệ thống Retrieval**: `AITeamVN/Vietnamese_Embedding_v2` + BM25 + `AITeamVN/Vietnamese_Reranker` (**Retrieval Recall: {m1['retrieval_recall_pct']}%**)",
        f"- **GPU chạy thí nghiệm**: `{m1['runtime']['gpu_name']}` ({m1['runtime']['gpu_vram_total_gb']} GB VRAM)",
        "",
        "## 1. Bảng Tổng Kết Đối Đầu",
        "",
        f"| Chỉ số | `{m1['model_name']}` | `{m2['model_name']}` |",
        "| :--- | :---: | :---: |",
        f"| **Số câu đúng (Accuracy)** | **{m1['correct']}/{n} ({m1['accuracy_pct']}%)** | **{m2['correct']}/{n} ({m2['accuracy_pct']}%)** |",
        f"| **Độ chính xác chạy (Precision)** | `{m1['runtime']['active_precision']}` | `{m2['runtime']['active_precision']}` |",
        f"| **Python Sandbox chạy thành công** | `{m1['calc_sandbox_ok']}` | `{m2['calc_sandbox_ok']}` |",
        f"| **Lỗi parse JSON / Fallback** | `{m1['parse_warnings']}` | `{m2['parse_warnings']}` |",
        f"| **Độ trễ LLM trung bình** | `{m1['avg_llm_ms']} ms` | `{m2['avg_llm_ms']} ms` |",
        f"| **Độ trễ E2E (Avg / P95 / Max)** | `{m1['avg_e2e_ms']} / {m1['p95_e2e_ms']} / {m1['max_e2e_ms']} ms` | `{m2['avg_e2e_ms']} / {m2['p95_e2e_ms']} / {m2['max_e2e_ms']} ms` |",
        f"| **Peak VRAM (GPU 0)** | `{m1['peak_vram_gb']} GB` | `{m2['peak_vram_gb']} GB` |",
        "",
        "## 2. Accuracy Theo Từng Dạng Câu Hỏi",
        "",
        f"| Dạng câu hỏi | `{m1['model_name']}` | `{m2['model_name']}` |",
        "| :--- | :---: | :---: |",
    ]

    all_cats = sorted(set(m1["by_category"].keys()) | set(m2["by_category"].keys()))
    for cat in all_cats:
        c1 = m1["by_category"][cat]
        c2 = m2["by_category"][cat]
        lines.append(
            f"| `{cat}` | {c1['correct']}/{c1['total']} ({c1['accuracy_pct']}%) | {c2['correct']}/{c2['total']} ({c2['accuracy_pct']}%) |"
        )

    # Phân tích câu khác biệt giữa 2 model
    r1_map = {r["id"]: r for r in m1["results"]}
    r2_map = {r["id"]: r for r in m2["results"]}
    only_m1 = []
    only_m2 = []
    both_wrong = []
    for qid in r1_map:
        a, b = r1_map[qid], r2_map[qid]
        if a["correct"] and not b["correct"]:
            only_m1.append((a, b))
        elif b["correct"] and not a["correct"]:
            only_m2.append((a, b))
        elif not a["correct"] and not b["correct"]:
            both_wrong.append((a, b))

    lines += [
        "",
        "## 3. Khác Biệt Chi Tiết Từng Câu",
        "",
        f"### `{m1['model_name']}` ĐÚNG nhưng `{m2['model_name']}` SAI ({len(only_m1)} câu)",
    ]
    for a, b in only_m1:
        lines.append(f"- **{a['id']}** (`{a['category']}`): Exp=`{a['expected']}` | M1=`{a['predicted']}` ✅ vs M2=`{b['predicted']}` ❌")

    lines += [
        "",
        f"### `{m2['model_name']}` ĐÚNG nhưng `{m1['model_name']}` SAI ({len(only_m2)} câu)",
    ]
    for a, b in only_m2:
        lines.append(f"- **{a['id']}** (`{a['category']}`): Exp=`{a['expected']}` | M1=`{a['predicted']}` ❌ vs M2=`{b['predicted']}` ✅")

    lines += [
        "",
        f"### Cả 2 model ĐỀU SAI ({len(both_wrong)} câu — cần tối ưu Prompt/Retrieval)",
    ]
    for a, b in both_wrong:
        lines.append(f"- **{a['id']}** (`{a['category']}`): Exp=`{a['expected']}` | M1=`{a['predicted']}` | M2=`{b['predicted']}` | PageHit=`{a['page_hit']}`")

    winner = m1 if m1["correct"] > m2["correct"] else (m2 if m2["correct"] > m1["correct"] else (m1 if m1["avg_e2e_ms"] <= m2["avg_e2e_ms"] else m2))
    lines += [
        "",
        f"## 4. Kết luận đề xuất",
        f"Model thắng cuộc trên bộ 40 câu: **`{winner['model_name']}`** ({winner['correct']}/{n} = **{winner['accuracy_pct']}%**, E2E trung bình `{winner['avg_e2e_ms']} ms`).",
    ]
    return "\n".join(lines) + "\n"


PDF_TO_BOOK_PAGE_OFFSET = 15  # trang PDF 16 = trang sách 1 (hằng số trên toàn bộ children.jsonl)


def load_cases(path: Path) -> list[dict[str, Any]]:
    """
    Đọc bộ câu hỏi: hỗ trợ benchmark_40q.jsonl (JSONL, trường expected/expected_pages)
    và đề mẫu BTC eval/sample_mcq.json (mảng JSON, trường answer/pdf_page).
    """
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        raw = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    cases: list[dict[str, Any]] = []
    for tc in raw:
        if "expected" not in tc and "answer" in tc:
            tc = {
                **tc,
                "id": f"S{int(tc['id']):02d}" if str(tc.get("id", "")).isdigit() else str(tc.get("id", "")),
                "expected": tc["answer"],
                "expected_pages": [int(tc["pdf_page"]) - PDF_TO_BOOK_PAGE_OFFSET] if tc.get("pdf_page") else [],
                "category": tc.get("category", f"Sample_{str(tc.get('section', '?')).split('.')[0]}"),
            }
        cases.append(tc)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark đối kháng A/B 2 model LLM trên 40 câu")
    parser.add_argument("--config", default="configs/rag_docker_qwen35.yaml")
    parser.add_argument("--benchmark", default="data/eval/benchmark_40q.jsonl")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out-json", default="ab_comparison_40q.json")
    parser.add_argument("--out-md", default="ab_comparison_40q.md")
    parser.add_argument(
        "--answer-mode",
        choices=["logprob", "generate"],
        default=None,
        help="Ghi đè reasoning.answer_mode trong config (để so sánh logprob vs generate)",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    if args.answer_mode:
        base_cfg.setdefault("reasoning", {})["answer_mode"] = args.answer_mode

    bm_path = Path(args.benchmark)
    if not bm_path.is_absolute():
        bm_path = PROJECT_ROOT / bm_path
    cases = load_cases(bm_path)

    print(f"=== BƯỚC 1: PRE-RETRIEVE 1 LẦN DUY NHẤT CHO {len(cases)} CÂU ===", flush=True)
    retriever = HybridRetriever(cfg_path)
    cached_retrievals: list[RetrievalResult] = []
    n_hit = 0
    for tc in cases:
        ret = retriever.retrieve(tc["question"], tc["options"], tc.get("answer_format"))
        cached_retrievals.append(ret)
        pages = {p for ctx in ret.selected_contexts for p in ctx.get("book_pages", [])}
        n_hit += int(bool(pages & set(tc["expected_pages"])))
    print(f"Pre-retrieval xong: Recall = {n_hit}/{len(cases)} ({100.0 * n_hit / len(cases):.1f}%)", flush=True)

    # Giải phóng VRAM của Embedding + Reranker trước khi nạp từng model 4B
    del retriever
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    reports: list[dict[str, Any]] = []
    for model_name in args.models:
        rep = eval_single_model(model_name, base_cfg, cases, cached_retrievals)
        reports.append(rep)

    out_json = Path(args.out_json)
    if not out_json.is_absolute():
        out_json = PROJECT_ROOT / out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"models": reports}, ensure_ascii=False, indent=2), encoding="utf-8")

    md_text = build_comparison_markdown(reports)
    out_md = Path(args.out_md)
    if not out_md.is_absolute():
        out_md = PROJECT_ROOT / out_md
    out_md.write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()

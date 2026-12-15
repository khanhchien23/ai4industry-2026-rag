"""
Chạy thử GIAO DIỆN trên máy cá nhân yếu (GPU ~4GB, chưa tải model AITeamVN) — KHÔNG dùng để đo điểm.

Giữ nguyên: server.py, input_parser.py, index.html, AI4IndustryRAGPipeline.answer (logprob, Path A/B).
Thay thế cho vừa máy:
  - Retrieval: chỉ BM25 (bỏ FAISS dense + reranker vì cần Vietnamese_Embedding_v2 / Vietnamese_Reranker)
  - LLM: model nhỏ (mặc định Qwen/Qwen3.5-0.8B, ~1.7GB, cùng kiến trúc 4B: đọc ảnh + thinking) thay cho Qwen/Qwen3.5-4B

Chạy (từ thư mục gốc dự án):
    pip install rank-bm25          # nếu chưa có
    python scripts/dev_ui_demo.py  # rồi mở http://127.0.0.1:9005
Đổi model nhỏ khác:  DEMO_LLM=Qwen/Qwen3-1.7B python scripts/dev_ui_demo.py
"""

import asyncio
import json
import os
import pickle
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))

import uvicorn  # noqa: E402

from src.app import server  # noqa: E402
from src.reasoning.llm_client import LLMClient  # noqa: E402
from src.reasoning.prompts import PromptTracer, load_prompts  # noqa: E402
from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline  # noqa: E402
from src.retrieval.retriever import HybridRetriever, RetrievalResult, est_tokens  # noqa: E402

DEMO_LLM = os.getenv("DEMO_LLM", "Qwen/Qwen3.5-0.8B")  # cùng kiến trúc 4B: đọc được ảnh + thinking
PORT = int(os.getenv("DEMO_PORT", "9005"))


class Bm25OnlyRetriever(HybridRetriever):
    """HybridRetriever rút gọn: phân tích câu hỏi + mở rộng truy vấn + BM25 + đóng gói parent."""

    def __init__(self) -> None:  # không gọi super().__init__ (sẽ nạp embedding/reranker)
        chunked = PROJ / "data/chunked"
        read_jsonl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]  # noqa: E731
        self.children = read_jsonl(chunked / "children.jsonl")
        self.parents_map = {p["parent_id"]: p for p in read_jsonl(chunked / "parents.jsonl")}
        self.formulas = json.loads((chunked / "formulas.json").read_text(encoding="utf-8"))
        self.lookup = json.loads((PROJ / "indices/structured_lookup.json").read_text(encoding="utf-8"))
        with (PROJ / "indices/bm25_index.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)["bm25"]
        self.embed_device = "disabled (demo: BM25 only)"
        self.reranker_device = "disabled (demo)"

    def retrieve(self, question, options=None, answer_format_hint=None):
        t0 = time.perf_counter()
        options = options or {}
        a = self.analyze_question(question, options, answer_format_hint)
        queries = self.expand_queries(question, options, a)
        scores: dict[int, float] = {}
        for qi, (qt, w) in enumerate(queries):
            for rank, idx in enumerate(self._bm25_search(qt, 25 if qi < 2 else 5), 1):
                scores[idx] = scores.get(idx, 0.0) + w / (60 + rank)
        top = sorted(scores.items(), key=lambda x: -x[1])[:6]
        ctxs, seen, used = [], set(), 0
        for idx, sc in top:
            p = self.parents_map[self.children[idx]["parent_id"]]
            if p["parent_id"] in seen:
                continue
            t = est_tokens(p["llm_text"])
            if used + t > 3400 and ctxs:
                continue
            seen.add(p["parent_id"])
            used += t
            ctxs.append({"context_id": p["parent_id"], "parent_id": p["parent_id"], "section_path": p["section_path"],
                         "book_pages": p["book_pages"], "score": round(sc, 4), "llm_text": p["llm_text"]})
        ordered = [ctxs[0]] + ctxs[2:] + [ctxs[1]] if len(ctxs) >= 3 else ctxs
        packed = "\n\n".join(
            f"=== TÀI LIỆU THAM KHẢO {i} (ID: {c['context_id']}) ===\n{c['llm_text']}" for i, c in enumerate(ordered, 1)
        )
        top_children = [{"chunk_id": self.children[i]["chunk_id"], "parent_id": self.children[i]["parent_id"],
                         "chunk_type": self.children[i]["chunk_type"], "section_path": self.children[i]["section_path"],
                         "book_pages": self.children[i]["book_pages"], "score": round(s, 4)} for i, s in top]
        return RetrievalResult(
            analysis=a,
            queries_used=[q for q, _ in queries],
            top_children=top_children,
            selected_contexts=ordered,
            matched_formulas=self.match_formulas(question, options) if a.reasoning_mode == "CALCULATION" else [],
            packed_context=packed,
            context_tokens_est=est_tokens(packed),
            timings_ms={"total_retrieval_ms": round((time.perf_counter() - t0) * 1000, 1)},
        )


def build_demo_pipeline() -> AI4IndustryRAGPipeline:
    p = object.__new__(AI4IndustryRAGPipeline)
    p.cfg = {"embedding": {"model_name": "(demo) BM25 only"}, "reranker": {"model_name": "(demo) disabled"}}
    p.retriever = Bm25OnlyRetriever()
    p.llm = LLMClient({"backend": "hf_local", "model_name": DEMO_LLM, "dtype": "bfloat16",
                       "load_in_4bit": False, "enable_thinking": False, "max_new_tokens": 640,
                       "temperature": 0.0})
    p.reasoning_cfg = {}
    p.enable_sandbox = True
    p.python_timeout = 2.0
    p.hard_watchdog = 75.0
    p.answer_mode = "logprob"
    p.logprob_reasoning_tokens = 0
    p.thinking_max_tokens = int(os.getenv("DEMO_THINKING_TOKENS", "512"))
    p.thinking_timeout = 60.0
    p.analysis_max_tokens = 320
    p.auto_think_threshold = 0.6
    p.auto_think_threshold_multi = 0.8
    # Prompt từ configs/prompts.yaml; demo bật hot reload mặc định để sửa prompt là thử được ngay.
    # RAG_DEBUG_PROMPTS=1 -> ghi prompt từng câu vào logs/prompts/
    os.environ.setdefault("RAG_PROMPTS_HOT_RELOAD", "1")
    p.prompts = load_prompts()
    p.tracer = PromptTracer.from_config()
    return p


@asynccontextmanager
async def demo_lifespan(_app):
    server.state.config_path = f"DEMO (BM25 + {DEMO_LLM}) — không phải cấu hình thi đấu"
    server.state.started_at = time.time()
    t0 = time.perf_counter()
    try:
        server.state.pipeline = await asyncio.to_thread(build_demo_pipeline)
        server.state.load_seconds = round(time.perf_counter() - t0, 2)
        print(f"[DEMO] Sẵn sàng sau {server.state.load_seconds}s — mở http://127.0.0.1:{PORT}", flush=True)
    except Exception as exc:
        server.state.load_error = f"{type(exc).__name__}: {exc}"
        print(f"[DEMO] Lỗi khởi tạo: {server.state.load_error}", flush=True)
    yield


server.app.router.lifespan_context = demo_lifespan

if __name__ == "__main__":
    uvicorn.run(server.app, host="127.0.0.1", port=PORT, log_level="warning")

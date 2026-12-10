"""
AI4Industry 2026 — FastAPI Web App & REST API Server (Port 9005).

Tính năng:
- GET  /            : Giao diện Web thi đấu 100% offline (không dùng CDN ngoài).
- GET  /health      : Healthcheck cho Docker & giám sát trạng thái model/GPU.
- POST /api/ask     : Trả lời 1 câu hỏi (Trắc nghiệm 1 đáp án / Chọn nhiều / Đúng-Sai / Tính toán).
- POST /api/batch   : Chấm hàng loạt nhiều câu hỏi theo danh sách JSON.

Chạy local trên RTX 4060 (port 9005):
    cd D:\AgentOCR
    uv run uvicorn src.app.server:app --host 0.0.0.0 --port 9005

Chạy qua Docker (BTC chỉ chạy `docker-compose up -d`):
    RAG_CONFIG_PATH=configs/rag_docker_qwen35.yaml (mặc định trong docker-compose.yml)
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


# ==============================================================================
# STATE TOÀN CỤC & KHÓA GPU (TRÁNH OOM KHI CÓ NHIỀU REQUEST ĐỒNG THỜI)
# ==============================================================================
class AppState:
    pipeline: AI4IndustryRAGPipeline | None = None
    config_path: str = "configs/rag.yaml"
    started_at: float = 0.0
    load_seconds: float = 0.0
    load_error: str | None = None
    infer_lock: asyncio.Lock = asyncio.Lock()
    jobs: dict[str, dict[str, Any]] = {}


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg_path = os.getenv("RAG_CONFIG_PATH", "configs/rag.yaml")
    state.config_path = cfg_path
    state.started_at = time.time()
    t0 = time.perf_counter()
    try:
        print(f"[AI4Industry Server] Đang nạp RAG Pipeline từ: {cfg_path} ...")
        state.pipeline = await asyncio.to_thread(AI4IndustryRAGPipeline, cfg_path)
        state.load_seconds = round(time.perf_counter() - t0, 2)
        state.load_error = None
        rt = state.pipeline.llm.get_runtime_info()
        print(
            f"[AI4Industry Server] SẴN SÀNG sau {state.load_seconds}s | "
            f"LLM={rt['backend']}/{rt['model_name']} ({rt['active_precision']}) | "
            f"GPU={rt['gpu_name']} ({rt['gpu_vram_total_gb']} GB)"
        )
    except Exception as exc:
        state.load_error = f"{type(exc).__name__}: {exc}"
        print(f"[AI4Industry Server] LỖI KHỞI TẠO: {state.load_error}")
    yield


app = FastAPI(
    title="AI4Industry 2026 — Offline Hybrid RAG Server",
    description="Hệ thống hỏi đáp chuyên sâu giáo trình Mạng Truyền Thông Công Nghiệp (Hoàng Minh Sơn)",
    version="1.0.0",
    lifespan=lifespan,
)


# ==============================================================================
# REQUEST / RESPONSE SCHEMAS
# ==============================================================================
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Nội dung câu hỏi")
    options: dict[str, str] | None = Field(
        default=None,
        description='Các phương án lựa chọn, vd: {"A": "...", "B": "...", "C": "...", "D": "..."}',
    )
    answer_format: Literal["auto", "single_choice", "multi_select", "true_false"] = Field(
        default="auto",
        description="Định dạng đáp án; 'auto' để hệ thống tự nhận diện",
    )


class BatchItem(BaseModel):
    id: str | int = ""
    question: str
    options: dict[str, str] | None = None
    answer_format: Literal["auto", "single_choice", "multi_select", "true_false"] = "auto"


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=200)


# ==============================================================================
# ROUTES
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX, media_type="text/html; charset=utf-8")
    return HTMLResponse("<h1>AI4Industry RAG Server is running on port 9005</h1>")


@app.get("/health")
async def health_check() -> dict[str, Any]:
    if state.load_error:
        return {
            "status": "error",
            "error": state.load_error,
            "config_path": state.config_path,
        }
    if state.pipeline is None:
        return {
            "status": "loading",
            "config_path": state.config_path,
            "uptime_s": round(time.time() - state.started_at, 1),
        }

    p = state.pipeline
    return {
        "status": "ready",
        "config_path": state.config_path,
        "load_seconds": state.load_seconds,
        "uptime_s": round(time.time() - state.started_at, 1),
        "index_chunks": len(p.retriever.children),
        "embedding_model": p.cfg["embedding"]["model_name"],
        "embedding_device": getattr(p.retriever, "embed_device", "unknown"),
        "reranker_model": p.cfg.get("reranker", {}).get("model_name", "disabled"),
        "reranker_device": getattr(p.retriever, "reranker_device", "unknown"),
        "llm": p.llm.get_runtime_info(),
        "offline_mode": os.getenv("HF_HUB_OFFLINE", "0").strip().lower() in ("1", "true", "yes"),
    }


async def _run_job_background(job_id: str, question: str, clean_opts: dict[str, str] | None, fmt: str | None) -> None:
    job = state.jobs[job_id]
    try:
        async with state.infer_lock:
            job["status"] = "running"
            job["started_at"] = time.time()
            ans = await asyncio.to_thread(
                state.pipeline.answer,
                question,
                clean_opts,
                fmt,
            )
            job["status"] = "done"
            job["result"] = asdict(ans)
            job["finished_at"] = time.time()
    except Exception as exc:
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["finished_at"] = time.time()


@app.post("/api/jobs")
async def create_ask_job(req: AskRequest) -> dict[str, Any]:
    """Tạo job bất đồng bộ trả về ngay trong <10ms — chống 100% lỗi 504 Gateway Timeout qua proxy (Pinggy/Cloudflare/nginx)."""
    if state.load_error:
        raise HTTPException(status_code=503, detail=f"Pipeline khởi tạo lỗi: {state.load_error}")
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail="Hệ thống đang nạp model, vui lòng thử lại sau ít giây.")

    clean_opts: dict[str, str] | None = None
    if req.options:
        clean_opts = {k.strip().upper(): v.strip() for k, v in req.options.items() if v and v.strip()} or None
    fmt = None if req.answer_format == "auto" else req.answer_format

    # Giới hạn bộ nhớ tối đa 100 job gần nhất
    if len(state.jobs) >= 100:
        oldest_key = next(iter(state.jobs))
        state.jobs.pop(oldest_key, None)

    job_id = uuid.uuid4().hex[:12]
    state.jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    asyncio.create_task(_run_job_background(job_id, req.question.strip(), clean_opts, fmt))
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
async def get_ask_job(job_id: str) -> dict[str, Any]:
    job = state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy job_id.")
    return {
        "job_id": job_id,
        "status": job["status"],
        "elapsed_s": round(time.time() - job["created_at"], 1),
        "result": job["result"],
        "error": job["error"],
    }


@app.post("/api/ask")
async def api_ask(req: AskRequest) -> dict[str, Any]:
    if state.load_error:
        raise HTTPException(status_code=503, detail=f"Pipeline khởi tạo lỗi: {state.load_error}")
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail="Hệ thống đang nạp model, vui lòng thử lại sau ít giây.")

    clean_opts: dict[str, str] | None = None
    if req.options:
        clean_opts = {
            k.strip().upper(): v.strip()
            for k, v in req.options.items()
            if v and v.strip()
        }
        if not clean_opts:
            clean_opts = None

    fmt = None if req.answer_format == "auto" else req.answer_format

    async with state.infer_lock:
        try:
            ans = await asyncio.to_thread(
                state.pipeline.answer,
                req.question.strip(),
                clean_opts,
                fmt,
            )
            return asdict(ans)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Lỗi xử lý câu hỏi: {type(exc).__name__}: {exc}")


@app.post("/api/batch")
async def api_batch(req: BatchRequest) -> dict[str, Any]:
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail="Hệ thống chưa sẵn sàng.")

    t0 = time.perf_counter()
    outputs: list[dict[str, Any]] = []
    async with state.infer_lock:
        for idx, item in enumerate(req.items, 1):
            clean_opts = (
                {k.strip().upper(): v.strip() for k, v in item.options.items() if v and v.strip()}
                if item.options
                else None
            )
            if clean_opts == {}:
                clean_opts = None
            fmt = None if item.answer_format == "auto" else item.answer_format
            ans = await asyncio.to_thread(
                state.pipeline.answer,
                item.question.strip(),
                clean_opts,
                fmt,
            )
            row = asdict(ans)
            row["id"] = item.id if item.id != "" else idx
            outputs.append(row)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "count": len(outputs),
        "total_ms": total_ms,
        "avg_ms": round(total_ms / len(outputs), 1),
        "results": outputs,
    }

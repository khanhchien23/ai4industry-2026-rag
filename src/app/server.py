"""
AI4Industry 2026 — FastAPI Web App & REST API Server (Port 9005).

Tính năng:
- GET  /            : Giao diện Web thi đấu 100% offline (không dùng CDN ngoài).
- GET  /health      : Healthcheck cho Docker & giám sát trạng thái model/GPU.
- POST /api/ask     : Trả lời 1 câu hỏi (Trắc nghiệm 1 đáp án / Chọn nhiều / Đúng-Sai / Tính toán).
- POST /api/batch   : Chấm hàng loạt nhiều câu hỏi theo danh sách JSON.
- POST /api/submit  : (Web UI) 1 ô text chứa cả câu hỏi + phương án, kèm ảnh / PDF (multipart) -> 1 job / câu.
- POST /api/ask_text: (API) như /api/submit nhưng JSON + base64, trả kết quả đồng bộ.
- GET  /api/jobs/{id}: Lấy kết quả job bất đồng bộ.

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

import base64
import binascii

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.app.input_parser import MAX_FILE_BYTES, ParsedQuestion, build_questions
from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline, normalize_think_mode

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
    warmup_seconds: float | None = None
    load_error: str | None = None
    infer_lock: asyncio.Lock = asyncio.Lock()
    jobs: dict[str, dict[str, Any]] = {}


state = AppState()


WARMUP_QUESTION = "Số trạm tối đa trong một đoạn RS-485 không dùng bộ lặp là bao nhiêu?"
WARMUP_OPTIONS = {"A": "16", "B": "32", "C": "64", "D": "126"}


def _warmup_pipeline(pipeline: AI4IndustryRAGPipeline) -> float | None:
    """
    Chạy thử 1 câu qua toàn bộ pipeline (embedding, reranker, LLM chấm xác suất)
    + 1 lần sinh text ngắn (dùng cho nhánh tính toán). Tắt bằng RAG_WARMUP=0.
    Lỗi khởi động không chặn server, chỉ in cảnh báo.
    """
    if os.getenv("RAG_WARMUP", "1").strip().lower() in ("0", "false", "no"):
        return None
    t0 = time.perf_counter()
    try:
        print("[AI4Industry Server] Đang chạy khởi động (warm-up) GPU ...", flush=True)
        pipeline.answer(WARMUP_QUESTION, dict(WARMUP_OPTIONS), "single_choice")
        pipeline.llm.generate(
            [{"role": "user", "content": "Trả lời ngắn: RS-485 là gì?"}],
            max_new_tokens=8,
            timeout_seconds=60,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[AI4Industry Server] Cảnh báo: warm-up lỗi ({type(exc).__name__}: {exc})", flush=True)
    secs = round(time.perf_counter() - t0, 2)
    print(f"[AI4Industry Server] Warm-up xong sau {secs}s", flush=True)
    return secs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg_path = os.getenv("RAG_CONFIG_PATH", "configs/rag.yaml")
    state.config_path = cfg_path
    state.started_at = time.time()
    t0 = time.perf_counter()
    try:
        print(f"[AI4Industry Server] Đang nạp RAG Pipeline từ: {cfg_path} ...")
        pipeline = await asyncio.to_thread(AI4IndustryRAGPipeline, cfg_path)
        # Chạy khởi động trước khi báo "ready": lần suy luận GPU đầu tiên rất chậm
        # (khởi tạo kernel CUDA/cuBLAS, cấp phát bộ nhớ...), không để câu hỏi thật đầu tiên gánh.
        state.warmup_seconds = await asyncio.to_thread(_warmup_pipeline, pipeline)
        state.pipeline = pipeline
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
    thinking: bool | str = Field(
        default="fast",
        description="Chế độ suy luận: fast | auto | think | deep (true = think, false = fast)",
    )


class BatchItem(BaseModel):
    id: str | int = ""
    question: str
    options: dict[str, str] | None = None
    answer_format: Literal["auto", "single_choice", "multi_select", "true_false"] = "auto"
    thinking: bool | str = "fast"


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=200)


class AskTextRequest(BaseModel):
    """Nhập đề dạng 1 ô text (câu hỏi + phương án trong cùng nội dung), kèm ảnh / PDF dạng base64."""

    text: str = Field(default="", description="Nội dung đề: 1 hoặc nhiều câu, phương án A/B/C/D nằm trong text")
    answer_format: Literal["auto", "single_choice", "multi_select", "true_false"] = "auto"
    images_base64: list[str] = Field(default_factory=list, max_length=10, description="Ảnh base64 (có thể là data URI)")
    pdf_base64: str | None = Field(default=None, description="File PDF base64 (có thể là data URI)")
    thinking: bool | str = Field(
        default="fast",
        description="Chế độ suy luận: fast | auto | think | deep (true = think, false = fast)",
    )


MAX_UPLOAD_FILES = 10
MAX_JOBS_KEPT = 300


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
        "warmup_seconds": getattr(state, "warmup_seconds", None),
        "uptime_s": round(time.time() - state.started_at, 1),
        "index_chunks": len(p.retriever.children),
        "prompts_path": str(getattr(getattr(p, "prompts", None), "path", "")),
        "prompts_hot_reload": bool(getattr(getattr(p, "prompts", None), "hot_reload", False)),
        "debug_prompts_dir": (
            str(p.tracer.out_dir) if getattr(getattr(p, "tracer", None), "enabled", False) else None
        ),
        "embedding_model": p.cfg["embedding"]["model_name"],
        "embedding_device": getattr(p.retriever, "embed_device", "unknown"),
        "reranker_model": p.cfg.get("reranker", {}).get("model_name", "disabled"),
        "reranker_device": getattr(p.retriever, "reranker_device", "unknown"),
        "llm": p.llm.get_runtime_info(),
        "offline_mode": os.getenv("HF_HUB_OFFLINE", "0").strip().lower() in ("1", "true", "yes"),
    }


async def _run_job_background(
    job_id: str,
    question: str,
    clean_opts: dict[str, str] | None,
    fmt: str | None,
    images: list[bytes] | None = None,
    parsed_info: dict[str, Any] | None = None,
    thinking: bool | str = "fast",
) -> None:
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
                images or None,
                thinking,
            )
            job["status"] = "done"
            result = asdict(ans)
            if parsed_info is not None:
                result["parsed_input"] = parsed_info
            job["result"] = result
            job["finished_at"] = time.time()
    except Exception as exc:
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["finished_at"] = time.time()


def _ensure_pipeline_ready() -> None:
    if state.load_error:
        raise HTTPException(status_code=503, detail=f"Pipeline khởi tạo lỗi: {state.load_error}")
    if state.pipeline is None:
        raise HTTPException(status_code=503, detail="Hệ thống đang nạp model, vui lòng thử lại sau ít giây.")


def _make_room_for_jobs(n_new: int) -> None:
    """Chỉ xóa job đã xong / lỗi (cũ nhất trước); không bao giờ xóa job đang chờ hoặc đang chạy."""
    overflow = len(state.jobs) + n_new - MAX_JOBS_KEPT
    if overflow <= 0:
        return
    for key in [k for k, j in state.jobs.items() if j["status"] in ("done", "error")][:overflow]:
        state.jobs.pop(key, None)


def _effective_format(user_fmt: str, pq: ParsedQuestion) -> str | None:
    """Định dạng người dùng chọn > nhãn trong đề ("Chọn nhiều đáp án"...) > tự nhận diện."""
    if user_fmt != "auto":
        return user_fmt
    return pq.answer_format_hint


def _parsed_info(pq: ParsedQuestion, fmt: str | None, thinking: bool | str = "fast") -> dict[str, Any]:
    return {
        "think_mode": normalize_think_mode(thinking),
        "number": pq.number,
        "question": pq.question,
        "options": pq.options,
        "answer_format_used": fmt or "auto",
        "images": len(pq.images),
        "warnings": pq.warnings,
    }


def _enqueue_parsed_questions(
    questions: list[ParsedQuestion], user_fmt: str, thinking: bool | str = "fast"
) -> list[dict[str, Any]]:
    _make_room_for_jobs(len(questions))
    created: list[dict[str, Any]] = []
    for pq in questions:
        fmt = _effective_format(user_fmt, pq)
        info = _parsed_info(pq, fmt, thinking)
        job_id = uuid.uuid4().hex[:12]
        state.jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "created_at": time.time(),
            "result": None,
            "error": None,
        }
        asyncio.create_task(
            _run_job_background(job_id, pq.question, pq.options, fmt, pq.images, info, thinking)
        )
        created.append({"job_id": job_id, **info})
    return created


def _decode_base64(data: str, what: str) -> bytes:
    payload = data.split(",", 1)[1] if data.strip().startswith("data:") else data
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail=f"{what}: base64 không hợp lệ.")
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"{what}: vượt quá {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    return raw


@app.post("/api/submit")
async def submit_text_and_files(
    text: str = Form(default=""),
    answer_format: Literal["auto", "single_choice", "multi_select", "true_false"] = Form(default="auto"),
    thinking: str = Form(default="fast"),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    """
    Giao diện Web: 1 ô text (câu hỏi + phương án A/B/C/D trong nội dung, 1 hoặc nhiều câu)
    + file đính kèm (ảnh / PDF). Tạo 1 job bất đồng bộ cho mỗi câu hỏi tách được.
    """
    _ensure_pipeline_ready()
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Tối đa {MAX_UPLOAD_FILES} file mỗi lần gửi.")

    file_blobs: list[tuple[str, bytes]] = []
    for f in files:
        data = await f.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"File '{f.filename}' vượt quá {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        file_blobs.append((f.filename or "file", data))

    try:
        questions, warnings = await asyncio.to_thread(build_questions, text, file_blobs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {"jobs": _enqueue_parsed_questions(questions, answer_format, thinking), "warnings": warnings}


@app.post("/api/ask_text")
async def api_ask_text(req: AskTextRequest) -> dict[str, Any]:
    """
    API đồng bộ cho chương trình chấm: gửi nguyên đề dạng text (+ ảnh / PDF base64),
    nhận lại đáp án của từng câu tách được.
    """
    _ensure_pipeline_ready()
    file_blobs: list[tuple[str, bytes]] = [
        (f"image_{i + 1}", _decode_base64(img, f"Ảnh {i + 1}")) for i, img in enumerate(req.images_base64)
    ]
    if req.pdf_base64:
        file_blobs.append(("document.pdf", _decode_base64(req.pdf_base64, "PDF")))

    try:
        questions, warnings = await asyncio.to_thread(build_questions, req.text, file_blobs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    async with state.infer_lock:
        for pq in questions:
            fmt = _effective_format(req.answer_format, pq)
            try:
                ans = await asyncio.to_thread(
                    state.pipeline.answer, pq.question, pq.options, fmt, pq.images or None, req.thinking
                )
                row = asdict(ans)
            except Exception as exc:
                row = {"error": f"{type(exc).__name__}: {exc}"}
            row["parsed_input"] = _parsed_info(pq, fmt, req.thinking)
            results.append(row)
    return {
        "count": len(results),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "warnings": warnings,
        "results": results,
    }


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

    _make_room_for_jobs(1)

    job_id = uuid.uuid4().hex[:12]
    state.jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    asyncio.create_task(
        _run_job_background(job_id, req.question.strip(), clean_opts, fmt, thinking=req.thinking)
    )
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
                None,
                req.thinking,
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
                None,
                item.thinking,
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

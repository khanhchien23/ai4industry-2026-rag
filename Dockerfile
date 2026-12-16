# AI4Industry 2026 — Production GPU Container (Port 9005)
# Chạy độc lập 100% (tích hợp sẵn chỉ mục FAISS + BM25 + Web UI + FastAPI + Qwen3.5-4B Auto-VRAM)
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# curl: Docker healthcheck.
# build-essential (gcc/g++): BẮT BUỘC. Qwen3.5 trong transformers>=5 tải kernel Triton `kernels-community/fla`
# (Gated DeltaNet) từ HF Hub; Triton phải biên dịch mã C lúc chạy -> thiếu gcc sẽ lỗi
# "RuntimeError: Failed to find C compiler. Please specify via CC environment variable." ngay khi nạp model.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/*
# USE_HUB_KERNELS=NO: KHÔNG tải kernel Triton từ HF Hub (dùng đường PyTorch thuần, cùng kết quả).
# Đo trên GPU: lần chạy đầu 0.84s thay vì 34s (tải + biên dịch kernel, HF Hub còn trả lỗi 429),
# và tránh lỗi Triton 3.2 < 3.3 mà kernel fla yêu cầu. gcc vẫn giữ để dự phòng nếu ai bật lại.
ENV CC=gcc \
    CXX=g++ \
    TRITON_CACHE_DIR=/cache/huggingface/triton \
    USE_HUB_KERNELS=NO

# Cài các thư viện RAG, FastAPI, Transformers 5 (hỗ trợ Qwen3.5-4B) và bitsandbytes (cho GPU <14GB)
# KHÓA đúng phiên bản đã test end-to-end (build lại không tự kéo bản mới có thay đổi API)
RUN pip install --no-cache-dir \
    "transformers==5.27.1" \
    "accelerate==1.16.0" \
    "sentence-transformers==6.3.0" \
    "faiss-cpu==1.16.1" \
    "rank-bm25==0.2.2" \
    "sentencepiece==0.2.3" \
    "protobuf==7.37.0" \
    "bitsandbytes==0.51.0" \
    "safetensors==0.8.0" \
    "pyyaml==6.0.2" \
    "pydantic==2.14.4" \
    "httpx==0.29.0" \
    "tqdm==4.67.1" \
    "fastapi==0.168.1" \
    "uvicorn[standard]==0.57.0" \
    "python-multipart==0.0.34" \
    "pymupdf==2.2" \
    "pillow==11.0.0" \
    "jinja2==3.1.6" \
    "huggingface_hub==2.7.0" \
    "tokenizers==0.23.3"

# Sao chép mã nguồn, cấu hình, dữ liệu đã chunk và bộ chỉ mục FAISS/BM25 đã build sẵn (~10 MB)
COPY configs/ ./configs/
COPY data/chunked/ ./data/chunked/
COPY data/preprocessed/ ./data/preprocessed/
COPY indices/ ./indices/
COPY src/ ./src/
COPY scripts/ask.py scripts/test_rag_e2e.py scripts/check_prompts.py ./scripts/

RUN mkdir -p /cache/huggingface/triton

EXPOSE 9005

CMD ["uvicorn", "src.app.server:app", "--host", "0.0.0.0", "--port", "9005"]

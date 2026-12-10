"""
Chạy trọn gói Web UI (FastAPI + index.html) + Qwen/Qwen3.5-4B (NO-THINKING)
ngay trên GPU Kaggle và mở link HTTPS public qua Cloudflare Quick Tunnel.

Cách dùng trên Kaggle Notebook Interactive:
1. Góc phải dưới -> Session options:
   - Accelerator: GPU T4 x2 (hoặc GPU P100)
   - Internet: On
2. Đảm bảo đã Add Input dataset `AI4Industry 2026 RAG Kit` (`khnhchin/ai4industry-rag-kit`).
3. Dán toàn bộ nội dung file này vào 1 ô Code duy nhất rồi bấm Run.
   Sau ~2–4 phút sẽ hiện link `https://xxxx.trycloudflare.com` để mở Web UI và gửi bạn bè test!
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

PROJECT_DIR = Path("/kaggle/working/project")
SERVER_LOG = Path("/kaggle/working/server.log")
CLOUDFLARED_BIN = Path("/kaggle/working/cloudflared")

print("=== [1/4] Kiểm tra GPU & sao chép mã nguồn từ /kaggle/input ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)

cfg_hits = list(Path("/kaggle/input").rglob("rag_docker_qwen35.yaml"))
assert cfg_hits, "Không tìm thấy dataset AI4Industry 2026 RAG Kit trong /kaggle/input!"
src_root = cfg_hits[0].parents[1]
if PROJECT_DIR.exists():
    shutil.rmtree(PROJECT_DIR)
shutil.copytree(src_root, PROJECT_DIR)
print(f"Đã nạp dự án từ: {src_root} -> {PROJECT_DIR}", flush=True)

print("\n=== [2/4] Cài thư viện RAG + FastAPI + tải cloudflared ===", flush=True)
pkgs = [
    "transformers>=5.0.0",
    "accelerate>=1.0.0",
    "sentence-transformers>=3.3.0",
    "faiss-cpu>=1.9.0",
    "rank-bm25>=0.2.2",
    "sentencepiece>=0.2.0",
    "protobuf>=4.25.0",
    "bitsandbytes>=0.45.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "python-multipart>=0.0.12",
    "pyyaml>=6.0.2",
    "httpx>=0.27.0",
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)

if not CLOUDFLARED_BIN.exists():
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        str(CLOUDFLARED_BIN),
    )
    os.chmod(CLOUDFLARED_BIN, 0o755)
print("Đã cài thư viện và cloudflared xong!", flush=True)

print("\n=== [3/4] Khởi chạy FastAPI (Port 9005) với Qwen/Qwen3.5-4B (no-thinking) ===", flush=True)
env = os.environ.copy()
env["RAG_CONFIG_PATH"] = "configs/rag_docker_qwen35.yaml"

log_f = SERVER_LOG.open("w", encoding="utf-8")
server_proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "src.app.server:app", "--host", "127.0.0.1", "--port", "9005"],
    cwd=str(PROJECT_DIR),
    env=env,
    stdout=log_f,
    stderr=subprocess.STDOUT,
)

# Đợi /health chuyển sang "ready" (lần đầu tải Qwen3.5-4B + Embedding + Reranker mất ~2-4 phút)
t0 = time.time()
ready_info = None
while time.time() - t0 < 600:
    if server_proc.poll() is not None:
        log_f.close()
        raise RuntimeError(f"Server thoát sớm! Log:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}")
    try:
        with urllib.request.urlopen("http://127.0.0.1:9005/health", timeout=3) as resp:
            info = json.loads(resp.read().decode("utf-8"))
            if info.get("status") == "ready":
                ready_info = info
                break
            if info.get("status") == "error":
                raise RuntimeError(f"Lỗi nạp model: {info}")
            print(f"  ... đang tải & nạp model vào GPU Kaggle ({int(time.time() - t0)}s) ...", flush=True)
    except Exception:
        print(f"  ... đang khởi động server ({int(time.time() - t0)}s) ...", flush=True)
    time.sleep(8)

assert ready_info is not None, f"Quá thời gian chờ model! Log:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}"
print("\nSERVER ĐÃ SẴN SÀNG:", json.dumps(ready_info, ensure_ascii=False, indent=2), flush=True)

print("\n=== [4/4] Mở Cloudflare Tunnel Public HTTPS (HTTP/2 cho Kaggle) ===", flush=True)
cf_proc = subprocess.Popen(
    [
        str(CLOUDFLARED_BIN),
        "tunnel",
        "--protocol",
        "http2",
        "--url",
        "http://127.0.0.1:9005",
        "--no-autoupdate",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

url_found = None
for line in cf_proc.stdout:
    print("[cloudflared]", line.rstrip(), flush=True)
    m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
    if m and not url_found:
        url_found = m.group(1)
        print("\n" + "=" * 72, flush=True)
        print("  WEB UI AI4INDUSTRY (QWEN3.5-4B NO-THINKING TRÊN GPU KAGGLE) ĐÃ MỞ!", flush=True)
        print(f"  MỞ NGAY LINK NÀY:  {url_found}", flush=True)
        print("  (Giữ nguyên ô này đang chạy; khi test xong bấm nút Stop trên Kaggle)", flush=True)
        print("=" * 72 + "\n", flush=True)
        break

# Giữ server + tunnel chạy tới khi bạn bấm Stop Session trên Kaggle
try:
    while server_proc.poll() is None and cf_proc.poll() is None:
        time.sleep(5)
except KeyboardInterrupt:
    print("\nĐang dừng server và tunnel...", flush=True)
finally:
    cf_proc.terminate()
    server_proc.terminate()
    log_f.close()

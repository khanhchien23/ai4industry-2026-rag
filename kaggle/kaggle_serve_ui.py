"""
Chạy trọn gói Web UI (FastAPI + index.html) + Qwen/Qwen3.5-4B (NO-THINKING)
ngay trên GPU Kaggle và mở link HTTPS public qua Cloudflare Quick Tunnel.

Cách dùng trên Kaggle Notebook Interactive:
1. Góc phải dưới -> Session options:
   - Accelerator: GPU T4 x2 (hoặc GPU P100)
   - Internet: On
2. Add Input dataset chứa code (zip ai4industry-rag-kit-v2 do bạn tải lên; bản có src/app/input_parser.py được ưu tiên).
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
# Nếu gắn nhiều bản dataset, ưu tiên bản code mới (có bộ đọc ảnh/PDF: src/app/input_parser.py)
roots = [h.parents[1] for h in cfg_hits]
new_roots = [r for r in roots if (r / "src" / "app" / "input_parser.py").exists()]
src_root = (new_roots or roots)[0]
if not new_roots:
    print("CẢNH BÁO: dataset đang dùng là bản code CŨ (chưa có nhập ảnh/PDF).", flush=True)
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
    "pymupdf>=1.24.0",  # đọc file PDF đầu vào (src/app/input_parser.py)
    "pillow>=10.0.0",   # chuẩn hoá ảnh đầu vào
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

print("\n=== [4/4] Mở link Public HTTPS (Cloudflare, dự phòng localhost.run) ===", flush=True)
import queue
import threading

TUNNEL_WAIT_S = 45  # chờ tối đa cho mỗi lần mở tunnel


def _start_tunnel(name, cmd, url_re):
    """Chạy 1 tunnel, đọc log ở luồng riêng; trả (proc, url) hoặc (None, None) nếu thất bại."""
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
    except FileNotFoundError as exc:
        print(f"[{name}] không chạy được: {exc}", flush=True)
        return None, None
    lines = queue.Queue()

    def _pump():
        for ln in proc.stdout:
            lines.put(ln)
        lines.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    deadline = time.time() + TUNNEL_WAIT_S
    while time.time() < deadline:
        try:
            ln = lines.get(timeout=1)
        except queue.Empty:
            continue
        if ln is None:
            break  # tiến trình tunnel đã thoát
        print(f"[{name}]", ln.rstrip()[:300], flush=True)
        m = re.search(url_re, ln)
        if m:
            # tiếp tục xả log ở nền để tunnel không bị nghẽn pipe
            threading.Thread(target=lambda: [lines.get() for _ in iter(int, 1)], daemon=True).start()
            return proc, m.group(1)
    proc.terminate()
    return None, None


def open_tunnel():
    """Thử Cloudflare tối đa 3 lần (lỗi 429 = Cloudflare đang giới hạn IP Kaggle), rồi localhost.run."""
    cf_cmd = [str(CLOUDFLARED_BIN), "tunnel", "--protocol", "http2",
              "--url", "http://127.0.0.1:9005", "--no-autoupdate"]
    for attempt in range(1, 4):
        proc, url = _start_tunnel("cloudflared", cf_cmd, r"(https://[a-z0-9-]+\.trycloudflare\.com)")
        if url:
            return proc, url
        wait = 20 * attempt
        print(f"  Cloudflare chưa mở được (lần {attempt}/3), thử lại sau {wait}s ...", flush=True)
        time.sleep(wait)
    lhr_cmd = ["ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
               "-o", "ServerAliveInterval=30", "-o", "ExitOnForwardFailure=yes",
               "-R", "80:127.0.0.1:9005", "nokey@localhost.run"]
    return _start_tunnel("localhost.run", lhr_cmd, r"(https://[a-z0-9-]+\.lhr\.life)")


def announce(url):
    print("\n" + "=" * 72, flush=True)
    print("  WEB UI AI4INDUSTRY (QWEN3.5-4B NO-THINKING TRÊN GPU KAGGLE) ĐÃ MỞ!", flush=True)
    print(f"  MỞ NGAY LINK NÀY:  {url}", flush=True)
    print("  (Giữ nguyên ô này đang chạy; khi test xong bấm nút Stop trên Kaggle)", flush=True)
    print("=" * 72 + "\n", flush=True)


# Giữ server chạy tới khi bạn bấm Stop. Tunnel hỏng thì tự mở lại, KHÔNG tắt server.
tunnel_proc = None
try:
    while server_proc.poll() is None:
        if tunnel_proc is None or tunnel_proc.poll() is not None:
            tunnel_proc, url_found = open_tunnel()
            if url_found:
                announce(url_found)
            else:
                print("Chưa mở được link public; server vẫn chạy, 60s nữa thử lại ...", flush=True)
                time.sleep(60)
                continue
        time.sleep(5)
    print(f"Server đã dừng! Log:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}", flush=True)
except KeyboardInterrupt:
    print("\nĐang dừng server và tunnel...", flush=True)
finally:
    if tunnel_proc is not None:
        tunnel_proc.terminate()
    server_proc.terminate()
    log_f.close()

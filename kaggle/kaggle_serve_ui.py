"""
Chạy trọn gói Web UI (FastAPI + index.html) + Qwen/Qwen3.5-4B (NO-THINKING)
ngay trên GPU Kaggle và mở link HTTPS public qua Cloudflare Quick Tunnel.

Cách dùng trên Kaggle Notebook Interactive:
1. Góc phải dưới -> Session options:
   - Accelerator: GPU T4 x2 (hoặc GPU P100)
   - Internet: On
2. Add Input dataset chứa code (zip ai4industry-rag-kit-v3 do bạn tải lên; bản có src/app/input_parser.py được ưu tiên).
3. Dán toàn bộ nội dung file này vào 1 ô Code duy nhất rồi bấm Run.
   Mỗi session mới phải tải lại ~14 GB model: sau ~5–10 phút sẽ hiện link
   `https://xxxx.trycloudflare.com` để mở Web UI và gửi bạn bè test!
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
    "transformers==5.27.1"  # bản đã test (bản mới hơn có thể đổi API cache),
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
    "jinja2>=3.1.6",    # transformers 5.x: apply_chat_template cần jinja2 >= 3.1.6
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

# Chạy lại cell lần 2 trong cùng session: tắt server/tunnel cũ (do chính script này mở) để khỏi trùng cổng 9005
subprocess.run(["pkill", "-f", "uvicorn src.app.server:app"], check=False)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
subprocess.run(["pkill", "-f", "nokey@localhost.run"], check=False)
subprocess.run(["pkill", "-f", "ngrok http 9005"], check=False)
time.sleep(2)

log_f = SERVER_LOG.open("w", encoding="utf-8")
server_proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "src.app.server:app", "--host", "127.0.0.1", "--port", "9005"],
    cwd=str(PROJECT_DIR),
    env=env,
    stdout=log_f,
    stderr=subprocess.STDOUT,
)

# Đợi /health chuyển sang "ready".
# Server chỉ trả lời /health SAU KHI nạp xong model + warm-up (nạp nằm trong lifespan), nên trong lúc
# chờ ta in dòng log mới nhất của server để biết đang tải model nào / có lỗi gì.
# Mỗi session Kaggle mới phải tải lại ~14 GB model (Qwen3.5-4B + Embedding + Reranker): thường 4–8 phút.
WAIT_LIMIT_S = 1500


def _last_log_line() -> str:
    try:
        txt = SERVER_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    # thanh tiến trình tải dùng \r -> lấy đoạn cuối cùng có nội dung
    parts = [p.strip() for p in re.split(r"[\r\n]+", txt) if p.strip()]
    return parts[-1][:160] if parts else ""


t0 = time.time()
ready_info = None
while time.time() - t0 < WAIT_LIMIT_S:
    if server_proc.poll() is not None:
        log_f.close()
        raise RuntimeError(f"Server thoát sớm! Log:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}")
    info = None
    try:
        with urllib.request.urlopen("http://127.0.0.1:9005/health", timeout=3) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except Exception:
        info = None  # server chưa mở cổng (đang nạp model trong lifespan)
    if info and info.get("status") == "ready":
        ready_info = info
        break
    if info and info.get("status") == "error":
        raise RuntimeError(
            f"Lỗi nạp model: {info.get('error')}\nLog:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}"
        )
    print(f"  ... đang tải/nạp model ({int(time.time() - t0)}s) | log: {_last_log_line()}", flush=True)
    time.sleep(10)

assert ready_info is not None, f"Quá thời gian chờ model! Log:\n{SERVER_LOG.read_text(encoding='utf-8')[-3000:]}"
print("\nSERVER ĐÃ SẴN SÀNG:", json.dumps(ready_info, ensure_ascii=False, indent=2), flush=True)

print("\n=== [4/4] Mở link Public HTTPS (Cloudflare, dự phòng localhost.run) ===", flush=True)
import queue
import threading

TUNNEL_WAIT_S = 45  # chờ tối đa cho mỗi lần mở tunnel
_KEEP_STDIN = []  # giữ stdin của tiến trình tunnel luôn mở
NGROK_BIN = Path("/kaggle/working/ngrok")


def _kaggle_secret(name):
    """Đọc Kaggle Secret (Add-ons -> Secrets) hoặc biến môi trường; không có thì trả ''."""
    val = os.environ.get(name, "")
    if val:
        return val.strip()
    try:
        from kaggle_secrets import UserSecretsClient
        return (UserSecretsClient().get_secret(name) or "").strip()
    except Exception as exc:
        print(f"  (không đọc được secret {name}: {type(exc).__name__})", flush=True)
        return ""


NGROK_AUTHTOKEN = _kaggle_secret("NGROK_AUTHTOKEN")
NGROK_DOMAIN = _kaggle_secret("NGROK_DOMAIN") if NGROK_AUTHTOKEN else ""  # tuỳ chọn: tên miền cố định
if NGROK_AUTHTOKEN:
    print("Đã thấy secret NGROK_AUTHTOKEN -> ưu tiên mở link bằng ngrok.", flush=True)
else:
    print("KHÔNG thấy secret NGROK_AUTHTOKEN -> dùng Cloudflare/localhost.run (kém ổn định).\n"
          "  Muốn dùng ngrok: Add-ons -> Secrets -> thêm NGROK_AUTHTOKEN và TÍCH CHỌN cho notebook này.",
          flush=True)


def _start_tunnel(name, cmd, url_re):
    """Chạy 1 tunnel, đọc log ở luồng riêng; trả (proc, url) hoặc (None, None) nếu thất bại."""
    try:
        # stdin=PIPE và KHÔNG đóng: với stdin rỗng (DEVNULL), ssh gửi EOF -> localhost.run đóng tunnel
        # ngay sau khi in link ("No tunnel here").
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        _KEEP_STDIN.append(proc.stdin)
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
            url = m.group(1)
            print(f"[{name}] Có link {url} -> đang kiểm tra truy cập (CHƯA mở vội) ...", flush=True)
            # cloudflared in ra link TRƯỚC khi kết nối xong -> phải kiểm tra link thật sự mở được
            # (nếu không sẽ gặp "DNS address could not be found" / NXDOMAIN).
            threading.Thread(target=_drain, args=(name, lines), daemon=True).start()
            if _url_works(url, proc):
                return proc, url
            print(f"[{name}] Link {url} không truy cập được -> bỏ, mở tunnel khác.", flush=True)
            break
    proc.terminate()
    return None, None


def _drain(name, lines):
    """Xả log tunnel ở nền (tránh nghẽn pipe); chỉ in các dòng lỗi."""
    while True:
        ln = lines.get()
        if ln is None:
            print(f"[{name}] tiến trình tunnel đã thoát.", flush=True)
            return
        if re.search(r"\b(ERR|error|failed|429)\b", ln, re.I):
            print(f"[{name}]", ln.rstrip()[:300], flush=True)


def _url_works(url, proc, limit_s=90):
    """Gọi thử {url}/health qua Internet cho tới khi trả 'ready' (DNS của link mới cần vài chục giây)."""
    deadline = time.time() + limit_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            req = urllib.request.Request(f"{url}/health", headers={
                "User-Agent": "Mozilla/5.0",
                "ngrok-skip-browser-warning": "1",  # bỏ trang cảnh báo của ngrok bản miễn phí
            })
            with urllib.request.urlopen(req, timeout=8) as resp:
                if b'"ready"' in resp.read():
                    return True
        except Exception:
            pass
        time.sleep(5)
    return False


def _ngrok_tunnel():
    """ngrok (cần tài khoản miễn phí): ổn định nhất, có thể dùng tên miền cố định."""
    if not NGROK_BIN.exists():
        import tarfile
        tgz = Path("/kaggle/working/ngrok.tgz")
        urllib.request.urlretrieve(
            "https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz", str(tgz))
        with tarfile.open(tgz) as tf:
            tf.extract("ngrok", path=str(NGROK_BIN.parent))
        os.chmod(NGROK_BIN, 0o755)
    subprocess.run([str(NGROK_BIN), "config", "add-authtoken", NGROK_AUTHTOKEN],
                   check=False, capture_output=True)
    cmd = [str(NGROK_BIN), "http", "9005", "--log", "stdout", "--log-format", "logfmt"]
    if NGROK_DOMAIN:
        dom = NGROK_DOMAIN.replace("https://", "").strip("/")
        cmd += ["--url", f"https://{dom}"]
    return _start_tunnel("ngrok", cmd, r"url=(https://[a-z0-9.-]+\.ngrok[a-z0-9.-]*)")


def open_tunnel():
    """ngrok (nếu có secret) -> Cloudflare tối đa 3 lần (429 = Cloudflare giới hạn IP Kaggle) -> localhost.run."""
    if NGROK_AUTHTOKEN:
        try:
            proc, url = _ngrok_tunnel()
            if url:
                return proc, url
        except Exception as exc:
            print(f"[ngrok] lỗi: {type(exc).__name__}: {exc}", flush=True)
        print("  ngrok chưa mở được -> thử Cloudflare ...", flush=True)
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
    print("  (Đã kiểm tra: link mở được từ Internet. Nếu máy bạn vẫn báo không tìm thấy DNS,")
    print("   đợi 1 phút rồi tải lại trang — trình duyệt đôi khi nhớ kết quả DNS lỗi lúc trước.)", flush=True)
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

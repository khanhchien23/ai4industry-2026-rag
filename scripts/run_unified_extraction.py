"""
Chạy thử UNIFIED_PROMPT.txt trên N trang đầu của cuốn sách.

LƯU Ý QUAN TRỌNG VỀ CHẾ ĐỘ CHẠY:
- Mục tiêu thật là đưa ẢNH trang sách vào VLM multimodal (Gemini Vision).
- Môi trường hiện tại: GEMINI_API_KEY đang trống, tài khoản OpenAI-compatible
  đang trỏ tới Groq và Groq KHÔNG có model vision. Vì vậy script này chạy ở
  chế độ TEXT-FROM-OCR: dùng lại văn bản OCR có sẵn trong data/ocr/text/ làm
  "nội dung nhìn thấy trong ảnh", rồi áp NGUYÊN prompt thống nhất.
- Khi có GEMINI_API_KEY, chỉ cần đổi hàm `call_model()` để gửi thêm image part;
  phần build prompt/schema/summary giữ nguyên 100%.

CÁCH CHẠY:
  uv run python scripts/run_unified_extraction.py --pages 20 --limit 1
  uv run python scripts/run_unified_extraction.py --limit 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT))  # cho phép chạy trực tiếp `uv run python scripts/...`

from local_settings import get_settings

TEXT_DIR = ROOT / "data" / "ocr" / "text"
OUT_DIR = ROOT / "data" / "ocr" / "structured"
PROMPT_FILE = OUT_DIR / "UNIFIED_PROMPT.txt"
PAGE_RE = re.compile(r"^===== PAGE (\d+) =====\s*$", re.MULTILINE)

# Header cảnh báo chèn vào prompt khi chạy chế độ không có ảnh (text-only).
TEXT_ONLY_HEADER = (
    "CHẾ ĐỘ THỬ NGHIỆM KHÔNG CÓ ẢNH: môi trường hiện không có VLM multimodal. "
    "Phần 'NOI DUNG OCR CUA TRANG' ở cuối là văn bản đã trích từ CHÍNH ẢNH trang đó. "
    "Hãy áp dụng đúng mọi quy tắc bên dưới, coi văn bản đó là những gì nhìn thấy trong ảnh.\n\n"
)


def read_pages() -> dict[int, str]:
    """Gom batch_*.md -> dict[page_no] = text."""
    pages: dict[int, str] = {}
    for path in sorted(TEXT_DIR.glob("batch_*.md"), key=lambda p: int(p.stem.split("_")[1])):
        parts = PAGE_RE.split(path.read_text(encoding="utf-8"))
        for i in range(1, len(parts), 2):
            body = parts[i + 1].strip()
            if body:
                pages[int(parts[i])] = body
    return pages


def build_user_content(page_no: int, pages: dict[int, str], template: str) -> str:
    """Điền ngữ cảnh 2 trang kề vào prompt rồi nối nội dung OCR của trang hiện tại."""
    prev_text = pages.get(page_no - 1, "")[:1500]
    next_text = pages.get(page_no + 1, "")[:1500]
    filled = (
        template.replace("{trang_ngay_truoc}", prev_text)
        .replace("{trang_ngay_sau}", next_text)
    )
    return (
        f"{TEXT_ONLY_HEADER}{filled}\n\n"
        f"===== NOI DUNG OCR CUA TRANG {page_no} =====\n{pages[page_no]}"
    )


def extract_json(raw: str) -> dict[str, Any] | None:
    """Chịu được model trả kèm ```json hoặc vài chữ rác trước/sau JSON."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


async def call_model(
    client: httpx.AsyncClient, model: str, content: str, *, max_retries: int = 5
) -> str:
    """Gọi OpenAI-compatible chat completions, retry 429/5xx theo backoff."""
    settings = get_settings()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        # 4096 bị cắt với các trang có nhiều block -> content rỗng/JSON断层.
        "max_completion_tokens": 8192,
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
    }
    for attempt in range(max_retries):
        try:
            resp = await client.post("/chat/completions", json=payload)
            if resp.status_code in (429, 500, 502, 503):
                wait = min(2**attempt, 30)
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            return str(msg.get("content") or "")
        except httpx.HTTPStatusError as exc:
            # Một số model không nhận response_format -> bỏ rồi thử lại 1 lần.
            if exc.response.status_code == 400 and "response_format" in payload:
                payload.pop("response_format")
                continue
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2**attempt)
        except (httpx.ReadError, httpx.RemoteProtocolError, httpx.ConnectError):
            # Groq free tier đôi khi đứt kết nối giữa chừng -> thử lại nguyên request.
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2**attempt)
    return ""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=0, help="Chỉ xử lý đúng trang này (debug)")
    parser.add_argument("--limit", type=int, default=30, help="Số trang đầu cần xử lý")
    # qwen3.8-27b stable hơn gpt-oss khi trả JSON dài (gpt-oss đôi khi trả content rỗng).
    parser.add_argument("--model", default="qwen/qwen3.8-27b")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pages = read_pages()
    template = PROMPT_FILE.read_text(encoding="utf-8")
    settings = get_settings()

    targets = [args.pages] if args.pages else list(range(1, args.limit + 1))
    targets = [n for n in targets if n in pages]

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    async with httpx.AsyncClient(
        base_url=settings.openai_compat_base_url,
        headers={"Authorization": f"Bearer {settings.openai_compat_api_key}"},
        timeout=180,
    ) as client:
        for n in targets:
            content = build_user_content(n, pages, template)
            raw = await call_model(client, args.model, content)
            obj = extract_json(raw)
            if obj is None:
                # Fallback 1 lần sang model kia, nhờ rút gọn nếu JSON bị cắt.
                fallback = (
                    "openai/gpt-oss-120b"
                    if args.model.startswith("qwen")
                    else "qwen/qwen3.8-27b"
                )
                raw = await call_model(
                    client,
                    fallback,
                    content
                    + "\n\nLẶC LẠI: lần trước output rỗng hoặc JSON bị cắt. "
                    "Hãy trả JSON đầy đủ, có thể rút gọn 'full_text' nếu cần.",
                    max_retries=3,
                )
                obj = extract_json(raw)
            if obj is None:
                errors.append({"page": str(n), "error": "JSON parse failed", "raw": raw[:400]})
                (OUT_DIR / f"page_{n:04d}.raw.txt").write_text(raw, encoding="utf-8")
                print(f"page {n:>3}: PARSE ERROR")
                continue
            obj["_page"] = n
            obj["_model"] = args.model
            (OUT_DIR / f"page_{n:04d}.json").write_text(
                json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            results.append(obj)
            fig = obj.get("figure")
            print(
                f"page {n:>3}: {obj.get('content_type'):<8} "
                f"blocks={len(obj.get('blocks') or []):>2} "
                f"figure={'yes' if fig else 'no'}"
            )
            # Nhịp nhẹ để không vượt rate limit free tier.
            await asyncio.sleep(0.4)

    # Tổng hợp để người đọc thấy ngay prompt đang hoạt động thế nào.
    counts: dict[str, int] = {}
    for obj in results:
        key = str(obj.get("content_type"))
        counts[key] = counts.get(key, 0) + 1
    lines = [
        "# Unified extraction — 30 trang đầu",
        "",
        f"- Model: `{args.model}` (chế độ TEXT-FROM-OCR, chưa có VLM key)",
        f"- Số trang thành công: **{len(results)}/{len(targets)}**",
        f"- Phân loại: `{counts}`",
        f"- Lỗi: {len(errors)}",
        "",
        "| Trang | content_type | section_path | figure_id | #blocks | caption/decription ngắn |",
        "|---:|---|---|---|---:|---|",
    ]
    for obj in sorted(results, key=lambda o: o["_page"]):
        fig = obj.get("figure") or {}
        desc = str(fig.get("description") or "")
        lines.append(
            f"| {obj['_page']} | {obj.get('content_type')} "
            f"| {str(obj.get('section_path') or '')[:60]} "
            f"| {str(fig.get('figure_id') or '')} "
            f"| {len(obj.get('blocks') or [])} | {desc[:70]} |"
        )
    if errors:
        lines += ["", "## Lỗi", ""] + [f"- {e}" for e in errors]
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    asyncio.run(main())

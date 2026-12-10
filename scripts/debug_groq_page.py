"""Debug tạm: kiểm tra tại sao một trang trả content rỗng."""
import asyncio
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from local_settings import get_settings
from scripts.run_unified_extraction import PROMPT_FILE, build_user_content, read_pages


async def main() -> None:
    settings = get_settings()
    pages = read_pages()
    page = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    model = sys.argv[2] if len(sys.argv) > 2 else "openai/gpt-oss-120b"
    content = build_user_content(page, pages, PROMPT_FILE.read_text(encoding="utf-8"))
    async with httpx.AsyncClient(
        base_url=settings.openai_compat_base_url,
        headers={"Authorization": f"Bearer {settings.openai_compat_api_key}"},
        timeout=180,
    ) as client:
        resp = await client.post(
            "/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_completion_tokens": 8192,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
            },
        )
        print("status", resp.status_code)
        data = resp.json()
        print("usage", data.get("usage"))
        msg = data["choices"][0]["message"]
        print("keys", list(msg.keys()))
        print("reasoning_len", len(str(msg.get("reasoning") or "")))
        print("content_len", len(str(msg.get("content") or "")))
        print("content_head", str(msg.get("content") or "")[:300])
        print("finish", data["choices"][0].get("finish_reason"))


if __name__ == "__main__":
    asyncio.run(main())

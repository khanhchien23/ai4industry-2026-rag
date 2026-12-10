"""Đọc tối thiểu 4 biến cần thiết từ D:\\AgentOCR\\.env (không phụ thuộc src/core của OtoPro)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent


def get_settings() -> SimpleNamespace:
    env: dict[str, str] = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return SimpleNamespace(
        openai_compat_base_url=env.get("OPENAI_COMPAT_BASE_URL", "https://api.groq.com/openai/v1"),
        openai_compat_api_key=env.get("OPENAI_COMPAT_API_KEY", ""),
        gemini_api_key=env.get("GEMINI_API_KEY", ""),
        gemini_fast_model=env.get("GEMINI_FAST_MODEL", "gemini-2.5-flash"),
    )

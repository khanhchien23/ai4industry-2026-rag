"""
CLI nhanh để hỏi trực tiếp 1 câu hỏi hoặc chấm 1 file JSONL bằng AI4IndustryRAGPipeline.

Ví dụ chạy local (RTX 4060 8GB):
    uv run python scripts/ask.py --config configs/rag.yaml ^
        --question "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?" ^
        --a "Cáp đồng trục mỏng, 185 m" --b "Cáp xoắn cặp, 100 m" --c "Cáp quang, 2000 m" --d "Cáp đồng trục dày, 500 m"

Ví dụ chuyển sang Kaggle Qwen3.5-4B no-thinking (chỉ đổi đúng --config):
    uv run python scripts/ask.py --config configs/rag_kaggle_qwen35.yaml --question "..."
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="AI4Industry 2026 Offline RAG CLI")
    parser.add_argument("--config", default="configs/rag.yaml", help="Đường dẫn file cấu hình YAML")
    parser.add_argument("--question", required=True, help="Nội dung câu hỏi")
    parser.add_argument("--a", default=None, help="Phương án A")
    parser.add_argument("--b", default=None, help="Phương án B")
    parser.add_argument("--c", default=None, help="Phương án C")
    parser.add_argument("--d", default=None, help="Phương án D")
    parser.add_argument("--format", default=None, choices=["single_choice", "multi_select", "true_false"])
    args = parser.parse_args()

    options: dict[str, str] | None = {}
    for key, val in (("A", args.a), ("B", args.b), ("C", args.c), ("D", args.d)):
        if val is not None:
            options[key] = val
    if not options:
        options = None

    pipeline = AI4IndustryRAGPipeline(args.config)
    ans = pipeline.answer(args.question, options=options, answer_format=args.format)

    print(json.dumps(asdict(ans), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

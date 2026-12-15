"""
Kiểm tra & xem trước prompt trong configs/prompts.yaml — KHÔNG cần GPU, KHÔNG nạp model.

  python scripts/check_prompts.py                      # kiểm tra cú pháp YAML, đủ mục, đúng tên biến
  python scripts/check_prompts.py --list               # liệt kê các mục prompt
  python scripts/check_prompts.py --show user.logprob  # xem 1 mục đã điền dữ liệu mẫu
  python scripts/check_prompts.py --show-all           # xem toàn bộ prompt đã điền dữ liệu mẫu
  python scripts/check_prompts.py --file my_prompts.yaml   # kiểm tra file khác

Muốn xem prompt THẬT của từng câu hỏi khi chạy server: đặt RAG_DEBUG_PROMPTS=1 rồi xem logs/prompts/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.reasoning.prompts import (  # noqa: E402
    DEFAULT_PROMPTS_PATH,
    PROMPT_SCHEMA,
    PromptBook,
    PromptError,
)

SAMPLE_VALUES = {
    "context": "[Trang 45] PROFIBUS-DP dùng phương pháp truy nhập Master/Slave kết hợp Token Passing ...",
    "binary_hint": "",
    "images_note": "",
    "question": "Phương pháp truy nhập bus nào được PROFIBUS-DP sử dụng?",
    "options": "A. CSMA/CD\nB. Master/Slave kết hợp Token Passing\nC. TDMA\nD. CSMA/CA",
    "format_instruction": "\nĐịnh dạng: CHỌN 1 ĐÁP ÁN (A/B/C/D). Trả lời đúng 1 dòng dạng: Đáp án: <chữ cái>",
    "option_analysis_example": '"A": "Đúng/Sai - lý do ngắn", "B": "Đúng/Sai - lý do ngắn"',
    "formulas": "- [F01] Thời gian bit (Trang 33): ...",
    "error": "NameError: name 'R' is not defined",
    "code": "R = 9600\nresult = 1 / R\nprint(result)",
    "formula_used": "T_bit = 1/R",
    "parameters": "R = 9600 bit/s",
    "python_result": "THÀNH CÔNG | result = 0.000104 | stdout = 0.000104",
    "keys": "A/B/C/D",
    "key": "A",
    "true_label": "Đúng",
    "false_label": "Sai",
    "option_lines": "A: Đúng/Sai\nB: Đúng/Sai",
    "first_key": "A",
    "count": 1,
    "image_slot": "<<IMAGE_SLOT>>",
    "formula_id": "F01",
    "name": "Thời gian bit",
    "pages": "[33]",
    "latex": "T_b = 1/R",
    "variables": "R: tốc độ bit (bit/s)",
    "conventions": "1 kbit/s = 1000 bit/s",
    "example": "R = 9600 -> T_b = 104 µs",
    "python_template": "result = 1 / R",
    "result": "0.000104",
    "stdout": "0.000104",
    "src": "0111111",
    "dst": "01111101",
    "expected": "01111101",
    "max_ones": 6,
    "algo": "HDLC bit-stuffing",
    "status": "KHỚP CHÍNH XÁC (ĐÚNG)",
    "ones": 3,
    "even": "10111",
    "odd": "10110",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_PROMPTS_PATH, help="file prompt cần kiểm tra")
    ap.add_argument("--list", action="store_true", help="liệt kê các mục")
    ap.add_argument("--show", metavar="MUC", help="xem 1 mục đã điền dữ liệu mẫu, vd user.logprob")
    ap.add_argument("--show-all", action="store_true", help="xem toàn bộ các mục")
    args = ap.parse_args()

    try:
        book = PromptBook(args.file)
    except PromptError as exc:
        print(f"LỖI ❌\n{exc}")
        return 1
    print(f"OK ✅  {book.path} — {len(book.keys())} mục, đủ mục bắt buộc, tên biến hợp lệ.")

    if args.list:
        for k in book.keys():
            allowed = ", ".join(sorted(PROMPT_SCHEMA[k])) or "-"
            print(f"  {k:48s} biến: {allowed}")

    targets = book.keys() if args.show_all else ([args.show] if args.show else [])
    for k in targets:
        if k not in PROMPT_SCHEMA:
            print(f"\nKhông có mục `{k}`. Dùng --list để xem tên các mục.")
            return 1
        print(f"\n{'=' * 30} {k} {'=' * 30}")
        print(book.render(k, **SAMPLE_VALUES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

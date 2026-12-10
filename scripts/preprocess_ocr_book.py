"""
Tiền xử lý văn bản OCR thủ công (thư mục data/ocr/text) -> kho chunk sẵn cho Hybrid RAG.

TAI SAO VIẾT RIÊNG:
- Ảnh scan PDF thường có header/footer lặp lại (tên chương, số trang in). Nếu không
  bỏ, BM25 bị nhiễu và chunk bị cắt ngang bởi rác.
- RAG trong dự án (src/knowledge/rag.py) cần 4 trường: doc_key, title, content,
  source_url + access_level. File đầu ra vì thế khớp TRỰC TIẾPschema knowledge_docs.
- Chunk theo RUNG (section 2.3.1...) chứ không cắt cứng theo số ký tự: câu trả
  lời RAG cần ngữ cảnh đề mục, và trích dẫn được page_start/page_end cụ thể.

CÁCH CHẠY: uv run python scripts/preprocess_ocr_book.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "data" / "ocr" / "text"
OUT_DIR = ROOT / "data" / "ocr"
BOOK_NAME = "Data-AI4I-Hackathon.pdf"

PAGE_RE = re.compile(r"^===== PAGE (\d+) =====\s*$", re.MULTILINE)
# Header/footer lặp trên từng trang in của sách -> bỏ để không làm nhiễu BM25.
HEADER_RE = re.compile(r"^\s*(Chương\s+\d+:\s*[^\n]+|\d+\.\d+(?:\.\d+)?\s+[^\n]+|\d+)\s*$")
FIG_RE = re.compile(r"^\[minh họa:.*\]$", re.MULTILINE)
HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*\s+.+|Chương\s+\d+:.+)$")

TARGET_CHARS = 900   # ~200-300 token: đủ ngữ nghĩa, không loãng context
OVERLAP_CHARS = 120  # chèn phần cuối chunk trước vào chunk sau để không mất câu bị cắt ranh giới


def read_pages() -> dict[int, str]:
    """Gom các batch_*.md theo thứ tự số, tách từng trang."""
    pages: dict[int, str] = {}
    for path in sorted(TEXT_DIR.glob("batch_*.md"), key=lambda p: int(p.stem.split("_")[1])):
        raw = path.read_text(encoding="utf-8")
        parts = PAGE_RE.split(raw)
        # parts = [preamble, page_no, text, page_no, text, ...]
        for i in range(1, len(parts), 2):
            page_no = int(parts[i])
            body = parts[i + 1].strip()
            if body:
                pages[page_no] = body
    return pages


def clean_page(text: str) -> str:
    """Bỏ header/footer, gộp gạch đầu dòng, chuẩn hóa khoảng trắng."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Dòng tiêu đề chạy ngang đầu trang (vd "Chương 2: Cơ sở kỹ thuật 38")
        if re.match(r"^(Chương\s+\d+:\s*.+\s+\d+|\d+\s+Chương\s+\d+:|\d+\.\d+\s+.+\s+\d+)$", line):
            continue
        # Số trang đứng riêng (hiếm, chỉ khi OCR tách dòng)
        if re.fullmatch(r"\d{1,3}", line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    # Gom các bullet bị xuống dòng; giữ dấu '•' để BM25 bắt cụm từ đầu dòng.
    text = re.sub(r"\n(?=[^\n•\-])", " ", text)  # nối dòng thường vào đoạn trước
    text = re.sub(r" +", " ", text)
    return text.strip()


def split_sections(pages: dict[int, str]) -> list[dict]:
    """Gom các đoạn theo đề mục; mỗi đoạn giữ page_start/page_end để trích nguồn."""
    sections: list[dict] = []
    current: dict | None = None
    for page_no in sorted(pages):
        for para in clean_page(pages[page_no]).split("\n"):
            para = para.strip()
            if not para:
                continue
            is_heading = bool(HEADING_RE.match(para)) and len(para) < 90
            if is_heading or current is None:
                if current and current["body"]:
                    sections.append(current)
                current = {
                    "title": para if is_heading else "Mạng truyền thông công nghiệp",
                    "body": "" if is_heading else para,
                    "page_start": page_no,
                    "page_end": page_no,
                }
            else:
                current["body"] += (" " if current["body"] else "") + para
                current["page_end"] = page_no
    if current and current["body"]:
        sections.append(current)
    return sections


def chunk_sections(sections: list[dict]) -> list[dict]:
    """Cắt mỗi section thành chunk ~TARGET_CHARS, có overlap."""
    chunks: list[dict] = []
    for sec in sections:
        body = re.sub(r"\s+", " ", sec["body"]).strip()
        start = 0
        idx = 1
        while start < len(body):
            end = min(start + TARGET_CHARS, len(body))
            if end < len(body):
                cut = body.rfind(" ", start + TARGET_CHARS // 2, end)
                if cut > start:
                    end = cut
            content = body[start:end].strip()
            if content:
                chunks.append(
                    {
                        "doc_key": f"book-ai4i-p{sec['page_start']:04d}-c{idx:02d}",
                        "title": sec["title"],
                        "content": content,
                        "source_url": f"local://{BOOK_NAME}#page={sec['page_start']}",
                        "access_level": "public",
                        "metadata": {
                            "page_start": sec["page_start"],
                            "page_end": sec["page_end"],
                            "book": "Mạng truyền thông công nghiệp - Hoàng Minh Sơn (2006)",
                        },
                    }
                )
            idx += 1
            if end >= len(body):
                break
            start = max(start + 1, end - OVERLAP_CHARS)
    return chunks


def main() -> None:
    pages = read_pages()
    if not pages:
        raise SystemExit("Không tìm thấy batch OCR nào trong data/ocr/text/")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    full = "\n\n".join(f"===== TRANG {n} =====\n{clean_page(t)}" for n, t in sorted(pages.items()))
    (OUT_DIR / "book_full.txt").write_text(full, encoding="utf-8")

    page_rows = [
        {"page": n, "text": clean_page(t), "source_url": f"local://{BOOK_NAME}#page={n}"}
        for n, t in sorted(pages.items())
    ]
    with (OUT_DIR / "book_pages.jsonl").open("w", encoding="utf-8") as f:
        for row in page_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    chunks = chunk_sections(split_sections(pages))
    with (OUT_DIR / "book_chunks.jsonl").open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"pages={len(pages)} sections={len(split_sections(pages))} chunks={len(chunks)}")
    print(f"-> {OUT_DIR / 'book_chunks.jsonl'}")


if __name__ == "__main__":
    main()

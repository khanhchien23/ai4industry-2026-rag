"""
Tách đề thi nhập dạng 1 ô text (có thể kèm ảnh / PDF) thành các câu hỏi có cấu trúc.

Hỗ trợ đúng định dạng đề mẫu BTC (Sample-AI4I-Hackathon.docx):
    Câu 1 . (Chọn 1 đáp án) <thân câu hỏi> A. ... B. ... C. ... D. ...
    Câu 2 . (Chọn nhiều đáp án) ...
    Câu 9 . (Đúng/sai) <nhận định> A. Đúng   B. Sai
- Phương án có thể nằm mỗi dòng một phương án hoặc cùng một dòng ("A. Đúng   B. Sai").
- Một ô text có thể chứa 1 câu (không cần "Câu N") hoặc nhiều câu.
- Nhãn "(Chọn 1 đáp án)" / "(Chọn nhiều đáp án)" / "(Đúng/sai)" được dùng làm gợi ý định dạng đáp án.

PDF: lấy text theo đúng thứ tự trên trang và các ảnh nhúng; mỗi ảnh được gắn vào câu hỏi
chứa vị trí của ảnh. PDF dạng scan (không có lớp text) được render thành ảnh từng trang.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

# ==============================================================================
# GIỚI HẠN AN TOÀN CHO FILE TẢI LÊN
# ==============================================================================
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_IMAGES_PER_QUESTION = 6
MAX_PDF_PAGES = 30
MIN_EMBEDDED_IMAGE_SIDE = 60      # bỏ icon / đường kẻ nhỏ trong PDF
SCANNED_TEXT_CHARS_PER_PAGE = 25  # ít hơn mức này -> coi trang là ảnh scan
DEFAULT_IMAGE_MAX_SIDE = 1024     # cạnh dài tối đa sau khi chuẩn hóa ảnh

# ==============================================================================
# REGEX NHẬN DIỆN CÂU HỎI, NHÃN ĐỊNH DẠNG, PHƯƠNG ÁN
# ==============================================================================
# "Câu 1 ." / "Câu 12:" / "Câu 3)" ở đầu dòng hoặc sau khoảng trắng
QUESTION_START_RE = re.compile(r"(?:^|(?<=\s))Câu\s*(\d{1,3})\s*[\.\:\)]", re.I)

FORMAT_TAG_RE = re.compile(
    r"\(\s*(chọn\s*1\s*đáp\s*án|chọn\s*một\s*đáp\s*án|chọn\s*nhiều\s*đáp\s*án|đúng\s*/\s*sai)\s*\)",
    re.I,
)

# Ký hiệu phương án: chữ A–H đứng đầu dòng hoặc sau khoảng trắng, theo sau là . ) hoặc :
OPTION_MARK_RE = re.compile(r"(?:^|(?<=\s))([A-H])\s*[\.\)\:](?=\s)")
# Phương án / ý viết thường "a) ...", "b. ..." — CHỈ nhận ở đầu dòng (tránh nhầm chữ "a." trong câu)
LOWER_OPTION_MARK_RE = re.compile(r"(?:^|(?<=\n))[ \t]*([a-h])\s*[\.\)](?=\s)")
# Lời dẫn kiểu đề Đúng/Sai nhiều ý: "Trong mỗi ý a), b), c), d) thí sinh chọn đúng hoặc sai"
TF_STATEMENTS_RE = re.compile(r"đúng\s*(?:hoặc|hay|/)\s*sai", re.I)

TRUE_WORDS = {"đúng", "true"}
FALSE_WORDS = {"sai", "false"}


@dataclass
class ParsedQuestion:
    question: str
    options: dict[str, str] | None
    answer_format_hint: str | None  # single_choice | multi_select | true_false | None
    number: int | None = None
    images: list[bytes] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def preview(self, n: int = 90) -> str:
        q = self.question.replace("\n", " ")
        return q[:n] + ("..." if len(q) > n else "")


# ==============================================================================
# TÁCH PHƯƠNG ÁN A/B/C/D TRONG MỘT KHỐI CÂU HỎI
# ==============================================================================
def _find_option_chain(text: str, mark_re: re.Pattern[str] = OPTION_MARK_RE) -> list[tuple[str, int, int]]:
    """
    Tìm chuỗi ký hiệu phương án liên tiếp A, B, C, ... theo đúng thứ tự xuất hiện.
    Trả về [(chữ_cái, vị_trí_bắt_đầu_ký_hiệu, vị_trí_bắt_đầu_nội_dung), ...].

    Chọn chuỗi dài nhất; nếu bằng nhau chọn chuỗi bắt đầu muộn nhất (phương án luôn nằm cuối câu),
    để tránh nhầm chữ "A." trong thân câu hỏi.
    """
    marks = [(m.group(1).upper(), m.start(1), m.end()) for m in mark_re.finditer(text)]
    best: list[tuple[str, int, int]] = []
    for i, (letter, _, _) in enumerate(marks):
        if letter != "A":
            continue
        chain = [marks[i]]
        expected = "B"
        for nxt in marks[i + 1:]:
            if nxt[0] == expected:
                chain.append(nxt)
                expected = chr(ord(expected) + 1)
        if len(chain) >= 2 and len(chain) >= len(best):
            best = chain
    return best


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_question_block(block: str, number: int | None = None) -> ParsedQuestion:
    """Tách 1 khối text thành thân câu hỏi + phương án + gợi ý định dạng."""
    warnings: list[str] = []
    text = block.strip()

    fmt_hint: str | None = None
    m_tag = FORMAT_TAG_RE.search(text)
    if m_tag:
        tag = _clean(m_tag.group(1)).lower()
        if "nhiều" in tag:
            fmt_hint = "multi_select"
        elif "sai" in tag:
            fmt_hint = "true_false"
        else:
            fmt_hint = "single_choice"
        text = (text[: m_tag.start()] + " " + text[m_tag.end():]).strip()

    chain = _find_option_chain(text)
    lowercase_marks = False
    if not chain:  # thử dạng a) b) c) d) ở đầu dòng
        chain = _find_option_chain(text, LOWER_OPTION_MARK_RE)
        lowercase_marks = bool(chain)
    options: dict[str, str] | None = None
    stem = text
    if chain:
        stem = text[: chain[0][1]]
        options = {}
        for idx, (letter, _, content_start) in enumerate(chain):
            content_end = chain[idx + 1][1] if idx + 1 < len(chain) else len(text)
            val = _clean(text[content_start:content_end])
            if val:
                options[letter] = val
        if len(options) < 2:
            options = None

    stem = _clean(stem)
    if not stem:
        warnings.append("empty_question_stem")

    # Đề Đúng/Sai dạng "A. Đúng  B. Sai" -> giữ phương án chữ cái, đánh dấu định dạng true_false
    if options and len(options) == 2:
        vals = {v.strip().lower().rstrip(".") for v in options.values()}
        if vals <= (TRUE_WORDS | FALSE_WORDS) and len(vals) == 2:
            fmt_hint = fmt_hint or "true_false"

    # Đề Đúng/Sai NHIỀU Ý (mỗi ý a, b, c, d là 1 nhận định Đúng/Sai) -> chấm từng ý như chọn nhiều:
    # đáp án = các ý ĐÚNG, các ý còn lại là SAI
    is_tf_statements = bool(options) and len(options) > 2 and (
        fmt_hint == "true_false" or (lowercase_marks and fmt_hint is None and TF_STATEMENTS_RE.search(stem))
    )
    if is_tf_statements:
        fmt_hint = "multi_select"
        warnings.append("dung_sai_nhieu_y: đáp án là các ý ĐÚNG, các ý không được chọn là SAI")

    if options is None and fmt_hint in ("single_choice", "multi_select"):
        warnings.append("options_not_found")

    return ParsedQuestion(
        question=stem,
        options=options,
        answer_format_hint=fmt_hint,
        number=number,
        warnings=warnings,
    )


def split_questions(text: str) -> list[tuple[int | None, int, int]]:
    """
    Chia text thành các khối theo mốc "Câu N".
    Trả về [(số_câu, vị_trí_bắt_đầu, vị_trí_kết_thúc), ...]. Không có mốc -> cả text là 1 câu.
    """
    starts = [(int(m.group(1)), m.start(), m.end()) for m in QUESTION_START_RE.finditer(text)]
    if not starts:
        return [(None, 0, len(text))]
    spans: list[tuple[int | None, int, int]] = []
    # Phần text trước "Câu 1" (vd tiêu đề đề thi) bị bỏ qua nếu không chứa phương án
    head = text[: starts[0][1]]
    if _find_option_chain(head):
        spans.append((None, 0, starts[0][1]))
    for i, (num, s, _) in enumerate(starts):
        e = starts[i + 1][1] if i + 1 < len(starts) else len(text)
        spans.append((num, s, e))
    return spans


def _strip_question_label(block: str) -> str:
    return QUESTION_START_RE.sub("", block, count=1).strip()


def parse_text(text: str) -> list[ParsedQuestion]:
    """Tách 1 ô text (1 hoặc nhiều câu) thành danh sách câu hỏi."""
    text = (text or "").replace("\r\n", "\n").replace(" ", " ")
    out: list[ParsedQuestion] = []
    for num, s, e in split_questions(text):
        block = _strip_question_label(text[s:e]) if num is not None else text[s:e]
        if not block.strip():
            continue
        out.append(parse_question_block(block, number=num))
    return out


# ==============================================================================
# ẢNH: KIỂM TRA ĐỊNH DẠNG THẬT + THU NHỎ
# ==============================================================================
def normalize_image(data: bytes, max_side: int = DEFAULT_IMAGE_MAX_SIDE) -> bytes:
    """
    Mở ảnh bằng Pillow (xác thực đúng là ảnh, không tin phần mở rộng tên file),
    chuyển RGB, thu nhỏ cạnh dài về <= max_side, xuất PNG.
    """
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        im.load()
        img = im.convert("RGB")
    w, h = img.size
    scale = max_side / float(max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


# ==============================================================================
# PDF: TEXT THEO THỨ TỰ ĐỌC + ẢNH NHÚNG (CÓ VỊ TRÍ) / ẢNH SCAN
# ==============================================================================
@dataclass
class PdfContent:
    text: str
    image_offsets: list[tuple[int, bytes]]  # (vị trí ký tự trong text, ảnh PNG)
    scanned: bool
    pages: int
    warnings: list[str] = field(default_factory=list)


def extract_pdf(data: bytes, image_max_side: int = DEFAULT_IMAGE_MAX_SIDE) -> PdfContent:
    """
    Đọc PDF bằng PyMuPDF:
    - Trang có lớp text: lấy các khối text + ảnh theo thứ tự từ trên xuống; mỗi ảnh ghi lại
      vị trí ký tự hiện tại trong text để biết ảnh thuộc câu hỏi nào.
    - Trang scan (gần như không có text): render cả trang thành ảnh.
    """
    import fitz  # PyMuPDF

    warnings: list[str] = []
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        n_pages = doc.page_count
        if n_pages > MAX_PDF_PAGES:
            warnings.append(f"pdf_truncated_to_{MAX_PDF_PAGES}_pages")
        parts: list[str] = []
        cur_len = 0
        image_offsets: list[tuple[int, bytes]] = []
        scanned_pages = 0

        for pno in range(min(n_pages, MAX_PDF_PAGES)):
            page = doc[pno]
            page_text_len = len(page.get_text("text").strip())

            if page_text_len < SCANNED_TEXT_CHARS_PER_PAGE:
                scanned_pages += 1
                pix = page.get_pixmap(dpi=150)
                image_offsets.append((cur_len, normalize_image(pix.tobytes("png"), image_max_side)))
                continue

            items: list[tuple[float, float, str, object]] = []
            for b in page.get_text("blocks"):
                x0, y0, _x1, _y1, txt, _no, btype = b[:7]
                if btype == 0 and txt.strip():
                    items.append((y0, x0, "text", txt))
            for info in page.get_image_info(xrefs=True):
                bx0, by0, bx1, by1 = info["bbox"]
                if (bx1 - bx0) < MIN_EMBEDDED_IMAGE_SIDE or (by1 - by0) < MIN_EMBEDDED_IMAGE_SIDE:
                    continue
                items.append((by0, bx0, "image", info))
            items.sort(key=lambda it: (round(it[0], 1), it[1]))

            for _y, _x, kind, payload in items:
                if kind == "text":
                    chunk = str(payload).strip() + "\n"
                    parts.append(chunk)
                    cur_len += len(chunk)
                    continue
                info = payload  # type: ignore[assignment]
                try:
                    xref = int(info.get("xref", 0))  # type: ignore[union-attr]
                    if xref > 0:
                        raw = doc.extract_image(xref)["image"]
                    else:  # ảnh inline không có xref -> chụp đúng vùng ảnh trên trang
                        clip = fitz.Rect(info["bbox"])  # type: ignore[index]
                        raw = page.get_pixmap(dpi=150, clip=clip).tobytes("png")
                    image_offsets.append((cur_len, normalize_image(raw, image_max_side)))
                except Exception as exc:  # ảnh hỏng không làm hỏng cả đề
                    warnings.append(f"pdf_image_skipped_p{pno + 1}:{type(exc).__name__}")
            parts.append("\n")
            cur_len += 1

        return PdfContent(
            text="".join(parts),
            image_offsets=image_offsets,
            scanned=scanned_pages > 0 and scanned_pages == min(n_pages, MAX_PDF_PAGES),
            pages=n_pages,
            warnings=warnings,
        )
    finally:
        doc.close()


# ==============================================================================
# GHÉP TẤT CẢ: TEXT Ô NHẬP + FILE ĐÍNH KÈM -> DANH SÁCH CÂU HỎI
# ==============================================================================
def build_questions(
    text: str,
    files: list[tuple[str, bytes]],
    image_max_side: int = DEFAULT_IMAGE_MAX_SIDE,
) -> tuple[list[ParsedQuestion], list[str]]:
    """
    text  : nội dung ô nhập (có thể rỗng nếu đề nằm trong PDF).
    files : [(tên_file, bytes)] gồm ảnh và/hoặc PDF.

    Quy tắc:
    - Ảnh tải lên trực tiếp -> gắn vào câu hỏi trong ô text (nếu ô text có nhiều câu: gắn vào câu đầu
      tiên và cảnh báo, vì không xác định được ảnh thuộc câu nào).
    - PDF có lớp text -> tách câu hỏi từ text PDF; ảnh nhúng gắn vào câu chứa vị trí của ảnh.
    - PDF scan -> ảnh từng trang được coi như ảnh đính kèm của câu hỏi trong ô text.
    """
    warnings: list[str] = []
    direct_images: list[bytes] = []
    pdf_questions: list[ParsedQuestion] = []

    for name, data in files:
        if not data:
            continue
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"File '{name}' vượt quá {MAX_FILE_BYTES // (1024 * 1024)} MB.")
        if is_pdf(data):
            pdf = extract_pdf(data, image_max_side)
            warnings.extend(f"{name}: {w}" for w in pdf.warnings)
            if pdf.scanned or not pdf.text.strip():
                direct_images.extend(img for _, img in pdf.image_offsets)
                warnings.append(
                    f"{name}: PDF dạng ảnh scan (không có lớp text) — chưa có OCR, "
                    "nội dung câu hỏi phải được nhập ở ô text; các trang PDF được gửi kèm như ảnh."
                )
                continue
            pdf_text = pdf.text.replace(" ", " ")
            for num, s, e in split_questions(pdf_text):
                block = pdf_text[s:e]
                if num is not None:
                    block = _strip_question_label(block)
                if not block.strip():
                    continue
                pq = parse_question_block(block, number=num)
                pq.images = [img for off, img in pdf.image_offsets if s <= off < e]
                pdf_questions.append(pq)
            continue
        try:
            direct_images.append(normalize_image(data, image_max_side))
        except Exception:
            raise ValueError(f"File '{name}' không phải ảnh hoặc PDF hợp lệ.")

    text_questions = parse_text(text) if (text or "").strip() else []

    questions = text_questions + pdf_questions
    if not questions:
        if direct_images:
            raise ValueError(
                "Chưa có nội dung câu hỏi: hãy nhập câu hỏi và các phương án vào ô text "
                "(ảnh/PDF scan chỉ là tài liệu đính kèm, hệ thống chưa có OCR để tự đọc đề)."
            )
        raise ValueError("Không tìm thấy câu hỏi nào trong nội dung nhập.")

    if direct_images:
        target = text_questions[0] if text_questions else questions[0]
        target.images = direct_images + target.images
        if len(questions) > 1:
            warnings.append(
                "Có nhiều câu hỏi nhưng ảnh được tải lên riêng: ảnh được gắn vào câu đầu tiên. "
                "Để gắn đúng ảnh cho từng câu, hãy gửi từng câu một hoặc dùng PDF có ảnh nằm trong câu."
            )

    for q in questions:
        if len(q.images) > MAX_IMAGES_PER_QUESTION:
            q.warnings.append(f"images_truncated_to_{MAX_IMAGES_PER_QUESTION}")
            q.images = q.images[:MAX_IMAGES_PER_QUESTION]

    return questions, warnings

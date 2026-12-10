"""
Bước 1 — Pipeline Tiền xử lý & Chuẩn hóa Dữ liệu OCR cho AI4Industry Challenge 2026.

Đầu vào (read-only):
    C:\\Downloads\\pages\\page_001.md .. page_271.md

Đầu ra (data/preprocessed/):
    1. book_clean.md               — Toàn văn nội dung chính (tr.16–269) đã hợp nhất, sạch 100%, phân cấp 4 tầng (#..####)
    2. pages_normalized.jsonl      — Từng trang chuẩn hóa kèm metadata trang & danh sách corrections tách riêng
    3. corrections_extracted.json  — Toàn bộ 37 thẻ [Đính chính] đã phân loại Nhóm A (sửa thẳng) & Nhóm B (ghi chú kỹ thuật)
    4. glossary_index.json         — Từ điển thuật ngữ parse từ tr.270–271 + alias Việt-Anh cho Query Expansion
    5. references_extracted.jsonl  — Danh sách Tài liệu tham khảo & URL tách riêng khỏi nội dung chính
    6. preprocess_report.json      — Báo cáo kiểm định chất lượng tự động (assertions & thống kê)

Nguyên tắc thiết kế:
    - KHÔNG sửa đổi file gốc trong C:\\Downloads\\pages.
    - KHÔNG thay đổi số liệu kỹ thuật gốc của sách (tránh lệch ground-truth chấm thi theo giáo trình),
      chỉ thay thẳng lỗi chính tả/nhãn thuần túy (Nhóm A) và bóc tách đính chính kiến thức (Nhóm B) ra metadata riêng.
    - Bảo toàn chính xác ánh xạ book_page <-> pdf_page xuyên suốt tài liệu bằng comment `<!-- page: pdf=X book=Y -->`.
"""

from __future__ import annotations

import glob
import json
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PAGES_DIR = Path(r"C:\Downloads\pages")
OUT_DIR = PROJECT_ROOT / "data" / "preprocessed"

# ==============================================================================
# QUY TẮC XỬ LÝ 37 THẺ [ĐÍNH CHÍNH: ...] & 3 TYPO NHỎ
# ==============================================================================
# Nhóm A: Lỗi chính tả, tên dịch vụ, tham chiếu mục/năm, nhãn nhầm thuần túy.
# Thay thẳng bằng từ đúng để không làm rác BM25 và Dense Embedding.
GROUP_A_EXACT_REPLACEMENTS: list[tuple[int, str, str, str]] = [
    # (pdf_page, pattern_exact, replacement, reason)
    (50, "diconnect.ind", "disconnect.ind", "typo_ocr_book"),
    (68, "Identity [Đính chính: Identify]", "Identify", "typo_service_name"),
    (
        113,
        "Physikalische Technische Bundesanstalt [Đính chính: Physikalisch-Technische Bundesanstalt]",
        "Physikalisch-Technische Bundesanstalt",
        "typo_german_name",
    ),
    (126, "UTSM [Đính chính: UMTS]", "UMTS", "typo_acronym"),
    (164, "Identity [Đính chính: Identify]", "Identify", "typo_service_name"),
    (
        164,
        "TerminateUploadSegment [Đính chính: TerminateUploadSequence]",
        "TerminateUploadSequence",
        "typo_service_name",
    ),
    (
        181,
        "bit ARC đầu tiên (ARC slot) [Đính chính: ACK, ACK slot]",
        "bit ACK đầu tiên (ACK slot)",
        "typo_acronym",
    ),
    (181, "bit ARC [Đính chính: ACK]", "bit ACK", "typo_acronym"),
    (185, "mục 3.3 [Đính chính: mục 4.3]", "mục 4.3", "wrong_cross_ref"),
    (187, "SDA [Đính chính: SDS]", "SDS", "typo_acronym"),
    (201, "Mã LCR [Đính chính: LRC]", "Mã LRC", "typo_acronym"),
    (201, "→ Mã LCR (2 ký tự)", "→ Mã LRC (2 ký tự)", "typo_reverted_fix"),
    (209, "Aplication Programming Interface", "Application Programming Interface", "typo_ocr_book"),
    (226, "chu kỳ bit [Đính chính: chu kỳ bus]", "chu kỳ bus", "typo_term"),
    (242, "NetBUI [Đính chính: NetBEUI]", "NetBEUI", "typo_acronym"),
    (247, "xem 3.4 [Đính chính: mục 3.5]", "xem 3.5", "wrong_cross_ref"),
    (247, "Một bộ lặp [Đính chính: bộ chuyển mạch]", "Một bộ chuyển mạch", "typo_term_switch"),
    (
        247,
        "**[Sơ đồ] Hình 4.45: Sử dụng bộ lặp trong mạng LAN 802.3 chuyển mạch** [Đính chính: bộ chuyển mạch (switch), không phải bộ lặp]",
        "**[Sơ đồ] Hình 4.45: Sử dụng bộ chuyển mạch (switch) trong mạng LAN 802.3 chuyển mạch**",
        "typo_term_switch_caption",
    ),
    (265, "an hoàn hệ thống", "an toàn hệ thống", "typo_ocr_book"),
    (265, "COM/COM [Đính chính: COM/DCOM]", "COM/DCOM", "typo_acronym"),
    (267, "1988b [Đính chính: 1998b]", "1998b", "typo_year"),
]

# Từ khóa chuẩn bổ sung cho Nhóm B (để bước 2 gắn vào search/bm25 keywords mà không sửa câu gốc)
GROUP_B_KEYWORDS: dict[int, list[str]] = {
    51: ["4 bit = 16 địa chỉ", "2^4 = 16"],
    64: ["UDP", "User Datagram Protocol"],
    66: ["ASN.1", "Abstract Syntax Notation One"],
    75: ["Token Ring IEEE 802.5", "Token Bus IEEE 802.4"],
    87: ["Parity 2 chiều", "HD=4", "chỉ sửa được 1 bit lỗi"],
    118: ["tia hồng ngoại IR", "infrared", "UV tia cực tím"],
    123: ["phản xạ toàn phần", "arcsin(n2/n1)", "sin alpha >= n2/n1"],
    153: ["MBP IEC 61158-2", "100 Ohm", "1 uF"],
    184: ["CAN phát hiện lỗi số bit lẻ", "odd number of bit errors"],
    193: ["DeviceNet nhóm 4", "7C0 - 7EF"],
    197: ["MAP", "Manufacturing Automation Protocol", "MMS"],
    223: ["AS-i Đặt tham số", "Write_Parameter", "I4 = 1"],
    249: ["DHCP", "Dynamic Host Configuration Protocol"],
    250: ["DHCP", "Dynamic Host Configuration Protocol"],
    271: ["UDP", "User Datagram Protocol"],
}

# ==============================================================================
# QUY TẮC NHẬN DIỆN HEADING CẤP 4 (####)
# ==============================================================================
# Các dòng plain-text KHÔNG PHẢI tiêu đề phụ (đã kiểm tra đầy đủ 126 ứng viên)
PLAIN_SUBHEADING_EXCLUDE_SUBSTRINGS = (
    "Bảng ",
    "Tài liệu tham khảo",
    "Các trang Web",
    "Dãy bit ",
    "Dạng đa thức",
    "Dạng nhị phân",
    "Dạng octal",
    "Phần dư ",
    "Tên gọi:",
    "Lớp cấu trúc",
    "Đa thức phát",
    "Khoảng cách Hamming: HD",
    "Tốc độ bit tối đa",
    "Một số đặc tính cơ bản của chuẩn IEC",
    "CP 5412",
    "Ô cuối cùng trong khung MAC",
    "Ví dụ ",
)

# Các tiêu đề ngắn 2–3 ký tự viết hoa hợp lệ làm #### (ví dụ SDS ở tr.187)
SHORT_SUBHEADING_WHITELIST = {"SDS"}

# Danh sách controlled aliases bổ sung cho bài toán thi (giải quyết lệch từ vựng như Slide 5)
EXTRA_DOMAIN_ALIASES: dict[str, list[str]] = {
    "Đôi dây xoắn": ["cáp xoắn cặp", "cáp đôi dây xoắn", "Twisted Pair", "STP", "UTP"],
    "Cấu trúc bus": ["cấu trúc đường thẳng", "bus topology", "daisy-chain", "trunk-line/drop-line"],
    "Cấu trúc hình sao": ["hình sao", "star topology"],
    "Cấu trúc mạch vòng": ["mạch vòng", "ring topology", "token ring"],
    "Chủ/tớ": ["Master/Slave", "chủ - tớ", "hỏi tuần tự", "polling"],
    "Nhồi bit": ["Bit Stuffing", "chèn bit"],
    "Bit chẵn lẻ": ["Parity bit", "kiểm tra chẵn lẻ"],
    "Đồng tải nguồn": ["Bus-Powered", "cấp nguồn trên đường bus", "MBP"],
    "Bộ lặp": ["Repeater", "khuếch đại và tái tạo tín hiệu"],
    "Cầu nối": ["Bridge", "lớp 2", "LLC"],
    "Bộ chuyển mạch": ["Switch", "phân vùng xung đột", "collision domain"],
    "Bộ chia": ["Hub", "thụ động"],
    "Modbus": [
        "Read Coils (01)",
        "Read Discrete Inputs (02)",
        "Read Holding Registers (03)",
        "Read Input Registers (04)",
        "Write Single Coil (05)",
        "Write Single Register (06)",
        "Write Multiple Coils (15)",
        "Write Multiple Registers (16)",
        "Preset Multiple Registers",
        "Force Multiple Coils",
    ],
    "OPC": ["OLE for Process Control", "Open Platform Communications", "OPC Classic", "DCOM"],
}


@dataclass
class CorrectionItem:
    id: str
    pdf_page: int
    book_page: int | None
    section: str
    group: str  # "typo_applied" | "substantive_note"
    original_snippet: str
    correction_text: str
    standard_keywords: list[str] = field(default_factory=list)


# ==============================================================================
# HÀM TIỆN ÍCH PARSE FRONTMATTER & CHUẨN HÓA
# ==============================================================================
def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Tách YAML frontmatter đơn giản (không cần PyYAML ngoài)."""
    m = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n(.*)$", raw, re.S)
    if not m:
        return {}, raw.strip()
    fm_lines = m.group(1).splitlines()
    body = m.group(2).strip()
    fm: dict[str, Any] = {}
    for line in fm_lines:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if v == "null":
            fm[k] = None
        elif v == "true":
            fm[k] = True
        elif v == "false":
            fm[k] = False
        elif v.startswith("[") and v.endswith("]"):
            try:
                fm[k] = json.loads(v)
            except Exception:
                fm[k] = v
        elif v.startswith('"') and v.endswith('"'):
            fm[k] = v[1:-1]
        elif re.fullmatch(r"-?\d+", v):
            fm[k] = int(v)
        else:
            fm[k] = v
    return fm, body


def normalize_whitespace(text: str) -> str:
    """Chuẩn hóa khoảng trắng ẩn (\u2003, non-breaking space) nhưng giữ nguyên codeblock."""
    lines = text.splitlines()
    out: list[str] = []
    in_code = False
    for line in lines:
        if line.strip().startswith("```"):
            in_code = not in_code
            out.append(line.rstrip())
            continue
        if in_code:
            out.append(line.rstrip())
        else:
            # Thay em-space và nbsp bằng space chuẩn (giữ 1 space, trừ bảng/indent)
            cleaned = line.replace("\u2003", " ").replace("\u00a0", " ")
            if not cleaned.lstrip().startswith("|"):
                cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
            out.append(cleaned.rstrip())
    return "\n".join(out)


def normalize_math_and_html(text: str) -> str:
    """
    Đồng nhất toàn bộ công thức toán về $...$ / $$...$$ và dọn thẻ HTML (<br>, <u>).
    - Lý do: dữ liệu gốc lẫn 3 kiểu LaTeX (\\(...\\), \\[...\\], $...$) và 2 loại thẻ HTML.
    """
    # 1. Block math \[ ... \] -> $$ ... $$
    text = re.sub(r"\\\[\s*(.*?)\s*\\\]", lambda m: f"$${m.group(1).strip()}$$", text, flags=re.S)
    # 2. Inline math \( ... \) -> $...$
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)

    # 3. HTML <br> trong bảng Markdown
    #    Dạng "- Initiate<br>- Abort" -> "Initiate; Abort"
    def clean_br_in_line(line: str) -> str:
        if "<br" not in line.lower():
            return line
        if line.lstrip().startswith("|"):
            # Xử lý từng cell
            cells = line.split("|")
            new_cells = []
            for c in cells:
                if "<br" in c.lower():
                    parts = [
                        re.sub(r"^\s*-\s+", "", p.strip())
                        for p in re.split(r"<br\s*/?>", c, flags=re.I)
                        if p.strip()
                    ]
                    # Nếu phần đầu là kết nối ký hiệu (VD: SD1...<br>SD4) thì nối bằng space
                    if len(parts) == 2 and parts[0].endswith("..."):
                        joined = f" {parts[0]} {parts[1]} "
                    else:
                        joined = " " + "; ".join(parts) + " "
                    new_cells.append(joined)
                else:
                    new_cells.append(c)
            return "|".join(new_cells)
        return re.sub(r"<br\s*/?>", "; ", line, flags=re.I)

    text = "\n".join(clean_br_in_line(l) for l in text.splitlines())

    # 4. HTML <u>...</u> (chỉ xuất hiện ở ví dụ parity bit p085 & bit stuffing p090)
    text = re.sub(r"<u>(.*?)</u>", r"**\1** (bit gạch chân)", text, flags=re.I)

    # 5. Đồng nhất bullet • -> -
    text = re.sub(r"^(\s*)•\s+", r"\1- ", text, flags=re.M)

    return text


def extract_and_inline_footnotes(pno: int, text: str) -> tuple[str, int]:
    """
    Gỡ toàn bộ footnote cuối trang (cả 3 kiểu: superscript ¹³⁴, số 2 ở p057, và [^n]:)
    rồi nhúng inline ngay cạnh vị trí tham chiếu.
    Nhờ vậy loại bỏ 100% lỗi footnote chặn ngang nối câu giữa 2 trang.
    """
    sup_to_num = {"¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}
    num_to_sup = {v: k for k, v in sup_to_num.items()}

    lines = text.splitlines()
    kept_lines: list[str] = []
    footnotes: dict[str, str] = {}

    for line in lines:
        s = line.strip()
        # Kiểu 1: [^5]: ...
        m1 = re.match(r"^\[\^(\d+)\]:\s*(.+)$", s)
        if m1:
            footnotes[m1.group(1)] = m1.group(2).strip()
            continue
        # Kiểu 2: ¹ Trong một số...
        m2 = re.match(r"^([¹²³⁴⁵⁶⁷⁸⁹])\s+(.+)$", s)
        if m2:
            footnotes[sup_to_num[m2.group(1)]] = m2.group(2).strip()
            continue
        # Kiểu 3: p057 dùng số thường "2 Ví dụ, một số tài liệu tiếng Đức..."
        if pno == 57:
            m3 = re.match(r"^2\s+(Ví dụ, một số tài liệu tiếng Đức.+)$", s)
            if m3:
                footnotes["2"] = m3.group(1).strip()
                continue
        kept_lines.append(line)

    if not footnotes:
        return text, 0

    body = "\n".join(kept_lines).strip()
    inlined_count = 0

    for num, fn_text in footnotes.items():
        # Trường hợp đặc biệt p125: footnote [^1] nằm bên trong bảng 3.2 -> đặt ngay dưới bảng
        if pno == 125 and num == "1":
            body = body.replace("[^1]", " (xem chú thích bảng)")
            # Chèn ngay sau dòng cuối của bảng Markdown
            blines = body.splitlines()
            last_tbl = max((i for i, l in enumerate(blines) if l.lstrip().startswith("|")), default=-1)
            if last_tbl != -1:
                blines.insert(last_tbl + 1, "")
                blines.insert(last_tbl + 2, f"(Chú thích bảng 3.2: {fn_text})")
                body = "\n".join(blines)
            inlined_count += 1
            continue

        # Tìm dấu tham chiếu [^num] hoặc superscript num_to_sup[num]
        marker_md = f"[^{num}]"
        marker_sup = num_to_sup.get(num, "")
        if marker_md in body:
            body = body.replace(marker_md, f" (Chú thích: {fn_text})", 1)
            inlined_count += 1
        elif marker_sup and marker_sup in body:
            body = body.replace(marker_sup, f" (Chú thích: {fn_text})", 1)
            inlined_count += 1
        else:
            # Fallback: gắn cuối trang nếu không tìm thấy marker
            body += f"\n\n(Chú thích: {fn_text})"
            inlined_count += 1

    return body, inlined_count


def process_corrections(
    pno: int, book_page: int | None, section_hint: str, text: str, counter_start: int
) -> tuple[str, list[CorrectionItem]]:
    """
    Xử lý 2 nhóm thẻ [Đính chính: ...]:
    - Nhóm A (typo/nhãn/tham chiếu): thay thẳng bằng từ đúng.
    - Nhóm B (kiến thức/số liệu/công thức): bóc ra khỏi giữa câu/bảng, lưu vào CorrectionItem riêng.
    """
    extracted: list[CorrectionItem] = []
    cid = counter_start

    # 1. Áp dụng Nhóm A trước
    for rule_pno, old_str, new_str, reason in GROUP_A_EXACT_REPLACEMENTS:
        if rule_pno != pno:
            continue
        while old_str in text:
            text = text.replace(old_str, new_str, 1)
            cid += 1
            extracted.append(
                CorrectionItem(
                    id=f"C{cid:03d}",
                    pdf_page=pno,
                    book_page=book_page,
                    section=section_hint,
                    group="typo_applied",
                    original_snippet=old_str,
                    correction_text=f"{old_str} => {new_str} ({reason})",
                    standard_keywords=[new_str],
                )
            )

    # 2. Bóc toàn bộ thẻ [Đính chính: ...] còn lại (Nhóm B — kiến thức/số liệu)
    #    Chú ý xử lý cả trường hợp thẻ đứng riêng 1 đoạn như ở p123.
    pattern = re.compile(r"\s*\[Đính chính:\s*([^\]]+)\]")
    matches = list(pattern.finditer(text))
    if matches:
        for m in matches:
            cid += 1
            s = max(0, m.start() - 60)
            e = min(len(text), m.end() + 40)
            snippet = text[s:e].replace("\n", " ").strip()
            corr_body = m.group(1).strip()
            # Đồng nhất ký hiệu toán bên trong correction_text sang $...$
            corr_body = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda x: f"${x.group(1).strip()}$", corr_body)
            # 3 mục Manufactoring ở p271 là typo thuần túy (đã sửa thẳng trong glossary_index.json)
            grp = (
                "typo_applied"
                if (pno == 271 and "Manufacturing" in corr_body)
                else "substantive_note"
            )
            extracted.append(
                CorrectionItem(
                    id=f"C{cid:03d}",
                    pdf_page=pno,
                    book_page=book_page,
                    section=section_hint,
                    group=grp,
                    original_snippet=snippet,
                    correction_text=corr_body,
                    standard_keywords=GROUP_B_KEYWORDS.get(pno, []),
                )
            )
        # Xóa thẻ khỏi văn bản gốc và dọn dấu cách thừa trước dấu câu
        text = pattern.sub("", text)
        text = re.sub(r" +([,.;:)])", r"\1", text)
        # Xóa dòng trống thừa nếu thẻ đứng riêng 1 dòng (p123)
        text = re.sub(r"\n{3,}", "\n\n", text)

    return text, extracted


def upgrade_subheadings_and_table_captions(pno: int, text: str) -> tuple[str, int, int]:
    """
    Nâng cấp các tiêu đề phụ (plain-text + bold-only) thành #### <Tiêu đề>,
    đồng thời chuẩn hóa mọi tiêu đề Bảng (Bảng X.Y: ...) thành **Bảng X.Y: ...**.
    """
    blocks = re.split(r"\r?\n\s*\r?\n", text)
    out_blocks: list[str] = []
    h4_added = 0
    tbl_caps = 0

    for idx, blk in enumerate(blocks):
        b = blk.strip()
        if not b:
            continue

        # Bỏ qua khối nhiều dòng, khối heading #, blockquote, bảng, list, codeblock, công thức
        if "\n" in b or b.startswith(("#", ">", "|", "-", "•", "[", "`", "$")):
            out_blocks.append(b)
            continue

        # 1. Kiểm tra dòng bold-only: **...**
        m_bold = re.fullmatch(r"\*\*([^*]+)\*\*", b)
        if m_bold:
            inner = m_bold.group(1).strip()
            if inner.startswith("Bảng "):
                out_blocks.append(f"**{inner}**")
                tbl_caps += 1
            elif inner in ("Ví dụ minh họa", "Tài liệu tham khảo"):
                out_blocks.append(b)
            else:
                out_blocks.append(f"#### {inner}")
                h4_added += 1
            continue

        # 2. Kiểm tra dòng plain-text là tiêu đề Bảng (không có **)
        if re.match(r"^Bảng\s+\d+\.\d+\s*:", b):
            out_blocks.append(f"**{b}**")
            tbl_caps += 1
            continue

        # 3. Kiểm tra dòng plain-text là tiêu đề phụ thật
        is_short_white = b in SHORT_SUBHEADING_WHITELIST
        is_candidate = (
            is_short_white
            or (
                4 <= len(b) <= 85
                and b[0].isupper()
                and not b.endswith((".", ":", ";", ",", "?", "!"))
                and "=" not in b
                and "->" not in b
                and "$" not in b
                and not any(sub in b for sub in PLAIN_SUBHEADING_EXCLUDE_SUBSTRINGS)
            )
        )
        if is_candidate:
            # Kiểm tra thêm: không phải dòng nối tiếp câu từ trang trước (ví dụ từ viết hoa lẻ đầu trang)
            # Ở trang 180 đầu trang có câu "INTERFRAME SPACE. ..." đã bị lọc bởi dấu chấm.
            out_blocks.append(f"#### {b}")
            h4_added += 1
            continue

        out_blocks.append(b)

    return "\n\n".join(out_blocks), h4_added, tbl_caps


def split_reference_blocks(
    pno: int, book_page: int, current_section: str, text: str
) -> tuple[str, list[dict[str, Any]]]:
    """
    Tách phần danh sách 'Tài liệu tham khảo' / 'Các trang Web về bus trường' và các mục [1]..[19]
    ra khỏi nội dung chính, nhưng GIỮ NGUYÊN đoạn văn xuôi 'Ghi chú' vì chứa kiến thức hay ra đề!
    """
    refs: list[dict[str, Any]] = []

    # Tìm dòng tiêu đề Tài liệu tham khảo (chỉ khi đứng riêng 1 dòng, KHÔNG khớp câu văn ở p251!)
    m = re.search(
        r"^(?:\*\*)?(Tài liệu tham khảo|Các trang Web về bus trường)(?:\*\*)?\s*$",
        text,
        re.M,
    )
    if m:
        main_part = text[: m.start()].rstrip()
        ref_part = text[m.start() :].strip()
        refs.append(
            {
                "pdf_page": pno,
                "book_page": book_page,
                "section": current_section,
                "content": ref_part,
            }
        )
        return main_part, refs

    # Trường hợp đặc biệt p116 (trang 101): toàn bộ trang là tiếp tục danh sách [2]..[5] của mục 2.9
    if pno == 116 and text.lstrip().startswith("[2]"):
        refs.append(
            {
                "pdf_page": pno,
                "book_page": book_page,
                "section": current_section,
                "content": text.strip(),
            }
        )
        return "", refs

    return text, refs


def merge_table_p164_p165(pages_data: list[dict[str, Any]]) -> bool:
    """
    Hợp nhất Bảng 4.4 (dịch vụ FMS) bị gãy qua trang 164 -> 165.
    Chuyển 4 dòng Event Management đầu trang 165 về cuối bảng trang 164 và cập nhật metadata.
    """
    p164 = next((p for p in pages_data if p["pdf_page"] == 164), None)
    p165 = next((p for p in pages_data if p["pdf_page"] == 165), None)
    if not p164 or not p165:
        return False

    lines_165 = p165["clean_body"].splitlines()
    # Lấy khối bảng ngay đầu trang 165
    tbl_end = 0
    while tbl_end < len(lines_165) and (
        lines_165[tbl_end].lstrip().startswith("|") or lines_165[tbl_end].strip() == ""
    ):
        if lines_165[tbl_end].strip() == "" and tbl_end > 0:
            break
        tbl_end += 1

    tbl_lines_165 = [l for l in lines_165[:tbl_end] if l.lstrip().startswith("|")]
    if len(tbl_lines_165) < 3:
        return False

    # Bỏ 2 dòng header lặp lại (| Dịch vụ | ... và |---|---|---|)
    data_rows = tbl_lines_165[2:]
    p164["clean_body"] = p164["clean_body"].rstrip() + "\n" + "\n".join(data_rows)
    p165["clean_body"] = "\n".join(lines_165[tbl_end:]).lstrip()
    p164["tables_on_page"] = ["Bảng 4.4"]
    p164["table_continues_from_pages"] = [164, 165]
    p165["tables_on_page"] = []  # Đã gộp trọn vẹn lên Bảng 4.4 (tr.149–150)
    return True


def should_merge_boundary(prev_text: str, next_text: str, fm_prev_cont: bool) -> bool:
    """
    Quyết định có ghép đoạn cuối trang i với đoạn đầu trang i+1 thành 1 đoạn liền mạch không.
    """
    if not prev_text.strip() or not next_text.strip():
        return False

    prev_blocks = [b.strip() for b in re.split(r"\n\s*\n", prev_text.strip()) if b.strip()]
    next_blocks = [b.strip() for b in re.split(r"\n\s*\n", next_text.strip()) if b.strip()]
    if not prev_blocks or not next_blocks:
        return False

    last_blk = prev_blocks[-1]
    first_blk = next_blocks[0]

    # Không ghép nếu một trong hai đầu là heading, bảng, blockquote, codeblock, công thức block, hoặc đầu mục bullet mới
    non_prose_starts = ("#", ">", "|", "```", "$$")
    if last_blk.startswith(non_prose_starts) or first_blk.startswith(non_prose_starts):
        return False
    if first_blk.startswith("- ") or re.match(r"^\*\*Bảng\s+", first_blk):
        return False

    # Kiểm tra dòng cuối cùng của khối cuối (có thể là bullet đang dở câu cuối trang!)
    last_line = last_blk.splitlines()[-1].strip()
    first_line = first_blk.splitlines()[0].strip()

    # Tín hiệu chắc chắn 1: đầu trang sau bắt đầu bằng chữ thường (VD: "cách khác...", "từ 1-10 Mbit/s...")
    if first_line and first_line[0].islower():
        return True

    # Tín hiệu chắc chắn 2: cuối trang trước không kết thúc bằng dấu kết câu chuẩn (VD: "Fieldbus Foundation's High" -> "Speed Ethernet")
    if last_line and not last_line.endswith((".", "?", "!", ":", "”", '"', ")")):
        # Tránh nối các dòng công thức lẻ kiểu "m = 8 bit" ở p084
        if not re.match(r"^\$?[a-zA-Z_]+\s*=", last_line):
            return True

    # Tín hiệu 3: cờ frontmatter báo nối trang và cuối trang không kết thúc bằng dấu chấm
    if fm_prev_cont and not last_line.endswith((".", "?", "!")):
        return True

    return False


def build_continuous_markdown(pages_data: list[dict[str, Any]]) -> tuple[str, int]:
    """
    Hợp nhất các trang nội dung chính (16..269) thành 1 tài liệu Markdown liên tục duy nhất:
    - Chèn marker `<!-- page: pdf=X book=Y -->` trước mỗi trang để Bước 2 truy vết chính xác số trang.
    - Nối các câu bị đứt qua ranh giới 2 trang thành cùng 1 đoạn văn (vẫn giữ marker inline nếu nối câu).
    """
    parts: list[str] = []
    merged_sentences = 0

    for idx, p in enumerate(pages_data):
        body = p["clean_body"].strip()
        if not body:
            continue
        marker = f"<!-- page: pdf={p['pdf_page']} book={p['book_page']} -->"

        if parts and should_merge_boundary(
            pages_data[idx - 1]["clean_body"], body, bool(pages_data[idx - 1]["continues_on_next_page"])
        ):
            # Nối trực tiếp đoạn đầu của trang này vào đoạn cuối của phần trước
            next_blocks = re.split(r"\n\s*\n", body)
            first_blk = next_blocks[0].strip()
            rest_blks = next_blocks[1:]

            prev_chunk = parts[-1].rstrip()
            # Xử lý dấu gạch nối ngang cuối dòng kiểu "bridge hay gateway -"
            if prev_chunk.endswith(" -"):
                parts[-1] = f"{prev_chunk} {marker} {first_blk}"
            else:
                parts[-1] = f"{prev_chunk} {marker} {first_blk}"
            merged_sentences += 1

            if rest_blks:
                parts.append("\n\n".join(b.strip() for b in rest_blks if b.strip()))
        else:
            parts.append(f"{marker}\n\n{body}")

    return "\n\n".join(parts) + "\n", merged_sentences


def parse_glossary_pages(p270_body: str, p271_body: str) -> list[dict[str, Any]]:
    """
    Parse 2 trang Danh mục thuật ngữ (page_270.md & page_271.md) thành cấu trúc chuẩn:
    - Tự động nối các mục bị xuống dòng (indent hoặc không kết thúc bằng số trang).
    - Sửa 3 lỗi chính tả 'Manufactoring' -> 'Manufacturing' và chuẩn hóa 'UDP = User Datagram Protocol'.
    - Bổ sung alias mở rộng cho Query Expansion.
    """
    combined = p270_body + "\n" + p271_body
    # Áp dụng sửa chính tả Nhóm A trong glossary
    combined = re.sub(
        r"MAP\s*\(Manufactoring Automation\s*\n\s*Protocol\)\s*\[Đính chính: Manufacturing Automation Protocol\]",
        "MAP (Manufacturing Automation Protocol)",
        combined,
    )
    combined = re.sub(
        r"MMS\s*\(Manufactoring Message\s*\n\s*Specification\)\s*\[Đính chính: Manufacturing Message Specification\]",
        "MMS (Manufacturing Message Specification)",
        combined,
    )
    combined = re.sub(
        r"MPS\s*\(Manufactoring\s*\n\s*Periodic/aperiodic Services\)\s*\[Đính chính: Manufacturing Periodic/aperiodic Services\]",
        "MPS (Manufacturing Periodic/aperiodic Services)",
        combined,
    )
    combined = combined.replace(
        "UDP (User Data Protocol), 49 [Đính chính: User Datagram Protocol]",
        "UDP (User Datagram Protocol), 49",
    )

    # Nối các dòng bị ngắt
    raw_lines = [l.replace("\u2003", " ").strip() for l in combined.splitlines()]
    entries_raw: list[str] = []
    for line in raw_lines:
        if not line or line == "Danh mục thuật ngữ":
            continue
        # Nếu dòng trước chưa kết thúc bằng chữ số (số trang) -> nối tiếp vào dòng trước
        if entries_raw and not re.search(r"\d+$", entries_raw[-1]):
            if entries_raw[-1].endswith("-"):
                entries_raw[-1] = entries_raw[-1] + line
            else:
                entries_raw[-1] = entries_raw[-1] + " " + line
        elif re.match(r"^\d+(?:[.,]\s*\d+)*$", line) and entries_raw:
            # Dòng chỉ toàn số trang nối tiếp (VD: "209", "173", "65")
            entries_raw[-1] = entries_raw[-1] + " " + line
        else:
            entries_raw.append(line)

    glossary: list[dict[str, Any]] = []
    for item in entries_raw:
        item = re.sub(r"\s+", " ", item).strip()
        # Tách phần tên thuật ngữ và danh sách số trang ở cuối
        m = re.match(r"^(.*?),\s*([\d,\.\s]+)$", item)
        if not m:
            continue
        label = m.group(1).strip()
        pages_str = m.group(2)
        book_pages = sorted({int(x) for x in re.findall(r"\d+", pages_str)})

        # Tách cụm trong ngoặc đơn (nếu có): VD "Đôi dây xoắn (Twisted Pair)" hoặc "CAN (Controller Area Network)"
        m_par = re.match(r"^([^(]+?)\s*\(([^)]+)\)$", label)
        primary = m_par.group(1).strip() if m_par else label
        in_paren = m_par.group(2).strip() if m_par else None

        aliases: list[str] = []
        if in_paren:
            aliases.append(in_paren)
        # Bổ sung domain aliases mở rộng nếu khớp
        for key, extra in EXTRA_DOMAIN_ALIASES.items():
            if key.lower() == primary.lower() or key.lower() in label.lower():
                for a in extra:
                    if a not in aliases and a != primary:
                        aliases.append(a)

        glossary.append(
            {
                "label": label,
                "primary_term": primary,
                "expanded_term": in_paren,
                "book_pages": book_pages,
                "aliases": aliases,
            }
        )

    return glossary


# ==============================================================================
# PIPELINE CHÍNH
# ==============================================================================
def run_preprocessing() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(RAW_PAGES_DIR / "page_*.md")))
    assert len(files) == 271, f"Kỳ vọng 271 file, tìm thấy {len(files)}"

    pages_main: list[dict[str, Any]] = []
    all_corrections: list[CorrectionItem] = []
    all_references: list[dict[str, Any]] = []
    total_footnotes = 0
    total_h4 = 0
    total_tbl_caps = 0
    current_section = "1.1"
    p270_body = ""
    p271_body = ""

    for fpath in files:
        raw = Path(fpath).read_text(encoding="utf-8")
        fm, body = parse_frontmatter(raw)
        pno = int(fm["pdf_page"])
        book_page = fm.get("book_page")

        # Lưu riêng 2 trang Danh mục thuật ngữ
        if pno == 270:
            p270_body = body
            continue
        if pno == 271:
            p271_body = body
            # Ghi nhận đính chính ở trang 271 vào báo cáo corrections
            _, corr_271 = process_corrections(pno, book_page, "Danh mục thuật ngữ", body, len(all_corrections))
            all_corrections.extend(corr_271)
            continue

        # Bỏ qua trang bìa / mục lục / danh mục hình vẽ (p1..p15) khỏi luồng nội dung chính
        if pno < 16:
            continue

        # Cập nhật section hiện hành từ frontmatter (đã chuẩn hóa khoảng trắng)
        secs_on_page = fm.get("sections_on_page") or []
        secs_on_page = [re.sub(r"\s+", " ", s).strip() for s in secs_on_page]
        if secs_on_page:
            m_sec = re.match(r"^(\d+(?:\.\d+)*)", secs_on_page[-1])
            if m_sec:
                current_section = m_sec.group(1)
        elif fm.get("section_at_start"):
            current_section = str(fm["section_at_start"])

        # Bước 1.1: Chuẩn hóa khoảng trắng ẩn
        body = normalize_whitespace(body)

        # Bước 1.2: Gỡ & nhúng inline Footnotes (trước khi ghép câu!)
        body, n_fn = extract_and_inline_footnotes(pno, body)
        total_footnotes += n_fn

        # Bước 1.3: Xử lý 37 thẻ [Đính chính: ...] + 3 typo nhỏ
        body, page_corrs = process_corrections(pno, book_page, current_section, body, len(all_corrections))
        all_corrections.extend(page_corrs)

        # Bước 1.4: Chuẩn hóa Toán ($...$/$$...$$), HTML (<br>, <u>), Bullet (• -> -)
        body = normalize_math_and_html(body)

        # Bước 1.5: Tách khối Tài liệu tham khảo / Các trang Web về bus trường
        body, page_refs = split_reference_blocks(pno, book_page, current_section, body)
        all_references.extend(page_refs)

        # Bước 1.6: Nâng cấp tiêu đề phụ lên #### và chuẩn hóa caption **Bảng X.Y:**
        if body:
            body, n_h4, n_tc = upgrade_subheadings_and_table_captions(pno, body)
            total_h4 += n_h4
            total_tbl_caps += n_tc

        # Xác định bảng thực sự nằm trên trang (thay vì lẫn với tables_mentioned)
        tables_on_page = re.findall(r"\*\*(Bảng\s+\d+\.\d+)\s*:", body)

        pages_main.append(
            {
                "pdf_page": pno,
                "book_page": book_page,
                "part": fm.get("part"),
                "section_at_start": fm.get("section_at_start"),
                "sections_on_page": secs_on_page,
                "figures": fm.get("figures") or [],
                "tables_on_page": tables_on_page,
                "continues_from_previous_page": bool(fm.get("continues_from_previous_page")),
                "continues_on_next_page": bool(fm.get("continues_on_next_page")),
                "correction_ids": [c.id for c in page_corrs if c.group == "substantive_note"],
                "clean_body": body,
            }
        )

    # Bước 1.7: Hợp nhất Bảng 4.4 tràn trang 164 -> 165
    merged_table_4_4 = merge_table_p164_p165(pages_main)

    # Bước 1.8: Hợp nhất thành book_clean.md liên tục (tự động nối câu đứt trang)
    book_clean_md, merged_sentences = build_continuous_markdown(pages_main)

    # Bước 1.9: Parse Glossary từ p270–271
    glossary = parse_glossary_pages(p270_body, p271_body)

    # ==========================================================================
    # GHI ĐẦU RA
    # ==========================================================================
    (OUT_DIR / "book_clean.md").write_text(book_clean_md, encoding="utf-8")

    with (OUT_DIR / "pages_normalized.jsonl").open("w", encoding="utf-8") as f:
        for p in pages_main:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    (OUT_DIR / "corrections_extracted.json").write_text(
        json.dumps([asdict(c) for c in all_corrections], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "glossary_index.json").write_text(
        json.dumps(glossary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (OUT_DIR / "references_extracted.jsonl").open("w", encoding="utf-8") as f:
        for r in all_references:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ==========================================================================
    # KIỂM ĐỊNH ĐỊNH LƯỢNG (ASSERTIONS & THỐNG KÊ)
    # ==========================================================================
    remaining_dinh_chinh = len(re.findall(r"\[Đính chính:", book_clean_md))
    remaining_html = len(re.findall(r"<(?:br|u)\b", book_clean_md, re.I))
    remaining_old_math = len(re.findall(r"\\[(\[]", book_clean_md))
    remaining_dot_bullets = len(re.findall(r"^\s*•\s+", book_clean_md, re.M))

    heading_counts = Counter(len(m.group(1)) for m in re.finditer(r"^(#{1,4})\s+", book_clean_md, re.M))

    # Đo phân bố độ dài từng tiểu mục (sau khi đã nâng cấp ####!)
    sec_sizes: list[tuple[int, str]] = []
    cur_h = "ROOT"
    buf: list[str] = []
    for line in book_clean_md.splitlines():
        mh = re.match(r"^(#{1,4})\s+(.+)", line)
        if mh:
            if buf:
                est_tok = int(len(" ".join(buf).split()) * 1.35)
                if est_tok > 0:
                    sec_sizes.append((est_tok, cur_h))
            cur_h = f"{mh.group(1)} {mh.group(2).strip()}"
            buf = []
        elif not line.startswith("<!-- page:"):
            buf.append(line)
    if buf:
        sec_sizes.append((int(len(" ".join(buf).split()) * 1.35), cur_h))
    sec_sizes.sort(reverse=True)

    report = {
        "input_files": len(files),
        "main_content_pages": len(pages_main),
        "book_clean_chars": len(book_clean_md),
        "book_clean_words": len(book_clean_md.split()),
        "est_total_tokens": int(len(book_clean_md.split()) * 1.35),
        "merged_sentences_across_pages": merged_sentences,
        "merged_table_4_4_p164_p165": merged_table_4_4,
        "footnotes_inlined": total_footnotes,
        "h4_subheadings_upgraded": total_h4,
        "table_captions_standardized": total_tbl_caps,
        "corrections_total": len(all_corrections),
        "corrections_group_a_typo_applied": sum(1 for c in all_corrections if c.group == "typo_applied"),
        "corrections_group_b_substantive_notes": sum(1 for c in all_corrections if c.group == "substantive_note"),
        "references_blocks_extracted": len(all_references),
        "glossary_terms_parsed": len(glossary),
        "heading_distribution": {f"H{k}": v for k, v in sorted(heading_counts.items())},
        "section_token_stats_after_h4": {
            "total_leaf_sections": len(sec_sizes),
            "max_tokens": sec_sizes[0][0] if sec_sizes else 0,
            "median_tokens": sec_sizes[len(sec_sizes) // 2][0] if sec_sizes else 0,
            "over_1200_tokens": sum(1 for t, _ in sec_sizes if t > 1200),
            "top_10_largest": [{"tokens": t, "heading": h} for t, h in sec_sizes[:10]],
        },
        "quality_assertions": {
            "remaining_dinh_chinh_tags": remaining_dinh_chinh,
            "remaining_html_tags_br_u": remaining_html,
            "remaining_old_latex_delimiters": remaining_old_math,
            "remaining_dot_bullets": remaining_dot_bullets,
            "all_clean": (
                remaining_dinh_chinh == 0
                and remaining_html == 0
                and remaining_old_math == 0
                and remaining_dot_bullets == 0
                and merged_table_4_4
            ),
        },
    }

    (OUT_DIR / "preprocess_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_preprocessing()

"""
Bước 2A — Structure-Aware Parent-Child Chunking & Tri-View Representation.

Đầu vào (từ Bước 1 — data/preprocessed/):
    - book_clean.md
    - corrections_extracted.json
    - glossary_index.json

Đầu ra (data/chunked/):
    - parents.jsonl       — ~320 Parent chunks (400–1.000 tokens, đơn vị đọc hiểu cho LLM <= 7B)
    - children.jsonl      — ~1.000 Child chunks (4 loại: narrative, table, figure, formula)
                            mỗi bản ghi có đủ 3 view: embed_text, bm25_text, llm_text
    - chunk_report.json   — Thống kê phân bố token, số lượng từng loại, kiểm định toàn vẹn

Thiết kế cốt lõi:
    1. Tách tài liệu theo cây phân cấp 4 tầng (# Chương -> ## Mục -> ### Tiểu mục -> #### Chủ đề con).
    2. Bảo toàn số trang sách (book_pages) & PDF (pdf_pages) từ marker `<!-- page: pdf=X book=Y -->`
       rồi gỡ sạch marker trước khi tạo text hiển thị/embedding.
    3. 4 loại khối nguyên tử:
       - `table`: 36 bảng top-level (bảng >15 dòng tách thêm sub-chunk 6–8 dòng lặp header cột;
         tự động Row-to-Text Serialization cho embed_text).
       - `figure`: 127 khối `> **[...]` nguyên tử, tự động kẹp 1–2 câu ngữ cảnh nhắc tên Hình X.Y.
       - `formula`: gom trọn cụm định nghĩa + công thức toán + giải thích biến + ví dụ số/codeblock.
       - `narrative`: gom đoạn văn + bullet theo ngân sách 180–320 tokens, overlap 1 câu cuối trong cùng Parent.
    4. Tự động gắn 15 mục đính chính Nhóm B (trang 16–269) vào đúng Parent & Child tương ứng qua
       khớp trang + từ khóa neo (anchor), đặt tách biệt trong `corrections` & cuối `llm_text`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN & NGƯỠNG CHUNK
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
OUT_DIR = PROJECT_ROOT / "data" / "chunked"

PARENT_MAX_TOKENS = 1100
PARENT_SPLIT_TARGET = 850
CHILD_MIN_TOKENS = 160
CHILD_TARGET_TOKENS = 280
CHILD_HARD_MAX_TOKENS = 380
TABLE_SPLIT_ROW_THRESHOLD = 15
TABLE_GROUP_ROWS = 7

# ==============================================================================
# TỪ ĐIỂN THỰC THỂ KỸ THUẬT & ALIAS PHỤC VỤ RETRIEVAL
# ==============================================================================
ENTITY_PATTERNS: list[tuple[str, str]] = [
    ("PROFIBUS-DP", r"\bPROFIBUS[\s-]?DP\b|\bDP-V[012]\b|\bDPM[12]\b"),
    ("PROFIBUS-PA", r"\bPROFIBUS[\s-]?PA\b|\bPA-Profile\b"),
    ("PROFIBUS-FMS", r"\bPROFIBUS[\s-]?FMS\b"),
    ("PROFIBUS", r"\bPROFIBUS\b|\bFDL\b"),
    ("CANopen", r"\bCANopen\b|\bCANOpen\b"),
    ("SDS", r"\bSDS\b|Smart Distributed System"),
    ("DeviceNet", r"\bDeviceNet\b|\bODVA\b"),
    ("CAN", r"\bCAN\b|\bCAN2\.0[AB]?\b|ISO\s*11898"),
    ("Modbus Plus", r"\bModbus\s+Plus\b"),
    ("Modbus", r"\bModbus\b|\bMODBUS\b"),
    ("INTERBUS", r"\bINTERBUS\b|\bInterbus-S\b|\bINTERBUS-Loop\b"),
    ("AS-i", r"\bAS-[iI]\b|AS-Interface|Actuator Sensor Interface"),
    ("Foundation Fieldbus", r"Foundation\s+Fieldbus|\bFF\b|\bLAS\b|Link Active Scheduler"),
    ("HSE", r"\bHSE\b|High[\s-]Speed\s+Ethernet"),
    ("Industrial Ethernet", r"Industrial\s+Ethernet"),
    ("Fast Ethernet", r"Fast\s+Ethernet|802\.3u|100BASE-(?:TX|T4|FX)"),
    ("10BASE5", r"\b10BASE5\b"),
    ("10BASE2", r"\b10BASE2\b"),
    ("10BASE-T", r"\b10BASE-T\b"),
    ("10BASE-F", r"\b10BASE-F\b"),
    ("100BASE-TX", r"\b100BASE-TX\b"),
    ("100BASE-T4", r"\b100BASE-T4\b"),
    ("100BASE-FX", r"\b100BASE-FX\b"),
    ("Ethernet", r"\bEthernet\b|IEEE\s*802\.3"),
    ("RS-232", r"\bRS-?232[CF]?\b|EIA/TIA-232|DB-9|DB-25"),
    ("RS-422", r"\bRS-?422\b|EIA/TIA-422"),
    ("RS-485", r"\bRS-?485(?:IS)?\b|EIA/TIA-485"),
    ("MBP", r"\bMBP\b|IEC\s*1158-2|IEC\s*61158-2|\bFISCO\b"),
    ("OSI", r"\bOSI\b|ISO\s*7498"),
    ("TCP/IP", r"\bTCP/IP\b|\bTCP\b|\bUDP\b"),
    ("MMS", r"\bMMS\b|ISO(?:/IEC)?\s*9506|\bVMD\b"),
    ("OPC", r"\bOPC\b|OLE for Process Control|\bDCOM\b"),
    ("IEC 61131-5", r"IEC\s*61131-5|\bCFB\b"),
    ("HDLC", r"\bHDLC\b"),
    ("UART", r"\bUART\b"),
    ("CSMA/CD", r"\bCSMA/CD\b|\bBEB\b|Binary Exponential Backoff"),
    ("CSMA/CA", r"\bCSMA/CA\b"),
    ("Token Passing", r"Token\s*Passing|Token\s*Ring|Token\s*Bus"),
    ("TDMA", r"\bTDMA\b"),
    ("Master/Slave", r"Master/Slave|chủ/tớ|hỏi tuần tự|\bpolling\b"),
    ("CRC", r"\bCRC\b|Cyclic Redundancy Check|đa thức phát"),
    ("LRC", r"\bLRC\b|Longitudinal Redundancy Check"),
    ("Parity", r"\b[Pp]arity\b|bit chẵn lẻ|bít chẵn lẻ"),
    ("Bit Stuffing", r"Bit\s*[Ss]tuffing|[Nn]hồi bit"),
    ("Manchester", r"\bManchester\b"),
    ("NRZ/RZ", r"\bNRZ\b|\bRZ\b"),
    ("AFP", r"\bAFP\b|xung sườn xoay chiều"),
    ("FSK", r"\bFSK\b|dịch tần số"),
    ("APM", r"\bAPM\b|Alternate Pulse Modulation"),
    ("Cáp quang", r"[Cc]áp quang|[Ss]ợi thủy tinh|Multimode|Single-Mode"),
    ("Đôi dây xoắn", r"[Đđ]ôi dây xoắn|Twisted\s*Pair|\bSTP\b|\bUTP\b"),
    ("Cáp đồng trục", r"[Cc]áp đồng trục|coaxial"),
]

# Các alias ngắn gọn chủ động bơm vào embed_text / bm25_text khi bắt gặp thuật ngữ sách
CONTROLLED_ALIAS_RULES: list[tuple[str, str]] = [
    (r"[Đđ]ôi dây xoắn", "cáp xoắn cặp, Twisted Pair"),
    (r"\bchủ/tớ\b", "Master/Slave"),
    (r"[Nn]hồi bit", "Bit Stuffing"),
    (r"[Đđ]ồng tải nguồn", "Bus-Powered, cấp nguồn trên đường bus"),
    (r"cấu trúc đường thẳng", "cấu trúc bus, bus topology"),
    (r"cấu trúc hình sao", "star topology"),
    (r"cấu trúc mạch vòng", "ring topology"),
    (r"\bRead Coil Status\b", "Read Coils (mã 01)"),
    (r"\bRead Input Status\b", "Read Discrete Inputs (mã 02)"),
    (r"\bForce Single Coil\b", "Write Single Coil (mã 05)"),
    (r"\bPreset Single Register\b", "Write Single Register (mã 06)"),
    (r"\bForce Multiple Coils\b", "Write Multiple Coils (mã 15)"),
    (r"\bPreset Multiple Registers\b", "Write Multiple Registers (mã 16)"),
    (r"\bOLE for Process Control\b", "OPC Classic, Open Platform Communications"),
]

# Từ khóa neo (anchor) giúp map chính xác 15 đính chính Nhóm B (p016–269) vào ĐÚNG chunk
CORRECTION_ANCHORS: dict[str, list[str]] = {
    "C003": ["32 hoặc 256 địa chỉ", "Ô địa chỉ"],
    "C004": ["User Data Protocol", "giao thức UDP"],
    "C005": ["Abstract Notation Number One", "ASN.1"],
    "C007": ["IEEE 802.4", "IEEE 802.5", "Token Ring"],
    "C008": ["hai bit bị lỗi nằm khác hàng và khác cột"],
    "C009": ["3 bit bị đảo"],
    "C011": ["tia hồng ngoại (UV)"],
    "C012": ["arctan", "phản xạ toàn phần"],
    "C014": ["100Ω và 2μF", "100Ω và 2µF", "trở đầu cuối dạng RC"],
    "C019": ["số bit lỗi là chẵn"],
    "C022": ["70C - 7EF", "Bảng 4.5"],
    "C023": ["Manufacturing Message Protocol"],
    "C027": ["Đặt tham số", "Hình 4.30"],
    "C034": ["Dynamic Host Control Protocol"],
    "C035": ["Dynamic Host Control Protocol"],
}

PAGE_MARKER_RE = re.compile(r"<!-- page: pdf=(\d+) book=(\d+) -->")


# ==============================================================================
# HÀM TIỆN ÍCH CƠ BẢN
# ==============================================================================
def est_tokens(text: str) -> int:
    """Ước lượng số tokens cho tiếng Việt + thuật ngữ kỹ thuật (~1.35 * số từ)."""
    return int(len(text.split()) * 1.35)


def strip_page_markers(text: str) -> str:
    """Gỡ toàn bộ marker `<!-- page: ... -->` khỏi text và dọn dấu cách thừa."""
    s = PAGE_MARKER_RE.sub(" ", text)
    # Dọn space thừa quanh xuống dòng
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return s.strip()


def extract_pages_in_span(text: str, default_pdf: int, default_book: int) -> tuple[list[int], list[int]]:
    """Thu thập tất cả số trang PDF và trang sách xuất hiện trong một đoạn văn bản."""
    pdfs: list[int] = [default_pdf]
    books: list[int] = [default_book]
    for m in PAGE_MARKER_RE.finditer(text):
        p, b = int(m.group(1)), int(m.group(2))
        if p not in pdfs:
            pdfs.append(p)
        if b not in books:
            books.append(b)
    return sorted(pdfs), sorted(books)


def extract_entities(text: str, section_path: str) -> list[str]:
    """Trích xuất danh sách thực thể kỹ thuật xuất hiện trong chunk và đường dẫn mục."""
    combined = f"{section_path}\n{text}"
    found: list[str] = []
    for name, pat in ENTITY_PATTERNS:
        if re.search(pat, combined):
            found.append(name)
    return found


def latex_to_readable(text: str) -> str:
    """Chuyển cú pháp LaTeX sang dạng gần ngôn ngữ tự nhiên giúp Dense Embedding đọc tốt hơn."""
    def _clean_expr(expr: str) -> str:
        e = expr
        e = re.sub(r"\\left|\\right", "", e)
        e = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", e)
        e = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", e)
        e = re.sub(r"\\log_2\b", "log2", e)
        e = re.sub(r"\\times\b", " x ", e)
        e = re.sub(r"\\cdot\b", " * ", e)
        e = re.sub(r"\\ge\b|\\geq\b", " >= ", e)
        e = re.sub(r"\\le\b|\\leq\b", " <= ", e)
        e = re.sub(r"\\approx\b", " ≈ ", e)
        e = re.sub(r"\\arctan\b", "arctan", e)
        e = re.sub(r"\\arcsin\b", "arcsin", e)
        e = re.sub(r"\\sin\b", "sin", e)
        e = re.sub(r"\\alpha\b", "alpha", e)
        e = re.sub(r"\\varphi\b|\\phi\b", "phi", e)
        e = re.sub(r"\\varepsilon\b|\\epsilon\b", "epsilon", e)
        e = re.sub(r"\\mu\b", "μ", e)
        e = re.sub(r"\\Omega\b", "Ω", e)
        e = re.sub(r"\\text\{([^{}]+)\}", r"\1", e)
        e = e.replace("{", "").replace("}", "")
        e = re.sub(r"\s+", " ", e).strip()
        return e

    text = re.sub(r"\$\$(.*?)\$\$", lambda m: f" {_clean_expr(m.group(1))} ", text, flags=re.S)
    text = re.sub(r"\$([^$\n]+)\$", lambda m: _clean_expr(m.group(1)), text)
    return text


def serialize_markdown_table(table_md: str, caption: str = "") -> str:
    """
    Chuyển bảng Markdown sang dạng Row-to-Text tự nhiên cho Dense Embedding & BM25.
    Xử lý thông minh 3 trường hợp đặc biệt trong sách:
    - Bảng thường có header + nhiều hàng dữ liệu -> lặp tên cột theo từng hàng.
    - Bảng có nhiều cột trùng giá trị liên tiếp (như Bảng 4.5 & 4.6 DeviceNet 11 bit mã căn cước)
      -> gộp gọn dải cột để tránh lặp từ rác.
    - Bảng khung 1–2 dòng (header-only frame như khung HDLC/Modbus) -> mô tả chuỗi trường từ trái sang phải.
    """
    lines = [l.strip() for l in table_md.splitlines() if l.strip().startswith("|")]
    if len(lines) < 2:
        return table_md

    def split_row(row_line: str) -> list[str]:
        parts = row_line.strip("|").split("|")
        return [p.strip() for p in parts]

    headers = split_row(lines[0])
    # Dòng thứ 2 thường là separator |---|---|
    start_idx = 2 if (len(lines) > 1 and re.fullmatch(r"[\s|:\-]+", lines[1])) else 1
    data_rows = [split_row(l) for l in lines[start_idx:]]

    out_lines: list[str] = []
    if caption:
        out_lines.append(caption.replace("**", "").strip())

    # Trường hợp bảng khung không có hàng dữ liệu (chỉ 1 hàng tiêu đề trường)
    if not data_rows:
        out_lines.append("Các trường khung theo thứ tự: " + " | ".join(h for h in headers if h) + ".")
        return "\n".join(out_lines)

    # Kiểm tra bảng nhiều cột bit (như Bảng 4.5 / 4.6: cột chứa số bit 10..0)
    is_bit_table = len(headers) >= 10 and any(h == "10" or "bit" in h.lower() for h in headers[:2])

    for r_idx, row in enumerate(data_rows, 1):
        # Đệm nếu thiếu cột
        while len(row) < len(headers):
            row.append("")
        if is_bit_table:
            # Gộp các cột liên tiếp có cùng giá trị để ngắn gọn, giàu nghĩa
            spans: list[str] = []
            i = 0
            while i < len(headers):
                val = row[i]
                j = i
                while j + 1 < len(headers) and row[j + 1] == val and i < len(headers) - 2:
                    j += 1
                if val:
                    if i == j:
                        spans.append(f"{headers[i]}={val}" if headers[i] else val)
                    else:
                        spans.append(f"cột {headers[i]}..{headers[j]}={val}")
                i = j + 1
            out_lines.append(f"- Hàng {r_idx}: " + "; ".join(spans) + ".")
        else:
            pairs: list[str] = []
            for h, val in zip(headers, row):
                if not val:
                    continue
                if h:
                    pairs.append(f"{h}: {val}")
                else:
                    pairs.append(val)
            if pairs:
                out_lines.append("- " + "; ".join(pairs) + ".")

    return "\n".join(out_lines)


def split_large_table(table_md: str, caption: str, group_rows: int = TABLE_GROUP_ROWS) -> list[tuple[str, str]]:
    """
    Với bảng lớn (>15 dòng như Bảng 4.4 39 dòng, Bảng 4.8 24 dòng, Bảng 4.7 19 dòng),
    tách thành các nhóm dòng có lặp lại caption + header cột.
    Riêng Bảng 4.4 (có cột 'Dịch vụ' phân nhóm rõ ràng) ưu tiên gom theo nhóm dịch vụ!
    Trả về list[(sub_caption, sub_table_md)].
    """
    lines = [l.strip() for l in table_md.splitlines() if l.strip().startswith("|")]
    if len(lines) < 3:
        return [(caption, table_md)]
    header_block = lines[:2]
    data_lines = lines[2:]
    if len(data_lines) <= TABLE_SPLIT_ROW_THRESHOLD:
        return [(caption, table_md)]

    # Nếu là Bảng 4.4 (FMS Services), gom theo cột 1 (nhóm dịch vụ) cho ngữ nghĩa hoàn hảo
    if "Bảng 4.4" in caption:
        groups: list[tuple[str, list[str]]] = []
        cur_name = ""
        cur_rows: list[str] = []
        for row in data_lines:
            first_col = row.strip("|").split("|")[0].strip()
            if first_col != cur_name and cur_rows:
                groups.append((cur_name, cur_rows))
                cur_rows = []
            cur_name = first_col
            cur_rows.append(row)
        if cur_rows:
            groups.append((cur_name, cur_rows))

        # Gom các nhóm rất nhỏ (<5 dòng) liền kề để chunk không quá vụn
        merged: list[tuple[str, list[str]]] = []
        for gname, grows in groups:
            if merged and len(merged[-1][1]) + len(grows) <= 10:
                merged[-1] = (f"{merged[-1][0]} & {gname}", merged[-1][1] + grows)
            else:
                merged.append((gname, grows))

        out: list[tuple[str, str]] = []
        for idx, (gname, grows) in enumerate(merged, 1):
            sub_cap = f"{caption} (Phần {idx}: {gname})"
            out.append((sub_cap, "\n".join(header_block + grows)))
        return out

    # Các bảng lớn khác (Bảng 4.7, Bảng 4.8): chia đều nhóm group_rows dòng
    out = []
    n_groups = math.ceil(len(data_lines) / group_rows)
    for i in range(n_groups):
        chunk_rows = data_lines[i * group_rows : (i + 1) * group_rows]
        sub_cap = f"{caption} (Phần {i + 1}/{n_groups})"
        out.append((sub_cap, "\n".join(header_block + chunk_rows)))
    return out


def inject_controlled_aliases(text: str) -> str:
    """Thêm danh sách từ đồng nghĩa trọng yếu vào cuối văn bản tìm kiếm (không làm rối câu)."""
    extras: list[str] = []
    for pat, alias_str in CONTROLLED_ALIAS_RULES:
        if re.search(pat, text):
            extras.append(alias_str)
    if not extras:
        return ""
    return "Từ khóa đồng nghĩa: " + "; ".join(dict.fromkeys(extras)) + "."


def build_tri_view(
    chunk_type: str,
    section_path: str,
    book_pages: list[int],
    raw_llm_content: str,
    entities: list[str],
    corrections: list[dict[str, Any]],
    table_caption: str = "",
) -> tuple[str, str, str]:
    """
    Chuyển hóa 1 chunk thành 3 biểu diễn chuyên biệt:
    1. embed_text: sạch cú pháp, có Contextual Breadcrumb Header, Row-to-Text cho bảng,
                   LaTeX dễ đọc, từ đồng nghĩa & từ khóa chuẩn.
    2. bm25_text : tối ưu khớp chính xác từ khóa/mã kỹ thuật, lặp thực thể + aliases.
    3. llm_text  : Markdown gốc sạch đẹp + trích trang + khối đính chính kỹ thuật tách riêng ở cuối.
    """
    page_label = (
        f"Trang {book_pages[0]}"
        if len(book_pages) == 1
        else f"Trang {book_pages[0]}–{book_pages[-1]}"
    )
    type_vi = {
        "narrative": "Nội dung",
        "table": "Bảng biểu",
        "figure": "Sơ đồ / Hình vẽ",
        "formula": "Công thức & Ví dụ tính toán",
        "protocol_card": "Bảng tổng hợp giao thức",
    }.get(chunk_type, chunk_type)

    header = f"[{section_path} | {page_label} | {type_vi}]"

    # --- 1. Xây llm_text ---
    llm_parts = [f"[Nguồn: {section_path} | {page_label}]", raw_llm_content.strip()]
    if corrections:
        corr_lines = "\n".join(f"> - {c['correction_text']}" for c in corrections)
        llm_parts.append(f"> **[Lưu ý đính chính kỹ thuật]** *(ưu tiên số liệu giáo trình nếu có trong đáp án)*:\n{corr_lines}")
    llm_text = "\n\n".join(llm_parts)

    # --- 2. Xây embed_text ---
    if chunk_type == "table":
        # Tách bảng Markdown trong raw_llm_content để serialize Row-to-Text
        lines = raw_llm_content.splitlines()
        tbl_lines = [l for l in lines if l.lstrip().startswith("|")]
        non_tbl = [l for l in lines if not l.lstrip().startswith("|") and not l.strip().startswith("**Bảng")]
        serialized = serialize_markdown_table("\n".join(tbl_lines), caption=table_caption)
        extra_notes = "\n".join(l.strip() for l in non_tbl if l.strip())
        core_embed = f"{serialized}\n{extra_notes}".strip() if extra_notes else serialized
    elif chunk_type == "figure":
        # Gỡ dấu '>' ở blockquote và serialize bảng bên trong hình (nếu có)
        unquoted_lines = [re.sub(r"^>\s?", "", l) for l in raw_llm_content.splitlines()]
        # Xử lý từng block bên trong hình
        sub_blocks = re.split(r"\n\s*\n", "\n".join(unquoted_lines))
        rendered: list[str] = []
        for sb in sub_blocks:
            sb = sb.strip()
            if sb.startswith("|"):
                rendered.append(serialize_markdown_table(sb))
            else:
                rendered.append(sb)
        core_embed = "\n".join(rendered)
    else:
        core_embed = raw_llm_content

    # Gỡ markdown đậm/nghiêng/code fence & chuyển LaTeX sang dạng dễ đọc
    core_embed = re.sub(r"```[a-zA-Z]*\n?", "", core_embed)
    core_embed = core_embed.replace("**", "")
    core_embed = latex_to_readable(core_embed)
    core_embed = re.sub(r"\n{3,}", "\n\n", core_embed).strip()

    # Ghép thêm từ khóa đồng nghĩa & từ khóa chuẩn (Nhóm B)
    tail_hints: list[str] = []
    alias_hint = inject_controlled_aliases(core_embed)
    if alias_hint:
        tail_hints.append(alias_hint)
    std_kws = []
    for c in corrections:
        for kw in c.get("standard_keywords", []):
            if kw not in std_kws:
                std_kws.append(kw)
    if std_kws:
        tail_hints.append("Thuật ngữ chuẩn liên quan: " + "; ".join(std_kws) + ".")

    embed_text = header + "\n" + core_embed
    if tail_hints:
        embed_text += "\n" + " ".join(tail_hints)

    # --- 3. Xây bm25_text ---
    ent_prefix = " ".join(entities)
    bm25_text = f"{ent_prefix} {section_path} {core_embed}"
    if tail_hints:
        bm25_text += " " + " ".join(tail_hints)
    bm25_text = re.sub(r"\s+", " ", bm25_text).strip()

    return embed_text, bm25_text, llm_text


# ==============================================================================
# PARSE CÂY PHÂN CẤP & PHÂN LOẠI KHỐI NGUYÊN TỬ TRONG MỖI LEAF SECTION
# ==============================================================================
def split_sentences_vi(text: str) -> list[str]:
    """Tách câu tiếng Việt đơn giản giữ nguyên số thập phân và viết tắt phổ biến."""
    sents = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9\-])", text.strip())
    return [s.strip() for s in sents if s.strip()]


def last_sentence_overlap(text: str, max_words: int = 45) -> str:
    """Lấy đúng 1 câu cuối (giới hạn <= 45 từ) để overlap giữa 2 chunk narrative trong cùng Parent."""
    sents = split_sentences_vi(text)
    if not sents:
        return ""
    last = sents[-1]
    words = last.split()
    if len(words) > max_words:
        return " ".join(words[-max_words:])
    return last


def is_formula_block(blk: str) -> bool:
    """Nhận diện khối mang công thức tính toán hoặc ví dụ tính số."""
    if "$$" in blk or "```" in blk:
        return True
    # Khối có công thức toán dạng phép tính / đẳng thức / bất đẳng thức
    if re.search(r"\$[^$\n]*(?:=|\\ge|\\le|<|>|/|\\log|\\sqrt|\\times)[^$\n]*\$", blk):
        return True
    if re.match(r"^(?:\*\*)?Ví dụ(?:\s+\d+|\s+minh họa|\s+dùng)", blk):
        return True
    return False


def parse_leaf_sections(md_text: str) -> list[dict[str, Any]]:
    """
    Duyệt book_clean.md thành danh sách các Leaf Sections tuần tự,
    bảo toàn đầy đủ đường dẫn phân cấp (H1 > H2 > H3 > H4) và vị trí trang từng khối.
    """
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", md_text) if b.strip()]

    h_stack: dict[int, str] = {}
    cur_pdf, cur_book = 16, 1
    sections: list[dict[str, Any]] = []
    cur_sec: dict[str, Any] | None = None

    def make_section_path() -> str:
        return " > ".join(h_stack[lvl] for lvl in sorted(h_stack.keys()))

    def make_section_code() -> str:
        for lvl in (3, 2, 1):
            if lvl in h_stack:
                m = re.match(r"^(\d+(?:\.\d+)*)", h_stack[lvl])
                if m:
                    return m.group(1)
        return "0"

    for blk in raw_blocks:
        # Nếu là marker đứng độc lập -> cập nhật trang hiện hành
        m_only = PAGE_MARKER_RE.fullmatch(blk)
        if m_only:
            cur_pdf, cur_book = int(m_only.group(1)), int(m_only.group(2))
            continue

        # Nếu là heading # .. ####
        m_h = re.match(r"^(#{1,4})\s+(.+)$", blk)
        if m_h:
            lvl = len(m_h.group(1))
            title = m_h.group(2).strip()
            h_stack[lvl] = title
            for deeper in list(h_stack.keys()):
                if deeper > lvl:
                    del h_stack[deeper]

            # Mở section mới khi gặp H1..H4 (chỉ lưu nếu có nội dung bên dưới)
            cur_sec = {
                "chapter": h_stack.get(1, ""),
                "section_code": make_section_code(),
                "section_path": make_section_path(),
                "heading_level": lvl,
                "heading_title": title,
                "blocks": [],
            }
            sections.append(cur_sec)
            continue

        # Khối nội dung: ghi nhận số trang trước & trong khối
        pdfs, books = extract_pages_in_span(blk, cur_pdf, cur_book)
        # Cập nhật trang hiện hành theo marker cuối cùng trong khối (nếu có nối câu xuyên trang)
        all_m = list(PAGE_MARKER_RE.finditer(blk))
        if all_m:
            cur_pdf, cur_book = int(all_m[-1].group(1)), int(all_m[-1].group(2))

        clean_blk = strip_page_markers(blk)
        if not clean_blk:
            continue

        if cur_sec is None:
            cur_sec = {
                "chapter": h_stack.get(1, ""),
                "section_code": make_section_code(),
                "section_path": make_section_path() or "Root",
                "heading_level": 1,
                "heading_title": "Root",
                "blocks": [],
            }
            sections.append(cur_sec)

        cur_sec["blocks"].append(
            {
                "text": clean_blk,
                "pdf_pages": pdfs,
                "book_pages": books,
            }
        )

    # Lọc bỏ các heading rỗng (VD: H1 Chương 2 ngay trước H2 2.1 không có đoạn giới thiệu riêng)
    return [s for s in sections if s["blocks"]]


def classify_and_group_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Gom các raw blocks trong 1 Leaf Section thành các Atomic Units có kiểu rõ ràng:
    - `table`   : gộp caption `**Bảng X.Y:...**` + bảng Markdown + dòng `(Chú thích bảng...)`.
    - `figure`  : khối `> **[...]` (tự động lưu tên `Hình X.Y` để kẹp câu dẫn kề cận).
    - `formula` : gom trọn cụm công thức + giải thích biến + ví dụ số / codeblock đi liền nhau.
    - `narrative`: các đoạn văn & danh sách bullet thông thường.
    """
    units: list[dict[str, Any]] = []
    i = 0
    n = len(blocks)

    while i < n:
        b = blocks[i]
        txt = b["text"]

        # 1. Bảng có caption **Bảng X.Y: ...** đi ngay trước bảng |...|
        if txt.startswith("**Bảng ") and i + 1 < n and blocks[i + 1]["text"].lstrip().startswith("|"):
            tbl_blk = blocks[i + 1]
            pdfs = sorted(set(b["pdf_pages"] + tbl_blk["pdf_pages"]))
            books = sorted(set(b["book_pages"] + tbl_blk["book_pages"]))
            parts = [txt, tbl_blk["text"]]
            j = i + 2
            # Kiểm tra dòng chú thích ngay dưới bảng (VD: (Chú thích bảng 3.2: ...) hoặc * T_B - Thời gian bit)
            if j < n and (
                blocks[j]["text"].startswith("(Chú thích bảng")
                or blocks[j]["text"].startswith("* ")
                or blocks[j]["text"].startswith("(1) ")
            ):
                parts.append(blocks[j]["text"])
                pdfs = sorted(set(pdfs + blocks[j]["pdf_pages"]))
                books = sorted(set(books + blocks[j]["book_pages"]))
                j += 1
            units.append(
                {
                    "type": "table",
                    "caption": txt,
                    "text": "\n\n".join(parts),
                    "pdf_pages": pdfs,
                    "book_pages": books,
                }
            )
            i = j
            continue

        # 2. Bảng không đánh số (đứng trực tiếp không có caption **Bảng)
        if txt.lstrip().startswith("|"):
            # Lấy câu dẫn ngắn phía trên nếu có (nhưng giữ nguyên narrative trước đó)
            units.append(
                {
                    "type": "table",
                    "caption": "",
                    "text": txt,
                    "pdf_pages": b["pdf_pages"],
                    "book_pages": b["book_pages"],
                }
            )
            i += 1
            continue

        # 3. Khối Hình vẽ / Sơ đồ / Đồ thị (> **[...])
        if txt.startswith(">"):
            units.append(
                {
                    "type": "figure",
                    "caption": txt.splitlines()[0].lstrip("> ").strip(),
                    "text": txt,
                    "pdf_pages": b["pdf_pages"],
                    "book_pages": b["book_pages"],
                }
            )
            i += 1
            continue

        # 4. Khối Công thức & Ví dụ tính toán (gom liền chuỗi block liên quan)
        if is_formula_block(txt):
            f_parts = [txt]
            pdfs = list(b["pdf_pages"])
            books = list(b["book_pages"])
            # Nếu khối ngay trước là câu dẫn ngắn kết thúc bằng dấu ':' (VD: "Ta có:", "theo công thức:") -> gộp vào công thức!
            if (
                units
                and units[-1]["type"] == "narrative"
                and units[-1]["text"].rstrip().endswith(":")
                and est_tokens(units[-1]["text"]) <= 110
            ):
                lead = units.pop()
                f_parts.insert(0, lead["text"])
                pdfs = sorted(set(lead["pdf_pages"] + pdfs))
                books = sorted(set(lead["book_pages"] + books))

            j = i + 1
            while j < n:
                nxt = blocks[j]["text"]
                # Dừng nếu gặp bảng/hình
                if nxt.startswith((">", "|", "**Bảng ")):
                    break
                # Gom tiếp các khối thuộc cụm công thức: giải thích biến ("với ...", "trong đó ...", "m - ..."),
                # ví dụ tính toán ("Ví dụ 1:", "Hiệu suất...", "$p = ...$"), codeblock chia CRC
                is_continuation = (
                    is_formula_block(nxt)
                    or re.match(r"^(?:với|trong đó|trong ấy|Hiệu suất|Phần dư|Dãy bit|Tên gọi:|Lớp cấu trúc|Đa thức phát|Khoảng cách Hamming:)", nxt, re.I)
                    or re.match(r"^\$?[a-zA-Z_][a-zA-Z0-9_]*\$?\s*(?:-|là|=)", nxt)
                    or re.match(r"^\d[\d\s,.*x×:=]+", nxt)
                )
                if is_continuation and est_tokens("\n\n".join(f_parts + [nxt])) <= 550:
                    f_parts.append(nxt)
                    pdfs = sorted(set(pdfs + blocks[j]["pdf_pages"]))
                    books = sorted(set(books + blocks[j]["book_pages"]))
                    j += 1
                else:
                    break

            units.append(
                {
                    "type": "formula",
                    "caption": "",
                    "text": "\n\n".join(f_parts),
                    "pdf_pages": sorted(set(pdfs)),
                    "book_pages": sorted(set(books)),
                }
            )
            i = j
            continue

        # 5. Đoạn văn bản thường (narrative)
        # Nếu là list bullet bắt đầu bằng '- ' và trước đó có câu dẫn kết thúc bằng ':' -> gom liền với câu dẫn!
        if txt.startswith("- ") and units and units[-1]["type"] == "narrative":
            prev = units[-1]
            if prev["text"].rstrip().endswith(":") and est_tokens(prev["text"] + "\n" + txt) <= CHILD_HARD_MAX_TOKENS:
                prev["text"] = prev["text"] + "\n\n" + txt
                prev["pdf_pages"] = sorted(set(prev["pdf_pages"] + b["pdf_pages"]))
                prev["book_pages"] = sorted(set(prev["book_pages"] + b["book_pages"]))
                i += 1
                continue

        units.append(
            {
                "type": "narrative",
                "caption": "",
                "text": txt,
                "pdf_pages": b["pdf_pages"],
                "book_pages": b["book_pages"],
            }
        )
        i += 1

    return units


def match_corrections(
    pdf_pages: list[int], text: str, substantive_corrs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Khớp chính xác các đính chính Nhóm B thuộc đúng trang và chứa từ khóa neo trong đoạn văn bản.
    Tránh gắn nhầm đính chính sang chunk không liên quan trên cùng 1 trang!
    """
    matched: list[dict[str, Any]] = []
    for c in substantive_corrs:
        if c["pdf_page"] not in pdf_pages:
            continue
        anchors = CORRECTION_ANCHORS.get(c["id"], [])
        if not anchors or any(a.lower() in text.lower() for a in anchors):
            matched.append(c)
    return matched


# ------------------------------------------------------------------------------
# NGỮ CẢNH CHO CHUNK HÌNH: tìm câu văn nhắc "Hình X.Y" ở BẤT KỲ đâu trong sách
# ------------------------------------------------------------------------------
FIG_CONTEXT_MAX_SENTS = 2
FIG_CONTEXT_MAX_WORDS = 70  # mỗi câu ngữ cảnh tối đa ~70 từ (cắt bớt câu quá dài)

# "Hình 2.3", "hình 2.3a", "Hình 2.3 và 2.4", "Hình 4.1, 4.2", "Hình 2.5–2.7".
# (?![\d]) chặn khớp nhầm "Hình 2.2" vào "Hình 2.22".
_FIG_LIST_RE = re.compile(
    r"[Hh]ình\s+(\d+\.\d+)[a-z]?(?!\d)((?:\s*(?:,|và|hoặc|đến|tới|–|-)\s*\d+\.\d+[a-z]?(?!\d))*)"
)
_FIG_NUM_RE = re.compile(r"(\d+)\.(\d+)")


def figure_number(caption: str) -> str | None:
    """'**[Sơ đồ] Hình 2.22: Phương pháp TDMA**' -> '2.22' (None nếu hình không đánh số)."""
    m = re.search(r"Hình\s+(\d+\.\d+)(?!\d)", caption)
    return m.group(1) if m else None


def extract_figure_refs(sentence: str) -> set[str]:
    """Các số hình được câu văn nhắc tới (mở rộng cả dạng liệt kê / khoảng 'Hình 2.5–2.7')."""
    refs: set[str] = set()
    for m in _FIG_LIST_RE.finditer(sentence):
        first, tail = m.group(1), m.group(2) or ""
        refs.add(first)
        prev = first
        for sep_m in re.finditer(r"(,|và|hoặc|đến|tới|–|-)\s*(\d+\.\d+)", tail):
            sep, num = sep_m.group(1), sep_m.group(2)
            pa, pb = map(int, _FIG_NUM_RE.match(prev).groups())
            na, nb = map(int, _FIG_NUM_RE.match(num).groups())
            if sep in ("–", "-", "đến", "tới") and pa == na and 0 < nb - pb <= 10:
                refs.update(f"{na}.{k}" for k in range(pb + 1, nb))
            refs.add(num)
            prev = num
    return refs


def _clip_words(text: str, max_words: int = FIG_CONTEXT_MAX_WORDS) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " …"


def build_sentence_index(section_units: list[list[list[dict[str, Any]]]]) -> dict[str, list[dict[str, Any]]]:
    """
    Chỉ mục toàn sách: số hình -> các câu văn (narrative) nhắc tới hình đó, kèm vị trí
    (section, parent, unit) để ưu tiên câu ở gần hình nhất.
    section_units[sec_idx][part_idx] = danh sách unit của parent đó.
    """
    index: dict[str, list[dict[str, Any]]] = {}
    for sec_idx, parts in enumerate(section_units):
        for part_idx, units in enumerate(parts):
            for u_idx, u in enumerate(units):
                if u["type"] != "narrative":
                    continue
                for s_idx, sent in enumerate(split_sentences_vi(u["text"])):
                    for ref in extract_figure_refs(sent):
                        index.setdefault(ref, []).append(
                            {"sec": sec_idx, "part": part_idx, "unit": u_idx, "sent_idx": s_idx, "text": sent}
                        )
    return index


def find_figure_context(
    fig_caption: str,
    loc: tuple[int, int, int],
    sentence_index: dict[str, list[dict[str, Any]]],
    parent_units: list[dict[str, Any]],
) -> tuple[str, str]:
    """
    Trả (nhãn, câu ngữ cảnh) cho 1 chunk hình.
    1) Câu nhắc đúng "Hình X.Y" — ưu tiên: cùng parent (gần hình nhất) > cùng mục > nơi khác trong sách.
    2) Hình không được nhắc ở đâu (hoặc không đánh số): lấy câu văn liền kề trong cùng parent
       (câu cuối của đoạn ngay trước, hoặc câu đầu của đoạn ngay sau) để nối nghĩa chữ <-> hình.
    """
    sec_idx, part_idx, u_idx = loc
    num = figure_number(fig_caption)
    if num and sentence_index.get(num):
        def rank(c: dict[str, Any]) -> tuple:
            same_parent = c["sec"] == sec_idx and c["part"] == part_idx
            same_sec = c["sec"] == sec_idx
            return (
                0 if same_parent else 1 if same_sec else 2,
                abs(c["unit"] - u_idx) if same_parent else abs(c["part"] - part_idx) if same_sec
                else abs(c["sec"] - sec_idx),
                0 if c["unit"] <= u_idx else 1,  # cùng khoảng cách: ưu tiên đoạn đứng TRƯỚC hình
                c["sent_idx"],
            )

        picked: list[str] = []
        for c in sorted(sentence_index[num], key=rank):
            if c["text"] not in picked:
                picked.append(c["text"])
            if len(picked) >= FIG_CONTEXT_MAX_SENTS:
                break
        return "Ngữ cảnh liên quan trong bài", " ".join(_clip_words(t) for t in picked)

    # Không có câu nào nhắc tới hình -> câu văn liền kề trong cùng parent
    for step in range(1, len(parent_units)):
        for idx, take_last in ((u_idx - step, True), (u_idx + step, False)):
            if 0 <= idx < len(parent_units) and parent_units[idx]["type"] == "narrative":
                sents = split_sentences_vi(parent_units[idx]["text"])
                if sents:
                    return "Đoạn văn liền kề trong bài", _clip_words(sents[-1] if take_last else sents[0])
    return "", ""


# ==============================================================================
# XÂY DỰNG PARENTS & CHILDREN
# ==============================================================================
def split_units_into_parents(
    sec: dict[str, Any], units: list[dict[str, Any]]
) -> list[list[dict[str, Any]]]:
    """
    Nếu Leaf Section <= PARENT_MAX_TOKENS -> giữ nguyên 1 Parent.
    Nếu > PARENT_MAX_TOKENS -> chia cân bằng theo ranh giới Atomic Units (~850 tokens/Parent).
    """
    total_tok = sum(est_tokens(u["text"]) for u in units)
    if total_tok <= PARENT_MAX_TOKENS or len(units) <= 1:
        return [units]

    n_parts = math.ceil(total_tok / PARENT_SPLIT_TARGET)
    target = total_tok / n_parts
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_tok = 0

    for u in units:
        u_tok = est_tokens(u["text"])
        if cur and cur_tok + u_tok > PARENT_MAX_TOKENS and len(groups) < n_parts - 1:
            groups.append(cur)
            cur = [u]
            cur_tok = u_tok
        elif cur and cur_tok >= target and len(groups) < n_parts - 1:
            groups.append(cur)
            cur = [u]
            cur_tok = u_tok
        else:
            cur.append(u)
            cur_tok += u_tok
    if cur:
        groups.append(cur)
    return groups


def make_slug(sec_code: str, idx: int) -> str:
    clean_code = sec_code.replace(".", "_")
    return f"s{clean_code}_p{idx:03d}"


def build_parents_and_children() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md_text = (PREPROCESSED_DIR / "book_clean.md").read_text(encoding="utf-8")
    all_corrs = json.loads((PREPROCESSED_DIR / "corrections_extracted.json").read_text(encoding="utf-8"))
    substantive_corrs = [
        c for c in all_corrs if c["group"] == "substantive_note" and c["pdf_page"] <= 269
    ]

    leaf_sections = parse_leaf_sections(md_text)
    # Lượt 1: tách unit + parent cho toàn sách -> chỉ mục câu nhắc "Hình X.Y" (dùng cho chunk hình)
    section_units: list[list[list[dict[str, Any]]]] = []
    for sec in leaf_sections:
        section_units.append(split_units_into_parents(sec, classify_and_group_blocks(sec["blocks"])))
    sentence_index = build_sentence_index(section_units)

    parents: list[dict[str, Any]] = []
    children: list[dict[str, Any]] = []
    parent_seq = 0
    child_seq = 0

    for sec_idx, sec in enumerate(leaf_sections):
        parent_groups = section_units[sec_idx]

        for part_idx, p_units in enumerate(parent_groups, 1):
            parent_seq += 1
            parent_id = f"P{parent_seq:03d}_{sec['section_code'].replace('.', '_')}"
            if len(parent_groups) > 1:
                parent_id += f"_part{part_idx}"

            p_pdfs = sorted({p for u in p_units for p in u["pdf_pages"]})
            p_books = sorted({b for u in p_units for b in u["book_pages"]})
            p_raw_text = "\n\n".join(u["text"] for u in p_units)
            p_entities = extract_entities(p_raw_text, sec["section_path"])
            p_corrs = match_corrections(p_pdfs, p_raw_text, substantive_corrs)

            page_label = (
                f"Trang {p_books[0]}"
                if len(p_books) == 1
                else f"Trang {p_books[0]}–{p_books[-1]}"
            )
            p_llm_parts = [f"[Nguồn: {sec['section_path']} | {page_label}]", p_raw_text]
            if p_corrs:
                c_lines = "\n".join(f"> - {c['correction_text']}" for c in p_corrs)
                p_llm_parts.append(
                    f"> **[Lưu ý đính chính kỹ thuật]** *(ưu tiên số liệu giáo trình nếu có trong đáp án)*:\n{c_lines}"
                )
            p_llm_text = "\n\n".join(p_llm_parts)

            p_child_ids: list[str] = []

            # ------------------------------------------------------------------
            # TẠO CHILD CHUNKS TRONG PARENT NÀY
            # ------------------------------------------------------------------
            # Buffer gom các narrative liền kề đạt 180–320 tokens
            nar_buf: list[dict[str, Any]] = []
            prev_nar_overlap = ""

            def flush_narrative_buf() -> None:
                nonlocal child_seq, nar_buf, prev_nar_overlap
                if not nar_buf:
                    return
                body = "\n\n".join(x["text"] for x in nar_buf)
                # Gắn overlap 1 câu cuối từ child narrative liền trước trong cùng Parent
                if prev_nar_overlap and not body.startswith(prev_nar_overlap[:25]):
                    full_body = f"{prev_nar_overlap}\n\n{body}"
                else:
                    full_body = body

                c_pdfs = sorted({p for x in nar_buf for p in x["pdf_pages"]})
                c_books = sorted({b for x in nar_buf for b in x["book_pages"]})
                c_entities = extract_entities(full_body, sec["section_path"])
                c_corrs = match_corrections(c_pdfs, full_body, substantive_corrs)
                embed_t, bm25_t, llm_t = build_tri_view(
                    "narrative", sec["section_path"], c_books, full_body, c_entities, c_corrs
                )
                child_seq += 1
                cid = f"C{child_seq:04d}_nar"
                p_child_ids.append(cid)
                children.append(
                    {
                        "chunk_id": cid,
                        "parent_id": parent_id,
                        "chunk_type": "narrative",
                        "chapter": sec["chapter"],
                        "section_code": sec["section_code"],
                        "section_path": sec["section_path"],
                        "protocol_entities": c_entities,
                        "book_pages": c_books,
                        "pdf_pages": c_pdfs,
                        "has_formula": bool("$" in full_body),
                        "has_correction": bool(c_corrs),
                        "correction_ids": [c["id"] for c in c_corrs],
                        "corrections": [c["correction_text"] for c in c_corrs],
                        "token_count_embed": est_tokens(embed_t),
                        "token_count_llm": est_tokens(llm_t),
                        "embed_text": embed_t,
                        "bm25_text": bm25_t,
                        "llm_text": llm_t,
                    }
                )
                prev_nar_overlap = last_sentence_overlap(body)
                nar_buf = []

            for u_idx, u in enumerate(p_units):
                utype = u["type"]

                if utype == "narrative":
                    u_tok = est_tokens(u["text"])
                    cur_tok = sum(est_tokens(x["text"]) for x in nar_buf)

                    # Nếu bản thân 1 đoạn narrative đơn lẻ quá dài (>380 tok) -> cắt theo câu an toàn
                    if u_tok > CHILD_HARD_MAX_TOKENS:
                        flush_narrative_buf()
                        sents = split_sentences_vi(u["text"])
                        sub_s: list[str] = []
                        for s in sents:
                            if sub_s and est_tokens(" ".join(sub_s + [s])) > CHILD_TARGET_TOKENS:
                                nar_buf.append(
                                    {"text": " ".join(sub_s), "pdf_pages": u["pdf_pages"], "book_pages": u["book_pages"]}
                                )
                                flush_narrative_buf()
                                sub_s = [s]
                            else:
                                sub_s.append(s)
                        if sub_s:
                            nar_buf.append(
                                {"text": " ".join(sub_s), "pdf_pages": u["pdf_pages"], "book_pages": u["book_pages"]}
                            )
                    elif nar_buf and cur_tok + u_tok > CHILD_TARGET_TOKENS and cur_tok >= CHILD_MIN_TOKENS:
                        flush_narrative_buf()
                        nar_buf.append(u)
                    else:
                        nar_buf.append(u)
                    continue

                # Gặp unit đặc biệt (table / figure / formula) -> xả narrative buffer trước
                flush_narrative_buf()
                prev_nar_overlap = ""  # Không kéo overlap câu văn xuyên qua bảng/hình

                if utype == "table":
                    # Kiểm tra xem có phải bảng lớn cần chia sub-chunk theo nhóm dòng không
                    lines = u["text"].splitlines()
                    tbl_md = "\n".join(l for l in lines if l.lstrip().startswith("|"))
                    extra_notes = "\n".join(
                        l for l in lines if not l.lstrip().startswith("|") and not l.strip().startswith("**Bảng")
                    ).strip()
                    sub_tables = split_large_table(tbl_md, u.get("caption", ""))

                    for sub_cap, sub_md in sub_tables:
                        full_tbl = (f"{sub_cap}\n\n{sub_md}" if sub_cap else sub_md)
                        if extra_notes and len(sub_tables) == 1:
                            full_tbl += f"\n\n{extra_notes}"
                        c_entities = extract_entities(full_tbl, sec["section_path"])
                        c_corrs = match_corrections(u["pdf_pages"], full_tbl, substantive_corrs)
                        embed_t, bm25_t, llm_t = build_tri_view(
                            "table",
                            sec["section_path"],
                            u["book_pages"],
                            full_tbl,
                            c_entities,
                            c_corrs,
                            table_caption=sub_cap,
                        )
                        child_seq += 1
                        cid = f"C{child_seq:04d}_tbl"
                        p_child_ids.append(cid)
                        children.append(
                            {
                                "chunk_id": cid,
                                "parent_id": parent_id,
                                "chunk_type": "table",
                                "table_caption": sub_cap.replace("**", "").strip(),
                                "chapter": sec["chapter"],
                                "section_code": sec["section_code"],
                                "section_path": sec["section_path"],
                                "protocol_entities": c_entities,
                                "book_pages": u["book_pages"],
                                "pdf_pages": u["pdf_pages"],
                                "has_formula": bool("$" in full_tbl),
                                "has_correction": bool(c_corrs),
                                "correction_ids": [c["id"] for c in c_corrs],
                                "corrections": [c["correction_text"] for c in c_corrs],
                                "token_count_embed": est_tokens(embed_t),
                                "token_count_llm": est_tokens(llm_t),
                                "embed_text": embed_t,
                                "bm25_text": bm25_t,
                                "llm_text": llm_t,
                            }
                        )

                elif utype == "figure":
                    ctx_label, ctx_sents = find_figure_context(
                        u.get("caption", ""), (sec_idx, part_idx - 1, u_idx), sentence_index, p_units
                    )
                    full_fig = f"{u['text']}\n\n{ctx_label}: {ctx_sents}" if ctx_sents else u["text"]
                    c_entities = extract_entities(full_fig, sec["section_path"])
                    c_corrs = match_corrections(u["pdf_pages"], full_fig, substantive_corrs)
                    embed_t, bm25_t, llm_t = build_tri_view(
                        "figure", sec["section_path"], u["book_pages"], full_fig, c_entities, c_corrs
                    )
                    child_seq += 1
                    cid = f"C{child_seq:04d}_fig"
                    p_child_ids.append(cid)
                    children.append(
                        {
                            "chunk_id": cid,
                            "parent_id": parent_id,
                            "chunk_type": "figure",
                            "figure_caption": u.get("caption", "").replace("**", "").strip(),
                            "chapter": sec["chapter"],
                            "section_code": sec["section_code"],
                            "section_path": sec["section_path"],
                            "protocol_entities": c_entities,
                            "book_pages": u["book_pages"],
                            "pdf_pages": u["pdf_pages"],
                            "has_formula": bool("$" in full_fig),
                            "has_correction": bool(c_corrs),
                            "correction_ids": [c["id"] for c in c_corrs],
                            "corrections": [c["correction_text"] for c in c_corrs],
                            "token_count_embed": est_tokens(embed_t),
                            "token_count_llm": est_tokens(llm_t),
                            "embed_text": embed_t,
                            "bm25_text": bm25_t,
                            "llm_text": llm_t,
                        }
                    )

                elif utype == "formula":
                    full_for = u["text"]
                    c_entities = extract_entities(full_for, sec["section_path"])
                    c_corrs = match_corrections(u["pdf_pages"], full_for, substantive_corrs)
                    embed_t, bm25_t, llm_t = build_tri_view(
                        "formula", sec["section_path"], u["book_pages"], full_for, c_entities, c_corrs
                    )
                    child_seq += 1
                    cid = f"C{child_seq:04d}_for"
                    p_child_ids.append(cid)
                    children.append(
                        {
                            "chunk_id": cid,
                            "parent_id": parent_id,
                            "chunk_type": "formula",
                            "chapter": sec["chapter"],
                            "section_code": sec["section_code"],
                            "section_path": sec["section_path"],
                            "protocol_entities": c_entities,
                            "book_pages": u["book_pages"],
                            "pdf_pages": u["pdf_pages"],
                            "has_formula": True,
                            "has_correction": bool(c_corrs),
                            "correction_ids": [c["id"] for c in c_corrs],
                            "corrections": [c["correction_text"] for c in c_corrs],
                            "token_count_embed": est_tokens(embed_t),
                            "token_count_llm": est_tokens(llm_t),
                            "embed_text": embed_t,
                            "bm25_text": bm25_t,
                            "llm_text": llm_t,
                        }
                    )

            # Xả nốt narrative cuối cùng trong Parent
            flush_narrative_buf()

            parents.append(
                {
                    "parent_id": parent_id,
                    "chapter": sec["chapter"],
                    "section_code": sec["section_code"],
                    "section_path": sec["section_path"],
                    "protocol_entities": p_entities,
                    "book_pages": p_books,
                    "pdf_pages": p_pdfs,
                    "child_ids": p_child_ids,
                    "prev_parent_id": None,
                    "next_parent_id": None,
                    "has_correction": bool(p_corrs),
                    "correction_ids": [c["id"] for c in p_corrs],
                    "token_count_llm": est_tokens(p_llm_text),
                    "llm_text": p_llm_text,
                }
            )

    # Nối danh sách liên kết đôi prev_parent_id / next_parent_id (chỉ trong cùng chương)
    for idx in range(len(parents)):
        if idx > 0 and parents[idx]["chapter"] == parents[idx - 1]["chapter"]:
            parents[idx]["prev_parent_id"] = parents[idx - 1]["parent_id"]
        if idx + 1 < len(parents) and parents[idx]["chapter"] == parents[idx + 1]["chapter"]:
            parents[idx]["next_parent_id"] = parents[idx + 1]["parent_id"]

    # Ghi file (lưu ý Bước 2B có thể nối thêm 12 protocol_cards sau)
    with (OUT_DIR / "parents.jsonl").open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with (OUT_DIR / "children.jsonl").open("w", encoding="utf-8") as f:
        for c in children:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Kiểm định độ phủ 15 đính chính Nhóm B (trang 16–269)
    mapped_cids = {cid for c in children for cid in c["correction_ids"]}
    expected_cids = {c["id"] for c in substantive_corrs}
    missing_cids = sorted(expected_cids - mapped_cids)

    p_toks = sorted(p["token_count_llm"] for p in parents)
    c_toks = sorted(c["token_count_embed"] for c in children)
    type_dist = Counter(c["chunk_type"] for c in children)

    report = {
        "total_parents": len(parents),
        "total_children": len(children),
        "children_by_type": dict(type_dist),
        "parent_token_stats": {
            "min": p_toks[0],
            "median": p_toks[len(p_toks) // 2],
            "p95": p_toks[int(len(p_toks) * 0.95)],
            "max": p_toks[-1],
            "over_1200": sum(1 for t in p_toks if t > 1200),
        },
        "child_embed_token_stats": {
            "min": c_toks[0],
            "median": c_toks[len(c_toks) // 2],
            "p95": c_toks[int(len(c_toks) * 0.95)],
            "max": c_toks[-1],
            "over_600": sum(1 for t in c_toks if t > 600),
        },
        "corrections_coverage": {
            "expected_substantive_p16_269": len(expected_cids),
            "mapped_to_children": len(mapped_cids),
            "missing_ids": missing_cids,
        },
        "quality_assertions": {
            "no_page_markers_in_embed": all("<!-- page:" not in c["embed_text"] for c in children),
            "no_page_markers_in_llm": all("<!-- page:" not in p["llm_text"] for p in parents),
            "no_dinh_chinh_inline_in_embed": all("[Đính chính:" not in c["embed_text"] for c in children),
            "all_substantive_corrections_mapped": len(missing_cids) == 0,
        },
    }
    (OUT_DIR / "chunk_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = build_parents_and_children()
    print(json.dumps(rep, ensure_ascii=False, indent=2))

"""
Technical Vietnamese + Acronym Tokenizer cho BM25 (AI4Industry Challenge 2026).

Tại sao không dùng `.split()` đơn thuần cho BM25?
1. Bảo toàn nguyên vẹn mã kỹ thuật chứa dấu gạch ngang, gạch chéo, dấu chấm, mã hex:
   `10BASE-T`, `100BASE-TX`, `RS-485`, `IEC-1158-2`, `CSMA/CD`, `SD2=68H`, `7C0-7EF`, `4-20mA`, `DB-9`.
2. Chuẩn hóa biến thể chính tả giữa sách in 2006 và đề thi hiện đại:
   `qui` <-> `quy`, `bít` <-> `bit`, `dầy` <-> `dày`, `kĩ` <-> `kỹ`, `tỉ` <-> `tỷ`.
3. Tạo song song token có dấu và không dấu cho từ tiếng Việt để tránh trượt khớp do lỗi gõ dấu.
"""

from __future__ import annotations

import re
import unicodedata

# Giữ nguyên mã chuẩn/ký hiệu kỹ thuật trước khi tách từ thông thường
TECH_TOKEN_RE = re.compile(
    r"(?:100?base-[a-z0-9]+|10base[25]|rs-?\d{3}(?:is)?|iec[\s-]?\d+(?:-\d+)?|iso[\s-]?\d+(?:-\d+)?|"
    r"ieee[\s-]?802\.\d+[a-z]?|profibus-[a-z]+|csma/[a-z]+|master/slave|chủ/tớ|"
    r"as-[iI]|db-\d+|4-20ma|eex|7[c0]0-7ef|0x[0-9a-f]+|[0-9a-f]{2,4}h|\d+(?:[.,]\d+)?\s*(?:kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|khz|mhz|ghz|ms|µs|us|ns|mv|ma|v|m|km|ω|ohm|pf|µf|uf))",
    re.I,
)

# Chuẩn hóa chính tả cũ (2006) -> hiện đại
ORTHOGRAPHY_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bqui\b", re.I), "quy"),
    (re.compile(r"\bbít\b", re.I), "bit"),
    (re.compile(r"\bdầy\b", re.I), "dày"),
    (re.compile(r"\bkĩ\b", re.I), "kỹ"),
    (re.compile(r"\btỉ\b", re.I), "tỷ"),
    (re.compile(r"\blý thuyết\b", re.I), "lý thuyết"),
    (re.compile(r"\bli\b", re.I), "ly"),
    (re.compile(r"µ", re.I), "u"),
    (re.compile(r"Ω", re.I), "ohm"),
]

VI_STOPWORDS = {
    "là", "của", "và", "các", "trong", "cho", "với", "được", "một", "có", "này",
    "đó", "những", "khi", "để", "từ", "theo", "tại", "về", "như", "trên", "cũng",
    "hoặc", "hay", "thì", "mà", "sẽ", "đã", "đang", "rằng", "vì", "nên", "do",
    "sau", "đây", "nào", "bao", "nhiêu", "nhất", "cần", "phải", "thể", "rất",
}


def strip_vietnamese_accents(s: str) -> str:
    """Chuyển chuỗi tiếng Việt có dấu sang không dấu (đ -> d)."""
    s = s.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def technical_tokenize(text: str, include_accentless: bool = True) -> list[str]:
    """
    Tokenize văn bản kỹ thuật Việt-Anh cho BM25Okapi:
    - Giữ nguyên token kỹ thuật đặc thù (RS-485, 10BASE-T, CSMA/CD, IEC 1158-2...).
    - Chuẩn hóa chính tả 2006 <-> hiện đại.
    - Bổ sung phiên bản không dấu cho từ tiếng Việt (weight phụ giúp chịu sai dấu).
    """
    if not text:
        return []

    norm = text.lower()
    for pat, repl in ORTHOGRAPHY_MAP:
        norm = pat.sub(repl, norm)

    tokens: list[str] = []

    # 1. Thu thập các mã kỹ thuật nguyên khối (không tách dấu - / .)
    for m in TECH_TOKEN_RE.finditer(norm):
        raw_tok = re.sub(r"\s+", "", m.group(0))
        tokens.append(raw_tok)
        # Thêm biến thể bỏ dấu gạch ngang cho mã như rs-485 -> rs485, as-i -> asi
        if "-" in raw_tok:
            tokens.append(raw_tok.replace("-", ""))

    # 2. Tách từ thường (giữ ký tự chữ Việt, số, dấu gạch dưới)
    words = re.findall(r"[a-z0-9àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]+", norm)
    for w in words:
        if len(w) <= 1 and not w.isdigit():
            continue
        if w in VI_STOPWORDS:
            continue
        tokens.append(w)
        if include_accentless:
            no_acc = strip_vietnamese_accents(w)
            if no_acc != w:
                tokens.append(no_acc)

    return tokens

"""
Tăng tốc câu tính toán (không gọi LLM):

1. solve_bits(): giải thẳng các dạng bit có đủ dữ liệu trong đề — CRC, nhồi bit HDLC/CAN, bit chẵn lẻ.
2. match_options(): so kết quả Python (số / chuỗi bit / bộ nhiều giá trị) với từng phương án,
   có quy đổi đơn vị (µs, ms, kbit/s, ngày, ...) và dung sai theo số chữ số thập phân của phương án.
   Khớp đúng 1 phương án thì trả lời luôn, bỏ được lượt LLM chấm đáp án.

Mọi hàm đều "an toàn": không chắc thì trả None / [] để pipeline quay về đường LLM như cũ.
"""

from __future__ import annotations

import math
import re
from typing import Any

# ==============================================================================
# ĐỌC SỐ VÀ ĐƠN VỊ TRONG PHƯƠNG ÁN
# ==============================================================================
# Hệ số quy về đơn vị cơ sở (giây, bit/s, Hz, mét, ampe, ...)
UNIT_SCALES: list[tuple[str, float]] = [
    (r"gbit/s|gbps|gb/s", 1e9),
    (r"mbit/s|mbps|mb/s|mbd", 1e6),
    (r"kbit/s|kbps|kb/s|kbd", 1e3),
    (r"bit/s|bps|baud|bd", 1.0),
    (r"ghz", 1e9),
    (r"mhz", 1e6),
    (r"khz", 1e3),
    (r"hz", 1.0),
    (r"ns", 1e-9),
    (r"µs|μs|us", 1e-6),
    (r"ms", 1e-3),
    (r"giây|s", 1.0),
    (r"phút", 60.0),
    (r"giờ", 3600.0),
    (r"ngày", 86400.0),
    (r"năm", 365.0 * 86400.0),
    (r"km", 1e3),
    (r"mm", 1e-3),
    (r"m", 1.0),
    (r"ma", 1e-3),
    (r"kbyte|kb", 8e3),
    (r"byte", 8.0),
    (r"%", 1e-2),
]
_UNIT_RE = re.compile(r"\s*(" + "|".join(u for u, _ in UNIT_SCALES) + r")(?![a-zà-ỹ])", re.I)
_BITS_RE = re.compile(r"(?<![\d.,])[01]{4,}(?![\d.,])")
_NUM_RE = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*(?:\s*[·x×*]\s*10\s*\^\s*[-−]?\d+)?")


def _to_float(tok: str) -> tuple[float, int] | None:
    """'12,5' -> (12.5, 1); '100.000.000' -> (1e8, 0); '2·10^8' -> (2e8, 0). Trả (giá trị, số chữ số thập phân)."""
    tok = tok.replace("−", "-").replace(" ", "")
    mant, exp = tok, 0
    m = re.match(r"(.+?)[·x×*]10\^(-?\d+)$", tok)
    if m:
        mant, exp = m.group(1), int(m.group(2))
    if "." in mant and "," in mant:  # 1.234,5 -> dấu chấm phân nghìn, dấu phẩy thập phân
        mant = mant.replace(".", "").replace(",", ".")
    elif "," in mant:
        mant = mant.replace(",", ".") if mant.count(",") == 1 else mant.replace(",", "")
    elif "." in mant and re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", mant):  # 18.600 / 100.000.000
        mant = mant.replace(".", "")
    try:
        val = float(mant)
    except ValueError:
        return None
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return val * (10.0 ** exp), decimals if exp == 0 else 6


def parse_option(text: str) -> dict[str, list[Any]]:
    """Tách các chuỗi bit và các số (kèm đơn vị) trong một phương án."""
    bits = _BITS_RE.findall(text)
    rest = _BITS_RE.sub(" ", text)
    nums: list[tuple[float, int, float | None]] = []  # (giá trị, số chữ số thập phân, hệ số đơn vị | None)
    for m in _NUM_RE.finditer(rest):
        parsed = _to_float(m.group(0))
        if parsed is None:
            continue
        um = _UNIT_RE.match(rest, m.end())
        scale = None
        if um:
            unit = um.group(1).lower()
            for pat, sc in UNIT_SCALES:
                if re.fullmatch(pat, unit):
                    scale = sc
                    break
        nums.append((parsed[0], parsed[1], scale))
    return {"bits": bits, "nums": nums}


# ==============================================================================
# SO KHỚP KẾT QUẢ VỚI PHƯƠNG ÁN
# ==============================================================================
def _flatten(result: Any) -> list[Any]:
    if isinstance(result, dict):
        return [x for v in result.values() for x in _flatten(v)]
    if isinstance(result, (list, tuple, set)):
        return [x for v in result for x in _flatten(v)]
    return [result]


def _result_values(result: Any) -> tuple[list[float], list[str]]:
    nums: list[float] = []
    bits: list[str] = []
    for item in _flatten(result):
        if isinstance(item, bool):
            nums.append(float(item))
        elif isinstance(item, (int, float)):
            if math.isfinite(float(item)):
                nums.append(float(item))
        elif isinstance(item, str):
            s = item.strip()
            if re.fullmatch(r"[01]{2,}", s):
                bits.append(s)
            else:
                bits.extend(_BITS_RE.findall(s))
                for m in _NUM_RE.finditer(_BITS_RE.sub(" ", s)):
                    p = _to_float(m.group(0))
                    if p is not None:
                        nums.append(p[0])
    return nums, bits


def _num_close(x: float, v: float, decimals: int, scale: float | None, loose: bool) -> bool:
    """x (kết quả) có bằng v (số trong phương án) sau khi làm tròn theo số chữ số thập phân của v không."""
    cands = [1.0] if scale is None else [1.0, scale]
    if loose:
        cands += [100.0, 0.01]
    for sc in cands:
        target = v * sc
        tol = (0.5 * 10.0 ** (-decimals)) * sc * 1.02 + abs(target) * 0.002
        if abs(x - target) <= tol:
            return True
    return False


def _option_matches(res_nums: list[float], res_bits: list[str], opt: dict[str, list[Any]],
                    known_bits: set[str], loose: bool) -> bool:
    if res_bits:
        ob = opt["bits"]
        if not ob:
            return False
        allowed = set(res_bits) | known_bits
        return set(ob) <= allowed and bool(set(ob) & set(res_bits))
    onums = opt["nums"]
    if not res_nums or not onums:
        return False
    if len(res_nums) == 1:
        x = res_nums[0]
        return any(_num_close(x, v, d, sc, loose) for v, d, sc in onums)
    # Nhiều giá trị (vd tốc độ bit + chu kỳ bit): phương án phải có đúng các giá trị đó, theo thứ tự
    if len(onums) != len(res_nums):
        return False
    return all(_num_close(x, v, d, sc, loose) for x, (v, d, sc) in zip(res_nums, onums))


def match_options(result: Any, options: dict[str, str] | None, known_bits: set[str] | None = None) -> list[str]:
    """
    Trả danh sách khóa phương án khớp với kết quả. Pipeline chỉ dùng khi khớp ĐÚNG 1 phương án.
    known_bits: các chuỗi bit có sẵn trong đề (vd dãy nguồn I) — được phép xuất hiện trong phương án.
    """
    if not options or result is None:
        return []
    res_nums, res_bits = _result_values(result)
    if not res_nums and not res_bits:
        return []
    parsed = {k: parse_option(v) for k, v in options.items()}
    known = known_bits or set()
    for loose in (False, True):  # lượt 2: cho phép lệch ×100 (kết quả ở dạng %)
        hits = [k for k, opt in parsed.items() if _option_matches(res_nums, res_bits, opt, known, loose)]
        if hits:
            return hits
        if res_bits:
            break
    return []


# ==============================================================================
# GIẢI THẲNG CÁC DẠNG BIT (KHÔNG CẦN LLM)
# ==============================================================================
def crc_remainder(data_bits: str, poly_bits: str) -> str:
    n = len(poly_bits) - 1
    buf = list(data_bits + "0" * n)
    for i in range(len(data_bits)):
        if buf[i] == "1":
            for j, g in enumerate(poly_bits):
                buf[i + j] = "0" if buf[i + j] == g else "1"
    return "".join(buf[-n:])


def bit_stuff_hdlc(bits: str, n: int = 5) -> str:
    out, ones = [], 0
    for b in bits:
        out.append(b)
        ones = ones + 1 if b == "1" else 0
        if ones == n:
            out.append("0")
            ones = 0
    return "".join(out)


def bit_stuff_can(bits: str, n: int = 5) -> str:
    out, cur, cnt = [], "", 0
    for b in bits:
        out.append(b)
        cnt = cnt + 1 if b == cur else 1
        cur = b
        if cnt == n:
            st = "0" if b == "1" else "1"
            out.append(st)
            cur, cnt = st, 1
    return "".join(out)


def _named_bits(question: str, names: str) -> str | None:
    """Tìm chuỗi bit gán cho tên, vd 'I = 110101', 'G = 1011', 'đa thức phát 10011'."""
    m = re.search(rf"(?:\b(?:{names})\b)\s*(?:=|:|là)?\s*([01]{{3,}})", question, re.I)
    return m.group(1) if m else None


def solve_bits(question: str, options: dict[str, str] | None) -> dict[str, Any] | None:
    """
    Giải thẳng câu bit nếu đề đủ dữ liệu. Trả {"result", "known_bits", "method", "code"} hoặc None.
    Chỉ dùng khi các phương án có chuỗi bit / số để so (pipeline sẽ match_options tiếp).
    """
    if not options:
        return None
    q = question
    ql = q.lower()
    all_bits = re.findall(r"(?<![\d])[01]{4,}(?![\d])", q)
    if not all_bits:
        return None

    # CRC: cần chuỗi nguồn và đa thức phát dạng bit
    if re.search(r"\bcrc\b|đa\s+thức\s+phát|phần\s+dư", ql):
        data = _named_bits(q, r"I|thông\s+tin\s+nguồn|chuỗi\s+(?:bit\s+)?nguồn|dữ\s+liệu")
        poly = _named_bits(q, r"G|đa\s+thức\s+phát|đa\s+thức\s+sinh|đa\s+thức")
        if data and poly and data != poly and poly[0] == "1" and len(poly) >= 3:
            r = crc_remainder(data, poly)
            return {
                "result": (r, data + r),
                "known_bits": {data, poly},
                "method": f"CRC: I={data}, G={poly} -> R={r}, D={data + r}",
                "code": f"r = crc_remainder('{data}', '{poly}')\nresult = (r, '{data}' + r)",
            }
        return None

    # Nhồi bit: HDLC (sau 5 bit 1 chèn 0) hoặc CAN (sau 5 bit giống nhau chèn bit đảo)
    if re.search(r"nhồi\s+bit|bit\s+stuffing|chèn\s+(?:thêm\s+)?(?:một\s+)?bit", ql):
        src = _named_bits(q, r"I|dãy\s+bit\s+nguồn|dãy\s+bit|chuỗi\s+bit|dữ\s+liệu") or max(all_bits, key=len)
        is_can = bool(re.search(r"\bcan\b|giống\s+nhau|nghịch\s+đảo|bit\s+đảo", ql))
        d = bit_stuff_can(src) if is_can else bit_stuff_hdlc(src)
        name = "CAN" if is_can else "HDLC"
        return {
            "result": d,
            "known_bits": {src},
            "method": f"Nhồi bit {name}: {src} -> {d}",
            "code": f"result = bit_stuff_{name.lower()}('{src}')",
        }

    # Bit chẵn lẻ: (P chẵn, P lẻ) hoặc chỉ một loại nếu đề nói rõ
    if re.search(r"parity|chẵn\s+lẻ", ql):
        src = max(all_bits, key=len)
        ones = src.count("1")
        p_even, p_odd = ones % 2, 1 - ones % 2
        wants_even = bool(re.search(r"parity\s+chẵn|chẵn\b(?!\s+lẻ)", ql))
        wants_odd = bool(re.search(r"parity\s+lẻ|(?<!chẵn\s)\blẻ\b", ql))
        both = (wants_even and wants_odd) or not (wants_even or wants_odd)
        if both:
            # Phương án dạng chuỗi bit đã gắn P -> so chuỗi; dạng chữ -> so cặp số (P chẵn, P lẻ)
            if any(_BITS_RE.search(v) for v in options.values()):
                return {"result": (src + str(p_even), src + str(p_odd)), "known_bits": {src},
                        "method": f"Parity: {src} có {ones} bit 1 -> P chẵn={p_even}, P lẻ={p_odd}",
                        "code": f"result = ('{src}' + even_parity('{src}'), '{src}' + odd_parity('{src}'))"}
            return {"result": (p_even, p_odd), "known_bits": {src},
                    "method": f"Parity: {src} có {ones} bit 1 -> P chẵn={p_even}, P lẻ={p_odd}",
                    "code": f"result = (int(even_parity('{src}')), int(odd_parity('{src}')))"}
        p = p_even if wants_even else p_odd
        if any(_BITS_RE.search(v) for v in options.values()):
            return {"result": src + str(p), "known_bits": {src},
                    "method": f"Parity {'chẵn' if wants_even else 'lẻ'}: {src} -> P={p}",
                    "code": f"result = '{src}' + {'even' if wants_even else 'odd'}_parity('{src}')"}
        return {"result": p, "known_bits": {src},
                "method": f"Parity {'chẵn' if wants_even else 'lẻ'}: {src} -> P={p}",
                "code": f"result = int({'even' if wants_even else 'odd'}_parity('{src}'))"}
    return None

"""
Bước 4 — End-to-End Dual-Path RAG Pipeline (AI4Industry 2026).

Kiến trúc 2 nhánh suy luận (Dual-Path Reasoning):
- Path A (Analytical Elimination) cho câu hỏi Tra cứu, So sánh đa chuẩn, Đúng/Sai, Chọn nhiều:
  + Ép LLM đánh giá từng phương án A/B/C/D theo bằng chứng trích xuất từ tài liệu,
    phát hiện rõ bẫy phủ định (KHÔNG đúng / NGOẠI TRỪ / SAI) và ưu tiên số liệu
    chính văn sách giáo khoa (quy tắc textbook-first cho khối [Lưu ý đính chính kỹ thuật]).
- Path B (Program-of-Thought + AST-Safe Python Sandbox) cho câu hỏi Tính toán:
  + Bơm trực tiếp công thức chuẩn sách (`matched_formulas`) + context vào prompt.
  + LLM sinh mã Python ngắn -> `python_sandbox.py` thực thi lấy số chính xác (tự sửa 1 lần nếu lỗi).
  + LLM đối chiếu kết quả Python chính xác với các phương án A/B/C/D để chốt đáp án.

Cơ chế phòng vệ thi đấu (Competition Guardrails):
- Strict JSON Output + Bộ giải mã tự phục hồi (repair trailing comma, regex fallback).
- Chuẩn hóa đáp án theo đúng định dạng (single_choice / multi_select / true_false).
- Watchdog timeout (mặc định 75s, an toàn dưới trần 90s/câu của cuộc thi).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.reasoning.llm_client import IMAGE_SLOT, LLMClient
from src.retrieval.retriever import HybridRetriever, RetrievalResult
from src.tools.python_sandbox import SandboxResult, execute_python_sandbox

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# PROMPT TEMPLATES (TIẾNG VIỆT KỸ THUẬT — NGẮN GỌN, CHẶT CHẼ CHO MODEL 3B–4B)
# ==============================================================================
SYSTEM_PATH_A = """Bạn là chuyên gia kỹ thuật về Mạng Truyền Thông Công Nghiệp (giáo trình GS. Hoàng Minh Sơn).
Nhiệm vụ: Trả lời chính xác câu hỏi trắc nghiệm CHỈ DỰA TRÊN tài liệu tham khảo được cung cấp.

QUY TẮC BẮT BUỘC:
1. KHÔNG tự bịa kiến thức ngoài tài liệu. Trích dẫn cực ngắn (tối đa 1 câu <= 25 từ kèm số trang).
2. Nếu tài liệu có mục `[Lưu ý đính chính kỹ thuật]`: ưu tiên số liệu/khẳng định CHÍNH VĂN trong sách giáo khoa trước; chỉ cân nhắc số liệu đính chính nếu số liệu chính văn không xuất hiện trong các phương án lựa chọn.
3. Trong `option_analysis`, đánh giá mỗi phương án A/B/C/D thật NGẮN GỌN (<= 12 từ mỗi phương án), ghi rõ bắt đầu bằng "Đúng -" hoặc "Sai -".
4. CHÚ Ý CÂU HỎI PHỦ ĐỊNH: nếu đề hỏi "KHÔNG đúng", "SAI", "NGOẠI TRỪ", "KHÔNG phải" -> ví dụ A=Đúng, B=Đúng, C=Sai, D=Đúng thì `final_answer` PHẢI là "C" (phương án SAI theo sách)!
5. Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, ngắn gọn, KHÔNG lặp từ, KHÔNG kèm chữ thừa ngoài JSON."""

SYSTEM_PATH_B_CODE = """Bạn là kỹ sư tự động hóa viết mã Python tính toán theo giáo trình Mạng Truyền Thông Công Nghiệp (Hoàng Minh Sơn).
Nhiệm vụ: Từ câu hỏi, công thức và tài liệu tham khảo, viết một đoạn mã Python ngắn để tính kết quả chính xác.

QUY TẮC VIẾT MÃ:
1. Đã có sẵn các hàm toán học (`math`, `log2`, `log10`, `sqrt`, `ceil`, `floor`, `pow`) và các hàm chuyên ngành:
   - `crc_remainder(data_bits, poly_bits)` -> chuỗi bit phần dư CRC
   - `crc_frame(data_bits, poly_bits)` -> khung bit sau khi gắn CRC
   - `bit_stuff_hdlc(bits)` -> nhồi bit 0 sau 5 bit 1 liên tiếp (HDLC)
   - `bit_stuff_can(bits)` -> nhồi bit đảo sau 5 bit giống nhau liên tiếp (CAN)
   - `even_parity(bits)` / `odd_parity(bits)` -> bit chẵn lẻ
   - `hamming_distance(a, b)` -> khoảng cách Hamming
   - `efficiency(data_bits, total_bits)` -> hiệu suất truyền (%)
2. KHÔNG dùng câu lệnh `import` (mọi hàm toán học và hàm chuyên ngành cần thiết đã có sẵn).
3. BẮT BUỘC khai báo & gán giá trị số cụ thể lấy từ đề bài cho TẤT CẢ các biến trước khi tính (tuyệt đối không dùng biến chưa khai báo như `n_slaves` hay `n_err`).
4. Bắt buộc gán kết quả cuối cùng vào biến `result` và `print(result)`.
5. Tuân thủ đúng quy ước đơn vị trong tài liệu (ví dụ: 1 kbit/s = 1000 bit/s hay 1024, quy đổi ms/µs/s, byte = 8 bit).
6. Chỉ trả về DUY NHẤT JSON ngắn gọn có đúng 1 trường `python_code` (không giải thích dài dòng):
   {"python_code": "..."}"""

SYSTEM_PATH_B_VERDICT = """Bạn là chuyên gia kỹ thuật Mạng Truyền Thông Công Nghiệp.
Bạn được cung cấp kết quả tính toán từ máy tính Python cùng tài liệu tham khảo.
QUY TẮC:
1. Đối chiếu KẾT QUẢ PYTHON với từng phương án để chọn đáp án khớp nhất (lưu ý làm tròn số và đơn vị).
2. Nếu câu hỏi nhắc trực tiếp một Bảng cụ thể trong sách (vd: Bảng 2.6) có giới hạn chuẩn thực tế nhỏ hơn phép chia lý thuyết (vd tối đa 32 trạm/đoạn), ưu tiên đúng số liệu trong Bảng của sách.
3. Trả lời cực kỳ ngắn gọn (mỗi phương án <= 8 từ) và chỉ xuất DUY NHẤT một đối tượng JSON hợp lệ, KHÔNG kèm chữ thừa."""

# Prompt cho chế độ chọn đáp án bằng xác suất token (answer_mode: logprob)
SYSTEM_LOGPROB = """Bạn là chuyên gia kỹ thuật về Mạng Truyền Thông Công Nghiệp (giáo trình GS. Hoàng Minh Sơn).
Nhiệm vụ: Trả lời câu hỏi trắc nghiệm CHỈ DỰA TRÊN tài liệu tham khảo được cung cấp.

QUY TẮC:
1. KHÔNG dùng kiến thức ngoài tài liệu.
2. Nếu tài liệu có mục `[Lưu ý đính chính kỹ thuật]`: ưu tiên số liệu CHÍNH VĂN sách giáo khoa; chỉ dùng số liệu đính chính khi số liệu chính văn không có trong các phương án.
3. CÂU HỎI PHỦ ĐỊNH ("KHÔNG đúng", "SAI", "NGOẠI TRỪ", "KHÔNG phải"): đáp án là phương án SAI theo sách.
4. Trả lời đúng định dạng được yêu cầu, không giải thích thêm."""

TRUE_LABEL = "Đúng"
FALSE_LABEL = "Sai"

# Chế độ suy luận (nút trên UI / trường "thinking" trong API)
THINK_MODES = ("fast", "auto", "think", "deep")


def normalize_think_mode(value: Any) -> str:
    """
    fast  : chấm xác suất ngay (nhanh nhất)
    auto  : chấm nhanh trước; chỉ khi độ tin cậy thấp mới phân tích lại (think)
    think : phân tích ngắn từng phương án (~150-300 token) rồi chấm
    deep  : suy nghĩ sâu bằng <think> của model (chậm, ngân sách thinking_max_tokens)
    bool cũ: True -> think, False -> fast.
    """
    if isinstance(value, bool):
        return "think" if value else "fast"
    v = str(value or "fast").strip().lower()
    aliases = {"true": "think", "1": "think", "on": "think", "false": "fast", "0": "fast", "off": "fast", "": "fast"}
    v = aliases.get(v, v)
    return v if v in THINK_MODES else "fast"


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class RAGAnswer:
    question: str
    options: dict[str, str] | None
    final_answer: str | list[str]
    answer_format: str
    reasoning_mode: str
    is_negated: bool
    confidence: float
    evidence: str
    option_analysis: dict[str, str] = field(default_factory=dict)
    python_code: str | None = None
    python_output: str | None = None
    retrieved_pages: list[int] = field(default_factory=list)
    top_children: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    raw_llm_output: str = ""
    parse_warning: str | None = None
    answer_mode: str = "generate"
    option_probs: dict[str, Any] = field(default_factory=dict)
    images_received: int = 0
    images_used: int = 0          # số ảnh thực sự đưa vào model
    thinking: bool = False        # câu này có thực sự chạy bước suy nghĩ/phân tích không
    thinking_text: str = ""       # nội dung suy nghĩ của model (để hiển thị trên UI)
    think_mode: str = "fast"      # chế độ được yêu cầu: fast | auto | think | deep
    think_escalated: bool = False # chế độ auto: có phải phân tích lại vì độ tin cậy thấp không


# ==============================================================================
# JSON PARSING & ANSWER NORMALIZATION (0% CRASH)
# ==============================================================================
def sanitize_parsed_verdict(obj: dict[str, Any]) -> dict[str, Any]:
    """
    Kéo các trường `final_answer`, `confidence`, `evidence` ra cấp top-level
    nếu LLM nhỏ (4B) lỡ đóng ngoặc `}` muộn khiến chúng bị lồng vào trong `option_analysis`.
    """
    oa = obj.get("option_analysis")
    if isinstance(oa, dict):
        for misplaced_key in ("final_answer", "confidence", "evidence"):
            if misplaced_key in oa:
                val = oa.pop(misplaced_key)
                if misplaced_key not in obj or obj[misplaced_key] in (None, "", []):
                    obj[misplaced_key] = val
    return obj


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Trích xuất JSON object từ chuỗi LLM (kể cả khi bọc markdown hoặc dư chữ)."""
    text = raw_text.strip()
    if not text:
        return None

    # Bóc code fence nếu có
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S | re.I)
    candidates = []
    if fence_match:
        candidates.append(fence_match.group(1))

    # Thử lấy từ dấu '{' đầu tiên đến dấu '}' cuối cùng
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    candidates.append(text)

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return sanitize_parsed_verdict(obj)
        except json.JSONDecodeError:
            # Thử sửa lỗi trailing comma phổ biến ở model nhỏ
            repaired = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return sanitize_parsed_verdict(obj)
            except json.JSONDecodeError:
                continue
    return None


def _infer_from_option_analysis(
    option_analysis: dict[str, Any] | None,
    valid_keys: list[str],
    is_negated: bool,
) -> list[str]:
    """Suy ra danh sách phương án khớp từ option_analysis khi final_answer bị thiếu/cắt cụt."""
    if not isinstance(option_analysis, dict):
        return []
    matched: list[str] = []
    for k in valid_keys:
        val = str(option_analysis.get(k) or option_analysis.get(k.lower()) or "").strip().lower()
        if not val:
            continue
        is_false = val.startswith(("sai", "không đúng", "không khớp", "false"))
        is_true = val.startswith(("đúng", "khớp", "chính xác", "true")) and not is_false
        if (is_negated and is_false) or (not is_negated and is_true):
            matched.append(k)
    return matched


def normalize_final_answer(
    raw_answer: Any,
    answer_format: str,
    options: dict[str, str] | None,
    raw_text: str = "",
    option_analysis: dict[str, Any] | None = None,
    is_negated: bool = False,
) -> tuple[str | list[str], str | None]:
    """
    Chuẩn hóa `final_answer` về đúng định dạng thi đấu.
    Trả về (normalized_answer, warning_or_none).
    """
    valid_keys = [k.upper() for k in options.keys()] if options else ["A", "B", "C", "D"]

    if answer_format == "true_false" and not options:
        text_val = str(raw_answer or raw_text).strip().lower()
        if any(tok in text_val for tok in ("đúng", "true", "yes")):
            if "sai" not in text_val or text_val.startswith("đúng") or text_val.startswith("true"):
                return "Đúng", None
        if any(tok in text_val for tok in ("sai", "false", "no")):
            return "Sai", None
        return "Đúng", "fallback_true_false"

    if answer_format == "multi_select":
        letters: list[str] = []
        if isinstance(raw_answer, list):
            for item in raw_answer:
                for ch in re.findall(r"\b([A-F])\b", str(item).upper()):
                    if ch in valid_keys and ch not in letters:
                        letters.append(ch)
        else:
            for ch in re.findall(r"\b([A-F])\b", str(raw_answer or "").upper()):
                if ch in valid_keys and ch not in letters:
                    letters.append(ch)
        if not letters and raw_text:
            for pat in (
                r'"final_answer"\s*:\s*\[([^\]]*)(?:\]|$)',
                r'"final_answer"\s*:\s*"([^"]+)"',
                r"(?:đáp\s+án|final_answer)[^A-F]{0,25}([A-F](?:[\s,;và]+[A-F])*)",
            ):
                m = re.search(pat, raw_text, re.I)
                if m:
                    for ch in re.findall(r"\b([A-F])\b", m.group(1).upper()):
                        if ch in valid_keys and ch not in letters:
                            letters.append(ch)
                    if letters:
                        break
        if not letters:
            inferred = _infer_from_option_analysis(option_analysis, valid_keys, is_negated)
            if inferred:
                return sorted(inferred), "inferred_from_option_analysis"
            return [valid_keys[0]], "fallback_multi_select"
        return sorted(letters), None

    # single_choice (hoặc true_false có kèm options A/B)
    ans_str = str(raw_answer or "").strip().upper()
    if ans_str in valid_keys:
        return ans_str, None

    # Nếu trả dạng "B. 100 m" hoặc ["B"]
    if isinstance(raw_answer, list) and raw_answer:
        first_item = str(raw_answer[0]).strip().upper()
        if first_item in valid_keys:
            return first_item, None

    m_lead = re.match(r"^([A-F])(?:[\.\)\s:]|$)", ans_str)
    if m_lead and m_lead.group(1) in valid_keys:
        return m_lead.group(1), None

    # Khớp nội dung đáp án nếu model ghi chữ thay vì ký tự A/B/C/D
    if options and ans_str:
        ans_low = str(raw_answer).strip().lower()
        for k, v in options.items():
            if ans_low == v.strip().lower() or (len(ans_low) >= 4 and ans_low in v.strip().lower()):
                return k.upper(), "matched_option_text"

    # Regex fallback trên raw_text
    if raw_text:
        for pat in (
            r'"final_answer"\s*:\s*"([A-F])"',
            r'"final_answer"\s*:\s*\[\s*"([A-F])"',
            r"(?:đáp\s+án\s+(?:đúng\s+)?(?:là|:)|chọn)\s*\*?\*?([A-F])\b",
        ):
            m = re.search(pat, raw_text, re.I)
            if m and m.group(1).upper() in valid_keys:
                return m.group(1).upper(), "regex_fallback"

    inferred = _infer_from_option_analysis(option_analysis, valid_keys, is_negated)
    if inferred:
        return inferred[0], "inferred_from_option_analysis"

    return valid_keys[0], "default_fallback"


def format_options_block(options: dict[str, str] | None) -> str:
    if not options:
        return "(Không có phương án A/B/C/D — trả lời Đúng hoặc Sai)"
    return "\n".join(f"{k.upper()}. {v}" for k, v in options.items())


def _build_binary_verification_hint(question: str, options: dict[str, str] | None) -> str:
    """
    Tiền kiểm chứng nhị phân bằng Python thuần (~0.2ms, 0 lượt gọi LLM) để khắc phục
    điểm mù BPE Tokenizer (LLM hay đếm nhầm số bit 1/0 trong chuỗi như '0111110').
    Tự động kích hoạt khi câu hỏi nhắc nhồi bit / chèn bit / parity / CRC và các phương án có chuỗi bit.
    """
    if not options:
        return ""
    q_low = question.lower()
    is_bit_stuff = bool(re.search(r"(?:nhồi\s+bit|bit\s+stuffing|chèn\s+bit\s*0|chèn\s+thêm\s+(?:một\s+)?bit)", q_low))
    is_can_stuff = is_bit_stuff and ("can" in q_low or "giống nhau" in q_low or "nghịch đảo" in q_low or "đảo" in q_low)
    is_parity = bool(re.search(r"(?:parity|bit\s+chẵn\s+lẻ|chẵn\s+lẻ)", q_low))
    if not (is_bit_stuff or is_parity):
        return ""

    def _hdlc(bits: str, n: int = 5) -> str:
        out, ones = [], 0
        for b in bits:
            out.append(b)
            ones = ones + 1 if b == "1" else 0
            if ones == n:
                out.append("0")
                ones = 0
        return "".join(out)

    def _can(bits: str, n: int = 5) -> str:
        out, ch, cnt = [], "", 0
        for b in bits:
            out.append(b)
            if b == ch:
                cnt += 1
            else:
                ch, cnt = b, 1
            if cnt == n:
                st = "0" if b == "1" else "1"
                out.append(st)
                ch, cnt = st, 1
        return "".join(out)

    pair_re = re.compile(r"([01]{4,})\s*(?:->|→|=>|\s-\s|thành|:)\s*([01]{4,})")
    lines: list[str] = []
    for k, v in options.items():
        m = pair_re.search(v)
        if not m:
            continue
        src_bits, dst_bits = m.group(1), m.group(2)
        if is_bit_stuff:
            expected = _can(src_bits) if is_can_stuff else _hdlc(src_bits)
            algo = "CAN bit-stuffing" if is_can_stuff else "HDLC bit-stuffing (chèn 0 sau 5 bit 1 liên tiếp)"
            max_ones = max((len(g) for g in re.findall(r"1+", src_bits)), default=0)
            status = "KHỚP CHÍNH XÁC (ĐÚNG)" if expected == dst_bits else f"KHÔNG KHỚP (SAI — kết quả đúng phải là {expected})"
            lines.append(
                f"- Phương án {k.upper()}: vào `{src_bits}` (chuỗi bit 1 liên tiếp dài nhất = {max_ones}) "
                f"-> {algo} cho `{expected}` | đề ghi `{dst_bits}` => **{status}**"
            )
        elif is_parity:
            ones = src_bits.count("1")
            p_even = "0" if ones % 2 == 0 else "1"
            p_odd = "0" if ones % 2 == 1 else "1"
            lines.append(
                f"- Phương án {k.upper()}: `{src_bits}` có {ones} bit 1 -> parity chẵn: `{src_bits + p_even}`, parity lẻ: `{src_bits + p_odd}` (đề ghi `{dst_bits}`)"
            )

    if not lines:
        return ""
    return (
        "\n\n### KẾT QUẢ KIỂM CHỨNG NHỊ PHÂN BẰNG PYTHON (CHÍNH XÁC TUYỆT ĐỐI 100% — HÃY DÙNG KẾT QUẢ NÀY)\n"
        + "\n".join(lines)
    )


def format_formulas_block(matched_formulas: list[dict[str, Any]]) -> str:
    if not matched_formulas:
        return "(Không có công thức tra sẵn — dùng công thức trong Tài liệu tham khảo bên dưới)"
    blocks: list[str] = []
    for f in matched_formulas[:3]:
        var_desc = ", ".join(f"{k}: {v}" for k, v in f.get("variables", {}).items())
        conv = "; ".join(f.get("book_conventions", [])) or f.get("notes", "")
        example = f.get("worked_example", "")
        blocks.append(
            f"- [{f['formula_id']}] {f['name']} (Trang {f.get('book_pages')}):\n"
            f"  Công thức: {f['latex']}\n"
            f"  Biến số: {var_desc}\n"
            f"  Quy ước sách: {conv}\n"
            f"  Ví dụ mẫu: {example}\n"
            f"  Mẫu Python gợi ý:\n{f.get('python_template', '')}"
        )
    return "\n\n".join(blocks)


# ==============================================================================
# END-TO-END RAG PIPELINE
# ==============================================================================
class AI4IndustryRAGPipeline:
    """Pipeline RAG hoàn chỉnh: Hybrid Retrieval -> Dual-Path Reasoning -> Python Sandbox -> Strict JSON."""

    def __init__(self, config_path: str | Path = "configs/rag.yaml") -> None:
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = PROJECT_ROOT / self.config_path
        with self.config_path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

        self.retriever = HybridRetriever(self.config_path)
        self.llm = LLMClient(self.cfg["llm"])
        self.reasoning_cfg = self.cfg.get("reasoning", {})
        self.enable_sandbox = bool(self.reasoning_cfg.get("enable_python_sandbox", True))
        self.python_timeout = float(self.reasoning_cfg.get("python_timeout_seconds", 2.0))
        self.hard_watchdog = float(self.reasoning_cfg.get("hard_watchdog_seconds", 75.0))
        # "logprob": chọn đáp án bằng xác suất token A/B/C/D (1 lượt forward, không sinh text)
        # "generate": sinh JSON rồi parse như cũ. logprob chỉ chạy được với backend hf_local.
        self.answer_mode = str(self.reasoning_cfg.get("answer_mode", "generate")).lower()
        # Số token cho đoạn phân tích ngắn trước khi chấm xác suất (0 = chấm thẳng, nhanh nhất)
        self.logprob_reasoning_tokens = int(self.reasoning_cfg.get("logprob_reasoning_tokens", 0))
        # Chế độ suy nghĩ kỹ (nút Thinking trên UI): ngân sách token / thời gian cho phần suy nghĩ
        self.thinking_max_tokens = int(self.reasoning_cfg.get("thinking_max_tokens", 1024))
        self.thinking_timeout = float(self.reasoning_cfg.get("thinking_timeout_seconds", 90.0))
        # Chế độ "think": phân tích ngắn có định hướng (không dùng <think>) — nhanh hơn ~3-6 lần
        self.analysis_max_tokens = int(self.reasoning_cfg.get("analysis_max_tokens", 320))
        # Chế độ "auto": độ tin cậy dưới ngưỡng này thì phân tích lại
        self.auto_think_threshold = float(self.reasoning_cfg.get("auto_think_threshold", 0.6))
        # Chọn nhiều: độ tin cậy = trung bình max(P, 1-P) từng phương án (0.5 = hoàn toàn không chắc)
        self.auto_think_threshold_multi = float(self.reasoning_cfg.get("auto_think_threshold_multi", 0.8))

    @property
    def use_logprob(self) -> bool:
        # getattr: một số script dựng pipeline bằng object.__new__ (không qua __init__)
        return getattr(self, "answer_mode", "generate") == "logprob" and self.llm.supports_logprob

    def answer(
        self,
        question: str,
        options: dict[str, str] | None = None,
        answer_format: str | None = None,
        images: list[bytes] | None = None,
        thinking: bool | str = False,
    ) -> RAGAnswer:
        """
        images: ảnh PNG đã chuẩn hóa đi kèm câu hỏi (từ ô tải ảnh hoặc trích từ PDF).
                Nếu LLM là model đa phương thức (Qwen3.5 hf_local) thì ảnh được đưa thẳng vào model
                cùng câu hỏi; nếu không, câu trả lời chỉ dựa trên text và có cảnh báo.
        thinking: chế độ suy luận fast | auto | think | deep (xem normalize_think_mode); bool cũ vẫn nhận.
        """
        t_start = time.perf_counter()
        mode = normalize_think_mode(thinking)

        # Bước 1: 5-Stage Hybrid Retrieval + Rerank + Context Packing (tìm theo text câu hỏi)
        ret: RetrievalResult = self.retriever.retrieve(question, options)
        effective_format = answer_format or ret.analysis.answer_format
        retrieved_pages = sorted(
            {p for ctx in ret.selected_contexts for p in ctx.get("book_pages", [])}
        )

        warnings: list[str] = []
        llm_images: list[bytes] | None = None
        if images:
            if getattr(self.llm, "supports_vision", False):
                llm_images = list(images)
            else:
                warnings.append(f"images_not_used:{len(images)}(model_khong_ho_tro_anh)")

        call = dict(
            question=question,
            options=options,
            answer_format=effective_format,
            ret=ret,
            retrieved_pages=retrieved_pages,
            t_start=t_start,
        )
        first_mode = "fast" if mode == "auto" else mode

        def run(m: str) -> RAGAnswer:
            nonlocal llm_images
            try:
                return self._dispatch(images=llm_images, thinking=m, **call)
            except Exception as exc:
                if not llm_images:
                    raise
                # An toàn thi đấu: lỗi khi xử lý ảnh -> trả lời lại chỉ bằng text
                warnings.append(f"vision_failed:{type(exc).__name__}")
                llm_images = None
                return self._dispatch(images=None, thinking=m, **call)

        ans = run(first_mode)
        escalated = False
        # Chế độ auto: chỉ phân tích lại khi chấm nhanh chưa đủ chắc chắn
        threshold = (
            getattr(self, "auto_think_threshold_multi", 0.8)
            if effective_format == "multi_select"
            else getattr(self, "auto_think_threshold", 0.6)
        )
        if mode == "auto" and ans.answer_mode == "logprob" and ans.confidence < threshold:
            fast_ms = ans.timings_ms.get("llm_ms", 0.0)
            fast_conf, fast_final = ans.confidence, ans.final_answer
            ans = run("think")
            escalated = True
            ans.timings_ms["llm_ms"] = round(ans.timings_ms.get("llm_ms", 0.0) + fast_ms, 1)
            ans.timings_ms["auto_fast_llm_ms"] = round(fast_ms, 1)
            note = f"Tự động: chấm nhanh chọn {fast_final} (tin cậy {fast_conf:.2f} < ngưỡng) -> phân tích lại."
            ans.evidence = f"{note}\n{ans.evidence}"

        if images:
            ans.images_received = len(images)
            ans.images_used = len(llm_images) if llm_images else 0
        ans.think_mode = mode
        ans.think_escalated = escalated
        ans.thinking = bool(ans.thinking_text) or (mode in ("think", "deep")) or escalated
        if warnings:
            w = ";".join(warnings)
            ans.parse_warning = f"{ans.parse_warning};{w}" if ans.parse_warning else w

        total_ms = (time.perf_counter() - t_start) * 1000.0
        ans.timings_ms["total_e2e_ms"] = round(total_ms, 1)
        return ans

    def _dispatch(self, *, images: list[bytes] | None, **call: Any) -> RAGAnswer:
        """Phân nhánh suy luận: Path B cho tính toán, Path A (logprob / sinh JSON) cho phần còn lại."""
        ret: RetrievalResult = call["ret"]
        if self.enable_sandbox and ret.analysis.reasoning_mode == "CALCULATION":
            return self._run_path_b_calculation(images=images, **call)
        if self.use_logprob:
            try:
                return self._run_path_a_logprob(images=images, **call)
            except Exception as exc:  # lỗi chấm xác suất -> quay về sinh JSON
                ans = self._run_path_a_analytical(images=images, **call)
                warn = f"logprob_failed:{type(exc).__name__}"
                ans.parse_warning = f"{warn};{ans.parse_warning}" if ans.parse_warning else warn
                return ans
        return self._run_path_a_analytical(images=images, **call)

    @staticmethod
    def _analysis_steer(answer_format: str, options: dict[str, str] | None, *, deep: bool) -> str:
        """Câu mở đầu viết sẵn cho phần phân tích: đi thẳng vào xét từng phương án theo tài liệu."""
        keys = [k.upper() for k in options.keys()] if options else []
        if answer_format == "true_false" and not keys:
            head = "Đối chiếu nhận định với tài liệu tham khảo (ngắn gọn):\n-"
        elif keys:
            head = (
                "Xét lần lượt từng phương án, đối chiếu với tài liệu tham khảo "
                "(mỗi phương án 1-2 câu, ghi rõ Đúng/Sai theo sách):\n"
                f"- {keys[0]}:"
            )
        else:
            head = "Phân tích ngắn theo tài liệu tham khảo:\n-"
        return head if deep else head.replace("Xét lần lượt", "Phân tích ngắn")

    @staticmethod
    def _analysis_stop_regex(options: dict[str, str] | None) -> str:
        """Dừng phân tích ngay khi đã viết xong dòng của phương án cuối (hoặc gặp dòng trống)."""
        keys = [k.upper() for k in options.keys()] if options else []
        if keys:
            last = re.escape(keys[-1])
            return rf"\n\s*[-*]?\s*\**{last}\**\s*[:.)][^\n]{{3,}}\n"
        return r"\n-[^\n]{3,}\n\s*\n"

    @staticmethod
    def _images_note(images: list[bytes] | None) -> str:
        if not images:
            return ""
        return (
            f"### HÌNH ẢNH ĐI KÈM CÂU HỎI ({len(images)} ảnh)\n{IMAGE_SLOT}\n"
            "Quan sát kỹ hình (sơ đồ, bảng, ký hiệu, số liệu). Thông tin trong hình là dữ kiện của đề bài; "
            "kết hợp với tài liệu tham khảo để trả lời.\n\n"
        )

    def _remaining_seconds(self, t_start: float) -> float:
        return max(5.0, self.hard_watchdog - (time.perf_counter() - t_start))

    def _build_format_instruction(self, answer_format: str, options: dict[str, str] | None, is_negated: bool) -> str:
        neg_warn = (
            "\n⚠️ CẢNH BÁO PHỦ ĐỊNH: Đề hỏi phương án KHÔNG ĐÚNG / SAI / NGOẠI TRỪ. "
            "Trong option_analysis hãy ghi rõ từng phương án là Đúng hay Sai theo sách, rồi chọn phương án SAI vào final_answer!"
            if is_negated
            else ""
        )
        if answer_format == "multi_select":
            return (
                f"{neg_warn}\nĐịnh dạng câu hỏi: CHỌN NHIỀU ĐÁP ÁN. "
                'Trường "final_answer" phải là mảng các chữ cái đúng (ví dụ: ["A", "C"]).'
            )
        if answer_format == "true_false" and not options:
            return (
                f"{neg_warn}\nĐịnh dạng câu hỏi: ĐÚNG / SAI. "
                'Trường "final_answer" phải là chuỗi "Đúng" hoặc "Sai".'
            )
        keys_str = "/".join(k.upper() for k in (options.keys() if options else ["A", "B", "C", "D"]))
        return (
            f"{neg_warn}\nĐịnh dạng câu hỏi: CHỌN 1 ĐÁP ÁN DUY NHẤT ({keys_str}). "
            'Trường "final_answer" chỉ ghi 1 chữ cái in hoa (ví dụ: "B").'
        )

    # --------------------------------------------------------------------------
    # CHỌN ĐÁP ÁN BẰNG XÁC SUẤT TOKEN (answer_mode: logprob)
    # --------------------------------------------------------------------------
    def _logprob_format_instruction(
        self, answer_format: str, options: dict[str, str] | None, is_negated: bool
    ) -> str:
        neg_warn = (
            "\n⚠️ Đề hỏi phương án KHÔNG ĐÚNG / SAI / NGOẠI TRỪ: hãy chọn phương án SAI theo sách."
            if is_negated
            else ""
        )
        if answer_format == "multi_select" and options:
            keys = list(options.keys())
            lines = "\n".join(f"{k.upper()}: {TRUE_LABEL}/{FALSE_LABEL}" for k in keys)
            return (
                "\nĐịnh dạng: CHỌN NHIỀU ĐÁP ÁN. Đánh giá TỪNG phương án là "
                f"{TRUE_LABEL} hay {FALSE_LABEL} theo sách, mỗi dòng một phương án:\n{lines}"
            )
        if answer_format == "true_false" and not options:
            # Chấm bằng chữ cái A/B: token "Đúng"/"Sai" lệch xác suất rõ rệt ở model nhỏ, token chữ cái thì không
            return (
                f"{neg_warn}\nĐịnh dạng: Nhận định ĐÚNG/SAI theo sách. Các lựa chọn:\n"
                f"A. {TRUE_LABEL} (nhận định khớp với tài liệu)\n"
                f"B. {FALSE_LABEL} (nhận định mâu thuẫn với tài liệu)\n"
                "Trả lời đúng 1 dòng dạng: Đáp án: <chữ cái>"
            )
        keys_str = "/".join(k.upper() for k in (options.keys() if options else ["A", "B", "C", "D"]))
        return f"{neg_warn}\nĐịnh dạng: CHỌN 1 ĐÁP ÁN ({keys_str}). Trả lời đúng 1 dòng dạng: Đáp án: <chữ cái>"

    def _logprob_decide(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        answer_format: str,
        options: dict[str, str] | None,
        is_negated: bool,
        t_start: float,
        images: list[bytes] | None = None,
        thinking: str = "fast",
    ) -> dict[str, Any]:
        """
        Chọn đáp án bằng xác suất token. Trả về dict gồm final_answer, option_probs,
        option_analysis, confidence, llm_ms, reasoning, thinking_text.

        thinking="think": phân tích ngắn TỪNG PHƯƠNG ÁN ở chế độ thường, có câu mở đầu viết sẵn
            (lái model đi thẳng vào đối chiếu tài liệu), tối đa analysis_max_tokens.
        thinking="deep": suy nghĩ bằng <think> của model, cũng có câu mở đầu tiếng Việt viết sẵn,
            tối đa thinking_max_tokens / thinking_timeout. Hết ngân sách giữa chừng vẫn chấm được.
        Phần phân tích/suy nghĩ được đặt trước câu trả lời rồi mới chấm xác suất.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        llm_ms = 0.0

        # Tùy chọn: sinh 1 đoạn phân tích rất ngắn trước khi chấm (đổi tốc độ lấy độ chính xác)
        reasoning = ""
        thinking_text = ""
        think_stats: dict[str, float] = {}
        if thinking in ("think", "deep"):
            steer = self._analysis_steer(answer_format, options, deep=thinking == "deep")
            if thinking == "deep":
                think = self.llm.generate(
                    messages,
                    max_new_tokens=getattr(self, "thinking_max_tokens", 1024),
                    timeout_seconds=getattr(self, "thinking_timeout", 90.0),
                    images=images,
                    enable_thinking=True,
                    assistant_prefix=steer,
                )
                thinking_text = (think.thinking or "").strip()
                parts = [thinking_text] if thinking_text else []
                if think.text.strip():
                    parts.append(f"Kết luận sơ bộ: {think.text.strip()}")
                reasoning = "\n\n".join(parts)
            else:
                think = self.llm.generate(
                    messages,
                    max_new_tokens=getattr(self, "analysis_max_tokens", 320),
                    timeout_seconds=getattr(self, "thinking_timeout", 90.0),
                    images=images,
                    enable_thinking=False,
                    assistant_prefix=steer,
                    stop_regex=self._analysis_stop_regex(options),
                )
                reasoning = think.text.strip()
                thinking_text = reasoning
            llm_ms += think.latency_ms
            toks = float(think.completion_tokens or 0)
            think_stats = {
                "thinking_ms": round(think.latency_ms, 1),
                "thinking_tokens": toks,
                "thinking_tok_per_s": round(toks / max(think.latency_ms / 1000.0, 1e-6), 1),
            }
        elif self.logprob_reasoning_tokens > 0:
            think_msgs = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_prompt
                    + "\n\nTrước tiên, phân tích thật ngắn từng phương án dựa trên tài liệu "
                    "(mỗi phương án <= 12 từ). CHƯA ghi đáp án cuối cùng.",
                },
            ]
            think = self.llm.generate(
                think_msgs,
                max_new_tokens=self.logprob_reasoning_tokens,
                timeout_seconds=self._remaining_seconds(t_start),
                images=images,
            )
            llm_ms += think.latency_ms
            reasoning = think.text.strip()

        lead = f"Phân tích:\n{reasoning}\n\n" if reasoning else ""
        keys = [k.upper() for k in options.keys()] if options else []

        if answer_format == "multi_select" and keys:
            steps = [(f"{lead}{keys[0]}:", [TRUE_LABEL, FALSE_LABEL])] + [
                (f"\n{k}:", [TRUE_LABEL, FALSE_LABEL]) for k in keys[1:]
            ]
            step_probs, ms = self.llm.score_choices(messages, steps, images=images)
            llm_ms += ms
            # Câu phủ định ("những phát biểu nào KHÔNG đúng") -> chọn các phương án bị đánh giá Sai
            target = FALSE_LABEL if is_negated else TRUE_LABEL
            per_opt = {k: sp[target] for k, sp in zip(keys, step_probs)}
            chosen = sorted(k for k, p in per_opt.items() if p >= 0.5)
            if not chosen:
                chosen = [max(per_opt, key=per_opt.get)]
            # Độ tin cậy = xác suất trung bình của quyết định (chọn/không chọn) trên mọi phương án
            conf = sum(max(p, 1.0 - p) for p in per_opt.values()) / len(per_opt)
            return {
                "final_answer": chosen,
                "option_probs": {k: round(p, 4) for k, p in per_opt.items()},
                "option_analysis": {
                    k: f"{TRUE_LABEL if sp[TRUE_LABEL] >= 0.5 else FALSE_LABEL} (P_{TRUE_LABEL}={sp[TRUE_LABEL]:.2f})"
                    for k, sp in zip(keys, step_probs)
                },
                "confidence": conf,
                "llm_ms": llm_ms,
                "reasoning": reasoning,
                "thinking_text": thinking_text,
                "think_stats": think_stats,
            }

        if answer_format == "true_false" and not keys:
            step_probs, ms = self.llm.score_choices(
                messages, [(f"{lead}Đáp án:", ["A", "B"])], images=images
            )
            probs = {TRUE_LABEL: step_probs[0]["A"], FALSE_LABEL: step_probs[0]["B"]}
        else:
            if not keys:
                keys = ["A", "B", "C", "D"]
            step_probs, ms = self.llm.score_choices(messages, [(f"{lead}Đáp án:", keys)], images=images)
            probs = step_probs[0]
        llm_ms += ms
        best = max(probs, key=probs.get)
        return {
            "final_answer": best,
            "option_probs": probs,
            "option_analysis": {k: f"P={p:.2f}" for k, p in probs.items()},
            "confidence": probs[best],
            "llm_ms": llm_ms,
            "reasoning": reasoning,
            "thinking_text": thinking_text,
            "think_stats": think_stats,
        }

    def _run_path_a_logprob(
        self,
        *,
        question: str,
        options: dict[str, str] | None,
        answer_format: str,
        ret: RetrievalResult,
        retrieved_pages: list[int],
        t_start: float,
        images: list[bytes] | None = None,
        thinking: str = "fast",
    ) -> RAGAnswer:
        # Kiểm chứng nhị phân bằng Python (nhồi bit / parity) — dùng chung với nhánh sinh JSON
        bin_hint = _build_binary_verification_hint(question, options)
        user_prompt = (
            f"### TÀI LIỆU THAM KHẢO\n{ret.packed_context}{bin_hint}\n\n"
            f"{self._images_note(images)}"
            f"### CÂU HỎI\n{question}\n\n"
            f"### CÁC PHƯƠNG ÁN\n{format_options_block(options)}\n\n"
            f"### YÊU CẦU ĐẦU RA"
            f"{self._logprob_format_instruction(answer_format, options, ret.analysis.is_negated)}"
        )
        dec = self._logprob_decide(
            system_prompt=SYSTEM_LOGPROB,
            user_prompt=user_prompt,
            answer_format=answer_format,
            options=options,
            is_negated=ret.analysis.is_negated,
            t_start=t_start,
            images=images,
            thinking=thinking,
        )
        timings = dict(ret.timings_ms)
        timings["llm_ms"] = round(dec["llm_ms"], 1)
        timings["python_sandbox_ms"] = 0.0
        timings.update(dec.get("think_stats") or {})
        top_ctx = ret.selected_contexts[0] if ret.selected_contexts else None
        evidence = (
            f"Chọn theo xác suất token; tài liệu xếp hạng cao nhất: {top_ctx['section_path']} "
            f"(trang {top_ctx['book_pages']})"
            if top_ctx
            else "Chọn theo xác suất token"
        )
        if dec["reasoning"]:
            evidence = f"{dec['reasoning']}\n\n{evidence}"
        return RAGAnswer(
            question=question,
            options=options,
            final_answer=dec["final_answer"],
            answer_format=answer_format,
            reasoning_mode=ret.analysis.reasoning_mode,
            is_negated=ret.analysis.is_negated,
            confidence=round(float(dec["confidence"]), 3),
            evidence=evidence,
            option_analysis=dec["option_analysis"],
            retrieved_pages=retrieved_pages,
            top_children=ret.top_children,
            timings_ms=timings,
            raw_llm_output=dec["reasoning"],
            answer_mode="logprob",
            option_probs=dec["option_probs"],
            thinking_text=dec.get("thinking_text", ""),
        )

    def _run_path_a_analytical(
        self,
        *,
        question: str,
        options: dict[str, str] | None,
        answer_format: str,
        ret: RetrievalResult,
        retrieved_pages: list[int],
        t_start: float,
        images: list[bytes] | None = None,
        thinking: str = "fast",
    ) -> RAGAnswer:
        fmt_inst = self._build_format_instruction(answer_format, options, ret.analysis.is_negated)
        opt_keys_example = (
            ", ".join(f'"{k.upper()}": "Đúng/Sai - lý do ngắn"' for k in options.keys())
            if options
            else '"Nhận định": "Đúng/Sai - lý do ngắn"'
        )
        bin_hint = _build_binary_verification_hint(question, options)
        user_prompt = (
            f"### TÀI LIỆU THAM KHẢO\n{ret.packed_context}{bin_hint}\n\n"
            f"{self._images_note(images)}"
            f"### CÂU HỎI\n{question}\n\n"
            f"### CÁC PHƯƠNG ÁN\n{format_options_block(options)}\n\n"
            f"### YÊU CẦU ĐẦU RA{fmt_inst}\n"
            "Trả về ĐÚNG cấu trúc JSON sau:\n"
            "{\n"
            '  "evidence": "Trích ngắn số liệu/câu then chốt từ tài liệu kèm số trang",\n'
            f'  "option_analysis": {{{opt_keys_example}}},\n'
            '  "final_answer": "...",\n'
            '  "confidence": 0.9\n'
            "}"
        )

        messages = [
            {"role": "system", "content": SYSTEM_PATH_A},
            {"role": "user", "content": user_prompt},
        ]
        llm_resp = self.llm.generate(
            messages,
            json_mode=True,
            timeout_seconds=(
                max(self._remaining_seconds(t_start), getattr(self, "thinking_timeout", 90.0))
                if thinking == "deep"
                else self._remaining_seconds(t_start)
            ),
            max_new_tokens=(
                getattr(self, "thinking_max_tokens", 1024) + self.llm.max_new_tokens
                if thinking == "deep"
                else None
            ),
            images=images,
            enable_thinking=True if thinking == "deep" else None,
        )

        parsed = extract_json_object(llm_resp.text)
        parse_warn: str | None = None
        if parsed is None:
            parse_warn = "json_parse_failed"
            parsed = {}

        opt_analysis = parsed.get("option_analysis", {})
        if not isinstance(opt_analysis, dict):
            opt_analysis = {}

        final_ans, norm_warn = normalize_final_answer(
            parsed.get("final_answer"),
            answer_format,
            options,
            raw_text=llm_resp.text,
            option_analysis=opt_analysis,
            is_negated=ret.analysis.is_negated,
        )
        if norm_warn:
            parse_warn = f"{parse_warn};{norm_warn}" if parse_warn else norm_warn

        try:
            conf = float(parsed.get("confidence", 0.5))
            conf = max(0.0, min(1.0, conf))
        except Exception:
            conf = 0.5

        timings = dict(ret.timings_ms)
        timings["llm_ms"] = llm_resp.latency_ms
        timings["python_sandbox_ms"] = 0.0

        return RAGAnswer(
            question=question,
            options=options,
            final_answer=final_ans,
            answer_format=answer_format,
            reasoning_mode=ret.analysis.reasoning_mode,
            is_negated=ret.analysis.is_negated,
            confidence=round(conf, 3),
            evidence=str(parsed.get("evidence", "")),
            option_analysis={str(k): str(v) for k, v in opt_analysis.items()},
            retrieved_pages=retrieved_pages,
            top_children=ret.top_children,
            timings_ms=timings,
            raw_llm_output=llm_resp.text,
            parse_warning=parse_warn,
            thinking_text=llm_resp.thinking,
        )

    def _run_path_b_calculation(
        self,
        *,
        question: str,
        options: dict[str, str] | None,
        answer_format: str,
        ret: RetrievalResult,
        retrieved_pages: list[int],
        t_start: float,
        images: list[bytes] | None = None,
        thinking: str = "fast",
    ) -> RAGAnswer:
        formulas_block = format_formulas_block(ret.matched_formulas)

        # Bước B1: Yêu cầu LLM viết mã Python tính toán dựa trên công thức sách
        code_prompt = (
            f"### CÔNG THỨC CHUẨN TRONG SÁCH\n{formulas_block}\n\n"
            f"### TÀI LIỆU THAM KHẢO\n{ret.packed_context}\n\n"
            f"{self._images_note(images)}"
            f"### CÂU HỎI TÍNH TOÁN\n{question}\n\n"
            f"### CÁC PHƯƠNG ÁN (để biết đơn vị cần xuất)\n{format_options_block(options)}\n\n"
            "Hãy viết đoạn mã Python ngắn nhất có thể (chỉ vài dòng), gán kết quả vào `result` và `print(result)`.\n"
            'Trả về JSON: {"python_code": "..."}'
        )

        llm_code_resp = self.llm.generate(
            [
                {"role": "system", "content": SYSTEM_PATH_B_CODE},
                {"role": "user", "content": code_prompt},
            ],
            json_mode=True,
            max_new_tokens=220,
            timeout_seconds=self._remaining_seconds(t_start),
            images=images,
        )
        llm_total_ms = llm_code_resp.latency_ms

        code_obj = extract_json_object(llm_code_resp.text) or {}
        py_code = str(code_obj.get("python_code", "")).strip()

        # Bước B2: Thực thi trong AST-Safe Python Sandbox (chỉ tự sửa 1 lần nếu vẫn còn nhiều thời gian)
        t_py = time.perf_counter()
        sb_res: SandboxResult = execute_python_sandbox(py_code, timeout_seconds=self.python_timeout)

        if not sb_res.ok and (time.perf_counter() - t_start) < 25.0:
            repair_prompt = (
                f"Mã trước lỗi: {sb_res.error}\nMã cũ:\n```python\n{py_code}\n```\n"
                'Sửa thật ngắn, không dùng `import`, gán `result`. Trả JSON: {"python_code": "..."}'
            )
            repair_resp = self.llm.generate(
                [
                    {"role": "system", "content": SYSTEM_PATH_B_CODE},
                    {"role": "user", "content": code_prompt},
                    {"role": "assistant", "content": llm_code_resp.text},
                    {"role": "user", "content": repair_prompt},
                ],
                json_mode=True,
                max_new_tokens=200,
                timeout_seconds=self._remaining_seconds(t_start),
            )
            llm_total_ms += repair_resp.latency_ms
            repair_obj = extract_json_object(repair_resp.text) or {}
            if repair_obj.get("python_code"):
                py_code = str(repair_obj["python_code"]).strip()
                sb_res = execute_python_sandbox(py_code, timeout_seconds=self.python_timeout)

        py_ms = (time.perf_counter() - t_py) * 1000.0
        py_summary = (
            f"THÀNH CÔNG | result = {sb_res.result!r} | stdout = {sb_res.stdout}"
            if sb_res.ok
            else f"KHÔNG CHẠY ĐƯỢC SANDBOX ({sb_res.error}) — hãy tính cẩn thận theo công thức trong tài liệu."
        )

        # Bước B3 (logprob): chấm xác suất đáp án, có kèm tài liệu tham khảo + kết quả Python
        logprob_warn: str | None = None
        if self.use_logprob:
            try:
                lp_prompt = (
                    f"### TÀI LIỆU THAM KHẢO\n{ret.packed_context}\n\n"
                    f"{self._images_note(images)}"
                    f"### CÂU HỎI\n{question}\n\n"
                    f"### CÁC PHƯƠNG ÁN\n{format_options_block(options)}\n\n"
                    f"### KẾT QUẢ TÍNH TOÁN TỪ PYTHON SANDBOX\n"
                    f"- Công thức dùng: {code_obj.get('formula_used', '')}\n"
                    f"- Mã Python:\n```python\n{sb_res.code}\n```\n"
                    f"- Kết quả thực thi: {py_summary}\n"
                    "Đối chiếu kết quả Python với các phương án (lưu ý làm tròn và đơn vị). "
                    "Nếu đề nhắc tới một Bảng cụ thể trong sách có giới hạn thực tế khác phép tính lý thuyết, "
                    "ưu tiên số liệu trong Bảng.\n\n"
                    f"### YÊU CẦU ĐẦU RA"
                    f"{self._logprob_format_instruction(answer_format, options, ret.analysis.is_negated)}"
                )
                dec = self._logprob_decide(
                    system_prompt=SYSTEM_LOGPROB,
                    user_prompt=lp_prompt,
                    answer_format=answer_format,
                    options=options,
                    is_negated=ret.analysis.is_negated,
                    t_start=t_start,
                    images=images,
                    thinking=thinking,
                )
                llm_total_ms += dec["llm_ms"]
                timings = dict(ret.timings_ms)
                timings["llm_ms"] = round(llm_total_ms, 1)
                timings["python_sandbox_ms"] = round(py_ms, 1)
                timings.update(dec.get("think_stats") or {})
                return RAGAnswer(
                    question=question,
                    options=options,
                    final_answer=dec["final_answer"],
                    answer_format=answer_format,
                    reasoning_mode="CALCULATION",
                    is_negated=ret.analysis.is_negated,
                    confidence=round(float(dec["confidence"]), 3),
                    evidence=f"{code_obj.get('formula_used', '')} -> {py_summary}",
                    option_analysis=dec["option_analysis"],
                    python_code=sb_res.code,
                    python_output=py_summary,
                    retrieved_pages=retrieved_pages,
                    top_children=ret.top_children,
                    timings_ms=timings,
                    raw_llm_output=llm_code_resp.text,
                    answer_mode="logprob",
                    option_probs=dec["option_probs"],
                    thinking_text=dec.get("thinking_text", ""),
                )
            except Exception as exc:  # quay về bước verdict sinh JSON như cũ
                logprob_warn = f"logprob_failed:{type(exc).__name__}"

        # Bước B3: Đối chiếu kết quả Python chính xác với các phương án A/B/C/D
        fmt_inst = self._build_format_instruction(answer_format, options, ret.analysis.is_negated)
        opt_keys_example = (
            ", ".join(f'"{k.upper()}": "Khớp/Không khớp với kết quả"' for k in options.keys())
            if options
            else '"Nhận định": "Đúng/Sai"'
        )
        verdict_prompt = (
            f"### CÂU HỎI\n{question}\n\n"
            f"### CÁC PHƯƠNG ÁN\n{format_options_block(options)}\n\n"
            f"### KẾT QUẢ TÍNH TOÁN TỪ PYTHON SANDBOX\n"
            f"- Công thức dùng: {code_obj.get('formula_used', '')}\n"
            f"- Tham số: {code_obj.get('parameters', '')}\n"
            f"- Mã Python:\n```python\n{sb_res.code}\n```\n"
            f"- Kết quả thực thi: {py_summary}\n\n"
            f"### YÊU CẦU ĐẦU RA{fmt_inst}\n"
            "Trả về ĐÚNG JSON:\n"
            "{\n"
            '  "evidence": "Công thức, phép tính và kết quả Python",\n'
            f'  "option_analysis": {{{opt_keys_example}}},\n'
            '  "final_answer": "...",\n'
            '  "confidence": 0.95\n'
            "}"
        )

        verdict_resp = self.llm.generate(
            [
                {"role": "system", "content": SYSTEM_PATH_B_VERDICT},
                {"role": "user", "content": verdict_prompt},
            ],
            json_mode=True,
            max_new_tokens=260,
            timeout_seconds=self._remaining_seconds(t_start),
            images=images,
        )
        llm_total_ms += verdict_resp.latency_ms

        parsed = extract_json_object(verdict_resp.text)
        parse_warn: str | None = None
        if parsed is None:
            parse_warn = "json_parse_failed"
            parsed = {}

        opt_analysis = parsed.get("option_analysis", {})
        if not isinstance(opt_analysis, dict):
            opt_analysis = {}

        final_ans, norm_warn = normalize_final_answer(
            parsed.get("final_answer"),
            answer_format,
            options,
            raw_text=verdict_resp.text,
            option_analysis=opt_analysis,
            is_negated=ret.analysis.is_negated,
        )
        if norm_warn:
            parse_warn = f"{parse_warn};{norm_warn}" if parse_warn else norm_warn
        if logprob_warn:
            parse_warn = f"{logprob_warn};{parse_warn}" if parse_warn else logprob_warn

        try:
            conf = float(parsed.get("confidence", 0.7 if sb_res.ok else 0.45))
            conf = max(0.0, min(1.0, conf))
        except Exception:
            conf = 0.6

        timings = dict(ret.timings_ms)
        timings["llm_ms"] = round(llm_total_ms, 1)
        timings["python_sandbox_ms"] = round(py_ms, 1)

        return RAGAnswer(
            question=question,
            options=options,
            final_answer=final_ans,
            answer_format=answer_format,
            reasoning_mode="CALCULATION",
            is_negated=ret.analysis.is_negated,
            confidence=round(conf, 3),
            evidence=str(parsed.get("evidence", "")),
            option_analysis={str(k): str(v) for k, v in opt_analysis.items()},
            python_code=sb_res.code,
            python_output=py_summary,
            retrieved_pages=retrieved_pages,
            top_children=ret.top_children,
            timings_ms=timings,
            raw_llm_output=verdict_resp.text,
            parse_warning=parse_warn,
        )

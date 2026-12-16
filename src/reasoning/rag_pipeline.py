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
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.reasoning import fast_calc
from src.reasoning.llm_client import IMAGE_SLOT, LLMClient
from src.reasoning.prompts import PromptBook, PromptTracer, get_default_prompts, load_prompts
from src.retrieval.retriever import HybridRetriever, RetrievalResult, est_tokens
from src.tools.python_sandbox import SandboxResult, execute_python_sandbox

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# PROMPT: toàn bộ nội dung prompt nằm trong configs/prompts.yaml (xem src/reasoning/prompts.py)
# ==============================================================================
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
# Bước B1 viết mã: mồi sẵn khối ```python để model vào thẳng mã (không bọc JSON, không escape \n),
# và dừng ngay khi đóng khối — tránh sinh thêm giải thích tới hết giờ.
CODE_PREFIX = "```python\n"
CODE_STOP_RE = r"\A```python\n[\s\S]*?```"


def extract_calc_code(text: str) -> tuple[dict[str, Any], str]:
    """Lấy mã Python từ câu trả lời B1: khối ```python (mặc định) hoặc JSON {"python_code": ...} (backend cũ)."""
    raw = (text or "").strip()
    if '"python_code"' in raw:
        obj = extract_json_object(raw) or {}
        if obj.get("python_code"):
            return obj, str(obj["python_code"]).strip()
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)(?:```|\Z)", raw)
    code = m.group(1) if m else raw
    return {}, code.strip()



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
    debug_trace_dir: str | None = None  # thư mục ghi prompt của câu này (khi bật RAG_DEBUG_PROMPTS)
    # Thời gian từng lượt gọi model: [{"stage", "ms", "prompt_tokens", "new_tokens"}] — để đo và tối ưu tốc độ
    stages: list[dict[str, Any]] = field(default_factory=list)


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


def format_options_block(options: dict[str, str] | None, prompts: PromptBook | None = None) -> str:
    if not options:
        return (prompts or get_default_prompts()).text("blocks.options_empty")
    return "\n".join(f"{k.upper()}. {v}" for k, v in options.items())


def _build_binary_verification_hint(
    question: str, options: dict[str, str] | None, prompts: PromptBook | None = None
) -> str:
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
    P = prompts or get_default_prompts()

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
            algo = P.text("blocks.binary_algo_can" if is_can_stuff else "blocks.binary_algo_hdlc")
            max_ones = max((len(g) for g in re.findall(r"1+", src_bits)), default=0)
            status = (
                P.text("blocks.binary_status_match")
                if expected == dst_bits
                else P.render("blocks.binary_status_mismatch", expected=expected)
            )
            lines.append(P.render(
                "blocks.binary_stuff_line", key=k.upper(), src=src_bits, max_ones=max_ones, algo=algo,
                expected=expected, dst=dst_bits, status=status,
            ))
        elif is_parity:
            ones = src_bits.count("1")
            p_even = "0" if ones % 2 == 0 else "1"
            p_odd = "0" if ones % 2 == 1 else "1"
            lines.append(P.render(
                "blocks.binary_parity_line", key=k.upper(), src=src_bits, ones=ones,
                even=src_bits + p_even, odd=src_bits + p_odd, dst=dst_bits,
            ))

    if not lines:
        return ""
    return "\n\n" + P.text("blocks.binary_header") + "\n" + "\n".join(lines)


def format_formulas_block(matched_formulas: list[dict[str, Any]], prompts: PromptBook | None = None) -> str:
    P = prompts or get_default_prompts()
    if not matched_formulas:
        return P.text("blocks.formulas_empty")
    blocks: list[str] = []
    for f in matched_formulas[:3]:
        var_desc = ", ".join(f"{k}: {v}" for k, v in f.get("variables", {}).items())
        conv = "; ".join(f.get("book_conventions", [])) or f.get("notes", "")
        example = f.get("worked_example", "")
        blocks.append(P.render(
            "blocks.formula_item", formula_id=f["formula_id"], name=f["name"], pages=str(f.get("book_pages")),
            latex=f["latex"], variables=var_desc, conventions=conv, example=example,
            python_template=f.get("python_template", ""),
        ))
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
        # Ngân sách thời gian (giây): câu tính toán, và chế độ auto (không phân tích lại nếu không kịp)
        self.calc_time_budget = float(self.reasoning_cfg.get("calc_time_budget_seconds", 7.0))
        self.calc_context_tokens = int(self.reasoning_cfg.get("calc_context_tokens", 900))
        self.calc_repair_before_s = float(self.reasoning_cfg.get("calc_repair_before_seconds", 4.0))
        # Kết quả Python khớp đúng 1 phương án -> trả lời luôn (bỏ lượt chấm). Env RAG_CALC_DIRECT=0/1 ghi đè.
        _cd_env = os.environ.get("RAG_CALC_DIRECT")
        self.calc_direct_match = (
            _cd_env.strip().lower() not in ("0", "false", "no", "off") if _cd_env is not None
            else bool(self.reasoning_cfg.get("calc_direct_match", True))
        )
        self.auto_time_budget = float(self.reasoning_cfg.get("auto_time_budget_seconds", 7.0))
        # Prompt đọc từ configs/prompts.yaml (mục `prompts:` trong file cấu hình / biến môi trường RAG_PROMPTS_*)
        self.prompts = load_prompts(self.cfg)
        self.tracer = PromptTracer.from_config(self.cfg)

    @property
    def P(self) -> PromptBook:
        # getattr: một số script dựng pipeline bằng object.__new__ (không qua __init__)
        return getattr(self, "prompts", None) or get_default_prompts()

    @property
    def _tracer(self) -> PromptTracer:
        t = getattr(self, "tracer", None)
        if t is None:
            t = self.tracer = PromptTracer(enabled=False)
        return t

    # --------------------------------------------------------------------------
    # GỌI LLM QUA 2 HÀM NÀY ĐỂ GHI PROMPT KHI BẬT DEBUG (RAG_DEBUG_PROMPTS=1)
    # --------------------------------------------------------------------------
    def _gen(self, stage: str, messages: list[dict[str, Any]], **kw: Any):
        tracer = self._tracer
        try:
            resp = self.llm.generate(messages, **kw)
            self._log_stage(stage, getattr(resp, "latency_ms", 0.0), getattr(resp, "prompt_tokens", None),
                            getattr(resp, "completion_tokens", None))
        except Exception as exc:
            tracer.record(stage, messages, assistant_prefix=kw.get("assistant_prefix"),
                          images=len(kw.get("images") or []), error=f"{type(exc).__name__}: {exc}")
            raise
        if tracer.enabled:
            params = {k: v for k, v in kw.items() if k not in ("images", "assistant_prefix")}
            params["latency_ms"] = round(float(getattr(resp, "latency_ms", 0.0) or 0.0), 1)
            params["completion_tokens"] = getattr(resp, "completion_tokens", None)
            tracer.record(stage, messages, assistant_prefix=kw.get("assistant_prefix"), params=params,
                          output=resp.text, thinking=getattr(resp, "thinking", None),
                          images=len(kw.get("images") or []))
        return resp

    def _score(self, stage: str, messages: list[dict[str, Any]], steps: list[tuple[str, list[str]]],
               images: list[bytes] | None = None):
        tracer = self._tracer
        try:
            probs, ms = self.llm.score_choices(messages, steps, images=images)
            self._log_stage(stage, ms, getattr(self.llm, "last_prompt_tokens", None), None,
                            method=getattr(self.llm, "last_score_method", None))
        except Exception as exc:
            tracer.record(stage, messages, images=len(images or []), error=f"{type(exc).__name__}: {exc}")
            raise
        if tracer.enabled:
            prefix = "".join(p for p, _ in steps)
            tracer.record(stage, messages, assistant_prefix=prefix,
                          params={"steps": [(p, labels) for p, labels in steps], "latency_ms": round(ms, 1)},
                          scores=probs, images=len(images or []))
        return probs, ms

    def _log_stage(self, stage: str, ms: Any, prompt_tokens: Any, new_tokens: Any, method: str | None = None) -> None:
        log = getattr(self, "_stage_log", None)
        if log is not None:
            rec = {"stage": stage, "ms": round(float(ms or 0.0), 1),
                   "prompt_tokens": prompt_tokens, "new_tokens": new_tokens}
            if method:
                rec["method"] = method
            log.append(rec)

    def _short_context(self, ret: RetrievalResult, max_tokens: int) -> str:
        """Vài đoạn child điểm cao nhất (thay cho cả ngữ cảnh ~3400 token) — dùng cho nhánh tính toán."""
        retr = self.retriever
        cid_to_idx = getattr(retr, "lookup", {}).get("chunk_id_to_idx", {})
        blocks: list[str] = []
        used = 0
        for tc in ret.top_children:
            idx = cid_to_idx.get(tc.get("chunk_id"))
            if idx is None:
                continue
            text = retr.children[idx]["llm_text"]
            tok = est_tokens(text)
            if blocks and used + tok > max_tokens:
                continue
            blocks.append(text)
            used += tok
            if used >= max_tokens:
                break
        return "\n\n".join(blocks) if blocks else ret.packed_context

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
        self.P.maybe_reload()
        self._stage_log: list[dict[str, Any]] = []
        self._think_timeout_cap: float | None = None

        # Bước 1: 5-Stage Hybrid Retrieval + Rerank + Context Packing (tìm theo text câu hỏi)
        # answer_format do người dùng chọn được truyền xuống để bước tìm kiếm biết câu chọn nhiều
        ret: RetrievalResult = self.retriever.retrieve(question, options, answer_format)
        effective_format = answer_format or ret.analysis.answer_format
        retrieved_pages = sorted(
            {p for ctx in ret.selected_contexts for p in ctx.get("book_pages", [])}
        )

        trace_dir = self._tracer.start(question, options, {
            "think_mode": mode,
            "answer_format": effective_format,
            "reasoning_mode": ret.analysis.reasoning_mode,
            "is_negated": ret.analysis.is_negated,
            "images": len(images or []),
            "retrieved_pages": retrieved_pages,
            "per_option": getattr(ret, "per_option", None),
            "option_evidence": getattr(ret, "option_evidence", {}),
        })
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
        elapsed = time.perf_counter() - t_start
        # Phân tích lại chỉ khi còn đủ thời gian trong ngân sách (phần còn lại dành cho suy nghĩ; chừa thời gian chấm lại)
        think_room = getattr(self, "auto_time_budget", 7.0) - elapsed - 1.1 * ans.timings_ms.get("llm_ms", 0.0) / 1000.0
        low_conf = mode == "auto" and ans.answer_mode == "logprob" and ans.confidence < threshold
        if low_conf and (ans.reasoning_mode == "CALCULATION" or think_room < 2.5):
            warnings.append(f"auto_skip_think(con_{max(think_room, 0):.1f}s)")
        elif low_conf:
            self._think_timeout_cap = think_room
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
        ans.stages = list(self._stage_log)
        if trace_dir:
            ans.debug_trace_dir = trace_dir
            self._tracer.finish({
                "final_answer": ans.final_answer, "confidence": ans.confidence, "answer_mode": ans.answer_mode,
                "option_probs": ans.option_probs, "option_analysis": ans.option_analysis,
                "python_code": ans.python_code, "python_output": ans.python_output,
                "parse_warning": ans.parse_warning, "timings_ms": ans.timings_ms,
            })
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

    def _analysis_steer(self, answer_format: str, options: dict[str, str] | None, *, deep: bool) -> str:
        """Câu mở đầu viết sẵn cho phần phân tích: đi thẳng vào xét từng phương án theo tài liệu."""
        keys = [k.upper() for k in options.keys()] if options else []
        if answer_format == "true_false" and not keys:
            return self.P.text("analysis.steer_true_false")
        if keys:
            key = "analysis.steer_options_deep" if deep else "analysis.steer_options_think"
            return self.P.render(key, first_key=keys[0])
        return self.P.text("analysis.steer_other")

    @staticmethod
    def _analysis_stop_regex(options: dict[str, str] | None) -> str:
        """Dừng phân tích ngay khi đã viết xong dòng của phương án cuối (hoặc gặp dòng trống)."""
        keys = [k.upper() for k in options.keys()] if options else []
        if keys:
            last = re.escape(keys[-1])
            return rf"\n\s*[-*]?\s*\**{last}\**\s*[:.)][^\n]{{3,}}\n"
        return r"\n-[^\n]{3,}\n\s*\n"

    def _images_note(self, images: list[bytes] | None) -> str:
        if not images:
            return ""
        return self.P.render("blocks.images_note", count=len(images), image_slot=IMAGE_SLOT) + "\n\n"

    def _think_timeout(self) -> float:
        """Thời gian tối đa cho phần suy nghĩ; chế độ auto bị giới hạn thêm bởi ngân sách thời gian còn lại."""
        cap = getattr(self, "_think_timeout_cap", None)
        base = getattr(self, "thinking_timeout", 90.0)
        return base if cap is None else max(1.0, min(base, cap))

    def _remaining_seconds(self, t_start: float) -> float:
        return max(5.0, self.hard_watchdog - (time.perf_counter() - t_start))

    def _build_format_instruction(self, answer_format: str, options: dict[str, str] | None, is_negated: bool) -> str:
        P = self.P
        neg_warn = "\n" + P.text("format_json.negation_warning") if is_negated else ""
        if answer_format == "multi_select":
            return f"{neg_warn}\n" + P.text("format_json.multi_select")
        if answer_format == "true_false" and not options:
            return f"{neg_warn}\n" + P.text("format_json.true_false")
        keys_str = "/".join(k.upper() for k in (options.keys() if options else ["A", "B", "C", "D"]))
        return f"{neg_warn}\n" + P.render("format_json.single_choice", keys=keys_str)

    def _option_analysis_example(self, options: dict[str, str] | None, kind: str) -> str:
        """Mẫu trường option_analysis trong JSON mẫu; kind = analytical | verdict."""
        if options:
            return ", ".join(
                self.P.render(f"format_json.option_example_{kind}", key=k.upper()) for k in options.keys()
            )
        return self.P.text(f"format_json.option_example_{kind}_no_options")

    # --------------------------------------------------------------------------
    # CHỌN ĐÁP ÁN BẰNG XÁC SUẤT TOKEN (answer_mode: logprob)
    # --------------------------------------------------------------------------
    def _logprob_format_instruction(
        self, answer_format: str, options: dict[str, str] | None, is_negated: bool
    ) -> str:
        P = self.P
        labels = {"true_label": TRUE_LABEL, "false_label": FALSE_LABEL}
        neg_warn = "\n" + P.text("format_logprob.negation_warning") if is_negated else ""
        if answer_format == "multi_select" and options:
            lines = "\n".join(
                P.render("format_logprob.multi_select_line", key=k.upper(), **labels) for k in options.keys()
            )
            return "\n" + P.render("format_logprob.multi_select", option_lines=lines, **labels)
        if answer_format == "true_false" and not options:
            # Chấm bằng chữ cái A/B: token "Đúng"/"Sai" lệch xác suất rõ rệt ở model nhỏ, token chữ cái thì không
            return f"{neg_warn}\n" + P.render("format_logprob.true_false", **labels)
        keys_str = "/".join(k.upper() for k in (options.keys() if options else ["A", "B", "C", "D"]))
        return f"{neg_warn}\n" + P.render("format_logprob.single_choice", keys=keys_str)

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
                think = self._gen(
                    "phan_tich_deep (<think>)",
                    messages,
                    max_new_tokens=getattr(self, "thinking_max_tokens", 1024),
                    timeout_seconds=self._think_timeout(),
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
                think = self._gen(
                    "phan_tich_think",
                    messages,
                    max_new_tokens=getattr(self, "analysis_max_tokens", 320),
                    timeout_seconds=self._think_timeout(),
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
                    "content": user_prompt + "\n\n" + self.P.text("analysis.reasoning_tokens_request"),
                },
            ]
            think = self._gen(
                "phan_tich_truoc_khi_cham",
                think_msgs,
                max_new_tokens=self.logprob_reasoning_tokens,
                timeout_seconds=self._remaining_seconds(t_start),
                images=images,
            )
            llm_ms += think.latency_ms
            reasoning = think.text.strip()

        lead = f"{self.P.text('scoring.analysis_title')}\n{reasoning}\n\n" if reasoning else ""
        answer_prefix = self.P.text("scoring.answer_prefix")
        keys = [k.upper() for k in options.keys()] if options else []

        if answer_format == "multi_select" and keys:
            steps = [(f"{lead}{keys[0]}:", [TRUE_LABEL, FALSE_LABEL])] + [
                (f"\n{k}:", [TRUE_LABEL, FALSE_LABEL]) for k in keys[1:]
            ]
            step_probs, ms = self._score("cham_xac_suat_chon_nhieu", messages, steps, images=images)
            llm_ms += ms
            # Prompt multi_select đã định nghĩa rõ: Đúng = chọn phương án làm đáp án của câu hỏi
            # (kể cả câu phủ định như "KHÔNG thuộc", "KHÔNG đúng"), Sai = không chọn.
            # Không đảo ngược theo is_negated để tránh lỗi phủ định kép (double negation).
            target = TRUE_LABEL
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
            step_probs, ms = self._score(
                "cham_xac_suat_dung_sai", messages, [(f"{lead}{answer_prefix}", ["A", "B"])], images=images
            )
            probs = {TRUE_LABEL: step_probs[0]["A"], FALSE_LABEL: step_probs[0]["B"]}
        else:
            if not keys:
                keys = ["A", "B", "C", "D"]
            step_probs, ms = self._score("cham_xac_suat", messages, [(f"{lead}{answer_prefix}", keys)],
                                         images=images)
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
        P = self.P
        user_prompt = P.render(
            "user.logprob",
            context=ret.packed_context,
            binary_hint=_build_binary_verification_hint(question, options, P),
            images_note=self._images_note(images),
            question=question,
            options=format_options_block(options, P),
            format_instruction=self._logprob_format_instruction(answer_format, options, ret.analysis.is_negated),
        )
        dec = self._logprob_decide(
            system_prompt=P.text("system.logprob"),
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
        P = self.P
        user_prompt = P.render(
            "user.analytical",
            context=ret.packed_context,
            binary_hint=_build_binary_verification_hint(question, options, P),
            images_note=self._images_note(images),
            question=question,
            options=format_options_block(options, P),
            format_instruction=self._build_format_instruction(answer_format, options, ret.analysis.is_negated),
            option_analysis_example=self._option_analysis_example(options, "analytical"),
        )

        messages = [
            {"role": "system", "content": P.text("system.path_a")},
            {"role": "user", "content": user_prompt},
        ]
        llm_resp = self._gen(
            "sinh_json_path_a",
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

    def _calc_direct_answer(
        self, *, question: str, options: dict[str, str] | None, answer_format: str, ret: RetrievalResult,
        retrieved_pages: list[int], key: str, sb_res: SandboxResult, llm_ms: float, py_ms: float,
        formula_used: str, raw: str, mode: str,
    ) -> RAGAnswer:
        """Đáp án lấy thẳng từ kết quả tính (khớp đúng 1 phương án) — không cần lượt LLM chấm đáp án."""
        summary = self.P.render("blocks.sandbox_ok", result=repr(sb_res.result), stdout=str(sb_res.stdout))
        timings = dict(ret.timings_ms)
        timings["llm_ms"] = round(llm_ms, 1)
        timings["python_sandbox_ms"] = round(py_ms, 1)
        final: str | list[str] = [key.upper()] if answer_format == "multi_select" else key.upper()
        return RAGAnswer(
            question=question,
            options=options,
            final_answer=final,
            answer_format=answer_format,
            reasoning_mode="CALCULATION",
            is_negated=ret.analysis.is_negated,
            confidence=0.95,
            evidence=f"{formula_used} -> {summary} -> khớp duy nhất phương án {key.upper()}".strip(" ->"),
            option_analysis={key.upper(): f"Khớp kết quả tính: {sb_res.result!r}"},
            python_code=sb_res.code,
            python_output=summary,
            retrieved_pages=retrieved_pages,
            top_children=ret.top_children,
            timings_ms=timings,
            raw_llm_output=raw,
            answer_mode=mode,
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
        P = self.P
        options_block = format_options_block(options, P)
        # Nhánh tính toán chỉ cần công thức + vài đoạn bằng chứng ngắn (không cần cả ~3400 token ngữ cảnh)
        short_ctx = self._short_context(ret, getattr(self, "calc_context_tokens", 900))
        budget = getattr(self, "calc_time_budget", 7.0)

        # Bước B0: dạng bit đủ dữ liệu (CRC / nhồi bit / parity) -> giải thẳng, khớp phương án, không gọi LLM
        if not images:
            solved = fast_calc.solve_bits(question, options)
            if solved is not None:
                hits = fast_calc.match_options(solved["result"], options, solved["known_bits"])
                if len(hits) == 1 and not ret.analysis.is_negated:
                    sb = SandboxResult(ok=True, stdout="", result=solved["result"], code=solved["code"])
                    return self._calc_direct_answer(
                        question=question, options=options, answer_format=answer_format, ret=ret,
                        retrieved_pages=retrieved_pages, key=hits[0], sb_res=sb, llm_ms=0.0, py_ms=0.0,
                        formula_used=solved["method"], raw="", mode="bit_solver",
                    )

        # Bước B1: Yêu cầu LLM viết mã Python tính toán dựa trên công thức sách
        code_prompt = P.render(
            "user.calc_code",
            formulas=format_formulas_block(ret.matched_formulas, P),
            context=short_ctx,
            images_note=self._images_note(images),
            question=question,
            options=options_block,
        )
        system_code = P.text("system.path_b_code")

        llm_code_resp = self._gen(
            "tinh_toan_B1_viet_ma_python",
            [
                {"role": "system", "content": system_code},
                {"role": "user", "content": code_prompt},
            ],
            max_new_tokens=int(self.reasoning_cfg.get("calc_code_max_tokens", 180)) if hasattr(self, "reasoning_cfg") else 180,
            timeout_seconds=min(self._remaining_seconds(t_start), max(2.0, budget - (time.perf_counter() - t_start))),
            images=images,
            enable_thinking=False,
            assistant_prefix=CODE_PREFIX,
            stop_regex=CODE_STOP_RE,
        )
        llm_total_ms = llm_code_resp.latency_ms

        code_obj, py_code = extract_calc_code(llm_code_resp.text)

        # Bước B2: Thực thi trong AST-Safe Python Sandbox (chỉ tự sửa 1 lần nếu vẫn còn nhiều thời gian)
        t_py = time.perf_counter()
        sb_res: SandboxResult = execute_python_sandbox(py_code, timeout_seconds=self.python_timeout)

        # Sửa mã 1 lần chỉ khi còn sớm (giữ câu tính toán dưới ngân sách thời gian)
        if not sb_res.ok and (time.perf_counter() - t_start) < getattr(self, "calc_repair_before_s", 4.0):
            repair_prompt = P.render("user.calc_repair", error=str(sb_res.error), code=py_code)
            repair_resp = self._gen(
                "tinh_toan_B2_sua_ma_loi",
                [
                    {"role": "system", "content": system_code},
                    {"role": "user", "content": code_prompt},
                    {"role": "assistant", "content": llm_code_resp.text},
                    {"role": "user", "content": repair_prompt},
                ],
                max_new_tokens=int(self.reasoning_cfg.get("calc_code_max_tokens", 180)) if hasattr(self, "reasoning_cfg") else 180,
                timeout_seconds=min(self._remaining_seconds(t_start), max(1.5, budget - 1.0 - (time.perf_counter() - t_start))),
                enable_thinking=False,
                assistant_prefix=CODE_PREFIX,
                stop_regex=CODE_STOP_RE,
            )
            llm_total_ms += repair_resp.latency_ms
            _, repaired = extract_calc_code(repair_resp.text)
            if repaired:
                py_code = repaired
                sb_res = execute_python_sandbox(py_code, timeout_seconds=self.python_timeout)

        py_ms = (time.perf_counter() - t_py) * 1000.0

        # Bước B2b: kết quả Python khớp ĐÚNG 1 phương án -> trả lời luôn, bỏ lượt LLM chấm đáp án
        if getattr(self, "calc_direct_match", True) and sb_res.ok and options and not ret.analysis.is_negated:
            known = set(re.findall(r"(?<![\d])[01]{4,}(?![\d])", question))
            hits = fast_calc.match_options(sb_res.result, options, known)
            if len(hits) == 1:
                return self._calc_direct_answer(
                    question=question, options=options, answer_format=answer_format, ret=ret,
                    retrieved_pages=retrieved_pages, key=hits[0], sb_res=sb_res, llm_ms=llm_total_ms,
                    py_ms=py_ms, formula_used=str(code_obj.get("formula_used", "")), raw=llm_code_resp.text,
                    mode="python_match",
                )

        py_summary = (
            P.render("blocks.sandbox_ok", result=repr(sb_res.result), stdout=str(sb_res.stdout))
            if sb_res.ok
            else P.render("blocks.sandbox_fail", error=str(sb_res.error))
        )

        # Bước B3 (logprob): chấm xác suất đáp án, có kèm tài liệu tham khảo + kết quả Python
        logprob_warn: str | None = None
        if self.use_logprob:
            try:
                lp_prompt = P.render(
                    "user.calc_logprob",
                    context=short_ctx,
                    images_note=self._images_note(images),
                    question=question,
                    options=options_block,
                    formula_used=str(code_obj.get("formula_used", "")),
                    code=str(sb_res.code),
                    python_result=py_summary,
                    format_instruction=self._logprob_format_instruction(
                        answer_format, options, ret.analysis.is_negated
                    ),
                )
                dec = self._logprob_decide(
                    system_prompt=P.text("system.logprob"),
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
        verdict_prompt = P.render(
            "user.calc_verdict",
            question=question,
            options=options_block,
            formula_used=str(code_obj.get("formula_used", "")),
            parameters=str(code_obj.get("parameters", "")),
            code=str(sb_res.code),
            python_result=py_summary,
            format_instruction=self._build_format_instruction(answer_format, options, ret.analysis.is_negated),
            option_analysis_example=self._option_analysis_example(options, "verdict"),
        )

        verdict_resp = self._gen(
            "tinh_toan_B3_doi_chieu_json",
            [
                {"role": "system", "content": P.text("system.path_b_verdict")},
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

"""
Bước 3B — 5-Stage Option-Aware Hybrid Retriever + Cross-Encoder Reranker + Context Packer.

Luồng truy xuất online (100% offline, < 250ms/câu):
    1. Question Analyzer & Mode Detector:
       - Nhận diện chế độ: FACTOID_LOOKUP | MULTI_ENTITY_COMPARE | CALCULATION
       - Nhận diện định dạng đáp án: single_choice | multi_select | true_false
       - Nhận diện bẫy phủ định: is_negated (KHÔNG, NGOẠI TRỪ, SAI, TRỪ)
       - Trích xuất thực thể kỹ thuật ở cả thân câu hỏi lẫn 4 phương án A/B/C/D.
    2. Option-Aware Multi-Query Expansion:
       - q_stem_expanded (mở rộng từ đồng nghĩa từ glossary_index + alias table)
       - q_full (câu hỏi + 4 đáp án)
       - q_option_probes (truy vấn nhắm từng thực thể trong A/B/C/D)
    3. 3-Channel Hybrid Retrieval + Weighted RRF (k=60):
       - FAISS Dense (AITeamVN/Vietnamese_Embedding_v2)
       - BM25 Technical Sparse
       - Structured Lookup (Protocol Cards & Formulas)
    4. Cross-Encoder Reranking (AITeamVN/Vietnamese_Reranker / BAAI/bge-reranker-v2-m3)
       + Option-Coverage Guard (chống thiếu bằng chứng loại trừ 4 đáp án).
    5. Parent Expansion + Anti-Lost-in-the-Middle Context Packing (<= max_context_tokens).
"""

from __future__ import annotations

import json
import os
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
import yaml
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.retrieval.tokenizer import technical_tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ==============================================================================
# QUY TẮC PHÂN LOẠI CÂU HỎI & TRÍCH THỰC THỂ
# ==============================================================================
NEGATION_RE = re.compile(
    r"\b(?:không\s+đúng|không\s+phải|ngoại\s+trừ|sai\b(?!\s+số)|không\s+thuộc|không\s+hỗ\s+trợ|không\s+sử\s+dụng|không\s+có|trừ\s+trường\s+hợp)\b",
    re.I,
)
MULTI_SELECT_RE = re.compile(
    r"(?:chọn\s+tất\s+cả|những\s+(?:phát\s+biểu|đáp\s+án|nhận\s+định)\s+nào|chọn\s+\d+\s+đáp\s+án|nhiều\s+đáp\s+án)",
    re.I,
)
TRUE_FALSE_RE = re.compile(r"(?:đúng\s+hay\s+sai|nhận\s+định\s+sau\s+đúng\s+hay\s+sai)", re.I)
# Câu hỏi mà mỗi phương án là một phát biểu riêng cần kiểm chứng ("phát biểu nào đúng/sai", "đặc điểm nào ...")
STATEMENT_Q_RE = re.compile(
    r"\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|mệnh\s+đề|điều|câu|ý|đặc\s+điểm|đặc\s+trưng|"
    r"ưu\s+điểm|nhược\s+điểm|tính\s+chất)\s+(?:nào|sau\s+đây)",
    re.I,
)
TF_OPTION_VALUES = {"đúng", "sai", "true", "false"}

# Câu tra cứu đơn giản (FACTOID_LOOKUP, không tìm theo phương án): ít ứng viên rerank hơn, và nếu reranker
# rất chắc chắn ở top-1 thì dùng ngữ cảnh ngắn hơn -> LLM đọc ít token hơn -> trả lời nhanh hơn.
FAST_LOOKUP_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "rerank_candidates": 15,
    "min_top_score": 0.8,       # điểm reranker (0-1) của đoạn top-1 để được rút gọn ngữ cảnh
    "max_context_tokens": 1800,
}

# Tìm theo từng phương án (per-option retrieval) — giá trị mặc định, ghi đè trong retrieval.per_option của YAML
PER_OPTION_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    # Bật khi nào: multi_select | statement | negated | long_options | compare
    "triggers": ["multi_select", "statement", "negated", "long_options", "compare"],
    "long_option_words": 8,       # phương án trung bình >= N từ thì coi là phát biểu
    "search_top_k": 10,           # mỗi phương án: lấy top-k từ FAISS và từ BM25
    "rerank_top_k": 5,            # mỗi phương án: số ứng viên đưa vào reranker
    "global_rerank_candidates": 15,  # ứng viên toàn cục khi đã tìm theo từng phương án
    "evidence_per_option": 2,     # tối đa số đoạn bằng chứng giữ cho mỗi phương án
    "second_evidence_ratio": 0.5, # đoạn thứ 2 chỉ giữ nếu điểm >= ratio * điểm đoạn 1
    "top1_parent_max_tokens": 700,  # tài liệu top-1 toàn cục được lấy cả parent nếu parent <= N token
}

CALC_VERB_RE = re.compile(
    r"(?:tính|bằng\s+bao\s+nhiêu|là\s+bao\s+nhiêu|tối\s+đa\s+(?:là\s+)?bao\s+nhiêu|"
    r"(?:lớn|nhỏ|dài|ngắn|cao|thấp)\s+hơn\s+bao\s+nhiêu|bao\s+nhiêu\s+(?:bit|byte|trạm|ms|µs|giây|mét|m\b)|"
    r"phần\s+dư\s+crc|mã\s+crc|nhồi\s+bit|bit\s+chẵn\s+lẻ|dãy\s+bit\s+gửi\s+đi|"
    r"hiệu\s+suất\s+truyền|thời\s+gian\s+lan\s+truyền|thời\s+gian\s+chu\s+kỳ|"
    r"xác\s+suất\s+.*xung\s+đột|tốc\s+độ\s+bit\s+tối\s+đa|mtbf|khoảng\s+cách\s+hamming)",
    re.I,
)
NUMBER_UNIT_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:bit|byte|kbit|mbit|gbit|bps|khz|mhz|hz|m\b|km|ms|µs|us|s\b|ma|v\b|ω|ohm|db|trạm|màu|ký\s+tự|lần|bức\s+điện)|[01]{5,}|10\^?-?\d+)",
    re.I,
)

# Bộ từ khóa thực thể nhanh để nhận diện chuẩn mạng trong câu hỏi & phương án A/B/C/D
QUERY_ENTITY_PATTERNS: list[tuple[str, str]] = [
    ("10BASE-T", r"\b10BASE-T\b"),
    ("10BASE2", r"\b10BASE2\b"),
    ("10BASE5", r"\b10BASE5\b"),
    ("10BASE-F", r"\b10BASE-F\b"),
    ("100BASE-TX", r"\b100BASE-TX\b"),
    ("100BASE-T4", r"\b100BASE-T4\b"),
    ("100BASE-FX", r"\b100BASE-FX\b"),
    ("PROFIBUS-DP", r"\bPROFIBUS[\s-]?DP\b|\bDP-V[012]\b"),
    ("PROFIBUS-PA", r"\bPROFIBUS[\s-]?PA\b"),
    ("PROFIBUS-FMS", r"\bPROFIBUS[\s-]?FMS\b"),
    ("PROFIBUS", r"\bPROFIBUS\b"),
    ("CANopen", r"\bCANopen\b"),
    ("SDS", r"\bSDS\b"),
    ("DeviceNet", r"\bDeviceNet\b"),
    ("CAN", r"\bCAN\b|ISO\s*11898"),
    ("Modbus Plus", r"\bModbus\s+Plus\b"),
    ("Modbus", r"\bModbus\b"),
    ("INTERBUS", r"\bINTERBUS\b"),
    ("AS-i", r"\bAS-[iI]\b|AS-Interface"),
    ("Foundation Fieldbus", r"Foundation\s+Fieldbus|\bFF\s*H1\b"),
    ("HSE", r"\bHSE\b|High[\s-]Speed\s+Ethernet"),
    ("Industrial Ethernet", r"Industrial\s+Ethernet"),
    ("Fast Ethernet", r"Fast\s+Ethernet|802\.3u"),
    ("Ethernet", r"\bEthernet\b|802\.3"),
    ("Token Ring", r"Token[\s-]?Ring|802\.5"),
    ("Token Bus", r"Token[\s-]?Bus|802\.4"),
    ("RS-232", r"\bRS-?232\b"),
    ("RS-422", r"\bRS-?422\b"),
    ("RS-485", r"\bRS-?485\b"),
    ("MBP", r"\bMBP\b|IEC\s*1158-2|IEC\s*61158-2"),
    ("MMS", r"\bMMS\b|ISO\s*9506"),
    ("OPC", r"\bOPC\b"),
    ("IEC 61131-5", r"IEC\s*61131-5"),
    ("HDLC", r"\bHDLC\b"),
    ("UART", r"\bUART\b"),
    ("CSMA/CD", r"\bCSMA/CD\b"),
    ("CSMA/CA", r"\bCSMA/CA\b"),
    ("TDMA", r"\bTDMA\b"),
]


@dataclass
class QuestionAnalysis:
    reasoning_mode: str  # "FACTOID_LOOKUP" | "MULTI_ENTITY_COMPARE" | "CALCULATION"
    answer_format: str   # "single_choice" | "multi_select" | "true_false"
    is_negated: bool
    stem_entities: list[str] = field(default_factory=list)
    option_entities: dict[str, list[str]] = field(default_factory=dict)
    all_entities: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    analysis: QuestionAnalysis
    queries_used: list[str]
    top_children: list[dict[str, Any]]
    selected_contexts: list[dict[str, Any]]
    matched_formulas: list[dict[str, Any]]
    packed_context: str
    context_tokens_est: int
    timings_ms: dict[str, float]
    # Lý do bật tìm theo từng phương án (None = tắt) và các chunk bằng chứng của từng phương án
    per_option: str | None = None
    option_evidence: dict[str, list[str]] = field(default_factory=dict)


# Số trong thân câu là tham số tính toán (bỏ số thuộc tên chuẩn / số hiệu hình, bảng, chương: RS-485, 10BASE-T,
# IEEE 802.3, IEC 61158, Hình 2.3, ...)
_PARAM_NUM_RE = re.compile(r"(?<![\w\-./^])\d+(?:[.,]\d+)*(?![\w\-/])")
_NOT_PARAM_PREFIX_RE = re.compile(
    r"(?:ieee|iec|iso|en|din|hình|bảng|chương|mục|trang|phần|câu|cat|rs|loại|kiểu|lớp|layer|tầng|"
    r"phiên\s+bản|version|v)\s*$",
    re.I,
)
EXPLICIT_CALC_RE = re.compile(r"(?:\btính\b|hãy\s+tính|áp\s+dụng\s+công\s+thức|theo\s+công\s+thức|tính\s+toán)", re.I)


def count_numeric_params(question: str) -> int:
    n = 0
    for m in _PARAM_NUM_RE.finditer(question):
        if re.fullmatch(r"[01]{4,}", m.group(0)):
            n += 1  # chuỗi bit dữ liệu
            continue
        if _NOT_PARAM_PREFIX_RE.search(question[max(0, m.start() - 14): m.start()]):
            continue
        n += 1
    return n


def options_are_numeric(options: dict[str, str] | None) -> bool:
    """Ít nhất một nửa số phương án chứa số hoặc chuỗi bit (câu chưa có phương án: coi như đúng)."""
    if not options:
        return True
    vals = [v for v in options.values() if v and v.strip()]
    if not vals:
        return True
    numeric = sum(1 for v in vals if re.search(r"\d", v))
    return numeric * 2 >= len(vals)


def est_tokens(text: str) -> int:
    return int(len(text.split()) * 1.35)


def extract_query_entities(text: str) -> list[str]:
    found: list[str] = []
    for name, pat in QUERY_ENTITY_PATTERNS:
        if re.search(pat, text, re.I):
            found.append(name)
    return found


class HybridRetriever:
    """Bộ máy truy xuất Hybrid 5 tầng chạy 100% offline trên 3 file chỉ mục tĩnh."""

    def __init__(self, config_path: str | Path = "configs/rag.yaml") -> None:
        cfg_p = Path(config_path)
        if not cfg_p.is_absolute():
            cfg_p = PROJECT_ROOT / cfg_p
        self.cfg: dict[str, Any] = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))

        chunked_dir = PROJECT_ROOT / self.cfg["paths"]["chunked_dir"]
        indices_dir = PROJECT_ROOT / self.cfg["paths"]["indices_dir"]

        # Load dữ liệu chunks & structured KB vào RAM (~3MB, siêu nhẹ!)
        self.children: list[dict[str, Any]] = [
            json.loads(l)
            for l in (chunked_dir / "children.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        self.parents_map: dict[str, dict[str, Any]] = {
            p["parent_id"]: p
            for p in (
                json.loads(l)
                for l in (chunked_dir / "parents.jsonl").read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        self.formulas: list[dict[str, Any]] = json.loads(
            (chunked_dir / "formulas.json").read_text(encoding="utf-8")
        )
        self.lookup: dict[str, Any] = json.loads(
            (indices_dir / "structured_lookup.json").read_text(encoding="utf-8")
        )

        # Load FAISS & BM25 tĩnh
        self.faiss_index = faiss.read_index(str(indices_dir / "faiss_dense.index"))
        with (indices_dir / "bm25_index.pkl").open("rb") as f:
            bm_obj = pickle.load(f)
        self.bm25 = bm_obj["bm25"]

        # Load Embedding model cho query (hỗ trợ "auto": >=14GB VRAM -> cuda, <14GB -> cpu để nhường VRAM cho LLM)
        emb_cfg = self.cfg["embedding"]
        q_dev = str(emb_cfg.get("query_device", "cpu")).lower()
        gpu_vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        if q_dev == "auto":
            q_dev = "cuda" if gpu_vram_gb >= 14.0 else "cpu"
        elif q_dev == "cuda" and not torch.cuda.is_available():
            q_dev = "cpu"
        self.embed_device = q_dev
        model_kwargs = {"torch_dtype": torch.float16} if q_dev == "cuda" else {}
        offline_env = os.getenv("HF_HUB_OFFLINE", "0").strip().lower() in ("1", "true", "yes")
        self.embedder = SentenceTransformer(
            emb_cfg["model_name"],
            device=q_dev,
            local_files_only=bool(emb_cfg.get("local_files_only", False)) or offline_env,
            model_kwargs=model_kwargs,
        )
        self.embedder.max_seq_length = int(emb_cfg.get("max_seq_length", 2048))

        # Load Cross-Encoder Reranker (nếu bật; hỗ trợ "auto": có CUDA >= 6GB -> cuda FP16, ngược lại cpu)
        rr_cfg = self.cfg.get("reranker", {})
        self.reranker: CrossEncoder | None = None
        self.reranker_device = "disabled"
        if rr_cfg.get("enabled", True):
            rr_dev = str(rr_cfg.get("device", "cuda")).lower()
            if rr_dev == "auto":
                rr_dev = "cuda" if gpu_vram_gb >= 6.0 else "cpu"
            elif rr_dev == "cuda" and not torch.cuda.is_available():
                rr_dev = "cpu"
            self.reranker_device = rr_dev
            rr_kwargs = {"torch_dtype": torch.float16} if (rr_dev == "cuda" and rr_cfg.get("use_fp16", True)) else {}
            self.reranker = CrossEncoder(
                rr_cfg["model_name"],
                max_length=int(rr_cfg.get("max_length", 1024)),
                device=rr_dev,
                local_files_only=bool(rr_cfg.get("local_files_only", False)) or offline_env,
                model_kwargs=rr_kwargs,
            )

        # Tìm theo từng phương án: YAML retrieval.per_option, biến môi trường RAG_PER_OPTION=0/1 ghi đè "enabled"
        po_cfg = dict(PER_OPTION_DEFAULTS)
        po_cfg.update(self.cfg.get("retrieval", {}).get("per_option") or {})
        env_po = os.getenv("RAG_PER_OPTION", "").strip().lower()
        if env_po:
            po_cfg["enabled"] = env_po in ("1", "true", "yes", "on")
        self.per_option_cfg = po_cfg
        fl_cfg = dict(FAST_LOOKUP_DEFAULTS)
        fl_cfg.update(self.cfg.get("retrieval", {}).get("fast_lookup") or {})
        env_fl = os.getenv("RAG_FAST_LOOKUP", "").strip().lower()
        if env_fl:
            fl_cfg["enabled"] = env_fl in ("1", "true", "yes", "on")
        self.fast_lookup_cfg = fl_cfg

    # --------------------------------------------------------------------------
    # TẦNG 1: PHÂN TÍCH CÂU HỎI & PHÂN LOẠI CHẾ ĐỘ
    # --------------------------------------------------------------------------
    def analyze_question(
        self,
        question: str,
        options: dict[str, str] | None = None,
        answer_format_hint: str | None = None,
    ) -> QuestionAnalysis:
        options = options or {}
        q_lower = question.lower()

        # 1. Định dạng đáp án
        if answer_format_hint:
            ans_fmt = answer_format_hint
        elif len(options) == 2 and all(
            v.strip().lower() in {"đúng", "sai", "true", "false"} for v in options.values()
        ) or TRUE_FALSE_RE.search(question):
            ans_fmt = "true_false"
        elif MULTI_SELECT_RE.search(question):
            ans_fmt = "multi_select"
        else:
            ans_fmt = "single_choice"

        # 2. Cờ phủ định
        # Câu Đúng/Sai chỉ hỏi tính đúng của nhận định, không phải bẫy phủ định
        # (tránh cụm "đúng hay sai" kích hoạt cảnh báo "chọn phương án SAI")
        is_negated = ans_fmt != "true_false" and bool(NEGATION_RE.search(question))

        # 3. Trích thực thể ở thân câu hỏi và từng phương án A/B/C/D
        stem_ents = extract_query_entities(question)
        opt_ents: dict[str, list[str]] = {}
        distinct_opt_ents: list[str] = []
        for k, v in options.items():
            ents = extract_query_entities(v)
            opt_ents[k] = ents
            for e in ents:
                if e not in distinct_opt_ents:
                    distinct_opt_ents.append(e)

        all_ents = list(dict.fromkeys(stem_ents + distinct_opt_ents))

        # 4. Chọn chế độ suy luận
        has_calc_verb = bool(CALC_VERB_RE.search(question))
        has_num_unit = bool(NUMBER_UNIT_RE.search(question))
        # Nếu câu hỏi tra cứu trực tiếp số liệu trong một Bảng cụ thể (vd: "Theo Bảng 2.6") -> đi Path A tra cứu bảng
        is_table_ref = bool(re.search(r"theo\s+bảng\s+\d", q_lower))
        # Không đẩy câu hỏi multi_select (kiểm tra 4 phép biến đổi độc lập ở A/B/C/D) vào Path B để tránh 2-3 lượt gọi LLM chậm
        # Chỉ xếp vào CALCULATION khi dữ liệu tính toán nằm ngay trong THÂN câu hỏi
        # Câu tra cứu số liệu ("Ethernet 10 Mbit/s có khe thời gian bằng bao nhiêu?") KHÔNG đi nhánh tính toán:
        # cần >= 2 tham số số trong thân câu (hoặc 1 tham số + động từ "tính" rõ ràng) và phương án là số / chuỗi bit.
        is_fig_ref = bool(re.search(r"hình\s+\d+\.\d+", q_lower))
        n_params = count_numeric_params(question)
        explicit_calc = bool(EXPLICIT_CALC_RE.search(question))
        opts_numeric = options_are_numeric(options)
        strong_calc = bool(re.search(
            r"(?:chia\s+đa\s+thức|phần\s+dư\s+crc|nhồi\s+bit.*[01]{5,}|parity.*[01]{5,}|chẵn\s+lẻ.*[01]{5,}|"
            r"(?:crc|đa\s+thức\s+phát).*[01]{4,}|e\s*=\s*m)", q_lower))
        is_calc = (not is_table_ref) and (not is_fig_ref) and (ans_fmt != "multi_select") and (
            strong_calc
            or (has_calc_verb and has_num_unit and opts_numeric and (n_params >= 2 or (n_params == 1 and explicit_calc)))
        )

        if is_calc:
            mode = "CALCULATION"
        elif len(distinct_opt_ents) >= 2 or len(all_ents) >= 3:
            mode = "MULTI_ENTITY_COMPARE"
        else:
            mode = "FACTOID_LOOKUP"

        return QuestionAnalysis(
            reasoning_mode=mode,
            answer_format=ans_fmt,
            is_negated=is_negated,
            stem_entities=stem_ents,
            option_entities=opt_ents,
            all_entities=all_ents,
        )

    # --------------------------------------------------------------------------
    # TẦNG 2: OPTION-AWARE MULTI-QUERY EXPANSION
    # --------------------------------------------------------------------------
    def expand_queries(
        self, question: str, options: dict[str, str], analysis: QuestionAnalysis
    ) -> list[tuple[str, float]]:
        """Trả về danh sách (query_text, weight) phục vụ Hybrid Search."""
        q_lower = question.lower()
        alias_map: dict[str, list[str]] = self.lookup.get("alias_to_expansion", {})

        # Mở rộng từ đồng nghĩa (VD: "cáp xoắn cặp" -> "đôi dây xoắn Twisted Pair")
        expansions: list[str] = []
        for alias, targets in alias_map.items():
            if len(alias) >= 3 and alias in q_lower:
                for t in targets[:3]:
                    if t.lower() not in q_lower and t not in expansions:
                        expansions.append(t)

        q_stem_exp = f"{question} {' '.join(expansions[:6])}".strip() if expansions else question
        queries: list[tuple[str, float]] = [(q_stem_exp, 1.0)]

        if options:
            opt_joined = " ; ".join(f"{k}: {v}" for k, v in options.items())
            queries.append((f"{q_stem_exp} {opt_joined}", 0.9))

        # Ở chế độ so sánh nhiều thực thể, tạo probe query riêng cho từng thực thể trong đáp án
        if analysis.reasoning_mode == "MULTI_ENTITY_COMPARE":
            # Lấy phần thân câu hỏi rút gọn làm từ khóa thuộc tính
            for ent in analysis.all_entities[:4]:
                queries.append((f"{ent} {q_stem_exp}", 0.55))

        return queries

    def per_option_reason(
        self, question: str, options: dict[str, str], analysis: QuestionAnalysis
    ) -> str | None:
        """Lý do bật tìm theo từng phương án, hoặc None (câu tra cứu thường giữ đường nhanh cũ)."""
        po = getattr(self, "per_option_cfg", None) or PER_OPTION_DEFAULTS
        if not po.get("enabled", True) or analysis.reasoning_mode == "CALCULATION":
            return None
        opts = [v.strip() for v in options.values() if v and v.strip().lower() not in TF_OPTION_VALUES]
        if len(opts) < 2:
            return None
        triggers = set(po.get("triggers", []))
        if "multi_select" in triggers and analysis.answer_format == "multi_select":
            return "multi_select"
        if "statement" in triggers and STATEMENT_Q_RE.search(question):
            return "statement"
        if "negated" in triggers and analysis.is_negated:
            return "negated"
        avg_words = sum(len(v.split()) for v in opts) / len(opts)
        if "long_options" in triggers and avg_words >= float(po.get("long_option_words", 8)):
            return "long_options"
        if "compare" in triggers and analysis.reasoning_mode == "MULTI_ENTITY_COMPARE":
            return "compare"
        return None

    # --------------------------------------------------------------------------
    # TẦNG 3: 3-CHANNEL HYBRID SEARCH + WEIGHTED RRF + FORMULA LOOKUP
    # --------------------------------------------------------------------------
    def match_formulas(self, question: str, options: dict[str, str]) -> list[dict[str, Any]]:
        """Tìm Top-2 công thức liên quan nhất trong formulas.json cho câu tính toán."""
        full_q = f"{question} " + " ".join(options.values())
        q_toks = set(technical_tokenize(full_q))
        full_lower = full_q.lower()

        scored: list[tuple[float, dict[str, Any]]] = []
        for f in self.formulas:
            score = 0.0
            for kw in f.get("keywords", []):
                if kw.lower() in full_lower:
                    score += 3.0
            name_toks = set(technical_tokenize(f["name"]))
            score += 0.5 * len(q_toks & name_toks)
            if score > 0:
                scored.append((score, f))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[:2]]

    def _dense_search(self, queries: list[str], top_k: int) -> list[list[int]]:
        q_vecs = self.embedder.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        _, idxs = self.faiss_index.search(q_vecs, top_k)
        return [row.tolist() for row in idxs]

    def _bm25_search(self, query: str, top_k: int) -> list[int]:
        q_toks = technical_tokenize(query)
        if not q_toks:
            return []
        scores = self.bm25.get_scores(q_toks)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [int(i) for i in top_idx if scores[i] > 0]

    def retrieve(
        self,
        question: str,
        options: dict[str, str] | None = None,
        answer_format_hint: str | None = None,
    ) -> RetrievalResult:
        t_start = time.perf_counter()
        options = options or {}
        r_cfg = self.cfg["retrieval"]

        # Stage 1: Analyze
        analysis = self.analyze_question(question, options, answer_format_hint)

        # Stage 2: Expand queries
        weighted_queries = self.expand_queries(question, options, analysis)
        query_texts = [q for q, _ in weighted_queries]

        # Stage 2b: mỗi phương án một truy vấn riêng (chỉ với câu nhiều phát biểu / chọn nhiều / phủ định / so sánh)
        po = getattr(self, "per_option_cfg", PER_OPTION_DEFAULTS)
        po_reason = self.per_option_reason(question, options, analysis)
        opt_items: list[tuple[str, str]] = (
            [
                (k, v.strip())
                for k, v in options.items()
                if v and v.strip() and v.strip().lower() not in TF_OPTION_VALUES
            ]
            if po_reason
            else []
        )
        po_k = int(po.get("search_top_k", 10))

        # Stage 3: Hybrid Search + Weighted RRF
        t_ret = time.perf_counter()
        rrf_k = int(r_cfg.get("rrf_k", 60))
        w_dense = float(r_cfg.get("rrf_weight_dense", 1.0))
        w_bm25 = float(r_cfg.get("rrf_weight_bm25", 1.0))
        dense_k = int(r_cfg.get("dense_top_k", 25))
        bm25_k = int(r_cfg.get("bm25_top_k", 25))

        rrf_scores: dict[int, float] = {}

        # Batch encode tất cả queries 1 lần cho nhanh
        opt_dense_queries = [f"{question}\n{v}" for _, v in opt_items]
        dense_all = self._dense_search(query_texts + opt_dense_queries, max(dense_k, po_k if opt_items else 0))
        dense_results = dense_all[: len(query_texts)]
        for q_idx, (q_text, q_weight) in enumerate(weighted_queries):
            limit = dense_k if q_idx < 2 else int(r_cfg.get("option_probe_top_k", 5))
            for rank, doc_idx in enumerate(dense_results[q_idx][:limit], 1):
                if doc_idx >= 0:
                    rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (w_dense * q_weight) / (rrf_k + rank)

            bm_limit = bm25_k if q_idx < 2 else int(r_cfg.get("option_probe_top_k", 5))
            for rank, doc_idx in enumerate(self._bm25_search(q_text, bm_limit), 1):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (w_bm25 * q_weight) / (rrf_k + rank)

        # Kênh 3: Structured Direct Injection (Protocol Cards & Formula Boost)
        entity_to_card: dict[str, str] = self.lookup.get("entity_to_card", {})
        cid_to_idx: dict[str, int] = self.lookup.get("chunk_id_to_idx", {})

        for ent in analysis.all_entities:
            card_cid = entity_to_card.get(ent.lower())
            if card_cid and card_cid in cid_to_idx:
                cidx = cid_to_idx[card_cid]
                boost = 0.025 if analysis.reasoning_mode == "MULTI_ENTITY_COMPARE" else 0.012
                rrf_scores[cidx] = rrf_scores.get(cidx, 0.0) + boost

        matched_formulas: list[dict[str, Any]] = []
        if analysis.reasoning_mode == "CALCULATION":
            matched_formulas = self.match_formulas(question, options)
            f_boost = float(r_cfg.get("formula_boost", 0.35)) / (rrf_k + 1)
            for doc_idx in list(rrf_scores.keys()):
                if self.children[doc_idx]["chunk_type"] == "formula":
                    rrf_scores[doc_idx] += f_boost

        n_candidates = int(r_cfg.get("rerank_candidates", 25))
        fl = getattr(self, "fast_lookup_cfg", FAST_LOOKUP_DEFAULTS)
        fast_lookup = bool(fl.get("enabled")) and not opt_items and analysis.reasoning_mode == "FACTOID_LOOKUP"
        if fast_lookup:
            n_candidates = min(n_candidates, int(fl.get("rerank_candidates", 15)))
        elif opt_items:
            # Đã có ứng viên riêng cho từng phương án -> phần toàn cục cần ít ứng viên hơn (reranker là bước chậm nhất)
            n_candidates = min(n_candidates, int(po.get("global_rerank_candidates", 15)))
        elif analysis.reasoning_mode == "CALCULATION":
            # Nhánh tính toán chỉ dùng công thức + 2-3 đoạn đầu
            n_candidates = min(n_candidates, int(r_cfg.get("calc_rerank_candidates", 12)))
        candidate_indices = [
            idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:n_candidates]
        ]

        # Ứng viên riêng của từng phương án: RRF(FAISS, BM25) trên truy vấn của phương án đó
        opt_pools: dict[str, list[int]] = {}
        opt_fused: dict[str, dict[int, float]] = {}
        stem_ent_str = " ".join(analysis.stem_entities)
        for j, (k, v) in enumerate(opt_items):
            fused: dict[int, float] = {}
            for rank, doc_idx in enumerate(dense_all[len(query_texts) + j][:po_k], 1):
                if doc_idx >= 0:
                    fused[doc_idx] = fused.get(doc_idx, 0.0) + w_dense / (rrf_k + rank)
            # BM25: nội dung phương án + thực thể ở thân câu (thân câu dài làm nhiễu từ khóa của phương án)
            bm_q = v if len(technical_tokenize(v)) >= 4 else f"{question} {v}"
            if stem_ent_str:
                bm_q = f"{bm_q} {stem_ent_str}"
            for rank, doc_idx in enumerate(self._bm25_search(bm_q, po_k), 1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + w_bm25 / (rrf_k + rank)
            opt_fused[k] = fused
            opt_pools[k] = [
                idx for idx, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)[: int(po.get("rerank_top_k", 5))]
            ]
        ret_ms = (time.perf_counter() - t_ret) * 1000.0

        # Stage 4: Cross-Encoder Reranking + Option-Coverage Guard
        t_rr = time.perf_counter()
        rerank_query = (
            f"{question}\n" + "\n".join(f"{k}) {v}" for k, v in options.items())
            if options
            else question
        )
        scored_candidates: list[tuple[float, int]] = []
        opt_scored: dict[str, list[tuple[float, int]]] = {}
        if self.reranker is not None and candidate_indices:
            pairs = [(rerank_query, self.children[i]["embed_text"]) for i in candidate_indices]
            # Reranker chấm riêng từng phương án: (câu hỏi + phương án đó, đoạn) — gộp chung 1 lượt predict
            opt_slices: list[tuple[str, int, int]] = []
            for k, v in opt_items:
                start = len(pairs)
                pairs.extend((f"{question}\n{k}) {v}", self.children[i]["embed_text"]) for i in opt_pools[k])
                opt_slices.append((k, start, len(pairs)))
            rr_scores = self.reranker.predict(
                pairs,
                batch_size=int(self.cfg["reranker"].get("batch_size", 16)),
                show_progress_bar=False,
            )
            n_glob = len(candidate_indices)
            scored_candidates = sorted(
                [(float(s), idx) for s, idx in zip(rr_scores[:n_glob], candidate_indices)],
                key=lambda x: x[0],
                reverse=True,
            )
            for k, a, b in opt_slices:
                opt_scored[k] = sorted(
                    [(float(s), idx) for s, idx in zip(rr_scores[a:b], opt_pools[k])],
                    key=lambda x: x[0],
                    reverse=True,
                )
        else:
            scored_candidates = [(rrf_scores[idx], idx) for idx in candidate_indices]
            for k, _ in opt_items:
                opt_scored[k] = [(opt_fused[k][idx], idx) for idx in opt_pools[k]]

        # Bằng chứng của từng phương án: luôn giữ đoạn tốt nhất, đoạn 2 nếu điểm đủ gần
        option_evidence: dict[str, list[tuple[float, int]]] = {}
        n_ev = int(po.get("evidence_per_option", 2))
        ratio = float(po.get("second_evidence_ratio", 0.5))
        for k, _ in opt_items:
            ranked = opt_scored.get(k, [])
            if not ranked:
                continue
            ev = [ranked[0]]
            for sc, idx in ranked[1:]:
                if len(ev) >= n_ev:
                    break
                if sc >= ratio * ranked[0][0]:
                    ev.append((sc, idx))
            option_evidence[k] = ev

        top_k_children = int(r_cfg.get("final_top_children", 6))
        picked_indices: list[tuple[float, int]] = scored_candidates[:top_k_children]
        picked_set = {idx for _, idx in picked_indices}

        # Option-Coverage Guard cho chế độ so sánh nhiều thực thể
        # (khi tìm theo từng phương án thì mỗi phương án đã có bằng chứng riêng — bỏ qua bước này)
        if analysis.reasoning_mode == "MULTI_ENTITY_COMPARE" and not option_evidence:
            covered_text = " ".join(self.children[idx]["embed_text"].lower() for _, idx in picked_indices)
            for ent in analysis.all_entities:
                if ent.lower() in covered_text:
                    continue
                # Tìm ứng viên điểm cao nhất nhắc tới thực thể này (ưu tiên trong scored_candidates, sau đó protocol_card)
                found_idx = None
                for sc, idx in scored_candidates:
                    if idx not in picked_set and ent.lower() in self.children[idx]["embed_text"].lower():
                        found_idx = (sc, idx)
                        break
                if found_idx is None:
                    card_cid = entity_to_card.get(ent.lower())
                    if card_cid and card_cid in cid_to_idx and cid_to_idx[card_cid] not in picked_set:
                        found_idx = (0.0, cid_to_idx[card_cid])
                if found_idx is not None and len(picked_indices) < top_k_children + 2:
                    picked_indices.append(found_idx)
                    picked_set.add(found_idx[1])
                    covered_text += " " + self.children[found_idx[1]]["embed_text"].lower()

        rr_ms = (time.perf_counter() - t_rr) * 1000.0

        # Stage 5: Parent Expansion & Anti-Lost-in-the-Middle Context Packing
        t_pack = time.perf_counter()
        max_ctx_tok = int(r_cfg.get("max_context_tokens", 3200))
        short_ctx = (
            fast_lookup
            and self.reranker is not None
            and bool(scored_candidates)
            and scored_candidates[0][0] >= float(fl.get("min_top_score", 0.9))
        )
        if short_ctx:
            max_ctx_tok = min(max_ctx_tok, int(fl.get("max_context_tokens", 1800)))
        large_tbl_thresh = int(r_cfg.get("large_table_parent_threshold", 900))

        top_children_out: list[dict[str, Any]] = []
        selected_contexts: list[dict[str, Any]] = []
        seen_context_keys: set[str] = set()
        used_tokens = 0

        # Dành sẵn 450 token ở đuôi cho Protocol Card bổ sung khi ở chế độ so sánh nhiều thực thể
        reserve_for_cards = 450 if analysis.reasoning_mode == "MULTI_ENTITY_COMPARE" else 0
        main_budget = max_ctx_tok - reserve_for_cards

        if option_evidence:
            selected_contexts, top_children_out, used_tokens = self._pack_per_option(
                picked_indices, option_evidence, main_budget
            )
            # Thẻ giao thức (protocol card) là parent 1 child: đã có child của nó thì không thêm lại
            seen_context_keys = {c["context_id"] for c in selected_contexts} | {
                c["parent_id"] for c in selected_contexts
            }

        for score, idx in ([] if option_evidence else picked_indices):
            ch = self.children[idx]
            top_children_out.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "parent_id": ch["parent_id"],
                    "chunk_type": ch["chunk_type"],
                    "section_path": ch["section_path"],
                    "book_pages": ch["book_pages"],
                    "score": round(score, 4),
                }
            )

            parent = self.parents_map[ch["parent_id"]]
            # Ngoại lệ cho 3 bảng lớn: nếu parent quá dài (>900 tok) và child là 1 phần bảng -> lấy đúng sub-table child
            use_child_only = (
                ch["chunk_type"] == "table" and parent["token_count_llm"] > large_tbl_thresh
            )
            ctx_key = ch["chunk_id"] if use_child_only else parent["parent_id"]
            if ctx_key in seen_context_keys:
                continue

            ctx_text = ch["llm_text"] if use_child_only else parent["llm_text"]
            ctx_tok = est_tokens(ctx_text)

            # Nếu vượt ngân sách token nhưng vẫn chưa đủ 1 context -> cắt nhẹ hoặc fallback sang child llm_text
            if used_tokens + ctx_tok > main_budget:
                ch_tok = est_tokens(ch["llm_text"])
                if used_tokens + ch_tok <= main_budget and not use_child_only:
                    ctx_text = ch["llm_text"]
                    ctx_tok = ch_tok
                    ctx_key = ch["chunk_id"]
                elif selected_contexts:
                    continue

            seen_context_keys.add(ctx_key)
            used_tokens += ctx_tok
            selected_contexts.append(
                {
                    "context_id": ctx_key,
                    "parent_id": parent["parent_id"],
                    "section_path": parent["section_path"],
                    "book_pages": ch["book_pages"] if use_child_only else parent["book_pages"],
                    "score": round(score, 4),
                    "tokens_est": ctx_tok,
                    "llm_text": ctx_text,
                }
            )

        # Bổ sung Protocol Card gọn (~150 tok) ở ĐUÔI cho những thực thể chưa có mục/thẻ riêng
        # (Tuyệt đối không chèn đè lên top #1/#2 của Cross-Encoder!)
        if analysis.reasoning_mode == "MULTI_ENTITY_COMPARE" and analysis.all_entities:
            covered_paths = " ".join(c["section_path"].lower() + " " + c["context_id"].lower() for c in selected_contexts)
            for ent in analysis.all_entities:
                ent_low = ent.lower()
                if ent_low in covered_paths:
                    continue
                card_cid = entity_to_card.get(ent_low)
                if not card_cid or card_cid not in cid_to_idx:
                    continue
                p_card = self.parents_map[self.children[cid_to_idx[card_cid]]["parent_id"]]
                if p_card["parent_id"] in seen_context_keys:
                    continue
                card_text = p_card["llm_text"]
                card_tok = est_tokens(card_text)
                if used_tokens + card_tok > max_ctx_tok:
                    continue
                seen_context_keys.add(p_card["parent_id"])
                used_tokens += card_tok
                covered_paths += " " + p_card["section_path"].lower()
                selected_contexts.append(
                    {
                        "context_id": p_card["parent_id"],
                        "parent_id": p_card["parent_id"],
                        "section_path": p_card["section_path"],
                        "book_pages": p_card["book_pages"],
                        "score": 0.5,
                        "tokens_est": card_tok,
                        "llm_text": card_text,
                    }
                )

        # Anti-Lost-in-the-Middle (U-shape): đặt #1 ở ĐẦU, #2 ở CUỐI, phần còn lại ở giữa
        # (tìm theo từng phương án: giữ thứ tự top-1 -> bằng chứng A, B, C, D -> phần còn lại)
        if option_evidence:
            ordered = selected_contexts
        elif len(selected_contexts) >= 3:
            ordered = [selected_contexts[0]] + selected_contexts[2:] + [selected_contexts[1]]
        else:
            ordered = selected_contexts

        def _block_header(i: int, c: dict[str, Any]) -> str:
            opt_note = f", Liên quan phương án: {', '.join(c['options'])}" if c.get("options") else ""
            return f"=== TÀI LIỆU THAM KHẢO {i} (ID: {c['context_id']}, Điểm liên quan: {c['score']}{opt_note}) ==="

        context_blocks = [f"{_block_header(i, c)}\n{c['llm_text']}" for i, c in enumerate(ordered, 1)]
        packed_context = "\n\n".join(context_blocks)
        pack_ms = (time.perf_counter() - t_pack) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RetrievalResult(
            analysis=analysis,
            queries_used=query_texts,
            top_children=top_children_out,
            selected_contexts=ordered,
            matched_formulas=matched_formulas,
            packed_context=packed_context,
            context_tokens_est=est_tokens(packed_context),
            timings_ms={
                "hybrid_search_ms": round(ret_ms, 1),
                "rerank_ms": round(rr_ms, 1),
                "pack_ms": round(pack_ms, 1),
                "total_retrieval_ms": round(total_ms, 1),
                "top1_rerank_score": round(scored_candidates[0][0], 4) if scored_candidates else 0.0,
                "short_context": 1.0 if short_ctx else 0.0,
            },
            per_option=po_reason if option_evidence else None,
            option_evidence={
                k: [self.children[idx]["chunk_id"] for _, idx in ev] for k, ev in option_evidence.items()
            },
        )

    # --------------------------------------------------------------------------
    # ĐÓNG GÓI NGỮ CẢNH KHI TÌM THEO TỪNG PHƯƠNG ÁN (ngân sách linh hoạt: child thay vì parent)
    # --------------------------------------------------------------------------
    def _pack_per_option(
        self,
        picked: list[tuple[float, int]],
        option_evidence: dict[str, list[tuple[float, int]]],
        budget: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        """
        Thứ tự nạp (đến khi hết ngân sách):
          top-1 toàn cục (cả parent nếu ngắn) -> bằng chứng số 1 của mọi phương án -> top-2, top-3 toàn cục
          -> bằng chứng số 2 của mọi phương án -> phần còn lại của top toàn cục.
        Mọi thứ trừ top-1 đưa vào ở mức child (~250 token) để chứa được 6-8 chủ đề trong ngân sách.
        Thứ tự in ra: top-1, rồi bằng chứng theo thứ tự phương án A, B, C, D, rồi phần còn lại.
        """
        po = getattr(self, "per_option_cfg", PER_OPTION_DEFAULTS)
        items: list[tuple[float, int, str | None]] = []  # (điểm, chỉ số child, phương án | None)
        if picked:
            items.append((picked[0][0], picked[0][1], None))
        max_ev = max((len(v) for v in option_evidence.values()), default=0)
        for rnd in range(max_ev):
            for k, ev in option_evidence.items():
                if rnd < len(ev):
                    items.append((ev[rnd][0], ev[rnd][1], k))
            if rnd == 0:
                items.extend((sc, idx, None) for sc, idx in picked[1:3])
        items.extend((sc, idx, None) for sc, idx in picked[3:])

        contexts: list[dict[str, Any]] = []
        by_chunk: dict[str, dict[str, Any]] = {}
        parent_ctx: dict[str, dict[str, Any]] = {}  # parent đã nạp nguyên -> context
        top_children_out: list[dict[str, Any]] = []
        used = 0

        def _tag(ctx: dict[str, Any], opt: str | None, score: float) -> None:
            if opt and opt not in ctx["options"]:
                ctx["options"].append(opt)
            ctx["score"] = round(max(ctx["score"], score), 4)

        for n, (score, idx, opt) in enumerate(items):
            ch = self.children[idx]
            existing = parent_ctx.get(ch["parent_id"]) or by_chunk.get(ch["chunk_id"])
            if existing is not None:
                _tag(existing, opt, score)
                continue
            as_parent = False
            text, tok = ch["llm_text"], est_tokens(ch["llm_text"])
            if n == 0 and opt is None:
                parent = self.parents_map[ch["parent_id"]]
                p_tok = est_tokens(parent["llm_text"])
                if p_tok <= int(po.get("top1_parent_max_tokens", 700)):
                    as_parent, text, tok = True, parent["llm_text"], p_tok
            if used + tok > budget and contexts:
                continue
            used += tok
            src = self.parents_map[ch["parent_id"]] if as_parent else ch
            ctx = {
                "context_id": ch["parent_id"] if as_parent else ch["chunk_id"],
                "parent_id": ch["parent_id"],
                "section_path": src["section_path"],
                "book_pages": src["book_pages"],
                "score": round(score, 4),
                "tokens_est": tok,
                "llm_text": text,
                "options": [opt] if opt else [],
                "is_parent": as_parent,
                "_order": n,
            }
            contexts.append(ctx)
            if as_parent:
                parent_ctx[ch["parent_id"]] = ctx
            else:
                by_chunk[ch["chunk_id"]] = ctx
            top_children_out.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "parent_id": ch["parent_id"],
                    "chunk_type": ch["chunk_type"],
                    "section_path": ch["section_path"],
                    "book_pages": ch["book_pages"],
                    "score": round(score, 4),
                    "for_option": opt,
                }
            )

        # Thứ tự in: top-1 -> nhóm theo phương án (A, B, C, D) -> phần còn lại
        opt_rank = {k: i for i, k in enumerate(option_evidence)}
        first = contexts[:1]
        rest = sorted(
            contexts[1:],
            key=lambda c: (min((opt_rank[o] for o in c["options"]), default=len(opt_rank)), c["_order"]),
        )
        ordered = first + rest
        for c in ordered:
            c.pop("_order", None)
        return ordered, top_children_out, used

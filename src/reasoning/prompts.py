"""
Nạp prompt từ configs/prompts.yaml + công cụ debug prompt.

- PromptBook: đọc file YAML, kiểm tra đủ mục + đúng tên biến ngay lúc khởi động
  (sai -> báo lỗi rõ ràng thay vì âm thầm gửi prompt hỏng cho model), điền biến ${...}.
  Tuỳ chọn hot_reload: sửa file YAML là câu hỏi kế tiếp dùng prompt mới (không phải nạp lại model).
- PromptTracer: khi bật (RAG_DEBUG_PROMPTS=1), ghi TỪNG lượt gọi LLM của mỗi câu hỏi
  (system + user + phần model tự viết + kết quả) thành file Markdown trong logs/prompts/<câu hỏi>/.

Biến môi trường (ưu tiên hơn file cấu hình rag*.yaml, mục `prompts:`):
  RAG_PROMPTS_PATH        đường dẫn file prompt (mặc định configs/prompts.yaml)
  RAG_PROMPTS_HOT_RELOAD  1 = tự nạp lại khi file prompt thay đổi
  RAG_DEBUG_PROMPTS       1 = ghi prompt của mọi câu hỏi ra thư mục debug
  RAG_DEBUG_PROMPTS_DIR   thư mục ghi (mặc định logs/prompts)
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from string import Template
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS_PATH = "configs/prompts.yaml"

_USER_COMMON = {"context", "binary_hint", "images_note", "question", "options", "format_instruction"}

# Mục bắt buộc trong prompts.yaml -> tập biến ${...} được phép dùng
PROMPT_SCHEMA: dict[str, set[str]] = {
    "system.logprob": set(),
    "system.path_a": set(),
    "system.path_b_code": set(),
    "system.path_b_verdict": set(),
    "user.logprob": _USER_COMMON,
    "user.analytical": _USER_COMMON | {"option_analysis_example"},
    "user.calc_code": {"formulas", "context", "images_note", "question", "options"},
    "user.calc_repair": {"error", "code"},
    "user.calc_logprob": {"context", "images_note", "question", "options", "formula_used", "code",
                          "python_result", "format_instruction"},
    "user.calc_verdict": {"question", "options", "formula_used", "parameters", "code", "python_result",
                          "format_instruction", "option_analysis_example"},
    "format_json.negation_warning": set(),
    "format_json.multi_select": set(),
    "format_json.true_false": set(),
    "format_json.single_choice": {"keys"},
    "format_json.option_example_analytical": {"key"},
    "format_json.option_example_analytical_no_options": set(),
    "format_json.option_example_verdict": {"key"},
    "format_json.option_example_verdict_no_options": set(),
    "format_logprob.negation_warning": set(),
    "format_logprob.multi_select": {"true_label", "false_label", "option_lines"},
    "format_logprob.multi_select_line": {"key", "true_label", "false_label"},
    "format_logprob.true_false": {"true_label", "false_label"},
    "format_logprob.single_choice": {"keys"},
    "scoring.answer_prefix": set(),
    "scoring.analysis_title": set(),
    "analysis.steer_options_think": {"first_key"},
    "analysis.steer_options_deep": {"first_key"},
    "analysis.steer_true_false": set(),
    "analysis.steer_other": set(),
    "analysis.reasoning_tokens_request": set(),
    "blocks.images_note": {"count", "image_slot"},
    "blocks.options_empty": set(),
    "blocks.formulas_empty": set(),
    "blocks.formula_item": {"formula_id", "name", "pages", "latex", "variables", "conventions", "example",
                            "python_template"},
    "blocks.sandbox_ok": {"result", "stdout"},
    "blocks.sandbox_fail": {"error"},
    "blocks.binary_header": set(),
    "blocks.binary_stuff_line": {"key", "src", "max_ones", "algo", "expected", "dst", "status"},
    "blocks.binary_algo_hdlc": set(),
    "blocks.binary_algo_can": set(),
    "blocks.binary_status_match": set(),
    "blocks.binary_status_mismatch": {"expected"},
    "blocks.binary_parity_line": {"key", "src", "ones", "even", "odd", "dst"},
}

# Mục phải chứa biến này (thiếu thì model mất dữ kiện quan trọng)
REQUIRED_VARS: dict[str, set[str]] = {
    "user.logprob": {"context", "question", "options", "format_instruction"},
    "user.analytical": {"context", "question", "options", "format_instruction"},
    "user.calc_code": {"question"},
    "user.calc_repair": {"error", "code"},
    "user.calc_logprob": {"question", "options", "python_result", "format_instruction"},
    "user.calc_verdict": {"question", "options", "python_result", "format_instruction"},
    "blocks.images_note": {"image_slot"},
}

_VAR_RE = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<named>[A-Za-z_][A-Za-z0-9_]*)|(?P<esc>\$))")


def _template_vars(text: str) -> set[str]:
    return {m.group("braced") or m.group("named") for m in _VAR_RE.finditer(text) if not m.group("esc")}


def _env_flag(name: str) -> bool | None:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return None
    return v.strip().lower() in ("1", "true", "yes", "on")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


class PromptError(ValueError):
    pass


class PromptBook:
    """Kho prompt đọc từ YAML; truy cập bằng khoá dạng 'user.logprob'."""

    def __init__(self, path: str | Path = DEFAULT_PROMPTS_PATH, *, hot_reload: bool = False) -> None:
        self.path = _resolve(path)
        self.hot_reload = hot_reload
        self._lock = threading.Lock()
        self._mtime = 0.0
        self._texts: dict[str, str] = {}
        self._templates: dict[str, Template] = {}
        self._load(strict=True)

    # ------------------------------------------------------------------ nạp & kiểm tra
    @staticmethod
    def parse(path: Path) -> dict[str, str]:
        """Đọc + kiểm tra file prompt; trả {khoá: nội dung}. Lỗi -> PromptError liệt kê đủ mọi vấn đề."""
        if not path.exists():
            raise PromptError(f"Không tìm thấy file prompt: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise PromptError(f"File prompt {path} sai cú pháp YAML: {exc}") from exc

        problems: list[str] = []
        texts: dict[str, str] = {}
        for key, allowed in PROMPT_SCHEMA.items():
            node: Any = data
            for part in key.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                problems.append(f"- thiếu mục `{key}`")
                continue
            if not isinstance(node, str):
                problems.append(f"- mục `{key}` phải là chuỗi văn bản")
                continue
            used = _template_vars(node)
            unknown = used - allowed
            if unknown:
                ok = ", ".join(sorted(allowed)) or "(không có biến nào)"
                problems.append(f"- mục `{key}` dùng biến không hợp lệ {sorted(unknown)}; được phép: {ok}")
            missing = REQUIRED_VARS.get(key, set()) - used
            if missing:
                problems.append(f"- mục `{key}` thiếu biến bắt buộc {sorted(missing)}")
            texts[key] = node
        if problems:
            raise PromptError(f"File prompt {path} có lỗi:\n" + "\n".join(problems))
        return texts

    def _load(self, *, strict: bool) -> None:
        try:
            texts = self.parse(self.path)
            mtime = self.path.stat().st_mtime
        except Exception as exc:
            if strict:
                raise
            print(f"[Prompts] KHÔNG nạp lại được ({exc}); vẫn dùng prompt cũ.", flush=True)
            # tránh in lỗi lặp lại cho tới khi file đổi tiếp
            try:
                self._mtime = self.path.stat().st_mtime
            except OSError:
                pass
            return
        self._texts = texts
        self._templates = {k: Template(v) for k, v in texts.items()}
        self._mtime = mtime
        if not strict:
            print(f"[Prompts] Đã nạp lại prompt từ {self.path}", flush=True)

    def maybe_reload(self) -> None:
        if not self.hot_reload:
            return
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime != self._mtime:
            with self._lock:
                if mtime != self._mtime:
                    self._load(strict=False)

    # ------------------------------------------------------------------ dùng
    def text(self, prompt_key: str) -> str:
        """Nội dung thô của 1 mục (không điền biến; '$$' -> '$')."""
        return self.render(prompt_key)

    def render(self, prompt_key: str, /, **values: Any) -> str:
        tpl = self._templates.get(prompt_key)
        if tpl is None:
            raise KeyError(f"Không có prompt `{prompt_key}` trong {self.path}")
        return tpl.safe_substitute({k: "" if v is None else str(v) for k, v in values.items()})

    def keys(self) -> list[str]:
        return list(self._texts)


# ==============================================================================
# PROMPT MẶC ĐỊNH (dùng chung toàn tiến trình)
# ==============================================================================
_DEFAULT: PromptBook | None = None
_DEFAULT_LOCK = threading.Lock()


def load_prompts(cfg: dict[str, Any] | None = None) -> PromptBook:
    """Tạo PromptBook theo mục `prompts:` của file cấu hình rag*.yaml (biến môi trường ưu tiên hơn)."""
    pcfg = (cfg or {}).get("prompts") or {}
    path = os.environ.get("RAG_PROMPTS_PATH") or pcfg.get("path") or DEFAULT_PROMPTS_PATH
    hot = _env_flag("RAG_PROMPTS_HOT_RELOAD")
    if hot is None:
        hot = bool(pcfg.get("hot_reload", False))
    book = PromptBook(path, hot_reload=hot)
    print(f"[Prompts] Nạp {len(book.keys())} mục prompt từ {book.path}"
          f"{' (hot reload BẬT)' if hot else ''}", flush=True)
    return book


def get_default_prompts() -> PromptBook:
    global _DEFAULT
    if _DEFAULT is None:
        with _DEFAULT_LOCK:
            if _DEFAULT is None:
                _DEFAULT = PromptBook(os.environ.get("RAG_PROMPTS_PATH") or DEFAULT_PROMPTS_PATH)
    return _DEFAULT


# ==============================================================================
# GHI PROMPT ĐỂ DEBUG
# ==============================================================================
def _slug(text: str, n: int = 40) -> str:
    s = re.sub(r"[^\w]+", "_", text.lower(), flags=re.UNICODE).strip("_")
    return s[:n] or "cau_hoi"


class PromptTracer:
    """Ghi mỗi lượt gọi LLM của một câu hỏi ra logs/prompts/<thời_gian>_<câu_hỏi>/NN_<bước>.md."""

    def __init__(self, enabled: bool = False, out_dir: str | Path = "logs/prompts") -> None:
        self.enabled = enabled
        self.out_dir = _resolve(out_dir)
        self._local = threading.local()
        self._seq_lock = threading.Lock()
        self._seq = 0

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None) -> "PromptTracer":
        pcfg = (cfg or {}).get("prompts") or {}
        enabled = _env_flag("RAG_DEBUG_PROMPTS")
        if enabled is None:
            enabled = bool(pcfg.get("debug_dump", False))
        out_dir = os.environ.get("RAG_DEBUG_PROMPTS_DIR") or pcfg.get("debug_dir") or "logs/prompts"
        tracer = cls(enabled, out_dir)
        if enabled:
            print(f"[Prompts] DEBUG: ghi prompt mọi câu hỏi vào {tracer.out_dir}", flush=True)
        return tracer

    # -------------------------------------------------------------- vòng đời 1 câu hỏi
    def start(self, question: str, options: dict[str, str] | None, meta: dict[str, Any]) -> str | None:
        self._local.dir = None
        self._local.step = 0
        if not self.enabled:
            return None
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        d = self.out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{seq:04d}_{_slug(question)}"
        try:
            d.mkdir(parents=True, exist_ok=True)
            opts = "\n".join(f"- {k.upper()}. {v}" for k, v in (options or {}).items()) or "(không có)"
            meta_txt = "\n".join(f"- {k}: {v}" for k, v in meta.items())
            (d / "00_cau_hoi.md").write_text(
                f"# Câu hỏi\n\n{question}\n\n## Phương án\n{opts}\n\n## Thông tin\n{meta_txt}\n", encoding="utf-8"
            )
        except OSError as exc:
            print(f"[Prompts] Không ghi được thư mục debug {d}: {exc}", flush=True)
            return None
        self._local.dir = d
        return str(d)

    def record(
        self,
        stage: str,
        messages: list[dict[str, Any]],
        *,
        assistant_prefix: str | None = None,
        params: dict[str, Any] | None = None,
        output: str | None = None,
        thinking: str | None = None,
        scores: Any = None,
        images: int = 0,
        error: str | None = None,
    ) -> None:
        d = getattr(self._local, "dir", None)
        if not self.enabled or d is None:
            return
        self._local.step = getattr(self._local, "step", 0) + 1
        parts = [f"# Bước {self._local.step:02d}: {stage}\n"]
        if params:
            parts.append("## Tham số\n" + "\n".join(f"- {k}: {v}" for k, v in params.items() if v is not None))
        if images:
            parts.append(f"## Ảnh gửi kèm\n- {images} ảnh (chèn tại vị trí <<IMAGE_SLOT>>)")
        for m in messages:
            content = m.get("content")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, default=str)
            parts.append(f"## [{m.get('role', '?')}]\n\n{content}")
        if assistant_prefix:
            parts.append(f"## [assistant — phần viết sẵn cho model]\n\n{assistant_prefix}")
        if thinking:
            parts.append(f"## Model suy nghĩ (<think>)\n\n{thinking}")
        if output is not None:
            parts.append(f"## Model trả lời\n\n{output}")
        if scores is not None:
            parts.append("## Xác suất chấm\n\n```json\n" + json.dumps(scores, ensure_ascii=False, indent=1,
                                                                   default=str) + "\n```")
        if error:
            parts.append(f"## LỖI\n\n{error}")
        try:
            (d / f"{self._local.step:02d}_{_slug(stage, 30)}.md").write_text("\n\n".join(parts) + "\n",
                                                                              encoding="utf-8")
        except OSError:
            pass

    def finish(self, result: dict[str, Any]) -> None:
        d = getattr(self._local, "dir", None)
        if not self.enabled or d is None:
            return
        try:
            (d / "99_ket_qua.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")
        except OSError:
            pass
        self._local.dir = None

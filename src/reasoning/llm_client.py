"""
Pluggable LLM Client thống nhất cho cả máy local (8GB VRAM) và Kaggle GPU / Docker thi đấu.

Hỗ trợ 3 backend qua 1 dòng cấu hình `llm.backend` trong YAML:
1. "ollama"            : Dùng cho máy local 8GB VRAM (vd: qwen2.5:3b ~1.9GB, tốn ~2.6GB VRAM).
2. "hf_local"          : Dùng trên Kaggle GPU / Docker offline với HuggingFace Transformers,
                         hỗ trợ sẵn `Qwen/Qwen3.5-4B` (kiến trúc `Qwen3_5ForConditionalGeneration`
                         hoặc `AutoModelForCausalLM`) với chế độ `enable_thinking: false`.
3. "openai_compatible" : Dùng với vLLM / SGLang server local trong container thi đấu.

Nguyên tắc an toàn:
- 100% offline-capable (không gọi cloud API khi thi đấu).
- Tự động loại bỏ thẻ `<think>...</think>` nếu model lỡ phát sinh.
- Tự động fallback nếu tokenizer chưa hỗ trợ tham số `enable_thinking`.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
# Đánh dấu vị trí chèn ảnh trong prompt user (không có dấu này thì ảnh đặt ở đầu tin nhắn)
IMAGE_SLOT = "<<IMAGE_SLOT>>"


def strip_thinking_tags(text: str) -> str:
    """Xóa block <think>...</think> nếu model sinh ra trước câu trả lời."""
    cleaned = THINK_BLOCK_RE.sub("", text)
    # Trường hợp model mở <think> nhưng bị cắt token trước khi đóng </think>
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


@dataclass
class LLMResponse:
    text: str
    latency_ms: float
    backend: str
    model_name: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking: str = ""  # nội dung <think>...</think> khi gọi với enable_thinking=True


def split_thinking(raw: str) -> tuple[str, str]:
    """
    Tách (phần suy nghĩ, phần trả lời) từ output thô của model thinking.
    - Có "</think>": phần trước là suy nghĩ, phần sau là trả lời.
    - Không có "</think>" (bị cắt do hết ngân sách token): toàn bộ là suy nghĩ dang dở.
    """
    if "</think>" in raw:
        think, answer = raw.split("</think>", 1)
        return think.replace("<think>", "").strip(), answer.strip()
    return raw.replace("<think>", "").strip(), ""


class LLMClient:
    """Giao diện gọi LLM thống nhất cho toàn bộ RAG pipeline."""

    def __init__(self, llm_cfg: dict[str, Any]) -> None:
        self.cfg = llm_cfg
        self.backend = str(llm_cfg.get("backend", "ollama")).lower()
        self.model_name = str(llm_cfg["model_name"])
        self.temperature = float(llm_cfg.get("temperature", 0.0))
        self.max_new_tokens = int(llm_cfg.get("max_new_tokens", 512))
        self.enable_thinking = bool(llm_cfg.get("enable_thinking", False))
        self.timeout_seconds = float(llm_cfg.get("timeout_seconds", 60.0))
        self.num_ctx = int(llm_cfg.get("num_ctx", 6144))

        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._hf_processor: Any = None  # bộ xử lý ảnh + text cho model đa phương thức (Qwen3.5)
        # Giới hạn số điểm ảnh mỗi ảnh đưa vào model (Qwen3.5: ~32x32 px = 1 token ảnh)
        self.vision_max_pixels = int(llm_cfg.get("vision_max_pixels", 1024 * 768))
        self.active_precision: str = self.backend
        # Chấm nhiều bước (chọn nhiều: A: B: C: D:) dùng lại KV-cache: đọc prompt 1 lần thay vì N lần.
        # Tắt bằng llm.score_kv_cache: false hoặc RAG_SCORE_KV_CACHE=0 (khi đó chạy lại cả prompt mỗi bước như cũ).
        env_kv = os.getenv("RAG_SCORE_KV_CACHE", "").strip().lower()
        self.score_kv_cache = (env_kv in ("1", "true", "yes", "on")) if env_kv else bool(llm_cfg.get("score_kv_cache", True))
        self.last_prompt_tokens: int | None = None
        self.last_score_method: str = ""

        if self.backend == "hf_local":
            self._init_hf_local()

    def get_runtime_info(self) -> dict[str, Any]:
        """Trả về thông tin phần cứng & cấu hình LLM thực tế để hiển thị trên /health và Web UI."""
        gpu_name = "CPU"
        vram_total_gb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        except Exception:
            pass
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "enable_thinking": self.enable_thinking,
            "active_precision": self.active_precision,
            "supports_vision": self.supports_vision,
            "gpu_name": gpu_name,
            "gpu_vram_total_gb": vram_total_gb,
        }

    def _init_hf_local(self) -> None:
        """
        Khởi tạo model HuggingFace trực tiếp trên GPU (dành cho Kaggle Qwen3.5-4B no-thinking).
        Tự xử lý cả AutoModelForCausalLM truyền thống lẫn Qwen3.5 (Qwen3_5ForConditionalGeneration).
        """
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        dtype_str = str(self.cfg.get("dtype") or self.cfg.get("torch_dtype") or "bfloat16").lower()
        # Chỉ dùng bfloat16 khi GPU có Tensor Core BF16 phần cứng (Ampere CC >= 8.0: L4/3090/4090/A100);
        # GPU Turing/Pascal (Tesla T4 CC 7.5, P100 CC 6.0) dùng native float16 nhanh hơn 3-5 lần!
        has_native_bf16 = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability(0)[0] >= 8
            and torch.cuda.is_bf16_supported()
        )
        if dtype_str == "bfloat16" and has_native_bf16:
            torch_dtype = torch.bfloat16
        elif dtype_str in ("float16", "fp16", "bfloat16") and torch.cuda.is_available():
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        local_only = bool(self.cfg.get("local_files_only", False)) or (
            os.getenv("HF_HUB_OFFLINE", "0").strip().lower() in ("1", "true", "yes")
        )
        device_map = self.cfg.get("device_map", "auto")
        attn_impl = self.cfg.get("attn_implementation", None)

        # Auto-Adaptive VRAM cho server BTC chưa biết trước dung lượng GPU:
        # >= 14GB VRAM (T4/P100/L4/3090/4090/A100) -> chạy full BF16/FP16 (~8.5GB)
        # <  14GB VRAM (8GB–12GB)                  -> tự động chuyển 4-bit NF4 (~3.0GB) chống OOM
        raw_4bit = self.cfg.get("load_in_4bit", False)
        if isinstance(raw_4bit, str) and raw_4bit.strip().lower() == "auto":
            vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )
            load_in_4bit = torch.cuda.is_available() and vram_gb < 14.0
        else:
            load_in_4bit = bool(raw_4bit)

        self._hf_tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=local_only,
            trust_remote_code=True,
        )

        load_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "local_files_only": local_only,
            "trust_remote_code": True,
        }
        if attn_impl:
            load_kwargs["attn_implementation"] = attn_impl

        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch_dtype,
                )
                self.active_precision = f"4bit-nf4 (compute={str(torch_dtype).replace('torch.', '')})"
            except Exception:
                load_kwargs["torch_dtype"] = torch_dtype
                self.active_precision = f"{str(torch_dtype).replace('torch.', '')} (4bit fallback)"
        else:
            load_kwargs["torch_dtype"] = torch_dtype
            self.active_precision = str(torch_dtype).replace("torch.", "")

        hf_config = AutoConfig.from_pretrained(
            self.model_name,
            local_files_only=local_only,
            trust_remote_code=True,
        )
        arch_list = getattr(hf_config, "architectures", None) or []
        is_multimodal_cond_gen = any(
            "ForConditionalGeneration" in a or "Qwen3_5" in a for a in arch_list
        )

        if is_multimodal_cond_gen:
            try:
                from transformers import AutoModelForImageTextToText

                self._hf_model = AutoModelForImageTextToText.from_pretrained(
                    self.model_name, **load_kwargs
                )
                self._load_processor(local_only)
            except Exception:
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **load_kwargs
                )
        else:
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **load_kwargs
            )
        self._hf_model.eval()

    def _load_processor(self, local_only: bool) -> None:
        """Nạp AutoProcessor (tokenizer + xử lý ảnh). Lỗi thì chạy chỉ-text như cũ."""
        if not bool(self.cfg.get("enable_vision", True)):
            return
        try:
            from transformers import AutoProcessor

            self._hf_processor = AutoProcessor.from_pretrained(
                self.model_name, local_files_only=local_only, trust_remote_code=True
            )
            if getattr(self._hf_processor, "image_processor", None) is None:
                self._hf_processor = None
        except Exception as exc:  # noqa: BLE001
            print(f"[LLMClient] Không nạp được processor ảnh ({type(exc).__name__}: {exc}) -> chỉ dùng text")
            self._hf_processor = None

    @property
    def supports_vision(self) -> bool:
        return self.backend == "hf_local" and self._hf_model is not None and self._hf_processor is not None

    def _prepare_images(self, images: list[bytes]) -> list[Any]:
        """bytes ảnh -> PIL RGB, thu nhỏ để không vượt vision_max_pixels."""
        import io

        from PIL import Image

        out = []
        for raw in images:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = img.size
            if w * h > self.vision_max_pixels:
                scale = (self.vision_max_pixels / float(w * h)) ** 0.5
                img = img.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.LANCZOS)
            out.append(img)
        return out

    @staticmethod
    def _attach_images_to_messages(messages: list[dict[str, Any]], n_images: int) -> list[dict[str, Any]]:
        """Chuyển tin nhắn user cuối cùng sang dạng [ảnh..., text] theo chuẩn chat template đa phương thức."""
        msgs = [dict(m) for m in messages]
        for m in reversed(msgs):
            if m.get("role") == "user":
                text = m.get("content", "")
                imgs = [{"type": "image"} for _ in range(n_images)]
                if IMAGE_SLOT in text:
                    # Đặt ảnh đúng vị trí đánh dấu (ngay trước câu hỏi, sau tài liệu tham khảo)
                    before, after = text.split(IMAGE_SLOT, 1)
                    m["content"] = (
                        ([{"type": "text", "text": before}] if before.strip() else [])
                        + imgs
                        + ([{"type": "text", "text": after}] if after.strip() else [])
                    )
                else:
                    m["content"] = imgs + [{"type": "text", "text": text}]
                break
        # Các tin nhắn còn lại cũng chuyển sang dạng list cho đồng nhất
        for m in msgs:
            if isinstance(m.get("content"), str):
                m["content"] = [{"type": "text", "text": m["content"]}]
        return msgs

    def _build_hf_inputs(
        self,
        messages: list[dict[str, Any]],
        *,
        assistant_prefix: str = "",
        images: list[bytes] | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Dựng tensor đầu vào (text, hoặc text + ảnh nếu model hỗ trợ) đã chuyển lên đúng device."""
        model = self._hf_model
        device = next(model.parameters()).device
        if images and self.supports_vision:
            pil_images = self._prepare_images(images)
            msgs = self._attach_images_to_messages(messages, len(pil_images))
            prompt = self._apply_chat_template(msgs, enable_thinking=enable_thinking, renderer=self._hf_processor)
            enc = self._hf_processor(text=[prompt + assistant_prefix], images=pil_images, return_tensors="pt")
        else:
            clean = [
                {**m, "content": m["content"].replace(IMAGE_SLOT, "")} if isinstance(m.get("content"), str) else m
                for m in messages
            ]
            prompt = self._apply_chat_template(clean, enable_thinking=enable_thinking)
            enc = self._hf_tokenizer([prompt + assistant_prefix], return_tensors="pt")
        model_dtype = getattr(model, "dtype", None)
        out: dict[str, Any] = {}
        for k, v in dict(enc).items():
            if not hasattr(v, "to"):
                continue
            v = v.to(device)
            if model_dtype is not None and v.is_floating_point():
                v = v.to(model_dtype)
            out[k] = v
        return out

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        timeout_seconds: float | None = None,
        images: list[bytes] | None = None,
        enable_thinking: bool | None = None,
        assistant_prefix: str = "",
        stop_regex: str | None = None,
    ) -> LLMResponse:
        """
        stop_regex: (hf_local) dừng sinh ngay khi (assistant_prefix + phần đã sinh) khớp regex này,
            và cắt câu trả lời tại cuối chỗ khớp. Dùng để dừng phân tích khi đã xét xong phương án cuối.
        assistant_prefix: đoạn mở đầu viết sẵn cho câu trả lời (hf_local) — model viết tiếp từ đó.
            Dùng để "lái" phần suy nghĩ đi thẳng vào xét từng phương án (bỏ phần mở đầu dài dòng).
        images: ảnh kèm câu hỏi (chỉ hf_local + model đa phương thức; backend khác bỏ qua).
        enable_thinking: ghi đè cấu hình cho riêng lần gọi này (None = theo cấu hình).
        """
        temp = self.temperature if temperature is None else float(temperature)
        max_tok = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        timeout = self.timeout_seconds if timeout_seconds is None else float(timeout_seconds)

        if self.backend == "ollama":
            return self._generate_ollama(messages, json_mode=json_mode, temperature=temp, max_new_tokens=max_tok, timeout=timeout)
        if self.backend == "hf_local":
            return self._generate_hf_local(
                messages,
                temperature=temp,
                max_new_tokens=max_tok,
                timeout=timeout,
                images=images,
                enable_thinking=enable_thinking,
                assistant_prefix=assistant_prefix,
                stop_regex=stop_regex,
            )
        if self.backend == "openai_compatible":
            return self._generate_openai_compatible(messages, json_mode=json_mode, temperature=temp, max_new_tokens=max_tok, timeout=timeout)
        raise ValueError(f"Backend LLM không được hỗ trợ: {self.backend}")

    def _generate_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_new_tokens: int,
        timeout: float,
    ) -> LLMResponse:
        base_url = str(
            os.getenv("OLLAMA_BASE_URL") or self.cfg.get("base_url", "http://localhost:11434")
        ).rstrip("/")
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_new_tokens,
                "num_ctx": self.num_ctx,
                "seed": 42,
            },
        }
        # Ollama hỗ trợ `think: false` cho các model Qwen3 / DeepSeek-R1
        if not self.enable_thinking and ("qwen3" in self.model_name.lower() or "deepseek-r1" in self.model_name.lower()):
            payload["think"] = False
        if json_mode:
            payload["format"] = "json"

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = str(data.get("message", {}).get("content", ""))
        return LLMResponse(
            text=strip_thinking_tags(raw_text),
            latency_ms=round(latency_ms, 1),
            backend="ollama",
            model_name=self.model_name,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    def _generate_hf_local(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_new_tokens: int,
        timeout: float | None = None,
        images: list[bytes] | None = None,
        enable_thinking: bool | None = None,
        assistant_prefix: str = "",
        stop_regex: str | None = None,
    ) -> LLMResponse:
        import torch

        assert self._hf_model is not None and self._hf_tokenizer is not None

        t0 = time.perf_counter()
        thinking_on = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        inputs = self._build_hf_inputs(
            messages, assistant_prefix=assistant_prefix, images=images, enable_thinking=thinking_on
        )
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._hf_tokenizer.eos_token_id,
        }
        # Watchdog thật cho hf_local: dừng sinh token khi hết thời gian còn lại của câu hỏi
        if timeout is not None and timeout > 0:
            gen_kwargs["max_time"] = float(timeout)
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        stop_re = re.compile(stop_regex) if stop_regex else None
        if stop_re is not None:
            from transformers import StoppingCriteria, StoppingCriteriaList

            tok = self._hf_tokenizer

            class _RegexStop(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):  # noqa: ANN001
                    text = assistant_prefix + tok.decode(input_ids[0][prompt_len:], skip_special_tokens=True)
                    return bool(stop_re.search(text))

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_RegexStop()])

        with torch.inference_mode():
            output_ids = self._hf_model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_len:]
        raw_text = assistant_prefix + self._hf_tokenizer.decode(new_tokens, skip_special_tokens=True)
        if stop_re is not None:
            m_stop = stop_re.search(raw_text)
            if m_stop:
                raw_text = raw_text[: m_stop.end()]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        thinking, answer_text = ("", strip_thinking_tags(raw_text))
        if thinking_on:
            thinking, answer_text = split_thinking(raw_text)
        return LLMResponse(
            text=answer_text,
            latency_ms=round(latency_ms, 1),
            backend="hf_local",
            model_name=self.model_name,
            prompt_tokens=prompt_len,
            completion_tokens=int(new_tokens.shape[0]),
            thinking=thinking,
        )

    # --------------------------------------------------------------------------
    # LOGPROB SCORING (chỉ hf_local): chọn đáp án bằng xác suất token thay vì sinh text
    # --------------------------------------------------------------------------
    @property
    def supports_logprob(self) -> bool:
        return self.backend == "hf_local" and self._hf_model is not None

    def _apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool | None = None,
        renderer: Any = None,
    ) -> str:
        """Chat template kèm cờ enable_thinking (chuẩn Qwen3 / Qwen3.5). renderer: tokenizer hoặc processor."""
        r = renderer or self._hf_tokenizer
        thinking_on = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        try:
            return r.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking_on,
            )
        except TypeError:
            return r.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _candidate_token_ids(self, candidates: list[str]) -> dict[str, list[int]]:
        """
        Token đầu tiên của mỗi ứng viên, xét cả dạng có và không có dấu cách đứng trước
        (BPE mã hóa " A" và "A" thành 2 token khác nhau). Bỏ token trùng giữa các ứng viên.
        """
        tok = self._hf_tokenizer
        raw: dict[str, set[int]] = {}
        for cand in candidates:
            ids: set[int] = set()
            for variant in (cand, " " + cand):
                enc = tok.encode(variant, add_special_tokens=False)
                if enc:
                    ids.add(int(enc[0]))
            raw[cand] = ids
        out: dict[str, list[int]] = {}
        for cand, ids in raw.items():
            others = set().union(*(v for c, v in raw.items() if c != cand)) if len(raw) > 1 else set()
            uniq = sorted(ids - others)
            if not uniq:
                raise ValueError(f"Ứng viên '{cand}' không có token đầu riêng biệt để chấm xác suất.")
            out[cand] = uniq
        return out

    def _last_token_logits(self, enc: dict[str, Any]) -> Any:
        """
        Logits của token cuối. Dùng logits_to_keep=1 để model chỉ tính lớp đầu ra cho 1 vị trí
        (vocab Qwen3.5 ~248k: tính cho cả 3000 vị trí tốn ~1.5GB VRAM và chậm vô ích).
        """
        if getattr(self, "_logits_to_keep_ok", True):
            try:
                out = self._hf_model(**enc, use_cache=False, logits_to_keep=1)
                return out.logits[0, -1].float()
            except TypeError:
                self._logits_to_keep_ok = False  # model cũ không hỗ trợ tham số này
        return self._hf_model(**enc, use_cache=False).logits[0, -1].float()

    def _step_probs(self, logits: Any, candidates: list[str]) -> dict[str, float]:
        import torch

        cand_ids = self._candidate_token_ids(candidates)
        logprobs = torch.log_softmax(logits, dim=-1)
        cand_scores = torch.stack([torch.logsumexp(logprobs[ids], dim=0) for ids in cand_ids.values()])
        probs = torch.softmax(cand_scores, dim=0).tolist()
        return {c: round(float(p), 4) for c, p in zip(cand_ids.keys(), probs)}

    def _score_choices_kv(self, messages: list[dict[str, Any]], steps: list[tuple[str, list[str]]]) -> list[dict[str, float]]:
        """
        Như score_choices nhưng chỉ đọc prompt dài 1 lần: các bước sau chỉ đưa thêm vài token mới vào model
        cùng KV-cache. Token của mỗi bước lấy từ việc mã hóa lại TOÀN BỘ chuỗi (giống hệt cách cũ); nếu phần đầu
        không trùng với phần đã có trong cache (hiếm, do ghép token ở ranh giới) thì đọc lại cả chuỗi cho bước đó.
        """
        import torch

        import inspect

        model = self._hf_model
        # transformers >= 5.2x đổi tên tham số/thuộc tính `past_key_values` -> `cache` (tên cũ sẽ bị bỏ):
        # dò tên đúng theo phiên bản đang cài để không bị bỏ qua cache một cách âm thầm.
        cache_kw = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"

        def _get_cache(o: Any) -> Any:
            c = getattr(o, "cache", None)
            if c is None:
                c = getattr(o, "past_key_values", None)
            if c is None:
                raise RuntimeError("Model không trả về KV-cache")
            return c

        assistant_so_far = steps[0][0]
        enc = self._build_hf_inputs(messages, assistant_prefix=assistant_so_far, enable_thinking=False)
        cur_ids = enc["input_ids"]
        self.last_prompt_tokens = int(cur_ids.shape[1])
        results: list[dict[str, float]] = []
        with torch.inference_mode():
            out = model(**enc, use_cache=True, logits_to_keep=1)
            past = _get_cache(out)
            probs = self._step_probs(out.logits[0, -1].float(), steps[0][1])
            results.append(probs)
            for prefix, candidates in steps[1:]:
                best = max(probs, key=probs.get)
                assistant_so_far += " " + best + prefix
                new_enc = self._build_hf_inputs(messages, assistant_prefix=assistant_so_far, enable_thinking=False)
                new_ids = new_enc["input_ids"]
                n_old = int(cur_ids.shape[1])
                if new_ids.shape[1] > n_old and torch.equal(new_ids[:, :n_old], cur_ids):
                    delta = new_ids[:, n_old:]
                    pos = torch.arange(n_old, new_ids.shape[1], device=new_ids.device)
                    # position_ids tường minh: Qwen3.5 giữ `rope_deltas` từ lần generate() trước và khi đó
                    # tự suy vị trí từ attention_mask (dài cả chuỗi, không phải phần delta) -> lệch kích thước.
                    out = model(
                        input_ids=delta,
                        attention_mask=torch.ones_like(new_ids),
                        position_ids=pos.unsqueeze(0),
                        use_cache=True,
                        cache_position=pos,
                        logits_to_keep=1,
                        **{cache_kw: past},
                    )
                else:
                    out = model(**new_enc, use_cache=True, logits_to_keep=1)
                past = _get_cache(out)
                # Chốt an toàn: cache phải phủ đúng toàn bộ chuỗi, nếu không (cache bị bỏ qua) -> báo lỗi
                # để score_choices quay về cách chấm đầy đủ thay vì cho xác suất sai.
                if hasattr(past, "get_seq_length") and int(past.get_seq_length()) != int(new_ids.shape[1]):
                    raise RuntimeError(f"KV-cache lệch độ dài ({past.get_seq_length()} != {new_ids.shape[1]})")
                cur_ids = new_ids
                probs = self._step_probs(out.logits[0, -1].float(), candidates)
                results.append(probs)
        return results

    def score_choices(
        self,
        messages: list[dict[str, str]],
        steps: list[tuple[str, list[str]]],
        images: list[bytes] | None = None,
    ) -> tuple[list[dict[str, float]], float]:
        """
        Chấm xác suất các ứng viên ngay sau phần mở đầu câu trả lời của assistant.

        `steps` là danh sách (đoạn_text_chèn_thêm, danh_sách_ứng_viên). Mỗi bước:
        nối đoạn text vào câu trả lời -> 1 lượt forward -> softmax trên token đầu của các ứng viên
        -> nối ứng viên có xác suất cao nhất vào rồi sang bước kế tiếp
        (dùng cho chọn nhiều: "A:" -> Đúng/Sai, "B:" -> Đúng/Sai, ...).

        Trả về (danh sách dict xác suất theo từng bước, tổng thời gian ms).
        images: ảnh kèm câu hỏi; model "nhìn" ảnh trong cùng lượt forward (chỉ tăng phần đọc đầu vào).
        Luôn chấm ở chế độ no-thinking (phần suy nghĩ, nếu có, đã nằm trong prefix).
        """
        import torch

        if not self.supports_logprob:
            raise RuntimeError(f"Backend '{self.backend}' không hỗ trợ chấm logprob.")

        t0 = time.perf_counter()
        if self.score_kv_cache and len(steps) > 1 and not images:
            try:
                results = self._score_choices_kv(messages, steps)
                self.last_score_method = "kv_cache"
                return results, round((time.perf_counter() - t0) * 1000.0, 1)
            except Exception as exc:  # an toàn: quay về cách chạy lại cả prompt từng bước
                self.last_score_method = f"full_fallback:{type(exc).__name__}"
                self.last_score_error = f"{type(exc).__name__}: {exc}"[:500]
                if isinstance(exc, torch.OutOfMemoryError) and torch.cuda.is_available():
                    torch.cuda.empty_cache()  # giải phóng phần KV dở dang trước khi chạy lại cả prompt
                # giữ nguyên t0: thời gian báo cáo gồm cả lần thử KV thất bại (đo trung thực)
        else:
            self.last_score_method = "full"
        assistant_so_far = ""
        results: list[dict[str, float]] = []
        for prefix, candidates in steps:
            assistant_so_far += prefix
            cand_ids = self._candidate_token_ids(candidates)
            enc = self._build_hf_inputs(
                messages, assistant_prefix=assistant_so_far, images=images, enable_thinking=False
            )
            self.last_prompt_tokens = int(enc["input_ids"].shape[1])
            with torch.inference_mode():
                logits = self._last_token_logits(enc)
            logprobs = torch.log_softmax(logits, dim=-1)
            # Gộp các biến thể token của cùng 1 ứng viên bằng logsumexp, rồi chuẩn hóa trên tập ứng viên
            cand_scores = torch.stack(
                [torch.logsumexp(logprobs[ids], dim=0) for ids in cand_ids.values()]
            )
            probs = torch.softmax(cand_scores, dim=0).tolist()
            step_probs = {c: round(float(p), 4) for c, p in zip(cand_ids.keys(), probs)}
            results.append(step_probs)
            best = max(step_probs, key=step_probs.get)
            assistant_so_far += " " + best

        return results, round((time.perf_counter() - t0) * 1000.0, 1)

    def _generate_openai_compatible(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
        temperature: float,
        max_new_tokens: int,
        timeout: float,
    ) -> LLMResponse:
        base_url = str(self.cfg.get("base_url", "http://127.0.0.1:8000/v1")).rstrip("/")
        api_key = str(self.cfg.get("api_key", "offline-token"))
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_new_tokens,
            # Tắt thinking cho vLLM / SGLang khi chạy Qwen3 / Qwen3.5
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage", {})
        return LLMResponse(
            text=strip_thinking_tags(raw_text),
            latency_ms=round(latency_ms, 1),
            backend="openai_compatible",
            model_name=self.model_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

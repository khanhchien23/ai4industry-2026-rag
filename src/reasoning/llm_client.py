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
        self.active_precision: str = self.backend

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
            except Exception:
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, **load_kwargs
                )
        else:
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **load_kwargs
            )
        self._hf_model.eval()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        max_new_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        temp = self.temperature if temperature is None else float(temperature)
        max_tok = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        timeout = self.timeout_seconds if timeout_seconds is None else float(timeout_seconds)

        if self.backend == "ollama":
            return self._generate_ollama(messages, json_mode=json_mode, temperature=temp, max_new_tokens=max_tok, timeout=timeout)
        if self.backend == "hf_local":
            return self._generate_hf_local(messages, temperature=temp, max_new_tokens=max_tok)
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
    ) -> LLMResponse:
        import torch

        assert self._hf_model is not None and self._hf_tokenizer is not None

        t0 = time.perf_counter()
        # Áp dụng chat template kèm cờ enable_thinking=False (chuẩn Qwen3 / Qwen3.5 no-thinking)
        try:
            prompt_text = self._hf_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt_text = self._hf_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self._hf_tokenizer([prompt_text], return_tensors="pt")
        device = next(self._hf_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self._hf_tokenizer.eos_token_id,
        }
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.inference_mode():
            output_ids = self._hf_model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_len:]
        raw_text = self._hf_tokenizer.decode(new_tokens, skip_special_tokens=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return LLMResponse(
            text=strip_thinking_tags(raw_text),
            latency_ms=round(latency_ms, 1),
            backend="hf_local",
            model_name=self.model_name,
            prompt_tokens=prompt_len,
            completion_tokens=int(new_tokens.shape[0]),
        )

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

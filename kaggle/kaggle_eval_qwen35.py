"""
Kaggle Headless GPU Runner — Qwen/Qwen3.5-4B (enable_thinking=False):
so sánh chọn đáp án bằng xác suất token (answer_mode=logprob) với sinh JSON (answer_mode=generate)
trên benchmark 40 câu (data/eval/benchmark_40q.jsonl) và đề mẫu BTC 25 câu (data/eval/sample_mcq.json).

Xuất báo cáo về /kaggle/working/:
    - eval_<40q|sample25>_<logprob|generate>.json
    - eval_<40q|sample25>_<logprob|generate>.md
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORKING_DIR = Path("/kaggle/working")
PROJECT_DIR = WORKING_DIR / "project"


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}")


def prepare_project_dir() -> Path:
    if PROJECT_DIR.exists():
        shutil.rmtree(PROJECT_DIR)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    input_root = Path("/kaggle/input")
    zips = list(input_root.rglob("ai4industry_rag_kit.zip"))
    if zips:
        print(f"[1/3] Giải nén {zips[0]} -> {PROJECT_DIR}", flush=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(PROJECT_DIR)
        return PROJECT_DIR

    cfg_hits = list(input_root.rglob("rag_docker_qwen35.yaml"))
    if cfg_hits:
        src_root = cfg_hits[0].parents[1]
        print(f"[1/3] Sao chép thư mục dự án từ {src_root} -> {PROJECT_DIR}", flush=True)
        shutil.copytree(src_root, PROJECT_DIR, dirs_exist_ok=True)
        return PROJECT_DIR

    raise FileNotFoundError(f"Không tìm thấy bộ kit RAG trong {input_root}!")


def install_dependencies() -> None:
    print("[2/3] Kiểm tra GPU & cài thư viện RAG (Transformers >= 5 hỗ trợ cả Qwen3 & Qwen3.5)...", flush=True)
    subprocess.run(["nvidia-smi"], check=False)
    pkgs = [
        "transformers==5.27.1"  # bản đã test (bản mới hơn có thể đổi API cache),
        "accelerate>=1.0.0",
        "sentence-transformers>=3.3.0",
        "faiss-cpu>=1.9.0",
        "rank-bm25>=0.2.2",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "bitsandbytes>=0.45.0",
        "pyyaml>=6.0.2",
        "httpx>=0.27.0",
    ]
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs])


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    proj = prepare_project_dir()
    install_dependencies()

    # So sánh logprob vs generate với Qwen3.5-4B trên benchmark 40 câu và đề mẫu BTC 25 câu
    benchmarks = [("40q", "data/eval/benchmark_40q.jsonl"), ("sample25", "data/eval/sample_mcq.json")]
    for bm_tag, bm_path in benchmarks:
        if not (proj / bm_path).exists():
            print(f"[SKIP] Không thấy {bm_path} trong kit", flush=True)
            continue
        for mode in ("logprob", "generate"):
            print(f"[3/3] Benchmark {bm_tag} | Qwen3.5-4B | answer_mode={mode}", flush=True)
            run_cmd(
                [
                    sys.executable,
                    "scripts/benchmark_ab_models.py",
                    "--config",
                    "configs/rag_docker_qwen35.yaml",
                    "--benchmark",
                    bm_path,
                    "--models",
                    "Qwen/Qwen3.5-4B",
                    "--answer-mode",
                    mode,
                    "--out-json",
                    str(WORKING_DIR / f"eval_{bm_tag}_{mode}.json"),
                    "--out-md",
                    str(WORKING_DIR / f"eval_{bm_tag}_{mode}.md"),
                ],
                cwd=proj,
                env=os.environ.copy(),
            )

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"\n=== HOÀN TẤT BENCHMARK A/B TRONG {elapsed}s ===", flush=True)


if __name__ == "__main__":
    main()

"""
Kaggle Headless GPU Runner — So sánh đối kháng A/B trên 40 câu:
    1) Qwen/Qwen3-4B-Instruct-2507
    2) Qwen/Qwen3.5-4B (enable_thinking=False)

Xuất báo cáo về /kaggle/working/:
    - ab_comparison_40q.json
    - ab_comparison_40q.md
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
OUT_JSON = WORKING_DIR / "ab_comparison_40q.json"
OUT_MD = WORKING_DIR / "ab_comparison_40q.md"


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
        "transformers>=5.0.0",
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

    print("[3/3] Chạy Benchmark Đối Kháng A/B: Qwen3-4B-Instruct-2507 vs Qwen3.5-4B (40 câu)...", flush=True)
    run_cmd(
        [
            sys.executable,
            "scripts/benchmark_ab_models.py",
            "--config",
            "configs/rag_docker_qwen35.yaml",
            "--benchmark",
            "data/eval/benchmark_40q.jsonl",
            "--models",
            "Qwen/Qwen3-4B-Instruct-2507",
            "Qwen/Qwen3.5-4B",
            "--out-json",
            str(OUT_JSON),
            "--out-md",
            str(OUT_MD),
        ],
        cwd=proj,
        env=os.environ.copy(),
    )

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"\n=== HOÀN TẤT BENCHMARK A/B TRONG {elapsed}s ===", flush=True)


if __name__ == "__main__":
    main()

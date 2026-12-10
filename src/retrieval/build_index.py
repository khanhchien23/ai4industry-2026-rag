"""
Bước 3A — Build 3 Chỉ mục Tĩnh 100% Offline cho AI4Industry RAG:
    1. indices/faiss_dense.index    — FAISS IndexFlatIP (Exact Cosine Search) từ AITeamVN/Vietnamese_Embedding_v2
    2. indices/bm25_index.pkl       — BM25Okapi trên bm25_text qua Technical Vietnamese Tokenizer
    3. indices/structured_lookup.json — Bảng ánh xạ nhanh entity -> protocol_card, glossary aliases, formula triggers
    4. indices/index_meta.json      — Metadata phiên bản index (model, dim, count, device, thời gian build)

Chạy bằng lệnh:
    cd D:\AgentOCR
    uv run python -m src.retrieval.build_index --config configs/rag.yaml
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
import yaml
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.retrieval.tokenizer import technical_tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_structured_lookup(
    children: list[dict[str, Any]],
    glossary: list[dict[str, Any]],
    formulas: list[dict[str, Any]],
    protocol_matrix: list[dict[str, Any]],
) -> dict[str, Any]:
    """Xây bảng tra cứu xác định (O(1)) cho Entity -> Protocol Card, Glossary Aliases và Formula Triggers."""
    # 1. Entity -> protocol_card chunk_id
    entity_to_card: dict[str, str] = {}
    card_alias_map = {
        "CCARD_RS232": ["RS-232", "RS232", "EIA/TIA-232", "DB-9", "DB-25"],
        "CCARD_RS422": ["RS-422", "RS422", "EIA/TIA-422"],
        "CCARD_RS485": ["RS-485", "RS485", "EIA/TIA-485", "RS-485IS"],
        "CCARD_MBP": ["MBP", "IEC 1158-2", "IEC 61158-2", "FISCO"],
        "CCARD_PROFIBUS": ["PROFIBUS", "PROFIBUS-DP", "PROFIBUS-PA", "PROFIBUS-FMS", "FDL"],
        "CCARD_CAN": ["CAN", "CANopen", "SDS", "ISO 11898"],
        "CCARD_DEVICENET": ["DeviceNet", "ODVA", "IEC 62026-3"],
        "CCARD_MODBUS": ["Modbus", "Modbus Plus", "Modbus RTU", "Modbus ASCII"],
        "CCARD_INTERBUS": ["INTERBUS", "Interbus-S", "INTERBUS-Loop"],
        "CCARD_ASI": ["AS-i", "AS-I", "AS-Interface", "APM"],
        "CCARD_FF_H1": ["Foundation Fieldbus", "Fieldbus Foundation", "FF H1", "LAS"],
        "CCARD_ETHERNET": [
            "Ethernet", "Fast Ethernet", "HSE", "High Speed Ethernet", "Industrial Ethernet",
            "10BASE5", "10BASE2", "10BASE-T", "10BASE-F", "100BASE-TX", "100BASE-T4", "100BASE-FX",
            "IEEE 802.3",
        ],
    }
    for cid, aliases in card_alias_map.items():
        for a in aliases:
            entity_to_card[a.lower()] = cid

    # 2. Glossary reverse alias map (dùng cho Query Expansion: gặp cụm từ trong đề -> mở rộng sang thuật ngữ sách)
    alias_to_expansion: dict[str, list[str]] = {
        "cáp xoắn cặp": ["đôi dây xoắn", "Twisted Pair", "STP", "UTP"],
        "xoắn cặp": ["đôi dây xoắn", "Twisted Pair"],
        "cáp đồng trục": ["coaxial", "10BASE5", "10BASE2"],
        "chủ tớ": ["chủ/tớ", "Master/Slave", "hỏi tuần tự", "polling"],
        "master/slave": ["chủ/tớ", "hỏi tuần tự", "polling"],
        "nhồi bit": ["Bit Stuffing"],
        "bit stuffing": ["nhồi bit"],
        "cấp nguồn trên đường truyền": ["đồng tải nguồn", "Bus-Powered", "MBP"],
        "đồng tải nguồn": ["Bus-Powered", "MBP", "Manchester", "AS-i"],
        "write multiple registers": ["Preset Multiple Registers", "mã hàm 16"],
        "write single register": ["Preset Single Register", "mã hàm 06"],
        "write single coil": ["Force Single Coil", "mã hàm 05"],
        "write multiple coils": ["Force Multiple Coils", "mã hàm 15"],
        "read coils": ["Read Coil Status", "mã hàm 01"],
        "read discrete inputs": ["Read Input Status", "mã hàm 02"],
        "bộ chuyển mạch": ["switch", "phân vùng xung đột"],
        "switch": ["bộ chuyển mạch", "phân vùng xung đột"],
        "hub": ["bộ chia"],
        "repeater": ["bộ lặp"],
        "bridge": ["cầu nối"],
        "đường thẳng": ["cấu trúc bus", "daisy-chain", "trunk-line"],
        "hình sao": ["star", "10BASE-T", "hub", "switch"],
        "mạch vòng": ["ring", "INTERBUS", "Token Ring", "FDDI"],
    }
    for g in glossary:
        primary = g["primary_term"].lower()
        exp = g.get("expanded_term")
        if exp:
            alias_to_expansion.setdefault(exp.lower(), [])
            if g["primary_term"] not in alias_to_expansion[exp.lower()]:
                alias_to_expansion[exp.lower()].append(g["primary_term"])
            alias_to_expansion.setdefault(primary, [])
            if exp not in alias_to_expansion[primary]:
                alias_to_expansion[primary].append(exp)
        for a in g.get("aliases", []):
            al = a.lower()
            alias_to_expansion.setdefault(al, [])
            if g["primary_term"] not in alias_to_expansion[al]:
                alias_to_expansion[al].append(g["primary_term"])

    # 3. Map chunk_id -> index position trong children list
    chunk_id_to_idx = {c["chunk_id"]: idx for idx, c in enumerate(children)}

    return {
        "entity_to_card": entity_to_card,
        "alias_to_expansion": alias_to_expansion,
        "chunk_id_to_idx": chunk_id_to_idx,
        "formulas_count": len(formulas),
        "protocol_cards_count": len(protocol_matrix),
    }


def run_build_index(config_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config(config_path)
    chunked_dir = PROJECT_ROOT / cfg["paths"]["chunked_dir"]
    prep_dir = PROJECT_ROOT / cfg["paths"]["preprocessed_dir"]
    indices_dir = PROJECT_ROOT / cfg["paths"]["indices_dir"]
    indices_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dữ liệu từ Bước 2
    children = [
        json.loads(l)
        for l in (chunked_dir / "children.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    formulas = json.loads((chunked_dir / "formulas.json").read_text(encoding="utf-8"))
    protocol_matrix = json.loads((chunked_dir / "protocol_matrix.json").read_text(encoding="utf-8"))
    glossary = json.loads((prep_dir / "glossary_index.json").read_text(encoding="utf-8"))

    print(f"[1/4] Loaded {len(children)} child chunks, {len(formulas)} formulas, {len(glossary)} glossary terms.")

    # 2. Build Dense Index với AITeamVN/Vietnamese_Embedding_v2
    emb_cfg = cfg["embedding"]
    device = emb_cfg.get("build_device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("  [WARN] CUDA không khả dụng, chuyển build embedding sang CPU.")
        device = "cpu"

    print(f"[2/4] Loading embedding model: {emb_cfg['model_name']} on {device} ...")
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    embedder = SentenceTransformer(
        emb_cfg["model_name"],
        device=device,
        local_files_only=bool(emb_cfg.get("local_files_only", False)),
        model_kwargs=model_kwargs,
    )
    embedder.max_seq_length = int(emb_cfg.get("max_seq_length", 2048))

    embed_texts = [c["embed_text"] for c in children]
    t_emb = time.perf_counter()
    vectors = embedder.encode(
        embed_texts,
        batch_size=int(emb_cfg.get("batch_size", 32)),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    emb_sec = time.perf_counter() - t_emb

    dim = int(vectors.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(vectors)
    faiss.write_index(faiss_index, str(indices_dir / "faiss_dense.index"))
    print(f"  -> Saved FAISS IndexFlatIP ({len(children)} x {dim}) in {emb_sec:.2f}s.")

    # Giải phóng VRAM ngay sau khi build dense index
    del embedder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Build BM25 Technical Sparse Index
    print("[3/4] Building BM25Okapi technical sparse index ...")
    t_bm = time.perf_counter()
    tokenized_corpus = [technical_tokenize(c["bm25_text"]) for c in children]
    bm25 = BM25Okapi(tokenized_corpus)
    with (indices_dir / "bm25_index.pkl").open("wb") as f:
        pickle.dump(
            {"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in children]},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    bm_sec = time.perf_counter() - t_bm
    print(f"  -> Saved BM25Okapi ({len(tokenized_corpus)} docs) in {bm_sec:.2f}s.")

    # 4. Build Structured Lookup Index & Metadata
    print("[4/4] Building structured_lookup.json ...")
    lookup = build_structured_lookup(children, glossary, formulas, protocol_matrix)
    (indices_dir / "structured_lookup.json").write_text(
        json.dumps(lookup, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    meta = {
        "embedding_model": emb_cfg["model_name"],
        "embedding_dim": dim,
        "num_children": len(children),
        "faiss_index_type": "IndexFlatIP (L2-normalized exact cosine)",
        "build_device": device,
        "embed_seconds": round(emb_sec, 2),
        "bm25_seconds": round(bm_sec, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    (indices_dir / "index_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline Hybrid indices (FAISS + BM25 + Lookup)")
    parser.add_argument("--config", type=str, default="configs/rag.yaml")
    args = parser.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    run_build_index(cfg_path)


if __name__ == "__main__":
    main()

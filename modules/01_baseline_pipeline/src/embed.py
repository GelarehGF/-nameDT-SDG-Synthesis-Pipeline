"""
Module 3 (v3): Per-Section Semantic Embeddings — 6-section schema.

Produces SIX vectors per paper (abstract, introduction, methodology, results,
discussion, conclusion) instead of v2's five. Sections that don't exist in a
paper get zero vectors and are masked out during downstream weighting.

Outputs:
    outputs/03_embeddings/section_embeddings.npz
        Compressed archive containing:
            - vectors_<section>: (n_papers, 384) float32 for each of 6 sections
            - section_present_<section>: (n_papers,) bool mask
            - paper_mean: (n_papers, 384) float32 mean over populated sections
            - paper_ids: (n_papers,) string array
    outputs/03_embeddings/df_embeddings_metadata.{parquet,csv}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from .utils import load_dataframe, save_dataframe


# v3: 6 sections
SECTION_NAMES = ["abstract", "introduction", "methodology", "results", "discussion", "conclusion"]


def resolve_device(requested: str) -> str:
    """Pick the best available device. auto: MPS > CUDA > CPU."""
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def chunk_text(text: str, max_words: int = 200) -> list[str]:
    """Word-based chunking. ~200 words ≈ 256 tokens."""
    if not text or not text.strip():
        return []
    words = text.split()
    if len(words) <= max_words:
        return [text]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def embed_section_chunks(
    model,
    chunks_per_section_per_paper: dict[tuple[int, str], list[str]],
    batch_size: int,
    n_papers: int,
):
    """Embed all chunks across all papers and sections, mean-pool per (paper, section)."""
    all_chunks: list[str] = []
    chunk_keys: list[tuple[int, str]] = []
    for (paper_idx, section_name), chunks in chunks_per_section_per_paper.items():
        all_chunks.extend(chunks)
        chunk_keys.extend([(paper_idx, section_name)] * len(chunks))

    if not all_chunks:
        section_vectors = {s: np.zeros((n_papers, 384), dtype=np.float32) for s in SECTION_NAMES}
        section_chunk_counts = {s: np.zeros(n_papers, dtype=np.int32) for s in SECTION_NAMES}
        return section_vectors, section_chunk_counts

    logger.info(f"Encoding {len(all_chunks)} chunks across {n_papers} papers")
    chunk_vecs = model.encode(
        all_chunks,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)

    section_vectors = {s: np.zeros((n_papers, 384), dtype=np.float32) for s in SECTION_NAMES}
    section_chunk_counts = {s: np.zeros(n_papers, dtype=np.int32) for s in SECTION_NAMES}

    from collections import defaultdict
    grouped: dict[tuple[int, str], list[int]] = defaultdict(list)
    for chunk_idx, key in enumerate(chunk_keys):
        grouped[key].append(chunk_idx)

    for (paper_idx, section_name), idxs in grouped.items():
        section_vectors[section_name][paper_idx] = chunk_vecs[idxs].mean(axis=0)
        section_chunk_counts[section_name][paper_idx] = len(idxs)

    return section_vectors, section_chunk_counts


def embed_corpus_per_section(cfg: dict, paths) -> tuple[dict, pd.DataFrame]:
    """v3 main routine: embed each of 6 sections separately."""
    from sentence_transformers import SentenceTransformer

    embed_cfg = cfg["embedding"]
    out_dir = paths.outputs_dir / "03_embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    logger.info(f"Loading {len(df_documents)} papers for per-section embedding (6-section schema)")

    device = resolve_device(embed_cfg["device"])
    logger.info(f"Loading model {embed_cfg['model_name']} on device={device}")
    model = SentenceTransformer(embed_cfg["model_name"], device=device)
    model.max_seq_length = embed_cfg["max_seq_length"]

    n_papers = len(df_documents)
    paper_ids = df_documents["paper_id"].tolist()

    # Build chunks per (paper_idx, section)
    chunks_dict: dict[tuple[int, str], list[str]] = {}
    for paper_idx, (_, row) in enumerate(df_documents.iterrows()):
        for section in SECTION_NAMES:
            text = row.get(section, "")
            if not isinstance(text, str) or not text.strip():
                # If abstract empty + fallback status, use full_clean_text for abstract slot
                if section == "abstract" and row.get("section_detection_status") == "fallback_full_text":
                    text = row.get("full_clean_text", "")
                if not isinstance(text, str) or not text.strip():
                    continue
            chunks = chunk_text(text, max_words=200)
            if chunks:
                chunks_dict[(paper_idx, section)] = chunks

    logger.info(f"Total (paper, section) pairs to embed: {len(chunks_dict)}")

    section_vectors, section_chunk_counts = embed_section_chunks(
        model, chunks_dict, batch_size=embed_cfg["batch_size"], n_papers=n_papers,
    )

    section_present = {s: section_chunk_counts[s] > 0 for s in SECTION_NAMES}

    # L2-normalize each section vector
    if embed_cfg["normalize"]:
        for s in SECTION_NAMES:
            v = section_vectors[s]
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            section_vectors[s] = (v / norms).astype(np.float32)

    # paper_mean over present sections
    stacked = np.stack([section_vectors[s] for s in SECTION_NAMES], axis=0)
    presence = np.stack([section_present[s] for s in SECTION_NAMES], axis=0).astype(np.float32)
    weights = presence[..., None]
    weighted_sum = (stacked * weights).sum(axis=0)
    weight_sum = weights.sum(axis=0)
    weight_sum[weight_sum == 0] = 1.0
    paper_mean = weighted_sum / weight_sum
    norms = np.linalg.norm(paper_mean, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    paper_mean = (paper_mean / norms).astype(np.float32)

    # Save NPZ
    save_kwargs = {f"vectors_{s}": section_vectors[s] for s in SECTION_NAMES}
    save_kwargs.update({f"section_present_{s}": section_present[s] for s in SECTION_NAMES})
    save_kwargs["paper_mean"] = paper_mean
    save_kwargs["paper_ids"] = np.array(paper_ids, dtype=object)
    npz_path = out_dir / "section_embeddings.npz"
    np.savez_compressed(npz_path, **save_kwargs)
    logger.info(f"Saved per-section embeddings: {npz_path}")
    logger.info(f"  Shape per section: ({n_papers}, 384) float32; 6 sections")

    # Metadata
    meta_rows = []
    for paper_idx, pid in enumerate(paper_ids):
        row = {"paper_id": pid, "row_index": paper_idx}
        n_total_chunks = 0
        for s in SECTION_NAMES:
            n = int(section_chunk_counts[s][paper_idx])
            row[f"n_chunks_{s}"] = n
            row[f"present_{s}"] = bool(section_present[s][paper_idx])
            n_total_chunks += n
        row["n_chunks_total"] = n_total_chunks
        row["n_sections_present"] = sum(row[f"present_{s}"] for s in SECTION_NAMES)
        row["is_zero_vector"] = n_total_chunks == 0
        meta_rows.append(row)
    df_meta = pd.DataFrame(meta_rows)
    save_dataframe(df_meta, out_dir / "df_embeddings_metadata")

    n_zero = df_meta["is_zero_vector"].sum()
    if n_zero > 0:
        logger.warning(f"{n_zero} papers have zero vectors")
    logger.info(f"Mean sections present per paper: {df_meta['n_sections_present'].mean():.2f}")

    section_data = {
        **{f"vectors_{s}": section_vectors[s] for s in SECTION_NAMES},
        **{f"section_present_{s}": section_present[s] for s in SECTION_NAMES},
        "paper_mean": paper_mean,
        "paper_ids": np.array(paper_ids, dtype=object),
    }
    return section_data, df_meta

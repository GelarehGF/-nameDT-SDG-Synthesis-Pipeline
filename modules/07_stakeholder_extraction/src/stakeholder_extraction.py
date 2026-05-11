"""
Module 14: Stakeholder Extraction from DT-SDG Claims

Pre-registered: 2026-05-10
Ontology: 15 stakeholder categories (5 primary + 5 secondary + 5 marginalized)
Method: Anchor-based semantic similarity, multi-label, threshold τ = 0.50

WORKFLOW:
1. Load 15-category ontology from config/stakeholder_ontology.yaml
2. Embed each anchor sentence using all-MiniLM-L6-v2
3. Compute centroid per category (mean of normalized anchor embeddings)
4. For each claim sentence:
   a. Embed sentence
   b. Cosine similarity to each centroid
   c. Multi-label: assign all categories above threshold τ
5. Save claims with stakeholder tags
6. Run sensitivity analysis at τ = {0.40, 0.45, 0.50, 0.55}

OUTPUTS:
  outputs/14_stakeholder_extraction/
    centroids.npz                       (15 × 384-dim centroids)
    claims_with_stakeholders.csv        (claim_id × stakeholder columns)
    extraction_summary.csv              (per-category coverage stats)
    threshold_sensitivity.csv           (yields at each threshold)
    yield_diagnostic.csv                (% of claims with 0/1/2/3+ stakeholder tags)
"""
from __future__ import annotations

from pathlib import Path
import yaml

import numpy as np
import pandas as pd
from loguru import logger

from .utils import load_dataframe


def _load_ontology(config_path: Path) -> dict:
    """Load stakeholder ontology from YAML."""
    with open(config_path, "r") as f:
        ontology = yaml.safe_load(f)
    return ontology


def _embed_anchors(ontology: dict, model_name: str) -> dict:
    """Embed all anchor sentences and compute per-category centroids.

    Returns dict mapping category_name -> normalized centroid (384-dim ndarray).
    """
    from sentence_transformers import SentenceTransformer

    logger.info(f"[14] Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    centroids = {}
    anchor_counts = {}
    for category, info in ontology["stakeholder_categories"].items():
        anchors = info["anchors"]
        if len(anchors) < ontology["extraction_config"]["min_anchor_centroid_components"]:
            logger.warning(f"[14] Category '{category}' has only {len(anchors)} anchors "
                           f"(min: {ontology['extraction_config']['min_anchor_centroid_components']})")
        anchor_embs = model.encode(anchors, normalize_embeddings=True, show_progress_bar=False)
        centroid = anchor_embs.mean(axis=0)
        # Re-normalize centroid
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        centroids[category] = centroid.astype(np.float32)
        anchor_counts[category] = len(anchors)
        logger.info(f"[14]   {category:35s}: {len(anchors)} anchors, centroid norm={np.linalg.norm(centroid):.4f}")

    logger.info(f"[14] All {len(centroids)} centroids built")
    return centroids, anchor_counts, model


def _embed_claims(df_claims: pd.DataFrame, model, batch_size: int = 256) -> np.ndarray:
    """Embed all claim sentences. Returns (n_claims, 384) normalized.

    PATCH v2: text column is 'sentence' in this corpus's df_claims schema.
    """
    # Try common variants in priority order
    candidate_cols = [
        "sentence",       # actual schema in this corpus
        "claim_text", "text", "sentence_text", "claim", "content", "evidence_text",
    ]
    text_col = None
    for candidate in candidate_cols:
        if candidate in df_claims.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(
            f"No text column found in df_claims. "
            f"Looked for: {candidate_cols}. "
            f"Available columns: {df_claims.columns.tolist()}"
        )

    logger.info(f"[14] Using text column: '{text_col}'")
    texts = df_claims[text_col].fillna("").astype(str).tolist()
    logger.info(f"[14] Embedding {len(texts):,} claims (batch_size={batch_size})...")

    embs = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    )
    logger.info(f"[14] Claim embeddings: shape={embs.shape}, dtype={embs.dtype}")
    return embs.astype(np.float32)


def _extract_stakeholders(claim_embs: np.ndarray, centroids: dict,
                          threshold: float, multilabel: bool = True) -> pd.DataFrame:
    """For each claim, identify which stakeholders are mentioned.

    Returns DataFrame with one column per category (1/0) plus similarity scores.
    """
    category_names = list(centroids.keys())
    centroid_matrix = np.vstack([centroids[c] for c in category_names])  # (15, 384)

    # Cosine similarity (both normalized) = dot product
    sim_matrix = claim_embs @ centroid_matrix.T  # (n_claims, 15)

    # Apply threshold
    above_threshold = (sim_matrix >= threshold).astype(np.int8)

    # Build columns: stakeholder_<name> (binary) and stakeholder_<name>_sim (float)
    columns = {}
    for i, cat in enumerate(category_names):
        columns[f"stk_{cat}"] = above_threshold[:, i]
        columns[f"stk_{cat}_sim"] = np.round(sim_matrix[:, i], 4)
    columns["stk_n_categories"] = above_threshold.sum(axis=1).astype(np.int16)
    columns["stk_top_category"] = [category_names[i] for i in sim_matrix.argmax(axis=1)]
    columns["stk_top_sim"] = np.round(sim_matrix.max(axis=1), 4)

    return pd.DataFrame(columns)


def _summarize_extraction(df_claims_with_stk: pd.DataFrame, ontology: dict,
                          threshold: float) -> pd.DataFrame:
    """Per-category coverage statistics."""
    category_names = list(ontology["stakeholder_categories"].keys())
    n_total = len(df_claims_with_stk)

    rows = []
    for cat in category_names:
        col = f"stk_{cat}"
        sim_col = f"stk_{cat}_sim"
        n_with = int(df_claims_with_stk[col].sum())
        pct = n_with / n_total * 100
        # Mean similarity among matched claims
        matched = df_claims_with_stk[df_claims_with_stk[col] == 1]
        mean_sim = float(matched[sim_col].mean()) if n_with > 0 else 0.0
        # Top similarity
        max_sim = float(df_claims_with_stk[sim_col].max())
        # Group
        group = ontology["stakeholder_categories"][cat]["group"]
        rows.append({
            "category": cat,
            "group": group,
            "threshold": threshold,
            "n_claims_matched": n_with,
            "pct_of_corpus": round(pct, 2),
            "mean_similarity_among_matched": round(mean_sim, 4),
            "max_similarity": round(max_sim, 4),
        })

    df = pd.DataFrame(rows)
    return df


def _yield_diagnostic(df_with_stk: pd.DataFrame) -> pd.DataFrame:
    """How many claims have 0, 1, 2, 3+ stakeholder tags?"""
    counts = df_with_stk["stk_n_categories"].value_counts().sort_index()
    rows = []
    n_total = len(df_with_stk)
    for n_tags, count in counts.items():
        rows.append({
            "n_stakeholder_tags": int(n_tags),
            "n_claims": int(count),
            "pct_of_corpus": round(count / n_total * 100, 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module14(cfg, paths, config_path: Path = None):
    """Main entry point: extract stakeholders from all claims."""
    logger.info("#" * 60)
    logger.info("# MODULE 14 — STAKEHOLDER EXTRACTION")
    logger.info("# Pre-registered ontology: 15 categories")
    logger.info("#" * 60)

    # Default config path
    if config_path is None:
        config_path = paths.outputs_dir.parent / "pipeline" / "config" / "stakeholder_ontology.yaml"
        if not config_path.exists():
            # Fall back to docs location
            config_path = paths.outputs_dir.parent / "docs" / "stakeholder" / "stakeholder_ontology.yaml"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Stakeholder ontology config not found. Expected at:\n"
                f"  {paths.outputs_dir.parent / 'pipeline' / 'config' / 'stakeholder_ontology.yaml'}\n"
                f"  or {paths.outputs_dir.parent / 'docs' / 'stakeholder' / 'stakeholder_ontology.yaml'}"
            )

    logger.info(f"[14] Loading ontology from: {config_path}")
    ontology = _load_ontology(config_path)
    extraction_cfg = ontology["extraction_config"]

    # Load claims
    df_claims = load_dataframe(paths.outputs_dir / "06_5_impact" / "df_claims")
    direction_cols = [c for c in df_claims.columns if c.startswith("direction_")]
    for col in direction_cols:
        df_claims[col] = df_claims[col].fillna("null").astype(str)
    logger.info(f"[14] Loaded {len(df_claims):,} claims; columns: {df_claims.columns.tolist()[:12]}...")

    out_dir = paths.outputs_dir / "14_stakeholder_extraction"
    out_dir.mkdir(parents=True, exist_ok=True)

    # PATCH v3: resume support for centroids — load if exists, skip anchor embedding
    centroids_path = out_dir / "centroids.npz"
    model = None  # only load if needed
    if centroids_path.exists():
        logger.info(f"[14] Loading existing centroids from {centroids_path}")
        centroids_npz = np.load(centroids_path, allow_pickle=True)
        category_names_cached = centroids_npz["category_names"].tolist()
        category_names_expected = list(ontology["stakeholder_categories"].keys())
        if list(category_names_cached) == category_names_expected:
            centroids = {cat: centroids_npz[f"centroid_{cat}"] for cat in category_names_cached}
            anchor_counts = {cat: len(ontology["stakeholder_categories"][cat]["anchors"])
                             for cat in category_names_cached}
            logger.info(f"[14] Reusing cached centroids for {len(centroids)} categories")
        else:
            logger.info(f"[14] Cached categories differ from ontology; rebuilding centroids")
            centroids, anchor_counts, model = _embed_anchors(ontology, extraction_cfg["embedding_model"])
            np.savez(
                centroids_path,
                **{f"centroid_{cat}": centroid for cat, centroid in centroids.items()},
                category_names=np.array(list(centroids.keys()), dtype=object),
            )
            logger.info(f"[14] Rebuilt and saved centroids to {centroids_path}")
    else:
        # Build centroids
        centroids, anchor_counts, model = _embed_anchors(ontology, extraction_cfg["embedding_model"])
        np.savez(
            centroids_path,
            **{f"centroid_{cat}": centroid for cat, centroid in centroids.items()},
            category_names=np.array(list(centroids.keys()), dtype=object),
        )
        logger.info(f"[14] Saved centroids to {centroids_path}")

    # PATCH v2/v3: resume support — load existing claim embeddings if available
    claim_embs_path = out_dir / "claim_embeddings.npy"
    if claim_embs_path.exists():
        logger.info(f"[14] Loading existing claim embeddings from {claim_embs_path}")
        claim_embs = np.load(claim_embs_path)
        if claim_embs.shape[0] != len(df_claims):
            logger.warning(f"[14] Cached embeddings shape {claim_embs.shape} doesn't match "
                           f"{len(df_claims)} claims. Re-embedding.")
            if model is None:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(extraction_cfg["embedding_model"])
            claim_embs = _embed_claims(df_claims, model, batch_size=256)
            np.save(claim_embs_path, claim_embs)
        else:
            logger.info(f"[14] Reusing cached embeddings: {claim_embs.shape}")
    else:
        # Embed claims
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(extraction_cfg["embedding_model"])
        claim_embs = _embed_claims(df_claims, model, batch_size=256)
        np.save(claim_embs_path, claim_embs)
        logger.info(f"[14] Saved claim embeddings to {claim_embs_path}")

    # Primary extraction at default threshold (now 0.45 per pre-registered Problem 3)
    primary_threshold = extraction_cfg["similarity_threshold"]
    logger.info(f"[14] Primary extraction at threshold τ = {primary_threshold}")
    df_stk = _extract_stakeholders(claim_embs, centroids, primary_threshold, multilabel=True)

    # PATCH v3: also produce τ=0.50 extraction for pre-registration transparency
    # The original pre-registered threshold was 0.50; we report both
    df_stk_050 = _extract_stakeholders(claim_embs, centroids, 0.50, multilabel=True)
    summary_050 = _summarize_extraction(
        pd.concat([df_claims[["paper_id"]].reset_index(drop=True), df_stk_050.reset_index(drop=True)], axis=1),
        ontology, 0.50,
    )
    summary_050.to_csv(out_dir / "extraction_summary_tau050_original_prereg.csv", index=False)
    logger.info(f"[14] Saved τ=0.50 (original pre-reg) summary for transparency")

    # Combine with claims (keep paper_id, section, sentence text, sdg, direction)
    # PATCH v2: actual columns are 'sentence', 'sdg_hybrid', 'sdg_paper', 'section'.
    # No 'claim_id' in source schema — synthesize one as row index for Module 15 reference.
    df_claims = df_claims.reset_index(drop=True)
    df_claims["claim_id"] = "C" + df_claims.index.astype(str).str.zfill(6)

    keep_claim_cols = [
        "claim_id", "paper_id", "section", "sentence",
        "sdg_hybrid", "sdg_paper", "sdg_sentence",
        "direction_simple", "direction_standard", "direction_granular",
    ]
    keep_claim_cols = [c for c in keep_claim_cols if c in df_claims.columns]
    logger.info(f"[14] Retaining claim columns: {keep_claim_cols}")

    # Add the master classification cols
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
    df_claims_enriched = df_claims[keep_claim_cols].merge(
        df_master[["paper_id", "dominant_theory", "dominant_outcome", "dominant_technology"]],
        on="paper_id", how="left",
    )
    df_claims_with_stk = pd.concat(
        [df_claims_enriched.reset_index(drop=True), df_stk.reset_index(drop=True)],
        axis=1,
    )
    df_claims_with_stk.to_csv(out_dir / "claims_with_stakeholders.csv", index=False)
    logger.info(f"[14] Saved claims_with_stakeholders.csv: {len(df_claims_with_stk):,} rows × "
                f"{len(df_claims_with_stk.columns)} cols")

    # Per-category summary
    summary = _summarize_extraction(df_claims_with_stk, ontology, primary_threshold)
    summary.to_csv(out_dir / "extraction_summary.csv", index=False)
    logger.info(f"\n[14] Per-category coverage at τ={primary_threshold}:")
    logger.info("\n" + summary.to_string(index=False))

    # Yield diagnostic
    yield_diag = _yield_diagnostic(df_claims_with_stk)
    yield_diag.to_csv(out_dir / "yield_diagnostic.csv", index=False)
    logger.info(f"\n[14] Yield diagnostic at τ={primary_threshold}:")
    logger.info("\n" + yield_diag.to_string(index=False))

    # Threshold sensitivity sweep
    logger.info(f"\n[14] Running threshold sensitivity sweep...")
    sensitivity_rows = []
    for thr in extraction_cfg["threshold_sweep"]:
        df_thr = _extract_stakeholders(claim_embs, centroids, thr, multilabel=True)
        n_total = len(df_thr)
        n_with_any = int((df_thr["stk_n_categories"] > 0).sum())
        n_with_multi = int((df_thr["stk_n_categories"] >= 2).sum())
        avg_categories = float(df_thr["stk_n_categories"].mean())
        sensitivity_rows.append({
            "threshold": thr,
            "n_claims_total": n_total,
            "n_with_any_stakeholder": n_with_any,
            "pct_with_any": round(n_with_any / n_total * 100, 2),
            "n_with_multi_stakeholder": n_with_multi,
            "pct_with_multi": round(n_with_multi / n_total * 100, 2),
            "avg_categories_per_claim": round(avg_categories, 3),
        })
    df_sensitivity = pd.DataFrame(sensitivity_rows)
    df_sensitivity.to_csv(out_dir / "threshold_sensitivity.csv", index=False)
    logger.info(f"\n[14] Threshold sensitivity sweep:")
    logger.info("\n" + df_sensitivity.to_string(index=False))

    logger.info("#" * 60)
    logger.info("# MODULE 14 COMPLETE")
    logger.info("#" * 60)
    logger.info(f"Outputs in: outputs/14_stakeholder_extraction/")
    logger.info("Next step: review extraction_summary.csv and yield_diagnostic.csv")
    logger.info("If yields are acceptable, proceed to Module 15 (network analysis).")

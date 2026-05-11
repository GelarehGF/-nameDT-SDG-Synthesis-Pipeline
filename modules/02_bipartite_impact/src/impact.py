"""
Module 6.5: Impact Claim Extraction

For each paper:
  1. Extract sentences from findings + discussion sections
  2. Filter: retain only sentences with (causal verb) + (DT noun OR sustain noun)
  3. For each retained claim, classify direction under THREE taxonomies:
       - simple:    positive / negative / null / mixed
       - standard:  positive / negative / null / conditional / mixed
       - granular:  strongly_positive / weakly_positive / null /
                    weakly_negative / strongly_negative / conditional / mixed
  4. Assign target SDG under THREE attribution rules:
       - paper:     copy from df_master_global.dominant_sdg
       - sentence:  re-classify the claim against 17 SDG anchors via cosine
       - hybrid:    sentence-level if explicit SDG marker present, else paper-level

Outputs:
  outputs/06_5_impact/df_claims.parquet         (sentence-level master, all variants as columns)
  outputs/06_5_impact/df_paper_impact_<variant>.parquet  (paper-level summaries, 9 files)
  outputs/06_5_impact/df_corpus_impact_<variant>.csv     (corpus-level positive-claim rates per SDG, 9 files)
  outputs/06_5_impact/cross_variant_agreement.csv        (paper-level cross-variant comparison)
  outputs/06_5_impact/impact_by_cluster_<variant>.csv    (cluster-level summaries, 9 files)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from loguru import logger
from tqdm import tqdm

from .utils import load_anchors, load_config, load_dataframe, save_dataframe


SECTION_NAMES = ["findings", "discussion"]
TAXONOMIES = ["simple", "standard", "granular"]
ATTRIBUTIONS = ["paper", "sentence", "hybrid"]


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_impact_config(pipeline_root: Path) -> dict:
    """Load impact_config.yaml from configs/."""
    p = pipeline_root / "configs" / "impact_config.yaml"
    if not p.exists():
        raise FileNotFoundError(f"impact_config.yaml not found at {p}")
    with open(p) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Sentence segmentation
# ---------------------------------------------------------------------------

def get_sentencizer(use_spacy: bool):
    """Return a function text -> list of sentences."""
    if use_spacy:
        try:
            import spacy
            try:
                nlp = spacy.load("en_core_web_sm", disable=["ner", "tagger", "lemmatizer", "attribute_ruler"])
            except OSError:
                # Fallback: blank pipeline with sentencizer
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")

            def split(text: str) -> list[str]:
                if not text or not text.strip():
                    return []
                doc = nlp(text[:1_000_000])  # spacy default max length
                return [s.text.strip() for s in doc.sents if s.text.strip()]

            return split
        except ImportError:
            logger.warning("spacy not available; using regex sentencizer")

    # Regex fallback
    sent_re = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def split(text: str) -> list[str]:
        if not text or not text.strip():
            return []
        parts = sent_re.split(text.strip())
        return [p.strip() for p in parts if p.strip()]

    return split


# ---------------------------------------------------------------------------
# Pattern compilation
# ---------------------------------------------------------------------------

def compile_patterns(impact_cfg: dict) -> dict:
    """Compile all regex patterns from the impact config once."""
    out = {}

    out["claim_verbs"] = [
        re.compile(r'\b' + p + r'\b', re.IGNORECASE) for p in impact_cfg["claim_verbs"]
    ]
    out["dt_nouns"] = [
        re.compile(p, re.IGNORECASE) for p in impact_cfg["dt_nouns"]
    ]
    out["sustain_nouns"] = [
        re.compile(p, re.IGNORECASE) for p in impact_cfg["sustain_nouns"]
    ]

    out["direction"] = {}
    for direction, sub in impact_cfg["direction_lexicons"].items():
        if direction == "mixed_markers":
            out["mixed_markers"] = [re.compile(p, re.IGNORECASE) for p in sub]
            continue
        out["direction"][direction] = {
            strength: [re.compile(p, re.IGNORECASE) for p in patterns]
            for strength, patterns in sub.items()
        }

    out["sdg_explicit"] = {
        sdg: [re.compile(p, re.IGNORECASE) for p in patterns]
        for sdg, patterns in impact_cfg["sdg_explicit_markers"].items()
    }
    return out


# ---------------------------------------------------------------------------
# Claim filter
# ---------------------------------------------------------------------------

def is_claim(sentence: str, patterns: dict) -> bool:
    """A sentence qualifies as a claim if it contains a causal verb AND a relevant noun."""
    has_verb = any(p.search(sentence) for p in patterns["claim_verbs"])
    if not has_verb:
        return False
    has_dt = any(p.search(sentence) for p in patterns["dt_nouns"])
    has_sustain = any(p.search(sentence) for p in patterns["sustain_nouns"])
    return has_dt or has_sustain


# ---------------------------------------------------------------------------
# Direction classification
# ---------------------------------------------------------------------------

def detect_direction_signals(sentence: str, patterns: dict) -> dict:
    """
    Run all direction patterns against the sentence.
    Returns booleans for each detected signal.
    """
    dir_pats = patterns["direction"]
    return {
        "pos_strong": any(p.search(sentence) for p in dir_pats["positive"]["strong"]),
        "pos_weak": any(p.search(sentence) for p in dir_pats["positive"]["weak"]),
        "pos_generic": any(p.search(sentence) for p in dir_pats["positive"]["generic"]),
        "neg_strong": any(p.search(sentence) for p in dir_pats["negative"]["strong"]),
        "neg_weak": any(p.search(sentence) for p in dir_pats["negative"]["weak"]),
        "neg_generic": any(p.search(sentence) for p in dir_pats["negative"]["generic"]),
        "null_": any(p.search(sentence) for p in dir_pats["null"]["generic"]),
        "conditional": any(p.search(sentence) for p in dir_pats["conditional"]["generic"]),
        "mixed_marker": any(p.search(sentence) for p in patterns["mixed_markers"]),
    }


def classify_direction(signals: dict, taxonomy: str) -> str:
    """
    Classify direction under one of three taxonomies.

    Logic priority (applied in order):
      1. Both positive AND negative present → mixed (or conditional if mixed marker absent)
      2. Null signal present without strong pos/neg → null
      3. Conditional signal present → conditional (standard, granular only)
      4. Strongest available positive → strongly_positive / weakly_positive / positive
      5. Strongest available negative → strongly_negative / weakly_negative / negative
      6. Fallback → null
    """
    has_pos = signals["pos_strong"] or signals["pos_weak"] or signals["pos_generic"]
    has_neg = signals["neg_strong"] or signals["neg_weak"] or signals["neg_generic"]
    has_null = signals["null_"]
    has_cond = signals["conditional"]
    has_mixed = signals["mixed_marker"]

    # Mixed: both positive AND negative present
    if has_pos and has_neg:
        return "mixed"

    # Null detection (only if not strongly positive/negative)
    if has_null and not (signals["pos_strong"] or signals["neg_strong"]):
        return "null"

    # Conditional (standard and granular only)
    if has_cond and taxonomy != "simple":
        # Only treat as conditional if there's a directional claim being conditioned
        if has_pos or has_neg or has_mixed:
            return "conditional"

    # Positive
    if has_pos:
        if taxonomy == "granular":
            if signals["pos_strong"]:
                return "strongly_positive"
            elif signals["pos_weak"]:
                return "weakly_positive"
            else:
                return "weakly_positive"  # generic defaults to weak in granular
        return "positive"

    # Negative
    if has_neg:
        if taxonomy == "granular":
            if signals["neg_strong"]:
                return "strongly_negative"
            elif signals["neg_weak"]:
                return "weakly_negative"
            else:
                return "weakly_negative"
        return "negative"

    # Fallback
    return "null"


# ---------------------------------------------------------------------------
# SDG attribution (sentence-level cosine + explicit-marker hybrid)
# ---------------------------------------------------------------------------

def detect_explicit_sdg(sentence: str, patterns: dict) -> str | None:
    """Return SDG name if any explicit marker matches; else None.
    If multiple match, return the first (in SDG number order)."""
    for sdg in [f"SDG{i}" for i in range(1, 18)]:
        if sdg not in patterns["sdg_explicit"]:
            continue
        for p in patterns["sdg_explicit"][sdg]:
            if p.search(sentence):
                return sdg
    return None


def attribute_sdg_sentence_level(
    sentence_embedding: np.ndarray,
    sdg_anchor_matrix: np.ndarray,
    sdg_names: list[str],
) -> str:
    """Cosine-similarity classification of a single sentence to 17 SDGs."""
    # sentence_embedding: (384,) L2-normalized
    # sdg_anchor_matrix: (17, 384) L2-normalized
    sims = sdg_anchor_matrix @ sentence_embedding
    return sdg_names[int(np.argmax(sims))]


# ---------------------------------------------------------------------------
# Main extraction routine
# ---------------------------------------------------------------------------

def extract_impact_claims(cfg: dict, paths) -> dict[str, pd.DataFrame]:
    """
    Run Module 6.5 end-to-end.

    Returns dict containing the master claims DataFrame and per-variant
    aggregations. All outputs are written to outputs/06_5_impact/.
    """
    out_dir = paths.outputs_dir / "06_5_impact"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load impact config
    impact_cfg = load_impact_config(paths.pipeline_root)
    patterns = compile_patterns(impact_cfg)
    extr_cfg = impact_cfg["extraction"]
    sentencize = get_sentencizer(extr_cfg["use_spacy"])

    # Load source dataframes
    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    # Build paper_id -> dominant_sdg lookup
    paper_to_sdg = dict(zip(df_master["paper_id"], df_master["dominant_sdg"]))
    paper_to_cluster = dict(zip(df_master["paper_id"], df_master.get("cluster", pd.Series(["UNKNOWN"] * len(df_master)))))

    # Embed SDG anchors for sentence-level attribution
    logger.info("Embedding SDG anchors for sentence-level attribution")
    sdg_anchors = load_anchors("sdgs")
    sdg_names = list(sdg_anchors.keys())
    sdg_texts = [a["text"] for a in sdg_anchors.values()]

    from sentence_transformers import SentenceTransformer
    from .embed import resolve_device

    embed_cfg = cfg["embedding"]
    device = resolve_device(embed_cfg["device"])
    model = SentenceTransformer(embed_cfg["model_name"], device=device)
    model.max_seq_length = embed_cfg["max_seq_length"]
    sdg_anchor_matrix = model.encode(
        sdg_texts, batch_size=embed_cfg["batch_size"],
        convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)
    logger.info(f"SDG anchor matrix: {sdg_anchor_matrix.shape}")

    # ---- Pass 1: Extract claim sentences ----
    logger.info("Pass 1: extracting candidate claim sentences from findings + discussion")
    claim_records = []
    for _, row in tqdm(df_documents.iterrows(), total=len(df_documents), desc="Extracting"):
        paper_id = row["paper_id"]
        for section in extr_cfg["source_sections"]:
            text = row.get(section, "")
            if not isinstance(text, str) or not text.strip():
                continue
            for sent in sentencize(text):
                wc = len(sent.split())
                if wc < extr_cfg["min_sentence_length"] or wc > extr_cfg["max_sentence_length"]:
                    continue
                if not is_claim(sent, patterns):
                    continue
                claim_records.append({
                    "paper_id": paper_id,
                    "section": section,
                    "sentence": sent,
                    "word_count": wc,
                })

    df_claims = pd.DataFrame(claim_records)
    logger.info(f"Extracted {len(df_claims)} candidate claim sentences from {df_documents['paper_id'].nunique()} papers")

    if df_claims.empty:
        logger.error("No claims extracted. Check verb/noun lexicons and source sections.")
        return {"claims": df_claims}

    # ---- Pass 2: Direction classification under all 3 taxonomies ----
    logger.info("Pass 2: direction classification (3 taxonomies)")
    for taxonomy in TAXONOMIES:
        logger.info(f"  taxonomy: {taxonomy}")
        directions = []
        for sent in tqdm(df_claims["sentence"], desc=f"  direction/{taxonomy}", leave=False):
            signals = detect_direction_signals(sent, patterns)
            directions.append(classify_direction(signals, taxonomy))
        df_claims[f"direction_{taxonomy}"] = directions

    # ---- Pass 3: SDG attribution under all 3 rules ----
    logger.info("Pass 3: SDG attribution (3 rules)")

    # Paper-level: simple lookup
    df_claims["sdg_paper"] = df_claims["paper_id"].map(paper_to_sdg).fillna("UNKNOWN")

    # Sentence-level: cosine to 17 SDG anchors. We embed all unique sentences in batches.
    logger.info("  attribution: sentence-level (embedding claims)")
    unique_sents = df_claims["sentence"].drop_duplicates().tolist()
    sent_emb_lookup = {}
    BATCH = 256
    for i in tqdm(range(0, len(unique_sents), BATCH), desc="  embedding sents"):
        batch = unique_sents[i:i + BATCH]
        vecs = model.encode(
            batch, batch_size=embed_cfg["batch_size"],
            convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)
        for s, v in zip(batch, vecs):
            sent_emb_lookup[s] = v

    sentence_sdgs = []
    for sent in tqdm(df_claims["sentence"], desc="  sentence-SDG match"):
        emb = sent_emb_lookup[sent]
        sentence_sdgs.append(attribute_sdg_sentence_level(emb, sdg_anchor_matrix, sdg_names))
    df_claims["sdg_sentence"] = sentence_sdgs

    # Hybrid: explicit marker overrides; otherwise sentence-level if confident, else paper-level
    logger.info("  attribution: hybrid (explicit marker > sentence > paper)")
    hybrid_sdgs = []
    for sent, sdg_paper, sdg_sent in zip(
        df_claims["sentence"], df_claims["sdg_paper"], df_claims["sdg_sentence"]
    ):
        explicit = detect_explicit_sdg(sent, patterns)
        if explicit is not None:
            hybrid_sdgs.append(explicit)
        elif pd.notna(sdg_paper) and sdg_paper != "UNKNOWN":
            hybrid_sdgs.append(sdg_paper)
        else:
            hybrid_sdgs.append(sdg_sent)
    df_claims["sdg_hybrid"] = hybrid_sdgs

    # Add cluster (carried from paper)
    df_claims["cluster"] = df_claims["paper_id"].map(paper_to_cluster).fillna("UNKNOWN")

    # ---- Save master claims ----
    save_dataframe(df_claims, out_dir / "df_claims")

    # ---- Pass 4: Per-variant aggregations ----
    logger.info("Pass 4: aggregating to paper, corpus, and cluster levels")
    results = {"claims": df_claims}

    for taxonomy in TAXONOMIES:
        for attribution in ATTRIBUTIONS:
            variant = f"{taxonomy}_{attribution}"
            dir_col = f"direction_{taxonomy}"
            sdg_col = f"sdg_{attribution}"

            # Paper-level summary
            df_paper = (
                df_claims.groupby(["paper_id", sdg_col, dir_col])
                .size()
                .unstack(fill_value=0)
                .reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            df_paper["n_claims_total"] = df_paper.drop(columns=["paper_id", "target_sdg"]).sum(axis=1)
            save_dataframe(df_paper, out_dir / f"df_paper_impact_{variant}")
            results[f"paper_{variant}"] = df_paper

            # Corpus-level: positive-claim rate per SDG
            df_corpus = (
                df_claims.groupby([sdg_col, dir_col]).size().unstack(fill_value=0).reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            dir_cols = [c for c in df_corpus.columns if c != "target_sdg"]
            df_corpus["n_total"] = df_corpus[dir_cols].sum(axis=1)

            # Compute positive_rate (combining strong/weak for granular)
            pos_cols = []
            for c in dir_cols:
                cs = str(c).lower()
                if cs in ("positive", "strongly_positive", "weakly_positive"):
                    pos_cols.append(c)
            neg_cols = []
            for c in dir_cols:
                cs = str(c).lower()
                if cs in ("negative", "strongly_negative", "weakly_negative"):
                    neg_cols.append(c)

            df_corpus["n_positive"] = df_corpus[pos_cols].sum(axis=1) if pos_cols else 0
            df_corpus["n_negative"] = df_corpus[neg_cols].sum(axis=1) if neg_cols else 0
            df_corpus["pct_positive"] = (df_corpus["n_positive"] / df_corpus["n_total"]).round(4)
            df_corpus["pct_negative"] = (df_corpus["n_negative"] / df_corpus["n_total"]).round(4)
            df_corpus.to_csv(out_dir / f"df_corpus_impact_{variant}.csv", index=False)
            results[f"corpus_{variant}"] = df_corpus

            # Cluster-level
            df_cluster = (
                df_claims.groupby(["cluster", sdg_col, dir_col]).size().unstack(fill_value=0).reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            df_cluster.to_csv(out_dir / f"impact_by_cluster_{variant}.csv", index=False)

    # ---- Cross-variant agreement ----
    logger.info("Computing cross-variant agreement at paper level (modal direction)")
    paper_modes = {}
    for taxonomy in TAXONOMIES:
        for attribution in ATTRIBUTIONS:
            variant = f"{taxonomy}_{attribution}"
            dir_col = f"direction_{taxonomy}"
            sdg_col = f"sdg_{attribution}"
            # For each paper, take the modal direction toward the modal SDG
            agg = (
                df_claims.groupby("paper_id")
                .agg(modal_direction=(dir_col, lambda x: x.mode().iloc[0] if len(x) else "none"),
                     modal_sdg=(sdg_col, lambda x: x.mode().iloc[0] if len(x) else "none"))
                .reset_index()
            )
            agg["variant"] = variant
            paper_modes[variant] = agg

    # Combine into wide form
    wide = paper_modes[f"{TAXONOMIES[0]}_{ATTRIBUTIONS[0]}"][["paper_id"]].copy()
    for variant, df in paper_modes.items():
        wide = wide.merge(
            df[["paper_id", "modal_direction", "modal_sdg"]].rename(
                columns={"modal_direction": f"dir_{variant}", "modal_sdg": f"sdg_{variant}"}
            ),
            on="paper_id", how="outer"
        )
    # Direction agreement across all 9 variants
    dir_cols = [c for c in wide.columns if c.startswith("dir_")]
    wide["n_distinct_directions"] = wide[dir_cols].nunique(axis=1)
    wide["all_directions_agree"] = wide["n_distinct_directions"] == 1

    sdg_cols = [c for c in wide.columns if c.startswith("sdg_")]
    wide["n_distinct_sdgs"] = wide[sdg_cols].nunique(axis=1)
    wide["all_sdgs_agree"] = wide["n_distinct_sdgs"] == 1

    wide.to_csv(out_dir / "cross_variant_agreement.csv", index=False)
    n_dir_agree = wide["all_directions_agree"].sum()
    n_sdg_agree = wide["all_sdgs_agree"].sum()
    logger.info(f"Cross-variant: directions agree on {n_dir_agree}/{len(wide)} papers, SDGs agree on {n_sdg_agree}/{len(wide)} papers")

    return results

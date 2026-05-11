"""
Module 6.5 (v3): Impact Claim Extraction — Analytical Pool

Source sections per paper = the analytical pool {results, discussion, conclusion}.
Whichever of these sections are populated for a given paper are concatenated
and scanned for claim sentences. If ALL three are empty, fall back to
full_clean_text. This handles the structural variation across journals:
some papers have separate Results/Discussion/Conclusion; others combine
Results-and-Discussion; others omit Conclusion entirely.

Outputs (unchanged from v2 patch 1.1):
  outputs/06_5_impact/df_claims.parquet
  outputs/06_5_impact/df_paper_impact_<variant>.parquet (9 files)
  outputs/06_5_impact/df_corpus_impact_<variant>.csv (9 files)
  outputs/06_5_impact/cross_variant_agreement.csv
  outputs/06_5_impact/impact_by_cluster_<variant>.csv (9 files)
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


# v3: analytical pool = results + discussion + conclusion
ANALYTICAL_POOL = ["results", "discussion", "conclusion"]
TAXONOMIES = ["simple", "standard", "granular"]
ATTRIBUTIONS = ["paper", "sentence", "hybrid"]


def load_impact_config(pipeline_root: Path) -> dict:
    p = pipeline_root / "configs" / "impact_config.yaml"
    if not p.exists():
        raise FileNotFoundError(f"impact_config.yaml not found at {p}")
    with open(p) as f:
        return yaml.safe_load(f)


def get_sentencizer(use_spacy: bool):
    if use_spacy:
        try:
            import spacy
            try:
                nlp = spacy.load("en_core_web_sm",
                                 disable=["ner", "tagger", "lemmatizer", "attribute_ruler"])
            except OSError:
                nlp = spacy.blank("en")
                nlp.add_pipe("sentencizer")

            def split(text):
                if not text or not text.strip():
                    return []
                doc = nlp(text[:1_000_000])
                return [s.text.strip() for s in doc.sents if s.text.strip()]
            return split
        except ImportError:
            logger.warning("spacy not available; using regex sentencizer")

    sent_re = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def split(text):
        if not text or not text.strip():
            return []
        parts = sent_re.split(text.strip())
        return [p.strip() for p in parts if p.strip()]
    return split


def compile_patterns(impact_cfg):
    out = {}
    out["claim_verbs"] = [re.compile(r'\b' + p + r'\b', re.IGNORECASE) for p in impact_cfg["claim_verbs"]]
    out["dt_nouns"] = [re.compile(p, re.IGNORECASE) for p in impact_cfg["dt_nouns"]]
    out["sustain_nouns"] = [re.compile(p, re.IGNORECASE) for p in impact_cfg["sustain_nouns"]]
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


def is_claim(sentence, patterns):
    if not any(p.search(sentence) for p in patterns["claim_verbs"]):
        return False
    has_dt = any(p.search(sentence) for p in patterns["dt_nouns"])
    has_sus = any(p.search(sentence) for p in patterns["sustain_nouns"])
    return has_dt or has_sus


def detect_direction_signals(sentence, patterns):
    dp = patterns["direction"]
    return {
        "pos_strong": any(p.search(sentence) for p in dp["positive"]["strong"]),
        "pos_weak": any(p.search(sentence) for p in dp["positive"]["weak"]),
        "pos_generic": any(p.search(sentence) for p in dp["positive"]["generic"]),
        "neg_strong": any(p.search(sentence) for p in dp["negative"]["strong"]),
        "neg_weak": any(p.search(sentence) for p in dp["negative"]["weak"]),
        "neg_generic": any(p.search(sentence) for p in dp["negative"]["generic"]),
        "null_": any(p.search(sentence) for p in dp["null"]["generic"]),
        "conditional": any(p.search(sentence) for p in dp["conditional"]["generic"]),
        "mixed_marker": any(p.search(sentence) for p in patterns["mixed_markers"]),
    }


def classify_direction(signals, taxonomy):
    has_pos = signals["pos_strong"] or signals["pos_weak"] or signals["pos_generic"]
    has_neg = signals["neg_strong"] or signals["neg_weak"] or signals["neg_generic"]
    if has_pos and has_neg:
        return "mixed"
    if signals["null_"] and not (signals["pos_strong"] or signals["neg_strong"]):
        return "null"
    if signals["conditional"] and taxonomy != "simple":
        if has_pos or has_neg or signals["mixed_marker"]:
            return "conditional"
    if has_pos:
        if taxonomy == "granular":
            if signals["pos_strong"]:
                return "strongly_positive"
            return "weakly_positive"
        return "positive"
    if has_neg:
        if taxonomy == "granular":
            if signals["neg_strong"]:
                return "strongly_negative"
            return "weakly_negative"
        return "negative"
    return "null"


def detect_explicit_sdg(sentence, patterns):
    for sdg in [f"SDG{i}" for i in range(1, 18)]:
        if sdg not in patterns["sdg_explicit"]:
            continue
        for p in patterns["sdg_explicit"][sdg]:
            if p.search(sentence):
                return sdg
    return None


def attribute_sdg_sentence_level(sentence_embedding, sdg_anchor_matrix, sdg_names):
    sims = sdg_anchor_matrix @ sentence_embedding
    return sdg_names[int(np.argmax(sims))]


def extract_impact_claims(cfg, paths):
    out_dir = paths.outputs_dir / "06_5_impact"
    out_dir.mkdir(parents=True, exist_ok=True)

    impact_cfg = load_impact_config(paths.pipeline_root)
    patterns = compile_patterns(impact_cfg)
    extr_cfg = impact_cfg["extraction"]
    sentencize = get_sentencizer(extr_cfg["use_spacy"])

    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    paper_to_sdg = dict(zip(df_master["paper_id"], df_master["dominant_sdg"]))
    paper_to_cluster = dict(zip(df_master["paper_id"], df_master.get("cluster", pd.Series(["UNKNOWN"] * len(df_master)))))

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

    # ---- Pass 1: Extract claims from analytical pool ----
    logger.info(f"Pass 1: extracting claims from analytical pool {ANALYTICAL_POOL}")
    claim_records = []
    n_with_pool = 0
    n_used_fallback = 0
    n_skipped = 0

    for _, row in tqdm(df_documents.iterrows(), total=len(df_documents), desc="Extracting"):
        paper_id = row["paper_id"]

        # Build analytical pool for this paper
        pool_texts = []
        for section in ANALYTICAL_POOL:
            t = row.get(section, "")
            if isinstance(t, str) and t.strip():
                pool_texts.append((section, t))

        if pool_texts:
            n_with_pool += 1
            sources = pool_texts
        else:
            # Fallback to full_clean_text
            full_text = row.get("full_clean_text", "")
            if not isinstance(full_text, str) or not full_text.strip():
                n_skipped += 1
                continue
            n_used_fallback += 1
            sources = [("fallback_full_text", full_text)]

        for section_label, text in sources:
            for sent in sentencize(text):
                wc = len(sent.split())
                if wc < extr_cfg["min_sentence_length"] or wc > extr_cfg["max_sentence_length"]:
                    continue
                if not is_claim(sent, patterns):
                    continue
                claim_records.append({
                    "paper_id": paper_id,
                    "section": section_label,
                    "sentence": sent,
                    "word_count": wc,
                })

    df_claims = pd.DataFrame(claim_records)
    logger.info(
        f"Pass 1 complete: {len(df_claims)} claims from "
        f"{df_claims['paper_id'].nunique() if not df_claims.empty else 0} papers"
    )
    logger.info(f"  Papers using analytical pool:        {n_with_pool}")
    logger.info(f"  Papers using full_clean_text fallback: {n_used_fallback}")
    logger.info(f"  Papers skipped (no text):              {n_skipped}")

    if df_claims.empty:
        logger.error("No claims extracted.")
        return {"claims": df_claims}

    source_breakdown = df_claims["section"].value_counts()
    logger.info(f"Claim source distribution:\n{source_breakdown}")

    # ---- Pass 2: Direction classification ----
    logger.info("Pass 2: direction classification (3 taxonomies)")
    for taxonomy in TAXONOMIES:
        logger.info(f"  taxonomy: {taxonomy}")
        directions = []
        for sent in tqdm(df_claims["sentence"], desc=f"  direction/{taxonomy}", leave=False):
            signals = detect_direction_signals(sent, patterns)
            directions.append(classify_direction(signals, taxonomy))
        df_claims[f"direction_{taxonomy}"] = directions

    # ---- Pass 3: SDG attribution ----
    logger.info("Pass 3: SDG attribution (3 rules)")
    df_claims["sdg_paper"] = df_claims["paper_id"].map(paper_to_sdg).fillna("UNKNOWN")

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

    df_claims["cluster"] = df_claims["paper_id"].map(paper_to_cluster).fillna("UNKNOWN")
    save_dataframe(df_claims, out_dir / "df_claims")

    # ---- Pass 4: Aggregations ----
    logger.info("Pass 4: aggregating to paper, corpus, and cluster levels")
    results = {"claims": df_claims}

    for taxonomy in TAXONOMIES:
        for attribution in ATTRIBUTIONS:
            variant = f"{taxonomy}_{attribution}"
            dir_col = f"direction_{taxonomy}"
            sdg_col = f"sdg_{attribution}"

            df_paper = (
                df_claims.groupby(["paper_id", sdg_col, dir_col])
                .size().unstack(fill_value=0).reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            df_paper["n_claims_total"] = df_paper.drop(columns=["paper_id", "target_sdg"]).sum(axis=1)
            save_dataframe(df_paper, out_dir / f"df_paper_impact_{variant}")
            results[f"paper_{variant}"] = df_paper

            df_corpus = (
                df_claims.groupby([sdg_col, dir_col]).size().unstack(fill_value=0).reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            dir_cols = [c for c in df_corpus.columns if c != "target_sdg"]
            df_corpus["n_total"] = df_corpus[dir_cols].sum(axis=1)
            pos_cols = [c for c in dir_cols if str(c).lower() in ("positive", "strongly_positive", "weakly_positive")]
            neg_cols = [c for c in dir_cols if str(c).lower() in ("negative", "strongly_negative", "weakly_negative")]
            df_corpus["n_positive"] = df_corpus[pos_cols].sum(axis=1) if pos_cols else 0
            df_corpus["n_negative"] = df_corpus[neg_cols].sum(axis=1) if neg_cols else 0
            df_corpus["pct_positive"] = (df_corpus["n_positive"] / df_corpus["n_total"]).round(4)
            df_corpus["pct_negative"] = (df_corpus["n_negative"] / df_corpus["n_total"]).round(4)
            df_corpus.to_csv(out_dir / f"df_corpus_impact_{variant}.csv", index=False)
            results[f"corpus_{variant}"] = df_corpus

            df_cluster = (
                df_claims.groupby(["cluster", sdg_col, dir_col]).size().unstack(fill_value=0).reset_index()
                .rename(columns={sdg_col: "target_sdg"})
            )
            df_cluster.to_csv(out_dir / f"impact_by_cluster_{variant}.csv", index=False)

    # ---- Cross-variant agreement ----
    logger.info("Computing cross-variant agreement at paper level")
    paper_modes = {}
    for taxonomy in TAXONOMIES:
        for attribution in ATTRIBUTIONS:
            variant = f"{taxonomy}_{attribution}"
            dir_col = f"direction_{taxonomy}"
            sdg_col = f"sdg_{attribution}"
            agg = (
                df_claims.groupby("paper_id")
                .agg(modal_direction=(dir_col, lambda x: x.mode().iloc[0] if len(x) else "none"),
                     modal_sdg=(sdg_col, lambda x: x.mode().iloc[0] if len(x) else "none"))
                .reset_index()
            )
            agg["variant"] = variant
            paper_modes[variant] = agg

    wide = paper_modes[f"{TAXONOMIES[0]}_{ATTRIBUTIONS[0]}"][["paper_id"]].copy()
    for variant, df in paper_modes.items():
        wide = wide.merge(
            df[["paper_id", "modal_direction", "modal_sdg"]].rename(
                columns={"modal_direction": f"dir_{variant}", "modal_sdg": f"sdg_{variant}"}
            ),
            on="paper_id", how="outer"
        )
    dir_cols = [c for c in wide.columns if c.startswith("dir_")]
    wide["n_distinct_directions"] = wide[dir_cols].nunique(axis=1)
    wide["all_directions_agree"] = wide["n_distinct_directions"] == 1

    sdg_cols = [c for c in wide.columns if c.startswith("sdg_")]
    wide["n_distinct_sdgs"] = wide[sdg_cols].nunique(axis=1)
    wide["all_sdgs_agree"] = wide["n_distinct_sdgs"] == 1

    def to_family(d):
        d = str(d).lower()
        if "positive" in d:
            return "positive_family"
        if "negative" in d:
            return "negative_family"
        return d
    for c in dir_cols:
        wide[f"{c}_family"] = wide[c].apply(to_family)
    family_cols = [f"{c}_family" for c in dir_cols]
    wide["n_distinct_dir_families"] = wide[family_cols].nunique(axis=1)
    wide["all_dir_families_agree"] = wide["n_distinct_dir_families"] == 1

    wide.to_csv(out_dir / "cross_variant_agreement.csv", index=False)
    n_dir_strict = wide["all_directions_agree"].sum()
    n_dir_family = wide["all_dir_families_agree"].sum()
    n_sdg_agree = wide["all_sdgs_agree"].sum()
    logger.info(f"Cross-variant: strict-direction agree on {n_dir_strict}/{len(wide)}")
    logger.info(f"Cross-variant: direction-family agree on {n_dir_family}/{len(wide)}")
    logger.info(f"Cross-variant: SDG agree on {n_sdg_agree}/{len(wide)}")

    return results

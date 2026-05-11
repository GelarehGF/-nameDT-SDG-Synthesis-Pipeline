"""
Modules 4, 5, 6 (v3): Document Classification with Three Modes — 6 sections.

Same three-mode framework as v2, updated for the 6-section schema:
   abstract, introduction, methodology, results, discussion, conclusion

Outputs (unchanged structure, 9 files per anchor type):
  04_theory_classification/df_theory_<mode>.{parquet,csv}
  05_sdg_classification/df_sdg_<mode>.{parquet,csv}
  06_outcome_tech/df_outcome_<mode>.{parquet,csv}
  06_outcome_tech/df_technology_<mode>.{parquet,csv}
  + agreement_<anchor_type>.csv per anchor type
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from .utils import load_anchors, load_dataframe, save_dataframe


# v3: 6 sections
SECTION_NAMES = ["abstract", "introduction", "methodology", "results", "discussion", "conclusion"]
MODES = ["section_weighted", "section_restricted", "claim_verified"]


# ---------------------------------------------------------------------------
# Anchor embedding (unchanged)
# ---------------------------------------------------------------------------

def embed_anchors(anchor_dict: dict[str, str], cfg: dict) -> tuple[list[str], np.ndarray]:
    from sentence_transformers import SentenceTransformer
    from .embed import resolve_device

    embed_cfg = cfg["embedding"]
    device = resolve_device(embed_cfg["device"])
    model = SentenceTransformer(embed_cfg["model_name"], device=device)
    model.max_seq_length = embed_cfg["max_seq_length"]

    names = list(anchor_dict.keys())
    texts = [anchor_dict[n] for n in names]
    vectors = model.encode(
        texts, batch_size=embed_cfg["batch_size"],
        show_progress_bar=False, convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    return names, vectors


def compute_per_section_similarity(section_data, anchor_matrix):
    return {s: section_data[f"vectors_{s}"] @ anchor_matrix.T for s in SECTION_NAMES}


# ---------------------------------------------------------------------------
# Mode A: section_weighted
# ---------------------------------------------------------------------------

def classify_section_weighted(per_section_sims, section_present, weights):
    n_papers, n_anchors = next(iter(per_section_sims.values())).shape
    weighted_sum = np.zeros((n_papers, n_anchors), dtype=np.float32)
    weight_total = np.zeros(n_papers, dtype=np.float32)
    for s in SECTION_NAMES:
        w = float(weights.get(s, 0.0))
        if w == 0.0:
            continue
        present = section_present[s].astype(np.float32)
        w_paper = w * present
        weighted_sum += per_section_sims[s] * w_paper[:, None]
        weight_total += w_paper
    weight_total[weight_total == 0] = 1.0
    return weighted_sum / weight_total[:, None]


# ---------------------------------------------------------------------------
# Mode B: section_restricted
# ---------------------------------------------------------------------------

def classify_section_restricted(per_section_sims, section_present, allowed_sections):
    weights = {s: (1.0 if s in allowed_sections else 0.0) for s in SECTION_NAMES}
    return classify_section_weighted(per_section_sims, section_present, weights)


# ---------------------------------------------------------------------------
# Mode C: claim_verified
# ---------------------------------------------------------------------------

def _compile_verb_patterns(verb_patterns):
    return [re.compile(p, re.IGNORECASE) for p in verb_patterns]


def _verify_claim_for_anchor(anchor_name, anchor_keywords, verification_text,
                              compiled_verbs, proximity_window=200):
    if not verification_text or not compiled_verbs or not anchor_keywords:
        return False
    text_lower = verification_text.lower()
    keyword_positions = []
    for kw in anchor_keywords:
        kw_lower = kw.lower()
        pos = 0
        while True:
            idx = text_lower.find(kw_lower, pos)
            if idx == -1:
                break
            keyword_positions.append(idx)
            pos = idx + 1
    if not keyword_positions:
        return False
    for verb_pat in compiled_verbs:
        for m in verb_pat.finditer(verification_text):
            verb_pos = m.start()
            for kw_pos in keyword_positions:
                if abs(verb_pos - kw_pos) <= proximity_window:
                    return True
    return False


def _build_anchor_keywords(anchor_dict):
    keywords = {}
    for name, text_or_dict in anchor_dict.items():
        if isinstance(text_or_dict, dict):
            text = text_or_dict.get("text", "")
            title = text_or_dict.get("title", "")
        else:
            text = text_or_dict
            title = ""
        kws = [name.replace("_", " ")]
        if title:
            kws.append(title)
        aliases = {
            "TAM": ["technology acceptance model", "perceived usefulness", "perceived ease of use"],
            "UTAUT": ["unified theory of acceptance", "performance expectancy", "effort expectancy"],
            "TOE": ["technology-organization-environment", "technology organization environment", "TOE framework"],
            "RBV": ["resource-based view", "resource based view", "VRIN", "valuable rare inimitable"],
            "Dynamic_Capabilities": ["dynamic capabilities", "sensing seizing", "capability reconfiguration"],
            "IDT": ["innovation diffusion", "diffusion of innovation", "rogers"],
            "Stakeholder_Theory": ["stakeholder theory", "stakeholder engagement", "stakeholder salience"],
            "STS": ["socio-technical", "sociotechnical", "joint optimization"],
            "Just_Digital": ["digital justice", "design justice", "algorithmic justice", "data justice"],
        }
        if name in aliases:
            kws.extend(aliases[name])
        sdg_match = re.match(r"^SDG(\d+)$", name)
        if sdg_match:
            num = sdg_match.group(1)
            kws.extend([f"SDG {num}", f"SDG-{num}", f"SDG{num}", f"goal {num}"])
        keywords[name] = kws
    return keywords


def classify_claim_verified(base_assignments, anchor_names, anchor_keywords,
                             df_documents, cfg, label_prefix):
    cv_cfg = cfg["classification"]["claim_verified"]
    k = cv_cfg["top_k_candidates"]
    verification_sections = cv_cfg["verification_sections"]
    fallback = cv_cfg["fallback_to_base"]
    verb_patterns = cv_cfg["application_verbs"].get(label_prefix, [])
    compiled_verbs = _compile_verb_patterns(verb_patterns)

    df_doc_indexed = df_documents.set_index("paper_id")
    verification_texts = {}
    for pid in df_doc_indexed.index:
        parts = []
        for s in verification_sections:
            if s in df_doc_indexed.columns:
                t = df_doc_indexed.loc[pid, s]
                if isinstance(t, str) and t.strip():
                    parts.append(t)
        verification_texts[pid] = " ".join(parts)

    sim_cols = anchor_names
    base_sims = base_assignments[sim_cols].to_numpy()
    order = np.argsort(-base_sims, axis=1)

    verified_labels = []
    verification_status = []
    for row_idx, pid in enumerate(base_assignments["paper_id"]):
        verif_text = verification_texts.get(pid, "")
        chosen = None
        for rank in range(min(k, len(anchor_names))):
            cand_idx = order[row_idx, rank]
            cand_name = anchor_names[cand_idx]
            if _verify_claim_for_anchor(
                cand_name, anchor_keywords.get(cand_name, []),
                verif_text, compiled_verbs,
            ):
                chosen = (cand_name, "verified", rank)
                break
        if chosen is None:
            if fallback:
                top_name = anchor_names[order[row_idx, 0]]
                chosen = (top_name, "fallback_no_verification", 0)
            else:
                chosen = ("UNVERIFIED", "no_match", -1)
        verified_labels.append(chosen[0])
        verification_status.append(chosen[1])

    df = base_assignments.copy()
    df[f"dominant_{label_prefix}"] = verified_labels
    df[f"{label_prefix}_verification_status"] = verification_status
    return df


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def build_assignment_df(sims, paper_ids, anchor_names, label_prefix):
    df = pd.DataFrame(sims, columns=anchor_names)
    df.insert(0, "paper_id", paper_ids)
    sorted_idx = np.argsort(-sims, axis=1)
    dominant_idx = sorted_idx[:, 0]
    second_idx = sorted_idx[:, 1] if sims.shape[1] > 1 else dominant_idx
    df[f"dominant_{label_prefix}"] = [anchor_names[i] for i in dominant_idx]
    df[f"secondary_{label_prefix}"] = [anchor_names[i] for i in second_idx]
    df[f"{label_prefix}_top_sim"] = sims[np.arange(len(sims)), dominant_idx]
    df[f"{label_prefix}_margin"] = (
        sims[np.arange(len(sims)), dominant_idx] - sims[np.arange(len(sims)), second_idx]
    )
    return df


def cross_mode_agreement(dfs, label_col):
    mode_names = list(dfs.keys())
    base = dfs[mode_names[0]][["paper_id", label_col]].rename(
        columns={label_col: f"{label_col}_{mode_names[0]}"}
    )
    for m in mode_names[1:]:
        col = dfs[m][["paper_id", label_col]].rename(columns={label_col: f"{label_col}_{m}"})
        base = base.merge(col, on="paper_id", how="outer")
    cols = [f"{label_col}_{m}" for m in mode_names]
    base["all_modes_agree"] = base[cols].nunique(axis=1) == 1
    base["mode_agreement_count"] = base[cols].nunique(axis=1)
    return base


def classify_anchor_type_three_modes(label_prefix, anchor_dict_raw, paths, cfg):
    anchor_text_dict = {}
    for k, v in anchor_dict_raw.items():
        if isinstance(v, dict):
            anchor_text_dict[k] = v.get("text", "")
        else:
            anchor_text_dict[k] = v

    anchor_names, anchor_matrix = embed_anchors(anchor_text_dict, cfg)
    logger.info(f"[{label_prefix}] Embedded {len(anchor_names)} anchors")

    npz_path = paths.outputs_dir / "03_embeddings" / "section_embeddings.npz"
    section_data = np.load(npz_path, allow_pickle=True)
    paper_ids = list(section_data["paper_ids"])

    per_section_sims = {}
    section_present = {}
    for s in SECTION_NAMES:
        per_section_sims[s] = section_data[f"vectors_{s}"] @ anchor_matrix.T
        section_present[s] = section_data[f"section_present_{s}"]

    weights_a = cfg["classification"]["section_weighted"][label_prefix]
    sims_a = classify_section_weighted(per_section_sims, section_present, weights_a)
    df_a = build_assignment_df(sims_a, paper_ids, anchor_names, label_prefix)

    allowed = cfg["classification"]["section_restricted"][label_prefix]
    sims_b = classify_section_restricted(per_section_sims, section_present, allowed)
    df_b = build_assignment_df(sims_b, paper_ids, anchor_names, label_prefix)

    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    anchor_keywords = _build_anchor_keywords(anchor_dict_raw)
    df_c = classify_claim_verified(
        base_assignments=df_a, anchor_names=anchor_names,
        anchor_keywords=anchor_keywords, df_documents=df_documents,
        cfg=cfg, label_prefix=label_prefix,
    )

    return {"section_weighted": df_a, "section_restricted": df_b, "claim_verified": df_c}


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def classify_theories(cfg, paths):
    out_dir = paths.outputs_dir / "04_theory_classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    theories = load_anchors("theories")
    dfs = classify_anchor_type_three_modes("theory", theories, paths, cfg)
    for mode, df in dfs.items():
        save_dataframe(df, out_dir / f"df_theory_{mode}")
        logger.info(f"[theory/{mode}] distribution:\n{df['dominant_theory'].value_counts()}")
    agreement = cross_mode_agreement(dfs, label_col="dominant_theory")
    agreement.to_csv(out_dir / "agreement_theory.csv", index=False)
    n_agree = agreement["all_modes_agree"].sum()
    logger.info(f"[theory] all 3 modes agree on {n_agree}/{len(agreement)} papers")
    return dfs


def classify_sdgs(cfg, paths):
    out_dir = paths.outputs_dir / "05_sdg_classification"
    out_dir.mkdir(parents=True, exist_ok=True)
    sdgs = load_anchors("sdgs")
    dfs = classify_anchor_type_three_modes("sdg", sdgs, paths, cfg)
    for mode, df in dfs.items():
        save_dataframe(df, out_dir / f"df_sdg_{mode}")
        logger.info(f"[sdg/{mode}] distribution:\n{df['dominant_sdg'].value_counts().sort_index()}")
    agreement = cross_mode_agreement(dfs, label_col="dominant_sdg")
    agreement.to_csv(out_dir / "agreement_sdg.csv", index=False)
    n_agree = agreement["all_modes_agree"].sum()
    logger.info(f"[sdg] all 3 modes agree on {n_agree}/{len(agreement)} papers")
    return dfs


def classify_outcomes_technologies(cfg, paths):
    out_dir = paths.outputs_dir / "06_outcome_tech"
    out_dir.mkdir(parents=True, exist_ok=True)
    ot = load_anchors("outcomes_technologies")

    dfs_o = classify_anchor_type_three_modes("outcome", ot["outcomes"], paths, cfg)
    for mode, df in dfs_o.items():
        save_dataframe(df, out_dir / f"df_outcome_{mode}")
        logger.info(f"[outcome/{mode}] distribution:\n{df['dominant_outcome'].value_counts()}")
    agreement_o = cross_mode_agreement(dfs_o, label_col="dominant_outcome")
    agreement_o.to_csv(out_dir / "agreement_outcome.csv", index=False)

    dfs_t = classify_anchor_type_three_modes("technology", ot["technologies"], paths, cfg)
    for mode, df in dfs_t.items():
        save_dataframe(df, out_dir / f"df_technology_{mode}")
        logger.info(f"[technology/{mode}] distribution:\n{df['dominant_technology'].value_counts()}")
    agreement_t = cross_mode_agreement(dfs_t, label_col="dominant_technology")
    agreement_t.to_csv(out_dir / "agreement_technology.csv", index=False)

    return dfs_o, dfs_t

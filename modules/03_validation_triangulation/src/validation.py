"""
Module 10 v3: Validation Pipeline (ASYMMETRIC CODING + null-string preserved)

PATCH NOTES (v3):
  ASYMMETRIC CODING SUPPORT (NEW)
    Adds support for asymmetric inter-rater design:
      - Rater A (lead author) codes ALL 200 papers
      - Rater B (second rater) codes a 75-paper OVERLAP SUBSET (stratified)
    This reduces second-rater burden from ~25-30 hours to ~8-10 hours,
    enabling co-author solicitation when full RA budget unavailable.

    Cohen's kappa is computed only on the 75 overlap papers.
    Algorithmic classification metrics (precision/recall vs Rater A) are
    computed on all 200 papers.

  PATCH NOTES (v2.1, retained):
    null-string preservation in CSV round-trip
  PATCH NOTES (v2, retained):
    Abstract preview fallback chain (100% coverage)
    V3 null-class inclusion (5 direction classes)

Implements three validation studies for top-tier journal submission.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from .utils import load_dataframe


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]
THEORY_OPTIONS = [
    "TAM", "UTAUT", "TOE", "RBV", "Dynamic_Capabilities",
    "IDT", "Stakeholder_Theory", "STS", "Just_Digital",
]
DIRECTION_OPTIONS = ["positive", "negative", "null", "conditional", "mixed"]


# ---------------------------------------------------------------------------
# VALIDATION 1 — Stratified Sampling for Inter-Rater Reliability
# ---------------------------------------------------------------------------

def v1_generate_stratified_sample(paths, n_per_sdg=12, seed=42):
    """Stratified random sample of papers for manual coding.

    UNCHANGED FROM v1 — the 204 sampled paper_ids stay identical (seed=42).
    """
    out_dir = paths.outputs_dir / "10_validation" / "sampling"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    rng = np.random.default_rng(seed)
    sample_rows = []
    for sdg in SDG_ORDER:
        pool = df_master[df_master["dominant_sdg"] == sdg]
        if len(pool) == 0:
            logger.warning(f"[V1] No papers for {sdg}; skipping")
            continue
        take = min(n_per_sdg, len(pool))
        idxs = rng.choice(pool.index, size=take, replace=False)
        sampled = df_master.loc[idxs].copy()
        sample_rows.append(sampled)

    df_sample = pd.concat(sample_rows, ignore_index=True)
    df_sample = df_sample.sample(frac=1, random_state=seed).reset_index(drop=True)

    cols_to_keep = [
        "paper_id", "dominant_sdg", "secondary_sdg",
        "dominant_theory", "secondary_theory",
        "dominant_outcome", "dominant_technology",
        "cluster",
    ]
    cols_present = [c for c in cols_to_keep if c in df_sample.columns]
    df_sample = df_sample[cols_present]

    df_sample.to_csv(out_dir / "v1_paper_sample_200.csv", index=False)
    logger.info(f"[V1] Stratified sample: {len(df_sample)} papers across {df_sample['dominant_sdg'].nunique()} SDGs")
    return df_sample


def v1_generate_coding_templates(paths, df_sample, preview_chars=400):
    """Generate blank CSV templates for raters A and B.

    PATCHED v2: Abstract preview now uses fallback chain to achieve 100% coverage.

    Fallback order:
      1. abstract (full content)
      2. introduction (first preview_chars characters) -- if abstract empty
      3. full_clean_text (first preview_chars characters) -- if both above empty

    A new column 'preview_source' indicates which field was used so raters can
    interpret the preview correctly.
    """
    out_dir = paths.outputs_dir / "10_validation" / "sampling"

    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")

    # Merge sample with full document text
    df_with_text = df_sample.merge(
        df_documents[["paper_id", "abstract", "introduction", "full_clean_text"]],
        on="paper_id",
        how="left",
    )

    def _is_substantive(s, min_chars=20):
        """Check if a string field has substantive content (not None, empty, or whitespace)."""
        if pd.isna(s):
            return False
        s = str(s).strip()
        return len(s) >= min_chars

    def _build_preview(row):
        """Apply fallback chain and return (preview_text, source_label)."""
        abstract = row.get("abstract")
        if _is_substantive(abstract):
            text = str(abstract).strip()
            return text[:preview_chars], "abstract"

        intro = row.get("introduction")
        if _is_substantive(intro):
            text = str(intro).strip()
            return text[:preview_chars], "introduction[:400]"

        full = row.get("full_clean_text")
        if _is_substantive(full):
            text = str(full).strip()
            return text[:preview_chars], "full_text[:400]"

        return "", "NONE_AVAILABLE"

    previews = df_with_text.apply(_build_preview, axis=1, result_type="expand")
    previews.columns = ["abstract_preview", "preview_source"]
    df_with_text = pd.concat([df_with_text, previews], axis=1)

    # Coverage statistics (logged for transparency)
    source_counts = df_with_text["preview_source"].value_counts()
    logger.info("[V1-PATCH] Preview coverage by source:")
    for src, cnt in source_counts.items():
        logger.info(f"  {src:25s}: {cnt:3d}/{len(df_with_text)} ({cnt/len(df_with_text)*100:.1f}%)")
    n_filled = (df_with_text["preview_source"] != "NONE_AVAILABLE").sum()
    logger.info(f"[V1-PATCH] Total preview coverage: {n_filled}/{len(df_with_text)} ({n_filled/len(df_with_text)*100:.1f}%)")

    template_cols = {
        "paper_id": df_with_text["paper_id"],
        "preview_source": df_with_text["preview_source"],
        "abstract_preview": df_with_text["abstract_preview"],
        "rater_dominant_sdg": "",
        "rater_secondary_sdg": "",
        "rater_dominant_theory": "",
        "rater_dominant_outcome_direction": "",
        "rater_confidence_1to5": "",
        "rater_notes": "",
    }
    df_template = pd.DataFrame(template_cols)

    df_template.to_csv(out_dir / "v1_coding_template_rater_A.csv", index=False)
    df_template.to_csv(out_dir / "v1_coding_template_rater_B.csv", index=False)
    logger.info("[V1] Generated blank coding templates for raters A and B (with fallback previews)")


def v1_generate_overlap_subset(paths, df_sample, n_overlap=75, seed=42):
    """ASYMMETRIC CODING SUPPORT (v3): generate a 75-paper overlap subset for Rater B.

    Rater A (lead author) codes all 204 papers.
    Rater B codes only this 75-paper subset to enable kappa computation.

    The subset is stratified across SDGs to preserve representativeness.
    With 17 SDGs and 75 papers, this works out to ~4-5 papers per SDG
    (we take 4 per SDG for SDGs 1-13 = 52 papers, then 5+5+6+7 from
    largest clusters to reach 75 = NOT exactly that, the actual logic
    is: floor(75/17) = 4 per SDG = 68 base, plus 7 extras drawn from
    the SDGs with largest pools).

    The 75 overlap papers are a SUBSET of the 204 already in df_sample —
    NOT a new random sample. This means Rater A's coding of these 75
    papers is automatically usable for kappa once Rater B completes.
    """
    out_dir = paths.outputs_dir / "10_validation" / "sampling"

    rng = np.random.default_rng(seed)
    base_per_sdg = n_overlap // len(SDG_ORDER)  # 4 per SDG
    extras = n_overlap - (base_per_sdg * len(SDG_ORDER))  # 7 extras

    overlap_rows = []
    sdg_pools = {}
    for sdg in SDG_ORDER:
        pool = df_sample[df_sample["dominant_sdg"] == sdg]
        if len(pool) == 0:
            continue
        take = min(base_per_sdg, len(pool))
        idxs = rng.choice(pool.index, size=take, replace=False)
        overlap_rows.append(df_sample.loc[idxs])
        # Save remaining pool for extras assignment below
        remaining = pool.drop(index=idxs)
        sdg_pools[sdg] = remaining

    # Assign 'extras' across SDGs with largest remaining pools
    while extras > 0:
        # Find SDG with largest remaining pool that has at least 1 paper left
        candidates = [(sdg, len(pool)) for sdg, pool in sdg_pools.items() if len(pool) > 0]
        if not candidates:
            break
        candidates.sort(key=lambda x: -x[1])
        chosen_sdg = candidates[0][0]
        pool = sdg_pools[chosen_sdg]
        idx = rng.choice(pool.index, size=1, replace=False)
        overlap_rows.append(df_sample.loc[idx])
        sdg_pools[chosen_sdg] = pool.drop(index=idx)
        extras -= 1

    df_overlap = pd.concat(overlap_rows, ignore_index=True)
    df_overlap = df_overlap.sample(frac=1, random_state=seed).reset_index(drop=True)

    actual_n = len(df_overlap)
    logger.info(f"[V1-OVERLAP] Generated {actual_n}-paper overlap subset for Rater B")
    logger.info("[V1-OVERLAP] Per-SDG distribution in overlap:")
    for sdg, count in df_overlap["dominant_sdg"].value_counts().sort_index().items():
        logger.info(f"  {sdg:10s}: {count}")

    # Build the rater B template using the same fallback preview logic
    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    df_with_text = df_overlap.merge(
        df_documents[["paper_id", "abstract", "introduction", "full_clean_text"]],
        on="paper_id", how="left",
    )

    def _is_substantive(s, min_chars=20):
        if pd.isna(s):
            return False
        return len(str(s).strip()) >= min_chars

    def _build_preview(row):
        for source_name, source_label, slice_chars in [
            ("abstract", "abstract", None),
            ("introduction", "introduction[:400]", 400),
            ("full_clean_text", "full_text[:400]", 400),
        ]:
            val = row.get(source_name)
            if _is_substantive(val):
                text = str(val).strip()
                if slice_chars:
                    text = text[:slice_chars]
                return text, source_label
        return "", "NONE_AVAILABLE"

    previews = df_with_text.apply(_build_preview, axis=1, result_type="expand")
    previews.columns = ["abstract_preview", "preview_source"]
    df_with_text = pd.concat([df_with_text, previews], axis=1)

    # Save the overlap template (will replace generic rater B template)
    template_b_overlap = pd.DataFrame({
        "paper_id": df_with_text["paper_id"],
        "preview_source": df_with_text["preview_source"],
        "abstract_preview": df_with_text["abstract_preview"],
        "rater_dominant_sdg": "",
        "rater_secondary_sdg": "",
        "rater_dominant_theory": "",
        "rater_dominant_outcome_direction": "",
        "rater_confidence_1to5": "",
        "rater_notes": "",
    })

    # Replace the generic rater B template with the overlap-only version
    overlap_template_path = out_dir / "v1_coding_template_rater_B.csv"
    template_b_overlap.to_csv(overlap_template_path, index=False)

    # Also save a list of the overlap paper IDs for later kappa scoring
    pd.DataFrame({"paper_id": df_overlap["paper_id"]}).to_csv(
        out_dir / "v1_overlap_paper_ids.csv", index=False
    )

    logger.info(f"[V1-OVERLAP] Saved Rater B overlap template ({actual_n} papers)")
    logger.info(f"[V1-OVERLAP] Saved overlap paper ID manifest")
    return df_overlap


def v1_write_coding_instructions(paths):
    """Coding instructions for human raters (PATCHED v2 — adds preview_source explanation)."""
    out_dir = paths.outputs_dir / "10_validation" / "sampling"
    instructions = """# Inter-Rater Coding Instructions — DT-SDG Synthesis Validation

You are coding 200 papers for the DT-SDG synthesis paper validation study.
Each paper requires four classifications, plus a confidence rating.

## How to Code

Open `v1_coding_template_rater_A.csv` (or B) in Excel or Google Sheets.
For each row, fill in the rater_* columns based on reading the paper.

You may use the `abstract_preview` column as a quick reference. The
`preview_source` column tells you what kind of preview you're reading:

  - "abstract" = full abstract text (most informative)
  - "introduction[:400]" = first 400 characters of the introduction
    (when abstract was unavailable)
  - "full_text[:400]" = first 400 characters of the full text
    (when neither abstract nor introduction was extracted)
  - "NONE_AVAILABLE" = no preview text could be retrieved
    (please retrieve the full PDF to read this paper)

For disputed or unclear cases, please retrieve the full paper PDF
(filenames match `paper_id`).

## The 4 Classifications

### 1. rater_dominant_sdg

Which SDG does this paper most centrally address?

Allowed values: SDG1, SDG2, SDG3, ..., SDG17

Pick the SDG that the paper's research question, data, or empirical
focus most directly engages. If the paper studies multiple SDGs, pick
the most central one based on emphasis in the abstract, hypotheses,
and conclusions.

### 2. rater_secondary_sdg

A secondary SDG if clearly present (otherwise leave blank).

### 3. rater_dominant_theory

Which theoretical framework most centrally guides this paper?

Allowed values:
  TAM, UTAUT, TOE, RBV, Dynamic_Capabilities,
  IDT, Stakeholder_Theory, STS, Just_Digital, OTHER, NONE

Use OTHER if the paper applies a recognizable theory not in the list
(e.g., institutional theory, network theory). Use NONE if the paper
is purely descriptive or empirical without an explicit theoretical
anchor.

Theory definitions:
  - TAM = Technology Acceptance Model (Davis 1989)
  - UTAUT = Unified Theory of Acceptance and Use of Technology (Venkatesh et al. 2003)
  - TOE = Technology-Organization-Environment (Tornatzky & Fleischer 1990)
  - RBV = Resource-Based View (Barney 1991)
  - Dynamic_Capabilities = Teece et al. 1997
  - IDT = Innovation Diffusion Theory (Rogers 1962)
  - Stakeholder_Theory = Freeman 1984
  - STS = Socio-Technical Systems (Trist & Bamforth 1951)
  - Just_Digital = Digital/Data/Design Justice perspectives

### 4. rater_dominant_outcome_direction

What does the paper conclude about DT's effect on SDG-relevant outcomes?

Allowed values: positive, negative, null, conditional, mixed

  - positive    = DT improves/enhances/enables outcomes
  - negative    = DT harms/worsens/limits outcomes
  - null        = DT has no significant effect, OR effects too small/insignificant,
                  OR paper does not make a directional claim
  - conditional = Effects depend on specified conditions (only if main thrust is conditional)
  - mixed       = Both positive AND negative findings reported as the main thrust

Use this to capture the paper's *overall conclusion*, not individual
findings buried in the body.

### 5. rater_confidence_1to5

Self-reported coding confidence:
  1 = very low confidence (paper unclear / outside expertise)
  2 = low
  3 = moderate
  4 = high
  5 = very high

## Independence Requirement

Rater A and Rater B must code INDEPENDENTLY. Do not consult each other
during coding. After both have completed, the scoring script computes
inter-rater agreement (Cohen's kappa).

## Time Estimate

About 5-10 minutes per paper for experienced raters. Total ~20-30 hours
per rater for 200 papers.

## File Submission

When complete, save the file with your initials, e.g.:
  v1_coding_completed_rater_A_GF.csv
  v1_coding_completed_rater_B_<initials>.csv

Save in: outputs/10_validation/sampling/

Then run the scoring script:
  python pipeline/scripts/10_run_validation.py --phase=score
"""
    (out_dir / "v1_coding_instructions.md").write_text(instructions, encoding="utf-8")
    logger.info("[V1] Coding instructions saved")


# ---------------------------------------------------------------------------
# VALIDATION 1 — Scoring (UNCHANGED FROM v1)
# ---------------------------------------------------------------------------

def v1_score_kappa(paths):
    """Compute Cohen's kappa between rater A, rater B, and algorithm.

    ASYMMETRIC CODING SUPPORT (v3):
      Rater A is expected to have coded all ~200 papers.
      Rater B is expected to have coded only the 75-paper overlap subset.
      Cohen's kappa is computed on the OVERLAP papers only.
      Classification metrics (algorithmic precision/recall) use Rater A's
      full 200-paper coding as the reference.
    """
    sampling_dir = paths.outputs_dir / "10_validation" / "sampling"
    scoring_dir = paths.outputs_dir / "10_validation" / "scoring"
    scoring_dir.mkdir(parents=True, exist_ok=True)

    rater_files = list(sampling_dir.glob("v1_coding_completed_rater_*.csv"))
    if len(rater_files) < 1:
        logger.warning("[V1-Score] No completed rater files found.")
        return

    rater_a_files = [f for f in rater_files if "_rater_A" in f.name]
    rater_b_files = [f for f in rater_files if "_rater_B" in f.name]

    if not rater_a_files:
        logger.warning("[V1-Score] No Rater A file found. Expected: v1_coding_completed_rater_A_*.csv")
        return

    df_a = pd.read_csv(rater_a_files[0], keep_default_na=False, na_values=[""])
    logger.info(f"[V1-Score] Loaded rater A ({len(df_a)} rows)")

    df_b = None
    if rater_b_files:
        df_b = pd.read_csv(rater_b_files[0], keep_default_na=False, na_values=[""])
        logger.info(f"[V1-Score] Loaded rater B ({len(df_b)} rows)")
    else:
        logger.warning("[V1-Score] No Rater B file. Skipping Cohen's kappa.")
        logger.warning("[V1-Score] Only algorithmic comparison vs Rater A will be computed.")

    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    df_a_renamed = df_a.add_prefix("a_").rename(columns={"a_paper_id": "paper_id"})

    # Two different merges depending on whether Rater B exists:
    # 1. Algorithmic comparison: uses ALL of Rater A's coding (full 200 papers)
    # 2. Rater A vs B: uses ONLY the overlap papers Rater B coded
    if df_b is not None:
        df_b_renamed = df_b.add_prefix("b_").rename(columns={"b_paper_id": "paper_id"})
        # Inner join on paper_id gives the overlap subset
        merged_overlap = df_a_renamed.merge(df_b_renamed, on="paper_id", how="inner")
        merged_overlap = merged_overlap.merge(
            df_master[["paper_id", "dominant_sdg", "dominant_theory"]],
            on="paper_id", how="left", suffixes=("", "_alg"),
        ).rename(columns={
            "dominant_sdg": "alg_dominant_sdg",
            "dominant_theory": "alg_dominant_theory",
        })
        logger.info(f"[V1-Score] Overlap subset for kappa: {len(merged_overlap)} papers")
    else:
        merged_overlap = None

    # For algorithmic comparison: use Rater A's full coding
    merged_full = df_a_renamed.merge(
        df_master[["paper_id", "dominant_sdg", "dominant_theory"]],
        on="paper_id", how="left", suffixes=("", "_alg"),
    ).rename(columns={
        "dominant_sdg": "alg_dominant_sdg",
        "dominant_theory": "alg_dominant_theory",
    })
    logger.info(f"[V1-Score] Full sample for algorithmic comparison: {len(merged_full)} papers")

    from sklearn.metrics import cohen_kappa_score, confusion_matrix, classification_report

    kappa_rows = []
    dimensions = [
        ("dominant_sdg", "a_rater_dominant_sdg", "b_rater_dominant_sdg", "alg_dominant_sdg"),
        ("dominant_theory", "a_rater_dominant_theory", "b_rater_dominant_theory", "alg_dominant_theory"),
        ("outcome_direction", "a_rater_dominant_outcome_direction", "b_rater_dominant_outcome_direction", None),
    ]

    for dim_name, col_a, col_b, col_alg in dimensions:
        # 1. RATER A vs RATER B (only on overlap subset, only if Rater B exists)
        if merged_overlap is not None and col_b in merged_overlap.columns:
            sub_overlap = merged_overlap[[col_a, col_b]].copy()
            sub_overlap = sub_overlap[(sub_overlap[col_a] != "") & (sub_overlap[col_b] != "")]
            sub_overlap = sub_overlap.dropna()

            n_overlap = len(sub_overlap)
            if n_overlap >= 10:
                kappa_ab = cohen_kappa_score(sub_overlap[col_a], sub_overlap[col_b])
                kappa_rows.append({
                    "dimension": dim_name,
                    "comparison": "rater_A_vs_rater_B (overlap)",
                    "n_pairs": n_overlap,
                    "kappa": round(kappa_ab, 4),
                    "interpretation": _interpret_kappa(kappa_ab),
                })

                labels = sorted(set(sub_overlap[col_a].unique()) | set(sub_overlap[col_b].unique()))
                cm = confusion_matrix(sub_overlap[col_a], sub_overlap[col_b], labels=labels)
                cm_df = pd.DataFrame(cm, index=[f"A_{l}" for l in labels], columns=[f"B_{l}" for l in labels])
                cm_df.to_csv(scoring_dir / f"v1_confusion_matrix_{dim_name}_AvsB_overlap.csv")
            else:
                logger.warning(f"[V1-Score] Too few overlap pairs for {dim_name}: {n_overlap}")

        # 2. RATER A vs ALGORITHM (full Rater A sample, only if algorithm has this dimension)
        if col_alg and col_alg in merged_full.columns:
            sub_full = merged_full[[col_a, col_alg]].copy()
            sub_full = sub_full[(sub_full[col_a] != "")]
            sub_full = sub_full.dropna()

            n_full = len(sub_full)
            if n_full >= 10:
                kappa_a_alg = cohen_kappa_score(sub_full[col_a], sub_full[col_alg])
                kappa_rows.append({
                    "dimension": dim_name,
                    "comparison": "rater_A_vs_algorithm (full)",
                    "n_pairs": n_full,
                    "kappa": round(kappa_a_alg, 4),
                    "interpretation": _interpret_kappa(kappa_a_alg),
                })

                # Per-class precision, recall, F1 (using Rater A as reference)
                report = classification_report(
                    sub_full[col_a], sub_full[col_alg],
                    output_dict=True, zero_division=0,
                )
                rows_pc = []
                for cls, metrics in report.items():
                    if isinstance(metrics, dict):
                        rows_pc.append({
                            "dimension": dim_name,
                            "class": cls,
                            "precision": round(metrics.get("precision", 0), 4),
                            "recall": round(metrics.get("recall", 0), 4),
                            "f1_score": round(metrics.get("f1-score", 0), 4),
                            "support": int(metrics.get("support", 0)),
                        })
                df_pc = pd.DataFrame(rows_pc)
                df_pc.to_csv(scoring_dir / f"v1_per_class_metrics_{dim_name}.csv", index=False)

                labels = sorted(set(sub_full[col_a].unique()) | set(sub_full[col_alg].unique()))
                cm = confusion_matrix(sub_full[col_a], sub_full[col_alg], labels=labels)
                cm_df = pd.DataFrame(cm, index=[f"A_{l}" for l in labels], columns=[f"alg_{l}" for l in labels])
                cm_df.to_csv(scoring_dir / f"v1_confusion_matrix_{dim_name}_AvsAlg.csv")

        # 3. RATER B vs ALGORITHM (overlap only, sanity check)
        if merged_overlap is not None and col_alg and col_b in merged_overlap.columns and col_alg in merged_overlap.columns:
            sub_b_alg = merged_overlap[[col_b, col_alg]].copy()
            sub_b_alg = sub_b_alg[(sub_b_alg[col_b] != "")]
            sub_b_alg = sub_b_alg.dropna()
            n_b_alg = len(sub_b_alg)
            if n_b_alg >= 10:
                kappa_b_alg = cohen_kappa_score(sub_b_alg[col_b], sub_b_alg[col_alg])
                kappa_rows.append({
                    "dimension": dim_name,
                    "comparison": "rater_B_vs_algorithm (overlap)",
                    "n_pairs": n_b_alg,
                    "kappa": round(kappa_b_alg, 4),
                    "interpretation": _interpret_kappa(kappa_b_alg),
                })

    df_kappa = pd.DataFrame(kappa_rows)
    df_kappa.to_csv(scoring_dir / "v1_kappa_results.csv", index=False)
    logger.info("[V1-Score] Kappa results saved:")
    logger.info("\n" + df_kappa.to_string(index=False))


def _interpret_kappa(k):
    """Landis-Koch interpretation of Cohen's kappa."""
    if k < 0.0:
        return "Poor (worse than chance)"
    elif k < 0.20:
        return "Slight"
    elif k < 0.40:
        return "Fair"
    elif k < 0.60:
        return "Moderate"
    elif k < 0.80:
        return "Substantial"
    else:
        return "Almost perfect"


# ---------------------------------------------------------------------------
# VALIDATION 2 — External Triangulation (UNCHANGED FROM v1)
# ---------------------------------------------------------------------------

def v2_generate_triangulation_template(paths):
    """Create a template CSV for external review rankings."""
    out_dir = paths.outputs_dir / "10_validation" / "triangulation"
    out_dir.mkdir(parents=True, exist_ok=True)

    test1_path = paths.outputs_dir / "09_synthesis" / "tables" / "test1_sdg_attention_hierarchy.csv"
    if test1_path.exists():
        ours = pd.read_csv(test1_path)
        ours = ours[["SDG", "n_papers", "rank_attention"]]
        ours = ours.rename(columns={
            "n_papers": "our_n_papers",
            "rank_attention": "our_rank",
        })
    else:
        ours = pd.DataFrame({
            "SDG": SDG_ORDER,
            "our_n_papers": [None] * 17,
            "our_rank": [None] * 17,
        })

    template = ours.copy()
    template["external_review_1_rank"] = ""
    template["external_review_1_n_papers"] = ""
    template["external_review_2_rank"] = ""
    template["external_review_2_n_papers"] = ""
    template["external_review_3_rank"] = ""
    template["external_review_3_n_papers"] = ""

    template.to_csv(out_dir / "v2_triangulation_template.csv", index=False)

    instructions = """# External Triangulation Instructions

To validate our SDG attention rankings against external bibliometric reviews:

## Step 1: Identify 2-3 Published Reviews

Find 2-3 published bibliometric or systematic reviews of DT-SDG (or
SDG bibliometrics generally, or DT-sustainability) that report SDG
attention distributions. Examples of likely candidate reviews:

  - Sianes et al. (2022) on SDG bibliometric distribution
  - Body et al. (2023) on SDG research alignment
  - Mishra et al. (2023) on SDG in business research
  - Recent DT-sustainability bibliometric reviews

## Step 2: Extract Their SDG Attention Rankings

For each review, extract their SDG attention ranking. This is typically
in a table or figure showing "papers per SDG". Some reviews don't cover
all 17 SDGs; that's fine — leave the missing ones blank.

## Step 3: Fill in v2_triangulation_template.csv

Open the template, replace external_review_N_rank with the rank
(1 = most-studied SDG in that review) and external_review_N_n_papers
with the actual paper count if reported.

Add a "v2_review_metadata.csv" file in the same directory listing
the citation details for each review (author, year, journal, scope).

## Step 4: Run the Scorer

  python pipeline/scripts/10_run_validation.py --phase=score

Output: v2_spearman_results.csv with rank correlations
between our findings and each external review.
"""
    (out_dir / "v2_triangulation_instructions.md").write_text(instructions, encoding="utf-8")
    logger.info("[V2] Triangulation template saved")


def v2_score_triangulation(paths):
    """After user fills in external rankings, compute Spearman correlations."""
    out_dir = paths.outputs_dir / "10_validation" / "triangulation"
    template_path = out_dir / "v2_triangulation_template.csv"
    if not template_path.exists():
        logger.warning("[V2-Score] No triangulation template found.")
        return

    df = pd.read_csv(template_path)
    if "our_rank" not in df.columns:
        logger.warning("[V2-Score] Template missing our_rank column.")
        return

    from scipy.stats import spearmanr

    rows = []
    for review_num in [1, 2, 3]:
        col = f"external_review_{review_num}_rank"
        if col not in df.columns:
            continue
        sub = df[df[col].notna() & (df[col] != "")].copy()
        if len(sub) < 5:
            continue
        try:
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub[sub[col].notna()]
        except Exception:
            continue
        if len(sub) < 5:
            continue

        rho, p = spearmanr(sub["our_rank"], sub[col])
        rows.append({
            "review": f"external_review_{review_num}",
            "n_sdgs_compared": len(sub),
            "spearman_rho": round(rho, 4),
            "p_value": round(p, 4),
            "interpretation": "Strong agreement (>=0.7)" if abs(rho) >= 0.7 else
                              "Moderate agreement (0.4-0.7)" if abs(rho) >= 0.4 else
                              "Weak agreement (<0.4)",
        })

    if rows:
        df_out = pd.DataFrame(rows)
        df_out.to_csv(out_dir / "v2_spearman_results.csv", index=False)
        logger.info("[V2-Score] Triangulation results:")
        logger.info("\n" + df_out.to_string(index=False))
    else:
        logger.info("[V2-Score] No external review data available yet.")


# ---------------------------------------------------------------------------
# VALIDATION 3 — Claim Spot-Check (PATCHED v2)
# ---------------------------------------------------------------------------

def v3_generate_claim_sample(paths, n_claims=100, seed=42):
    """Random sample of 100 claims for direction-classification spot check.

    PATCHED v2: All 5 direction classes now sampled (including null).

    BUG FIX: v1 silently dropped the 'null' class (54.2% of all claims).
    v2 explicitly stratifies across all 5 classes and warns if any
    class is missing from the source data.
    """
    out_dir = paths.outputs_dir / "10_validation" / "sampling"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_claims = load_dataframe(paths.outputs_dir / "06_5_impact" / "df_claims")

    # Diagnostic: report direction_standard distribution in source data
    dist = df_claims["direction_standard"].value_counts(dropna=False)
    logger.info("[V3-PATCH] Source df_claims direction_standard distribution:")
    for direction, count in dist.items():
        logger.info(f"  {str(direction):15s}: {count:6,d} ({count/len(df_claims)*100:5.1f}%)")

    rng = np.random.default_rng(seed)
    sampled = []
    n_per_class = n_claims // len(DIRECTION_OPTIONS)  # 20 per class for 5 classes

    classes_used = []
    classes_missing = []
    for direction in DIRECTION_OPTIONS:
        pool = df_claims[df_claims["direction_standard"] == direction]
        if len(pool) == 0:
            classes_missing.append(direction)
            logger.warning(f"[V3-PATCH] Class '{direction}' has 0 claims in source — cannot sample")
            continue
        take = min(n_per_class, len(pool))
        idxs = rng.choice(pool.index, size=take, replace=False)
        sampled.append(df_claims.loc[idxs])
        classes_used.append(direction)
        logger.info(f"[V3-PATCH] Sampled {take} claims for class '{direction}'")

    if classes_missing:
        logger.error(f"[V3-PATCH] Classes missing from source: {classes_missing}")
    logger.info(f"[V3-PATCH] Successfully sampled across {len(classes_used)}/{len(DIRECTION_OPTIONS)} direction classes: {classes_used}")

    df_sample = pd.concat(sampled, ignore_index=True)
    df_sample = df_sample.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Reveal NOTHING about the algorithmic direction to avoid biasing the rater
    df_sample_for_template = df_sample[["paper_id", "section", "sentence", "word_count"]].copy()
    df_sample_for_template["rater_is_real_claim"] = ""
    df_sample_for_template["rater_direction"] = ""
    df_sample_for_template["rater_target_sdg"] = ""
    df_sample_for_template["rater_notes"] = ""

    df_sample_for_template.to_csv(out_dir / "v3_claim_coding_template.csv", index=False)

    # PATCH v2.1: Preserve the literal string "null" in direction columns.
    # pandas treats "null" as NaN by default on read; writing with na_rep="null"
    # ensures the string survives a round-trip when the file is reloaded with
    # keep_default_na=False (or when the scoring code uses pd.NA awareness).
    # We also add a string-typed direction column to make the file self-documenting.
    direction_cols = [c for c in df_sample.columns if c.startswith("direction_")]
    df_to_save = df_sample.copy()
    for col in direction_cols:
        df_to_save[col] = df_to_save[col].fillna("null").astype(str)
    df_to_save.to_csv(out_dir / "v3_claim_sample_with_algorithm.csv", index=False)

    # Final coverage report
    final_dist = df_sample["direction_standard"].value_counts()
    logger.info("[V3-PATCH] Final claim sample direction distribution:")
    for direction, count in final_dist.items():
        logger.info(f"  {direction:15s}: {count:3d}")
    logger.info(f"[V3-PATCH] Total claims sampled: {len(df_sample)}")

    instructions = """# Claim Spot-Check Coding Instructions

For each of approximately 100 claim sentences, please code:

## rater_is_real_claim
  yes = This sentence is a substantive causal/evaluative claim about DT-SDG
  no  = Not actually a claim (background, methodology, citation, etc.)

## rater_direction (only fill if rater_is_real_claim = yes)
  positive    = Claim asserts DT improves/enhances outcome
  negative    = Claim asserts DT worsens/harms outcome
  null        = Claim asserts no significant effect, OR sentence makes no
                directional claim about DT impact (e.g., descriptive,
                methodological, or background statement)
  conditional = Effect depends on specified conditions
  mixed       = Both positive AND negative aspects in the same claim

NOTE: The 'null' category is the largest direction class in our corpus
(54% of all extracted claims). Many sentences that pass the claim-verb
filter are actually descriptive or methodological rather than evaluative.
Coding these as 'null' is correct.

## rater_target_sdg (only fill if rater_is_real_claim = yes)
  Which SDG is this claim ABOUT? (SDG1 - SDG17)
  Use the SDG most directly addressed by the claim's content.

## rater_notes
  Any uncertainty, ambiguity, or comments.

When complete, save as: v3_claim_coding_completed.csv
Then run: python pipeline/scripts/10_run_validation.py --phase=score
"""
    (out_dir / "v3_claim_coding_instructions.md").write_text(instructions, encoding="utf-8")
    logger.info(f"[V3] Generated {len(df_sample)} claim sample for spot-check")


def v3_score_claim_check(paths):
    """Compute precision/recall on direction classification from completed coding."""
    sampling_dir = paths.outputs_dir / "10_validation" / "sampling"
    scoring_dir = paths.outputs_dir / "10_validation" / "scoring"
    scoring_dir.mkdir(parents=True, exist_ok=True)

    completed_path = sampling_dir / "v3_claim_coding_completed.csv"
    algo_path = sampling_dir / "v3_claim_sample_with_algorithm.csv"
    if not completed_path.exists() or not algo_path.exists():
        logger.warning("[V3-Score] Completed coding or algorithm sample not found.")
        return

    df_human = pd.read_csv(completed_path)
    # PATCH v2.1: Read with keep_default_na=False on direction-related columns
    # to preserve the literal string "null" instead of converting to NaN.
    df_algo = pd.read_csv(algo_path, keep_default_na=False, na_values=[""])

    merged = df_human.merge(
        df_algo[["paper_id", "sentence", "direction_standard", "sdg_hybrid"]],
        on=["paper_id", "sentence"],
        how="inner",
    ).rename(columns={
        "direction_standard": "algo_direction",
        "sdg_hybrid": "algo_sdg",
    })

    real_claims = merged[merged["rater_is_real_claim"].str.lower() == "yes"].copy()
    n_total = len(merged)
    n_real = len(real_claims)
    claim_filter_precision = n_real / n_total if n_total > 0 else 0
    logger.info(f"[V3] Claim filter precision: {n_real}/{n_total} = {claim_filter_precision:.3f}")

    if n_real < 10:
        logger.warning("[V3] Too few real claims for direction analysis.")
        return

    from sklearn.metrics import classification_report

    real_claims = real_claims[
        real_claims["rater_direction"].notna() & (real_claims["rater_direction"] != "")
    ]
    if len(real_claims) >= 10:
        report = classification_report(
            real_claims["rater_direction"],
            real_claims["algo_direction"],
            output_dict=True, zero_division=0,
        )
        rows = []
        for cls, metrics in report.items():
            if isinstance(metrics, dict):
                rows.append({
                    "direction_class": cls,
                    "precision": round(metrics.get("precision", 0), 4),
                    "recall": round(metrics.get("recall", 0), 4),
                    "f1_score": round(metrics.get("f1-score", 0), 4),
                    "support": int(metrics.get("support", 0)),
                })
        df_out = pd.DataFrame(rows)
        df_out.to_csv(scoring_dir / "v3_claim_precision_recall.csv", index=False)

        summary = pd.DataFrame([{
            "n_total_sampled": n_total,
            "n_real_claims": n_real,
            "claim_filter_precision": round(claim_filter_precision, 4),
            "overall_direction_accuracy": round(
                (real_claims["rater_direction"] == real_claims["algo_direction"]).mean(), 4
            ),
        }])
        summary.to_csv(scoring_dir / "v3_overall_metrics.csv", index=False)
        logger.info("[V3-Score] Per-class direction metrics saved:")
        logger.info("\n" + df_out.to_string(index=False))


# ---------------------------------------------------------------------------
# Phase routing
# ---------------------------------------------------------------------------

def run_phase1_sampling(cfg, paths):
    """Phase 1: Generate all sampling templates. Run once at the start.

    v3: Includes asymmetric coding overlap subset generation.
    """
    logger.info("=" * 60)
    logger.info("VALIDATION PIPELINE v3 — PHASE 1: SAMPLING (asymmetric coding)")
    logger.info("=" * 60)

    df_sample = v1_generate_stratified_sample(paths, n_per_sdg=12, seed=42)
    v1_generate_coding_templates(paths, df_sample)
    v1_generate_overlap_subset(paths, df_sample, n_overlap=75, seed=42)
    v1_write_coding_instructions(paths)

    v2_generate_triangulation_template(paths)

    v3_generate_claim_sample(paths, n_claims=100, seed=42)

    logger.info("=" * 60)
    logger.info("PHASE 1 COMPLETE — sampling templates ready (asymmetric design)")
    logger.info("Next steps:")
    logger.info("  V1 RATER A (Gipsy): code ALL ~204 papers in v1_coding_template_rater_A.csv (~25-30 hrs)")
    logger.info("  V1 RATER B (co-author): code 75 OVERLAP papers in v1_coding_template_rater_B.csv (~8-10 hrs)")
    logger.info("  V2: Find 2-3 external reviews, fill v2_triangulation_template.csv (2-4 hrs)")
    logger.info("  V3: One rater completes v3_claim_coding_template.csv (~4-6 hrs)")
    logger.info("Then run with --phase=score to compute kappa (overlap), full Rater-A vs algorithm, Spearman, PR")


def run_phase3_scoring(cfg, paths):
    """Phase 3: Score completed coding. Run once human input is in place."""
    logger.info("=" * 60)
    logger.info("VALIDATION PIPELINE v2 — PHASE 3: SCORING")
    logger.info("=" * 60)

    v1_score_kappa(paths)
    v2_score_triangulation(paths)
    v3_score_claim_check(paths)

    logger.info("=" * 60)
    logger.info("PHASE 3 COMPLETE — scoring outputs in 10_validation/scoring/")

"""
Module 12.5: Stakeholder Theory Subset Analysis

Limited proxy for stakeholder-centric impact analysis using existing data.

CONCEPTUAL FRAMING (clearly stated for transparency):
This module analyzes the 5,163 claims classified under Stakeholder Theory
as a proxy for "stakeholder-conscious DT-SDG research." This is NOT a
direct stakeholder identification (which would require Module 14 future work).
What this DOES show: when researchers explicitly use stakeholder framing,
which DT-SDG patterns emerge in their findings.

KEY ANALYTICAL ASSUMPTION:
Papers using Stakeholder Theory frameworks more likely consider multi-actor
impact accountability. Comparing this subset to the full corpus reveals
whether stakeholder-conscious research finds different impact patterns than
the field as a whole.

ANALYSES PERFORMED:

A1 — Stakeholder Subset vs Full Corpus
  Direction distribution comparison: do stakeholder-conscious claims
  report more/less positive impact?

A2 — Stakeholder Subset Per SDG
  Within stakeholder-classified claims, which SDGs show highest positive
  impact?

A3 — Stakeholder Subset Per Technology
  Within stakeholder-classified claims, which technologies show
  highest positive impact?

A4 — Stakeholder Subset Per Outcome
  Within stakeholder-classified claims, which outcomes (efficiency vs
  equity vs inclusion) show different patterns than the full corpus?

A5 — Differential Analysis: Where Does Stakeholder Framing Diverge?
  For each (SDG, technology, outcome) combination, compare:
  - % positive in stakeholder-classified claims
  - % positive in full corpus
  Highlights where stakeholder framing finds different patterns.

OUTPUTS:
  outputs/12_5_stakeholder_proxy/
    stakeholder_vs_full_overall.csv
    stakeholder_per_sdg.csv
    stakeholder_per_technology.csv
    stakeholder_per_outcome.csv
    stakeholder_differential.csv
    figures/   (publication-quality PNGs with proper label positioning)

LIMITATIONS:
This is a proxy analysis. Stakeholder Theory classification ≠ stakeholder
identification. Claims using Stakeholder Theory may discuss stakeholders
abstractly without identifying them. True stakeholder analysis requires
Module 14 (stakeholder extraction from text) — planned as future work.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

from .utils import load_dataframe


SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]
DIRECTION_OPTIONS = ["positive", "negative", "null", "conditional", "mixed"]
DIRECTION_COLORS = {
    "positive": "#2ca02c",
    "conditional": "#1f77b4",
    "mixed": "#ff7f0e",
    "null": "#7f7f7f",
    "negative": "#d62728",
}


def _wilson_ci(p, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = p / 100 if p > 1 else p
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    halfwidth = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - halfwidth) * 100, min(1.0, center + halfwidth) * 100)


def _load_claims(paths):
    df_claims = load_dataframe(paths.outputs_dir / "06_5_impact" / "df_claims")
    direction_cols = [c for c in df_claims.columns if c.startswith("direction_")]
    for col in direction_cols:
        df_claims[col] = df_claims[col].fillna("null").astype(str)
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
    df_claims = df_claims.merge(
        df_master[["paper_id", "dominant_theory", "dominant_outcome", "dominant_technology"]],
        on="paper_id", how="left", suffixes=("", "_paper")
    )
    return df_claims, df_master


def _direction_breakdown(df_subset, label):
    """Compute direction percentages with Wilson CIs."""
    n_total = len(df_subset)
    if n_total == 0:
        return None
    counts = df_subset["direction_standard"].value_counts()
    row = {"subset": label, "n_claims_total": n_total}
    for direction in DIRECTION_OPTIONS:
        n_dir = counts.get(direction, 0)
        pct = n_dir / n_total * 100
        ci_lo, ci_hi = _wilson_ci(pct, n_total)
        row[f"n_{direction}"] = int(n_dir)
        row[f"pct_{direction}"] = round(pct, 2)
        row[f"ci_lo_{direction}"] = round(ci_lo, 2)
        row[f"ci_hi_{direction}"] = round(ci_hi, 2)
    return row


# ---------------------------------------------------------------------------
# A1 — Stakeholder Subset vs Full Corpus
# ---------------------------------------------------------------------------

def analysis_1_overall(paths, df_claims):
    logger.info("=" * 60)
    logger.info("A1 — Stakeholder Subset vs Full Corpus")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_5_stakeholder_proxy"
    out_dir.mkdir(parents=True, exist_ok=True)

    sh_claims = df_claims[df_claims["dominant_theory"] == "Stakeholder_Theory"]
    other_claims = df_claims[df_claims["dominant_theory"] != "Stakeholder_Theory"]

    rows = [
        _direction_breakdown(df_claims, "FULL_CORPUS"),
        _direction_breakdown(sh_claims, "STAKEHOLDER_THEORY_only"),
        _direction_breakdown(other_claims, "OTHER_THEORIES"),
    ]
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "stakeholder_vs_full_overall.csv", index=False)

    logger.info("[A1] Direction distribution comparison:")
    cols_to_show = ["subset", "n_claims_total", "pct_positive", "pct_null", "pct_negative"]
    logger.info("\n" + df_out[cols_to_show].to_string(index=False))

    # Two-proportion z-test: stakeholder vs other
    from scipy.stats import norm
    n1, n2 = len(sh_claims), len(other_claims)
    x1 = (sh_claims["direction_standard"] == "positive").sum()
    x2 = (other_claims["direction_standard"] == "positive").sum()
    p1, p2 = x1/n1, x2/n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    z = (p1 - p2) / se if se > 0 else 0
    p_value = 2 * (1 - norm.cdf(abs(z)))

    pd.DataFrame([{
        "comparison": "Stakeholder_Theory vs all other theories",
        "n_stakeholder": n1, "n_other": n2,
        "pct_positive_stakeholder": round(p1*100, 2),
        "pct_positive_other": round(p2*100, 2),
        "diff_pp": round((p1-p2)*100, 2),
        "z_statistic": round(z, 4),
        "p_value": round(p_value, 6) if p_value > 1e-6 else "<1e-6",
        "significant_at_05": p_value < 0.05,
        "significant_at_001": p_value < 0.001,
    }]).to_csv(out_dir / "stakeholder_vs_other_z_test.csv", index=False)
    logger.info(f"[A1] Z-test (stakeholder vs other): p1={p1:.4f}, p2={p2:.4f}, z={z:.3f}, p={p_value:.4g}")


# ---------------------------------------------------------------------------
# A2-A4 — Per-dimension breakdown within stakeholder subset
# ---------------------------------------------------------------------------

def _per_group_analysis(paths, df_claims, group_col, label):
    out_dir = paths.outputs_dir / "12_5_stakeholder_proxy"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sh = df_claims[df_claims["dominant_theory"] == "Stakeholder_Theory"].copy()
    sh = sh[sh[group_col].notna() & (sh[group_col] != "")]

    rows = []
    for grp_val, grp in sh.groupby(group_col):
        n_total = len(grp)
        if n_total < 30:
            continue
        n_pos = (grp["direction_standard"] == "positive").sum()
        n_neg = (grp["direction_standard"] == "negative").sum()
        n_null = (grp["direction_standard"] == "null").sum()
        pct_pos = n_pos / n_total * 100
        ci_lo, ci_hi = _wilson_ci(pct_pos, n_total)
        rows.append({
            label: grp_val,
            "n_claims": n_total,
            "pct_positive": round(pct_pos, 2),
            "ci_lo": round(ci_lo, 2),
            "ci_hi": round(ci_hi, 2),
            "pct_null": round(n_null / n_total * 100, 2),
            "pct_negative": round(n_neg / n_total * 100, 2),
        })

    df_out = pd.DataFrame(rows).sort_values("pct_positive", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / f"stakeholder_per_{label}.csv", index=False)
    logger.info(f"[Stakeholder per {label}]:")
    logger.info("\n" + df_out.to_string(index=False))

    # Plot with proper label positioning (FIX from Module 12 figures)
    df_plot = df_out.sort_values("pct_positive", ascending=True)
    fig, ax = plt.subplots(figsize=(11, max(5, 0.5 * len(df_plot))))
    y_pos = np.arange(len(df_plot))
    bars = ax.barh(y_pos, df_plot["pct_positive"], color="#9467bd",
                   alpha=0.8, edgecolor="black")
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo"]
    err_hi = df_plot["ci_hi"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos,
                xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3, linewidth=1)

    # FIXED: Position labels OUTSIDE the bar, with proper spacing
    x_max = df_plot["ci_hi"].max() * 1.05  # extend axis to make room
    ax.set_xlim(0, max(60, x_max + 8))
    for i, row in df_plot.reset_index(drop=True).iterrows():
        # Place label OUTSIDE the right end of the error bar
        x_pos = row["ci_hi"] + 1
        ax.text(x_pos, i, f"{row['pct_positive']:.1f}% (n={row['n_claims']:,})",
                va="center", ha="left", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot[label])
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title(f"Stakeholder-Conscious DT Impact Per {label.title()} (95% Wilson CIs)\n"
                 f"Subset: {len(sh):,} claims classified under Stakeholder Theory framework")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / f"stakeholder_per_{label}_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


def analysis_2_per_sdg(paths, df_claims):
    logger.info("=" * 60)
    logger.info("A2 — Stakeholder Subset Per SDG")
    logger.info("=" * 60)
    sh = df_claims[df_claims["dominant_theory"] == "Stakeholder_Theory"].copy()
    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df_claims.columns else "sdg_paper"
    sh_renamed = sh.rename(columns={sdg_col: "sdg"})
    df_claims_renamed = df_claims.rename(columns={sdg_col: "sdg"})
    _per_group_analysis(paths, df_claims_renamed, "sdg", "sdg")


def analysis_3_per_technology(paths, df_claims):
    logger.info("=" * 60)
    logger.info("A3 — Stakeholder Subset Per Technology")
    logger.info("=" * 60)
    _per_group_analysis(paths, df_claims, "dominant_technology", "technology")


def analysis_4_per_outcome(paths, df_claims):
    logger.info("=" * 60)
    logger.info("A4 — Stakeholder Subset Per Outcome")
    logger.info("=" * 60)
    _per_group_analysis(paths, df_claims, "dominant_outcome", "outcome")


# ---------------------------------------------------------------------------
# A5 — Differential Analysis: Where does stakeholder framing diverge?
# ---------------------------------------------------------------------------

def analysis_5_differential(paths, df_claims):
    """For each dimension, compare stakeholder subset vs full corpus.

    Highlights where stakeholder framing finds DIFFERENT patterns from
    the field overall.
    """
    logger.info("=" * 60)
    logger.info("A5 — Differential Analysis: Stakeholder vs Full Corpus")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_5_stakeholder_proxy"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sh = df_claims[df_claims["dominant_theory"] == "Stakeholder_Theory"]
    full = df_claims

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df_claims.columns else "sdg_paper"

    diff_rows = []

    # By SDG
    for sdg in SDG_ORDER:
        sh_sdg = sh[sh[sdg_col] == sdg]
        full_sdg = full[full[sdg_col] == sdg]
        if len(sh_sdg) < 30 or len(full_sdg) < 30:
            continue
        sh_pct = (sh_sdg["direction_standard"] == "positive").mean() * 100
        full_pct = (full_sdg["direction_standard"] == "positive").mean() * 100
        diff_rows.append({
            "dimension": "SDG", "category": sdg,
            "n_stakeholder": len(sh_sdg), "n_full": len(full_sdg),
            "pct_pos_stakeholder": round(sh_pct, 2),
            "pct_pos_full_corpus": round(full_pct, 2),
            "differential_pp": round(sh_pct - full_pct, 2),
        })

    # By technology
    for tech, full_tech_grp in full.groupby("dominant_technology"):
        if pd.isna(tech) or tech == "":
            continue
        sh_tech = sh[sh["dominant_technology"] == tech]
        if len(sh_tech) < 30 or len(full_tech_grp) < 30:
            continue
        sh_pct = (sh_tech["direction_standard"] == "positive").mean() * 100
        full_pct = (full_tech_grp["direction_standard"] == "positive").mean() * 100
        diff_rows.append({
            "dimension": "Technology", "category": tech,
            "n_stakeholder": len(sh_tech), "n_full": len(full_tech_grp),
            "pct_pos_stakeholder": round(sh_pct, 2),
            "pct_pos_full_corpus": round(full_pct, 2),
            "differential_pp": round(sh_pct - full_pct, 2),
        })

    # By outcome
    for outcome, full_out_grp in full.groupby("dominant_outcome"):
        if pd.isna(outcome) or outcome == "":
            continue
        sh_out = sh[sh["dominant_outcome"] == outcome]
        if len(sh_out) < 30 or len(full_out_grp) < 30:
            continue
        sh_pct = (sh_out["direction_standard"] == "positive").mean() * 100
        full_pct = (full_out_grp["direction_standard"] == "positive").mean() * 100
        diff_rows.append({
            "dimension": "Outcome", "category": outcome,
            "n_stakeholder": len(sh_out), "n_full": len(full_out_grp),
            "pct_pos_stakeholder": round(sh_pct, 2),
            "pct_pos_full_corpus": round(full_pct, 2),
            "differential_pp": round(sh_pct - full_pct, 2),
        })

    df_diff = pd.DataFrame(diff_rows).sort_values("differential_pp", key=abs, ascending=False).reset_index(drop=True)
    df_diff.to_csv(out_dir / "stakeholder_differential.csv", index=False)
    logger.info("[A5] Differential analysis (sorted by |diff|):")
    logger.info("\n" + df_diff.head(20).to_string(index=False))

    # Plot: divergent bar chart
    df_plot = df_diff.head(20).sort_values("differential_pp")
    colors = ["#d62728" if x < 0 else "#2ca02c" for x in df_plot["differential_pp"]]
    fig, ax = plt.subplots(figsize=(11, 8))
    labels = [f"{r['dimension']}: {r['category']}" for _, r in df_plot.iterrows()]
    y_pos = np.arange(len(df_plot))
    ax.barh(y_pos, df_plot["differential_pp"], color=colors, alpha=0.85, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    # Position labels
    for i, val in enumerate(df_plot["differential_pp"]):
        x_pos = val + 0.3 if val >= 0 else val - 0.3
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, i, f"{val:+.1f}pp", va="center", ha=ha, fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Differential: % positive in stakeholder subset − % positive in full corpus")
    ax.set_title("Where Does Stakeholder Framing Find Different Patterns?\n"
                 "Green = stakeholder-conscious research finds MORE positive impact than field overall\n"
                 "Red = stakeholder-conscious research finds LESS positive impact than field overall")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "stakeholder_differential_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module12_5(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 12.5 — STAKEHOLDER THEORY SUBSET ANALYSIS")
    logger.info("# (Proxy for stakeholder-centric impact analysis)")
    logger.info("#" * 60)

    df_claims, _ = _load_claims(paths)
    logger.info(f"Total claims: {len(df_claims):,}")
    logger.info(f"Stakeholder-classified claims: "
                f"{(df_claims['dominant_theory']=='Stakeholder_Theory').sum():,}")

    try:
        analysis_1_overall(paths, df_claims)
    except Exception as e:
        logger.error(f"A1 failed: {e}")

    try:
        analysis_2_per_sdg(paths, df_claims)
    except Exception as e:
        logger.error(f"A2 failed: {e}")

    try:
        analysis_3_per_technology(paths, df_claims)
    except Exception as e:
        logger.error(f"A3 failed: {e}")

    try:
        analysis_4_per_outcome(paths, df_claims)
    except Exception as e:
        logger.error(f"A4 failed: {e}")

    try:
        analysis_5_differential(paths, df_claims)
    except Exception as e:
        logger.error(f"A5 failed: {e}")
        import traceback
        logger.error(traceback.format_exc())

    logger.info("#" * 60)
    logger.info("# MODULE 12.5 COMPLETE")
    logger.info("#" * 60)
    logger.info("Outputs in: outputs/12_5_stakeholder_proxy/")

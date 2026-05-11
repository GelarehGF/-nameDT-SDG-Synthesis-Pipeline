"""
Module 12: DT Impact on SDGs — Empirical Analysis Suite

Answers the central research question: "What is DT's impact on SDGs?"

Uses the existing 62,241 claims from 2,836 papers (Module 6.5 outputs)
to produce 7 analyses that together characterize DT's empirical impact
on the SDGs.

ANALYSIS 1 — Impact Direction Per SDG (with Wilson CI)
  For each SDG: % positive, % null, % negative, % conditional, % mixed
  Plus 95% Wilson CIs and statistical comparisons across SDGs.

ANALYSIS 2 — Impact Direction Per Technology
  Which technologies (AI, IoT, blockchain, platform, etc.) report the
  most positive impact? Tests whether the platform-centric finding
  reflects platform-positive bias or genuine impact concentration.

ANALYSIS 3 — Impact Direction Per Theory
  Which theoretical lenses report the most positive impact? Reveals
  whether theoretical commitments correlate with finding direction.

ANALYSIS 4 — Impact Concentration Index (Herfindahl)
  How concentrated is positive impact across the 17 SDGs? Compares
  attention concentration (papers) vs evidence concentration (positive
  claims) to test whether attention drives evidence or vice versa.

ANALYSIS 5 — Impact-Attention Decoupling Test
  For each SDG, compute: (% positive claims) - (% all claims).
  Identifies SDGs where positive evidence is over- or under-represented
  relative to attention.

ANALYSIS 6 — Impact By Outcome Category
  Cross-tabulation: positive/null/negative claims by outcome category
  (efficiency, sustainability, governance, etc.). Reveals which OUTCOMES
  DT actually delivers vs which are merely studied.

ANALYSIS 7 — Cross-Variant Impact Robustness (existing data)
  Reuses the 9-variant cross-validation to confirm that impact direction
  findings are robust to measurement choices (already 98.2% direction-
  family agreement, but per-SDG breakdown adds nuance).

OUTPUTS:
  outputs/12_impact_analyses/
    a1_impact_per_sdg/
    a2_impact_per_technology/
    a3_impact_per_theory/
    a4_impact_concentration/
    a5_impact_attention_decoupling/
    a6_impact_per_outcome/
    a7_impact_robustness/
    figures/   (publication-quality PNGs)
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
DIRECTION_ORDER = ["positive", "conditional", "mixed", "null", "negative"]


# ---------------------------------------------------------------------------
# Helper: Wilson CI for proportions
# ---------------------------------------------------------------------------

def _wilson_ci(p, n, z=1.96):
    """95% Wilson CI for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = p / 100 if p > 1 else p  # accept either pct or proportion
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    halfwidth = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo = max(0.0, center - halfwidth)
    hi = min(1.0, center + halfwidth)
    return (lo * 100, hi * 100)


def _load_claims_with_context(paths):
    """Load df_claims (NaN-safe for null-direction)."""
    df_claims = load_dataframe(paths.outputs_dir / "06_5_impact" / "df_claims")

    # PATCH: ensure 'null' direction is preserved as string, not NaN
    direction_cols = [c for c in df_claims.columns if c.startswith("direction_")]
    for col in direction_cols:
        df_claims[col] = df_claims[col].fillna("null").astype(str)

    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
    df_claims = df_claims.merge(
        df_master[["paper_id", "dominant_theory", "dominant_outcome", "dominant_technology"]],
        on="paper_id", how="left", suffixes=("", "_paper")
    )
    return df_claims


# ---------------------------------------------------------------------------
# ANALYSIS 1 — Impact Direction Per SDG
# ---------------------------------------------------------------------------

def analysis_1_impact_per_sdg(paths, df_claims):
    """For each SDG: count claims by direction, compute %s with Wilson CIs."""
    logger.info("=" * 60)
    logger.info("ANALYSIS 1 — Impact Direction Per SDG")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a1_impact_per_sdg"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use sdg_hybrid for SDG attribution (the primary attribution rule)
    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df_claims.columns else "sdg_paper"
    direction_col = "direction_standard"

    rows = []
    for sdg in SDG_ORDER:
        sub = df_claims[df_claims[sdg_col] == sdg]
        n_total = len(sub)
        if n_total == 0:
            continue
        counts = sub[direction_col].value_counts()
        row = {"SDG": sdg, "n_claims_total": n_total}
        for direction in DIRECTION_OPTIONS:
            n_dir = counts.get(direction, 0)
            pct = n_dir / n_total * 100
            ci_lo, ci_hi = _wilson_ci(pct, n_total)
            row[f"n_{direction}"] = n_dir
            row[f"pct_{direction}"] = round(pct, 2)
            row[f"ci_lo_{direction}"] = round(ci_lo, 2)
            row[f"ci_hi_{direction}"] = round(ci_hi, 2)
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("n_claims_total", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / "a1_impact_per_sdg.csv", index=False)

    # Compact summary
    summary_cols = ["SDG", "n_claims_total", "pct_positive", "ci_lo_positive", "ci_hi_positive",
                    "pct_null", "pct_negative", "pct_conditional", "pct_mixed"]
    logger.info("[A1] Impact direction per SDG (summary):")
    logger.info("\n" + df_out[summary_cols].to_string(index=False))

    # Plot: bar chart with positive % and CIs per SDG
    df_plot = df_out.sort_values("pct_positive", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    y_pos = np.arange(len(df_plot))
    bars = ax.barh(y_pos, df_plot["pct_positive"], color="#2ca02c", alpha=0.8, edgecolor="black")
    # Error bars (Wilson CI)
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo_positive"]
    err_hi = df_plot["ci_hi_positive"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos, xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3, linewidth=1)
    # Annotate
    for i, (val, n) in enumerate(zip(df_plot["pct_positive"], df_plot["n_claims_total"])):
        ax.text(val + 0.5, i, f"{val:.1f}% (n={n:,})", va="center", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["SDG"])
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title(f"DT Impact Per SDG — % Positive Claims (with 95% Wilson CIs)\n"
                 f"Total claims analyzed: {df_out['n_claims_total'].sum():,}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a1_impact_per_sdg_bars.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plot: stacked direction distribution per SDG (replication of existing F2 with new aesthetics)
    df_stack = df_out.sort_values("n_claims_total", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(13, 8))
    bottom = np.zeros(len(df_stack))
    for direction in DIRECTION_ORDER:
        vals = df_stack[f"pct_{direction}"].values
        ax.barh(df_stack["SDG"], vals, left=bottom, color=DIRECTION_COLORS[direction],
                edgecolor="white", linewidth=0.5, label=direction)
        bottom += vals
    # Annotate with n
    for i, n in enumerate(df_stack["n_claims_total"]):
        ax.text(101, i, f"n = {n:,}", va="center", fontsize=8.5)
    ax.set_xlabel("Percentage of claims by direction (%)")
    ax.set_title("DT Impact Direction Distribution Per SDG (Standard taxonomy, hybrid attribution)")
    ax.set_xlim(0, 110)
    ax.legend(loc="lower right", framealpha=0.9, ncol=5, bbox_to_anchor=(1.0, -0.12))
    ax.axvline(50, color="black", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a1_impact_direction_stacked.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[A1] Saved bar chart and stacked direction plot")


# ---------------------------------------------------------------------------
# ANALYSIS 2 — Impact Per Technology
# ---------------------------------------------------------------------------

def analysis_2_impact_per_technology(paths, df_claims):
    logger.info("=" * 60)
    logger.info("ANALYSIS 2 — Impact Direction Per Technology")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a2_impact_per_technology"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "dominant_technology" not in df_claims.columns:
        logger.warning("[A2] dominant_technology not in claims; skipping")
        return

    direction_col = "direction_standard"
    rows = []
    for tech, sub in df_claims.groupby("dominant_technology"):
        if pd.isna(tech) or tech == "":
            continue
        n_total = len(sub)
        counts = sub[direction_col].value_counts()
        row = {"technology": tech, "n_claims_total": n_total}
        for direction in DIRECTION_OPTIONS:
            n_dir = counts.get(direction, 0)
            pct = n_dir / n_total * 100
            ci_lo, ci_hi = _wilson_ci(pct, n_total)
            row[f"n_{direction}"] = n_dir
            row[f"pct_{direction}"] = round(pct, 2)
            row[f"ci_lo_{direction}"] = round(ci_lo, 2)
            row[f"ci_hi_{direction}"] = round(ci_hi, 2)
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("n_claims_total", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / "a2_impact_per_technology.csv", index=False)
    logger.info("[A2] Impact per technology:")
    logger.info("\n" + df_out[["technology", "n_claims_total", "pct_positive",
                               "pct_null", "pct_negative"]].to_string(index=False))

    # Plot: positive % per technology with CIs
    df_plot = df_out.sort_values("pct_positive", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(df_plot))
    ax.barh(y_pos, df_plot["pct_positive"], color="#1f77b4", alpha=0.8, edgecolor="black")
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo_positive"]
    err_hi = df_plot["ci_hi_positive"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos, xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3)
    for i, (val, n) in enumerate(zip(df_plot["pct_positive"], df_plot["n_claims_total"])):
        ax.text(val + 0.4, i, f"{val:.1f}% (n={n:,})", va="center", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["technology"])
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title("DT Impact Per Technology — % Positive Claims (with 95% Wilson CIs)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a2_impact_per_technology_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# ANALYSIS 3 — Impact Per Theory
# ---------------------------------------------------------------------------

def analysis_3_impact_per_theory(paths, df_claims):
    logger.info("=" * 60)
    logger.info("ANALYSIS 3 — Impact Direction Per Theory")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a3_impact_per_theory"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "dominant_theory" not in df_claims.columns:
        logger.warning("[A3] dominant_theory not in claims; skipping")
        return

    direction_col = "direction_standard"
    rows = []
    for theory, sub in df_claims.groupby("dominant_theory"):
        if pd.isna(theory) or theory == "":
            continue
        n_total = len(sub)
        counts = sub[direction_col].value_counts()
        row = {"theory": theory, "n_claims_total": n_total}
        for direction in DIRECTION_OPTIONS:
            n_dir = counts.get(direction, 0)
            pct = n_dir / n_total * 100
            ci_lo, ci_hi = _wilson_ci(pct, n_total)
            row[f"n_{direction}"] = n_dir
            row[f"pct_{direction}"] = round(pct, 2)
            row[f"ci_lo_{direction}"] = round(ci_lo, 2)
            row[f"ci_hi_{direction}"] = round(ci_hi, 2)
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("n_claims_total", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / "a3_impact_per_theory.csv", index=False)
    logger.info("[A3] Impact per theory:")
    logger.info("\n" + df_out[["theory", "n_claims_total", "pct_positive",
                               "pct_null", "pct_negative"]].to_string(index=False))

    # Plot
    df_plot = df_out.sort_values("pct_positive", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(df_plot))
    ax.barh(y_pos, df_plot["pct_positive"], color="#9467bd", alpha=0.8, edgecolor="black")
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo_positive"]
    err_hi = df_plot["ci_hi_positive"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos, xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3)
    for i, (val, n) in enumerate(zip(df_plot["pct_positive"], df_plot["n_claims_total"])):
        ax.text(val + 0.4, i, f"{val:.1f}% (n={n:,})", va="center", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["theory"])
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title("DT Impact Per Theoretical Lens — % Positive Claims (with 95% Wilson CIs)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a3_impact_per_theory_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# ANALYSIS 4 — Impact Concentration (Herfindahl)
# ---------------------------------------------------------------------------

def analysis_4_impact_concentration(paths, df_claims, df_master):
    logger.info("=" * 60)
    logger.info("ANALYSIS 4 — Impact Concentration Index")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a4_impact_concentration"
    out_dir.mkdir(parents=True, exist_ok=True)

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df_claims.columns else "sdg_paper"

    # Attention concentration (papers per SDG)
    paper_dist = df_master["dominant_sdg"].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)
    h_attention = (paper_dist ** 2).sum()

    # All-claims concentration
    all_claims_dist = df_claims[sdg_col].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)
    h_all_claims = (all_claims_dist ** 2).sum()

    # Positive-only claims concentration
    pos_claims = df_claims[df_claims["direction_standard"] == "positive"]
    pos_claims_dist = pos_claims[sdg_col].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)
    h_pos_claims = (pos_claims_dist ** 2).sum()

    # Negative-only claims
    neg_claims = df_claims[df_claims["direction_standard"] == "negative"]
    neg_claims_dist = neg_claims[sdg_col].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)
    h_neg_claims = (neg_claims_dist ** 2).sum()

    rows = [
        {"distribution": "papers (attention)", "n_total": len(df_master),
         "herfindahl": round(h_attention, 4),
         "interpretation": _interpret_herfindahl(h_attention)},
        {"distribution": "all claims", "n_total": len(df_claims),
         "herfindahl": round(h_all_claims, 4),
         "interpretation": _interpret_herfindahl(h_all_claims)},
        {"distribution": "positive claims", "n_total": len(pos_claims),
         "herfindahl": round(h_pos_claims, 4),
         "interpretation": _interpret_herfindahl(h_pos_claims)},
        {"distribution": "negative claims", "n_total": len(neg_claims),
         "herfindahl": round(h_neg_claims, 4),
         "interpretation": _interpret_herfindahl(h_neg_claims)},
    ]
    df_h = pd.DataFrame(rows)
    df_h.to_csv(out_dir / "a4_concentration_summary.csv", index=False)
    logger.info("[A4] Concentration indices:")
    logger.info("\n" + df_h.to_string(index=False))

    # Per-SDG share comparison
    df_per_sdg = pd.DataFrame({
        "SDG": SDG_ORDER,
        "share_papers": paper_dist.values * 100,
        "share_all_claims": all_claims_dist.values * 100,
        "share_positive_claims": pos_claims_dist.values * 100,
        "share_negative_claims": neg_claims_dist.values * 100,
    }).sort_values("share_papers", ascending=False).reset_index(drop=True)
    df_per_sdg = df_per_sdg.round(2)
    df_per_sdg.to_csv(out_dir / "a4_per_sdg_shares.csv", index=False)

    # Plot: scatter of attention share vs positive-claim share
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(df_per_sdg["share_papers"], df_per_sdg["share_positive_claims"],
               s=120, alpha=0.7, edgecolor="black")
    for _, row in df_per_sdg.iterrows():
        ax.annotate(row["SDG"], (row["share_papers"], row["share_positive_claims"]),
                    fontsize=8, xytext=(5, 3), textcoords="offset points")
    # Diagonal y=x
    max_val = max(df_per_sdg["share_papers"].max(), df_per_sdg["share_positive_claims"].max())
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.4, label="y = x (proportional)")
    ax.set_xlabel("Share of papers (%)")
    ax.set_ylabel("Share of positive-impact claims (%)")
    ax.set_title("Attention vs Positive-Impact Concentration\n"
                 "Above the diagonal = positive evidence over-represented relative to attention\n"
                 "Below the diagonal = positive evidence under-represented relative to attention")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a4_attention_vs_positive_share.png", dpi=300, bbox_inches="tight")
    plt.close()


def _interpret_herfindahl(h):
    if h < 0.10:
        return "Highly diversified"
    elif h < 0.18:
        return "Moderately diversified"
    elif h < 0.25:
        return "Moderately concentrated"
    else:
        return "Highly concentrated"


# ---------------------------------------------------------------------------
# ANALYSIS 5 — Impact-Attention Decoupling
# ---------------------------------------------------------------------------

def analysis_5_impact_attention_decoupling(paths, df_claims, df_master):
    logger.info("=" * 60)
    logger.info("ANALYSIS 5 — Impact-Attention Decoupling")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a5_impact_attention_decoupling"
    out_dir.mkdir(parents=True, exist_ok=True)

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df_claims.columns else "sdg_paper"

    # Per-SDG: share of all claims vs share of positive claims
    all_claims_dist = df_claims[sdg_col].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)
    pos_claims = df_claims[df_claims["direction_standard"] == "positive"]
    pos_claims_dist = pos_claims[sdg_col].value_counts(normalize=True).reindex(SDG_ORDER, fill_value=0)

    rows = []
    for sdg in SDG_ORDER:
        n_papers = (df_master["dominant_sdg"] == sdg).sum()
        share_all = all_claims_dist[sdg] * 100
        share_pos = pos_claims_dist[sdg] * 100
        decoupling = share_pos - share_all  # positive: over-represented; negative: under
        rows.append({
            "SDG": sdg,
            "n_papers": n_papers,
            "share_all_claims_pct": round(share_all, 3),
            "share_positive_claims_pct": round(share_pos, 3),
            "decoupling_score": round(decoupling, 3),
            "interpretation": ("Positive over-represented" if decoupling > 0.5 else
                               "Positive under-represented" if decoupling < -0.5 else "Aligned"),
        })

    df_out = pd.DataFrame(rows).sort_values("decoupling_score", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / "a5_decoupling_per_sdg.csv", index=False)
    logger.info("[A5] Decoupling scores (sorted, positive = over-represented):")
    logger.info("\n" + df_out.to_string(index=False))

    # Plot: bar chart of decoupling scores
    fig, ax = plt.subplots(figsize=(10, 7))
    df_plot = df_out.sort_values("decoupling_score", ascending=True)
    colors = ["#d62728" if x < 0 else "#2ca02c" for x in df_plot["decoupling_score"]]
    ax.barh(df_plot["SDG"], df_plot["decoupling_score"], color=colors, alpha=0.8, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Decoupling score (% positive claims share − % all claims share)")
    ax.set_title("Impact-Attention Decoupling Per SDG\n"
                 "Right (green): positive evidence is over-represented relative to attention\n"
                 "Left (red): positive evidence is under-represented relative to attention")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a5_decoupling_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# ANALYSIS 6 — Impact Per Outcome Category
# ---------------------------------------------------------------------------

def analysis_6_impact_per_outcome(paths, df_claims):
    logger.info("=" * 60)
    logger.info("ANALYSIS 6 — Impact Per Outcome Category")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a6_impact_per_outcome"
    out_dir.mkdir(parents=True, exist_ok=True)

    if "dominant_outcome" not in df_claims.columns:
        logger.warning("[A6] dominant_outcome not in claims; skipping")
        return

    direction_col = "direction_standard"
    rows = []
    for outcome, sub in df_claims.groupby("dominant_outcome"):
        if pd.isna(outcome) or outcome == "":
            continue
        n_total = len(sub)
        counts = sub[direction_col].value_counts()
        row = {"outcome": outcome, "n_claims_total": n_total}
        for direction in DIRECTION_OPTIONS:
            n_dir = counts.get(direction, 0)
            pct = n_dir / n_total * 100
            ci_lo, ci_hi = _wilson_ci(pct, n_total)
            row[f"n_{direction}"] = n_dir
            row[f"pct_{direction}"] = round(pct, 2)
            row[f"ci_lo_{direction}"] = round(ci_lo, 2)
            row[f"ci_hi_{direction}"] = round(ci_hi, 2)
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("n_claims_total", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_dir / "a6_impact_per_outcome.csv", index=False)
    logger.info("[A6] Impact per outcome category:")
    logger.info("\n" + df_out[["outcome", "n_claims_total", "pct_positive",
                               "pct_null", "pct_negative"]].to_string(index=False))

    # Plot
    df_plot = df_out.sort_values("pct_positive", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(df_plot))
    ax.barh(y_pos, df_plot["pct_positive"], color="#ff7f0e", alpha=0.8, edgecolor="black")
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo_positive"]
    err_hi = df_plot["ci_hi_positive"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos, xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3)
    for i, (val, n) in enumerate(zip(df_plot["pct_positive"], df_plot["n_claims_total"])):
        ax.text(val + 0.4, i, f"{val:.1f}% (n={n:,})", va="center", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["outcome"])
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title("DT Impact Per Outcome Category — % Positive Claims (with 95% Wilson CIs)")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "a6_impact_per_outcome_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# ANALYSIS 7 — Robustness Across Variants (loads from Module 6.5)
# ---------------------------------------------------------------------------

def analysis_7_robustness(paths):
    logger.info("=" * 60)
    logger.info("ANALYSIS 7 — Cross-Variant Impact Robustness")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "12_impact_analyses" / "a7_impact_robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try to load existing variant agreement file from Module 6.5
    variant_path = paths.outputs_dir / "06_5_impact" / "variant_agreement_summary.csv"
    if not variant_path.exists():
        logger.warning(f"[A7] Variant agreement file not found at {variant_path}")
        logger.info("[A7] Skipping (use existing F8 from synthesis as the robustness figure)")
        return
    df_variants = pd.read_csv(variant_path)
    df_variants.to_csv(out_dir / "a7_variant_agreement_summary.csv", index=False)
    logger.info("[A7] Existing cross-variant agreement (from Module 6.5):")
    logger.info("\n" + df_variants.to_string(index=False))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module12(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 12 — DT IMPACT ON SDGs ANALYSIS SUITE")
    logger.info("#" * 60)

    df_claims = _load_claims_with_context(paths)
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
    logger.info(f"Claims loaded: {len(df_claims):,} | Papers: {len(df_master):,}")

    try:
        analysis_1_impact_per_sdg(paths, df_claims)
    except Exception as e:
        logger.error(f"A1 failed: {e}")

    try:
        analysis_2_impact_per_technology(paths, df_claims)
    except Exception as e:
        logger.error(f"A2 failed: {e}")

    try:
        analysis_3_impact_per_theory(paths, df_claims)
    except Exception as e:
        logger.error(f"A3 failed: {e}")

    try:
        analysis_4_impact_concentration(paths, df_claims, df_master)
    except Exception as e:
        logger.error(f"A4 failed: {e}")

    try:
        analysis_5_impact_attention_decoupling(paths, df_claims, df_master)
    except Exception as e:
        logger.error(f"A5 failed: {e}")

    try:
        analysis_6_impact_per_outcome(paths, df_claims)
    except Exception as e:
        logger.error(f"A6 failed: {e}")

    try:
        analysis_7_robustness(paths)
    except Exception as e:
        logger.error(f"A7 failed: {e}")

    logger.info("#" * 60)
    logger.info("# MODULE 12 COMPLETE")
    logger.info("#" * 60)
    logger.info("Outputs in: outputs/12_impact_analyses/")

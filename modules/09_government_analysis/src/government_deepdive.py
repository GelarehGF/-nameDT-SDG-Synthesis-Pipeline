"""
Module 16: Government Deep-Dive Analysis

Focused supplementary module on government's role in DT-SDG impact.
Tests government-specific patterns across technology, outcome, SDG, and
multi-stakeholder co-occurrence configurations.

PRE-REGISTERED RESEARCH QUESTIONS (locked alongside Module 15 hypotheses):
G-RQ1: With which technologies is government most positive-impact associated?
G-RQ2: With which outcomes is government most positive-impact associated?
G-RQ3: Per SDG, does government presence shift the positive-impact rate?
G-RQ4: Does government interact (moderate) with technology/outcome in
       predicting positive impact?
G-RQ5: When government co-occurs with another stakeholder, is the combined
       positive-impact rate higher than either alone?
G-RQ6: Are government-only claims more or less positive than gov+other-actor
       claims?

ANALYSES:
  G1 — Government × Technology subgroup analysis
  G2 — Government × Outcome subgroup analysis
  G3 — Government × SDG subgroup analysis
  G4 — Logistic regression with gov×tech and gov×outcome interactions
  G5 — Gov + Stakeholder pair effects (combined %positive)
  G6 — Gov-only vs gov+other stakeholders

OUTPUTS:
  outputs/16_government_deepdive/
    g1_government_x_technology.csv
    g2_government_x_outcome.csv
    g3_government_x_sdg.csv
    g4_logistic_with_interactions.csv
    g5_gov_pair_combinations.csv
    g6_gov_only_vs_combined.csv
    figures/
      g1_gov_x_tech_bars.png
      g2_gov_x_outcome_bars.png
      g3_gov_x_sdg_bars.png
      g4_top_interactions.png
"""
from __future__ import annotations

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

from .utils import load_dataframe


SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]
STAKEHOLDER_GROUPS = {
    "primary": ["firms_companies", "employees_workers", "consumers_customers",
                "investors_shareholders", "suppliers_supply_chain"],
    "secondary": ["government_state", "civil_society_ngos", "academia_researchers",
                  "communities", "international_organizations"],
    "marginalized": ["women_gender", "low_income_poverty", "rural_smallholders",
                     "youth_children", "indigenous_disabilities"],
}
ALL_STAKEHOLDERS = (STAKEHOLDER_GROUPS["primary"] +
                    STAKEHOLDER_GROUPS["secondary"] +
                    STAKEHOLDER_GROUPS["marginalized"])


def _wilson_ci(p, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = p / 100 if p > 1 else p
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    halfwidth = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - halfwidth) * 100, min(1.0, center + halfwidth) * 100)


def _cohens_h(p1, p2):
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return float(abs(phi1 - phi2))


def _two_prop_z(x1, n1, x2, n2):
    """Two-proportion z-test. Returns (z, p_value)."""
    from scipy.stats import norm
    if n1 < 5 or n2 < 5:
        return (0.0, 1.0)
    p1, p2 = x1/n1, x2/n2
    p_pool = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    p = 2 * (1 - norm.cdf(abs(z)))
    return (float(z), float(p))


def _load_data(paths):
    csv_path = paths.outputs_dir / "14_stakeholder_extraction" / "claims_with_stakeholders.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Module 14 output not found: {csv_path}")
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    direction_cols = [c for c in df.columns if c.startswith("direction_")]
    for col in direction_cols:
        df[col] = df[col].fillna("null").astype(str).replace("", "null")
    logger.info(f"[16] Loaded {len(df):,} claims")
    logger.info(f"[16] Government-tagged claims: {df['stk_government_state'].sum():,}")
    return df


# ---------------------------------------------------------------------------
# G1 — Government × Technology
# ---------------------------------------------------------------------------

def g1_government_technology(paths, df):
    logger.info("=" * 60)
    logger.info("G1 — Government × Technology")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gov_claims = df[df["stk_government_state"] == 1]
    non_gov_claims = df[df["stk_government_state"] == 0]

    rows = []
    for tech in sorted(df["dominant_technology"].dropna().unique()):
        if tech == "":
            continue
        gov_tech = gov_claims[gov_claims["dominant_technology"] == tech]
        non_gov_tech = non_gov_claims[non_gov_claims["dominant_technology"] == tech]
        n_gov = len(gov_tech)
        n_non = len(non_gov_tech)
        if n_gov < 30:
            continue
        x_gov = (gov_tech["direction_standard"] == "positive").sum()
        x_non = (non_gov_tech["direction_standard"] == "positive").sum()
        p_gov = x_gov / n_gov
        p_non = x_non / n_non if n_non > 0 else 0
        ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
        z, pv = _two_prop_z(x_gov, n_gov, x_non, n_non)
        h = _cohens_h(p_gov, p_non)
        rows.append({
            "technology": tech,
            "n_gov_claims": n_gov,
            "n_non_gov_claims": n_non,
            "pct_pos_gov": round(p_gov * 100, 2),
            "ci_lo_gov": round(ci_lo, 2),
            "ci_hi_gov": round(ci_hi, 2),
            "pct_pos_non_gov": round(p_non * 100, 2),
            "diff_pp": round((p_gov - p_non) * 100, 2),
            "z": round(z, 4),
            "p_value": round(pv, 6),
            "cohens_h": round(h, 4),
            "significant_05": pv < 0.05,
        })

    df_g1 = pd.DataFrame(rows).sort_values("diff_pp", ascending=False).reset_index(drop=True)
    df_g1.to_csv(out_dir / "g1_government_x_technology.csv", index=False)
    logger.info(f"\n[G1] Government effect per technology:")
    logger.info("\n" + df_g1.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(11, max(5, 0.5 * len(df_g1))))
    df_plot = df_g1.sort_values("diff_pp")
    y = np.arange(len(df_plot))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df_plot["diff_pp"]]
    ax.barh(y, df_plot["diff_pp"], color=colors, alpha=0.85, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    for i, row in df_plot.reset_index(drop=True).iterrows():
        val = row["diff_pp"]
        marker = "*" if row["significant_05"] else ""
        x_pos = val + 0.3 if val >= 0 else val - 0.3
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, i, f"{val:+.1f}pp{marker} (n_gov={row['n_gov_claims']:,})",
                va="center", ha=ha, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["technology"])
    ax.set_xlabel("Differential (%positive in gov claims) − (%positive in non-gov claims)")
    ax.set_title("Government Effect Per Technology\n"
                 "Green = government BOOSTS positive rate vs non-gov claims\n"
                 "Red = government DEPRESSES positive rate vs non-gov claims\n"
                 "* = significant at p<0.05")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "g1_gov_x_tech_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# G2 — Government × Outcome
# ---------------------------------------------------------------------------

def g2_government_outcome(paths, df):
    logger.info("=" * 60)
    logger.info("G2 — Government × Outcome")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"
    fig_dir = out_dir / "figures"

    gov_claims = df[df["stk_government_state"] == 1]
    non_gov_claims = df[df["stk_government_state"] == 0]

    rows = []
    for outcome in sorted(df["dominant_outcome"].dropna().unique()):
        if outcome == "":
            continue
        gov_out = gov_claims[gov_claims["dominant_outcome"] == outcome]
        non_gov_out = non_gov_claims[non_gov_claims["dominant_outcome"] == outcome]
        n_gov = len(gov_out)
        n_non = len(non_gov_out)
        if n_gov < 30:
            continue
        x_gov = (gov_out["direction_standard"] == "positive").sum()
        x_non = (non_gov_out["direction_standard"] == "positive").sum()
        p_gov = x_gov / n_gov
        p_non = x_non / n_non if n_non > 0 else 0
        ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
        z, pv = _two_prop_z(x_gov, n_gov, x_non, n_non)
        h = _cohens_h(p_gov, p_non)
        rows.append({
            "outcome": outcome,
            "n_gov_claims": n_gov,
            "n_non_gov_claims": n_non,
            "pct_pos_gov": round(p_gov * 100, 2),
            "ci_lo_gov": round(ci_lo, 2),
            "ci_hi_gov": round(ci_hi, 2),
            "pct_pos_non_gov": round(p_non * 100, 2),
            "diff_pp": round((p_gov - p_non) * 100, 2),
            "z": round(z, 4),
            "p_value": round(pv, 6),
            "cohens_h": round(h, 4),
            "significant_05": pv < 0.05,
        })

    df_g2 = pd.DataFrame(rows).sort_values("diff_pp", ascending=False).reset_index(drop=True)
    df_g2.to_csv(out_dir / "g2_government_x_outcome.csv", index=False)
    logger.info(f"\n[G2] Government effect per outcome:")
    logger.info("\n" + df_g2.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, max(5, 0.5 * len(df_g2))))
    df_plot = df_g2.sort_values("diff_pp")
    y = np.arange(len(df_plot))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df_plot["diff_pp"]]
    ax.barh(y, df_plot["diff_pp"], color=colors, alpha=0.85, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    for i, row in df_plot.reset_index(drop=True).iterrows():
        val = row["diff_pp"]
        marker = "*" if row["significant_05"] else ""
        x_pos = val + 0.3 if val >= 0 else val - 0.3
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, i, f"{val:+.1f}pp{marker} (n_gov={row['n_gov_claims']:,})",
                va="center", ha=ha, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["outcome"])
    ax.set_xlabel("Differential (%positive in gov claims) − (%positive in non-gov claims)")
    ax.set_title("Government Effect Per Outcome\n"
                 "Green = government BOOSTS positive rate | Red = depresses\n"
                 "* = significant at p<0.05")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "g2_gov_x_outcome_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# G3 — Government × SDG
# ---------------------------------------------------------------------------

def g3_government_sdg(paths, df):
    logger.info("=" * 60)
    logger.info("G3 — Government × SDG")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"
    fig_dir = out_dir / "figures"
    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"

    gov_claims = df[df["stk_government_state"] == 1]
    non_gov_claims = df[df["stk_government_state"] == 0]

    rows = []
    for sdg in SDG_ORDER:
        gov_s = gov_claims[gov_claims[sdg_col] == sdg]
        non_gov_s = non_gov_claims[non_gov_claims[sdg_col] == sdg]
        n_gov = len(gov_s)
        n_non = len(non_gov_s)
        if n_gov < 30:
            continue
        x_gov = (gov_s["direction_standard"] == "positive").sum()
        x_non = (non_gov_s["direction_standard"] == "positive").sum()
        p_gov = x_gov / n_gov
        p_non = x_non / n_non if n_non > 0 else 0
        ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
        z, pv = _two_prop_z(x_gov, n_gov, x_non, n_non)
        h = _cohens_h(p_gov, p_non)
        rows.append({
            "sdg": sdg,
            "n_gov_claims": n_gov,
            "n_non_gov_claims": n_non,
            "pct_pos_gov": round(p_gov * 100, 2),
            "ci_lo_gov": round(ci_lo, 2),
            "ci_hi_gov": round(ci_hi, 2),
            "pct_pos_non_gov": round(p_non * 100, 2),
            "diff_pp": round((p_gov - p_non) * 100, 2),
            "z": round(z, 4),
            "p_value": round(pv, 6),
            "cohens_h": round(h, 4),
            "significant_05": pv < 0.05,
        })

    df_g3 = pd.DataFrame(rows).sort_values("diff_pp", ascending=False).reset_index(drop=True)
    df_g3.to_csv(out_dir / "g3_government_x_sdg.csv", index=False)
    logger.info(f"\n[G3] Government effect per SDG:")
    logger.info("\n" + df_g3.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, max(5, 0.5 * len(df_g3))))
    df_plot = df_g3.sort_values("diff_pp")
    y = np.arange(len(df_plot))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in df_plot["diff_pp"]]
    ax.barh(y, df_plot["diff_pp"], color=colors, alpha=0.85, edgecolor="black")
    ax.axvline(0, color="black", linewidth=1)
    for i, row in df_plot.reset_index(drop=True).iterrows():
        val = row["diff_pp"]
        marker = "*" if row["significant_05"] else ""
        x_pos = val + 0.3 if val >= 0 else val - 0.3
        ha = "left" if val >= 0 else "right"
        ax.text(x_pos, i, f"{val:+.1f}pp{marker} (n_gov={row['n_gov_claims']:,})",
                va="center", ha=ha, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["sdg"])
    ax.set_xlabel("Differential (%positive in gov claims) − (%positive in non-gov claims)")
    ax.set_title("Government Effect Per SDG\n* = significant at p<0.05")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "g3_gov_x_sdg_bars.png", dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# G4 — Logistic Regression with Government × Tech and Government × Outcome Interactions
# ---------------------------------------------------------------------------

def g4_logistic_interactions(paths, df):
    logger.info("=" * 60)
    logger.info("G4 — Logistic Regression with Government Interactions")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"
    fig_dir = out_dir / "figures"

    try:
        import statsmodels.api as sm
    except ImportError:
        logger.error("[G4] statsmodels required")
        return

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"

    d = df.copy()
    d = d[d[sdg_col].notna() & (d[sdg_col] != "")]
    d = d[d["dominant_technology"].notna() & (d["dominant_technology"] != "")]
    d = d[d["dominant_outcome"].notna() & (d["dominant_outcome"] != "")]
    d["is_positive"] = (d["direction_standard"] == "positive").astype(int)
    d["is_gov"] = d["stk_government_state"].astype(int)

    # Build dummies
    sdg_d = pd.get_dummies(d[sdg_col], prefix="sdg", drop_first=True).astype(np.float64)
    tech_d = pd.get_dummies(d["dominant_technology"], prefix="tech", drop_first=True).astype(np.float64)
    out_d = pd.get_dummies(d["dominant_outcome"], prefix="out", drop_first=True).astype(np.float64)
    gov_d = d["is_gov"].astype(np.float64).reset_index(drop=True)

    # Reset all indices to align
    sdg_d = sdg_d.reset_index(drop=True)
    tech_d = tech_d.reset_index(drop=True)
    out_d = out_d.reset_index(drop=True)

    # Government × Tech interactions
    gov_tech_interactions = pd.DataFrame({
        f"gov_x_{col}": (gov_d * tech_d[col]).values
        for col in tech_d.columns
    })

    # Government × Outcome interactions
    gov_out_interactions = pd.DataFrame({
        f"gov_x_{col}": (gov_d * out_d[col]).values
        for col in out_d.columns
    })

    X = pd.concat([sdg_d, tech_d, out_d,
                   pd.DataFrame({"is_gov": gov_d.values}),
                   gov_tech_interactions, gov_out_interactions], axis=1)
    Xc = sm.add_constant(X.astype(np.float64))
    y = d["is_positive"].values.astype(np.float64)

    logger.info(f"[G4] Fitting interaction logistic model: n={len(d):,}, features={Xc.shape[1]}")
    model = sm.Logit(y, Xc).fit(disp=0, maxiter=400)

    coefs = []
    for feat in model.params.index:
        coef = float(model.params[feat])
        se = float(model.bse[feat])
        z = float(model.tvalues[feat])
        p = float(model.pvalues[feat])
        ci_lo, ci_hi = float(model.conf_int().loc[feat, 0]), float(model.conf_int().loc[feat, 1])
        coefs.append({
            "feature": feat,
            "coef": round(coef, 4),
            "std_error": round(se, 4),
            "z": round(z, 4),
            "p_value": round(p, 6),
            "odds_ratio": round(np.exp(coef), 4),
            "or_ci_lo": round(np.exp(ci_lo), 4),
            "or_ci_hi": round(np.exp(ci_hi), 4),
            "significant_05": p < 0.05,
            "is_gov_main": feat == "is_gov",
            "is_gov_x_tech": feat.startswith("gov_x_tech_"),
            "is_gov_x_out": feat.startswith("gov_x_out_"),
        })
    df_coefs = pd.DataFrame(coefs).sort_values("p_value").reset_index(drop=True)
    df_coefs.to_csv(out_dir / "g4_logistic_with_interactions.csv", index=False)

    # Main gov effect plus interactions
    main_gov = df_coefs[df_coefs["is_gov_main"]]
    gov_tech_i = df_coefs[df_coefs["is_gov_x_tech"]].sort_values("p_value")
    gov_out_i = df_coefs[df_coefs["is_gov_x_out"]].sort_values("p_value")

    logger.info(f"\n[G4] Main government effect (controlling for tech/outcome/SDG and interactions):")
    if len(main_gov) > 0:
        logger.info("\n" + main_gov[["feature", "coef", "odds_ratio", "or_ci_lo", "or_ci_hi", "p_value", "significant_05"]].to_string(index=False))

    logger.info(f"\n[G4] Government × Technology interactions:")
    logger.info("\n" + gov_tech_i[["feature", "coef", "odds_ratio", "or_ci_lo", "or_ci_hi", "p_value", "significant_05"]].head(15).to_string(index=False))

    logger.info(f"\n[G4] Government × Outcome interactions:")
    logger.info("\n" + gov_out_i[["feature", "coef", "odds_ratio", "or_ci_lo", "or_ci_hi", "p_value", "significant_05"]].head(15).to_string(index=False))

    # Plot top interactions
    sig_interactions = pd.concat([gov_tech_i, gov_out_i])
    sig_interactions = sig_interactions[sig_interactions["significant_05"]].sort_values("coef", ascending=True)
    if len(sig_interactions) > 0:
        fig, ax = plt.subplots(figsize=(12, max(5, 0.5 * len(sig_interactions))))
        y = np.arange(len(sig_interactions))
        colors = ["#2ca02c" if c >= 0 else "#d62728" for c in sig_interactions["coef"]]
        ax.barh(y, sig_interactions["coef"], color=colors, alpha=0.85, edgecolor="black")
        ax.axvline(0, color="black", linewidth=1)
        for i, (_, row) in enumerate(sig_interactions.iterrows()):
            ax.text(row["coef"] + 0.005 * np.sign(row["coef"]), i,
                    f"OR={row['odds_ratio']:.2f} [{row['or_ci_lo']:.2f},{row['or_ci_hi']:.2f}]",
                    va="center", ha="left" if row["coef"] > 0 else "right", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(sig_interactions["feature"])
        ax.set_xlabel("Interaction coefficient (log-odds scale)")
        ax.set_title("Significant Government × {Technology, Outcome} Interactions\n"
                     "Green = government AMPLIFIES positive impact in this combination\n"
                     "Red = government DEPRESSES positive impact in this combination")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "g4_top_interactions.png", dpi=300, bbox_inches="tight")
        plt.close()


# ---------------------------------------------------------------------------
# G5 — Government Pair Effects
# ---------------------------------------------------------------------------

def g5_gov_pair_effects(paths, df):
    logger.info("=" * 60)
    logger.info("G5 — Government + Other Stakeholder Pair Effects")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"

    gov_only = df[(df["stk_government_state"] == 1)]

    rows = []
    other_stks = [s for s in ALL_STAKEHOLDERS if s != "government_state"]
    for other in other_stks:
        sub = gov_only[gov_only[f"stk_{other}"] == 1]
        n = len(sub)
        if n < 30:
            continue
        n_pos = (sub["direction_standard"] == "positive").sum()
        pct_pos = n_pos / n * 100
        ci_lo, ci_hi = _wilson_ci(pct_pos, n)
        # Compare to government overall
        gov_n = len(gov_only)
        gov_pos = (gov_only["direction_standard"] == "positive").sum()
        z, pv = _two_prop_z(n_pos, n, gov_pos, gov_n)
        rows.append({
            "paired_stakeholder": other,
            "group": next(g for g, cats in STAKEHOLDER_GROUPS.items() if other in cats),
            "n_claims_gov_plus_other": n,
            "pct_pos_combined": round(pct_pos, 2),
            "ci_lo": round(ci_lo, 2),
            "ci_hi": round(ci_hi, 2),
            "pct_pos_gov_overall": round(gov_pos / gov_n * 100, 2),
            "diff_from_gov_baseline_pp": round(pct_pos - (gov_pos / gov_n * 100), 2),
            "z_vs_gov_baseline": round(z, 4),
            "p_vs_gov_baseline": round(pv, 6),
            "significant_05": pv < 0.05,
        })

    df_g5 = pd.DataFrame(rows).sort_values("diff_from_gov_baseline_pp", ascending=False).reset_index(drop=True)
    df_g5.to_csv(out_dir / "g5_gov_pair_combinations.csv", index=False)
    logger.info(f"\n[G5] Government + paired stakeholder effects (vs gov-overall baseline):")
    logger.info("\n" + df_g5.to_string(index=False))


# ---------------------------------------------------------------------------
# G6 — Gov-only vs Multi-Stakeholder
# ---------------------------------------------------------------------------

def g6_gov_only_vs_multi(paths, df):
    logger.info("=" * 60)
    logger.info("G6 — Government Alone vs Government + Other Stakeholders")
    logger.info("=" * 60)
    out_dir = paths.outputs_dir / "16_government_deepdive"

    gov_claims = df[df["stk_government_state"] == 1].copy()
    # Count other stakeholders per claim
    other_cols = [f"stk_{s}" for s in ALL_STAKEHOLDERS if s != "government_state"]
    gov_claims["n_other_stks"] = gov_claims[other_cols].sum(axis=1)

    rows = []
    for label, sub in [
        ("government_only (no other stakeholders)", gov_claims[gov_claims["n_other_stks"] == 0]),
        ("government + 1 other stakeholder", gov_claims[gov_claims["n_other_stks"] == 1]),
        ("government + 2 others", gov_claims[gov_claims["n_other_stks"] == 2]),
        ("government + 3-4 others", gov_claims[gov_claims["n_other_stks"].isin([3, 4])]),
        ("government + 5+ others", gov_claims[gov_claims["n_other_stks"] >= 5]),
    ]:
        n = len(sub)
        if n < 20:
            continue
        n_pos = (sub["direction_standard"] == "positive").sum()
        n_neg = (sub["direction_standard"] == "negative").sum()
        pct_pos = n_pos / n * 100
        ci_lo, ci_hi = _wilson_ci(pct_pos, n)
        rows.append({
            "configuration": label,
            "n_claims": n,
            "pct_positive": round(pct_pos, 2),
            "ci_lo": round(ci_lo, 2),
            "ci_hi": round(ci_hi, 2),
            "pct_negative": round(n_neg / n * 100, 2),
        })

    df_g6 = pd.DataFrame(rows)
    df_g6.to_csv(out_dir / "g6_gov_only_vs_combined.csv", index=False)
    logger.info(f"\n[G6] Government alone vs in combination:")
    logger.info("\n" + df_g6.to_string(index=False))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module16(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 16 — GOVERNMENT DEEP-DIVE ANALYSIS")
    logger.info("#" * 60)

    df = _load_data(paths)

    g1_government_technology(paths, df)
    g2_government_outcome(paths, df)
    g3_government_sdg(paths, df)
    g4_logistic_interactions(paths, df)
    g5_gov_pair_effects(paths, df)
    g6_gov_only_vs_multi(paths, df)

    logger.info("#" * 60)
    logger.info("# MODULE 16 COMPLETE")
    logger.info("#" * 60)
    logger.info(f"Outputs in: outputs/16_government_deepdive/")

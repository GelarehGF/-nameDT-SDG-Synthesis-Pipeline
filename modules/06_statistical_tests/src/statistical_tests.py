"""
Module 13: Statistical Inference on DT Impact Findings

Converts Module 12 descriptive findings into inferential statistics with
p-values, effect sizes, and confidence intervals expected at top-tier
journal review.

TESTS PERFORMED:

T1 — Chi-Square Independence: Direction × SDG
  H0: Direction distribution is independent of SDG.
  H1: Direction depends on SDG.
  Plus Cramér's V effect size and standardized residuals.

T2 — Chi-Square Independence: Direction × Technology
  Tests the platform vs IoT finding (38% vs 48% positive).

T3 — Chi-Square Independence: Direction × Theory
  Tests the strategic-vs-acceptance theory split (43% TOE vs 33% UTAUT).

T4 — Chi-Square Independence: Direction × Outcome
  Tests efficiency-vs-equity finding (50% efficiency vs 33% inclusion).

T5 — Pairwise Post-hoc with Bonferroni Correction
  For each significant test (T1-T4), pairwise comparisons of % positive
  between top vs bottom categories. Bonferroni-adjusted alpha.

T6 — Two-Proportion Z-Tests (Targeted Substantive Comparisons)
  Specific hypothesis tests:
    - Platform vs IoT positive rate
    - TOE vs UTAUT positive rate
    - Efficiency vs Inclusion positive rate
    - SDG9 vs SDG5 positive rate (highest vs lowest attention)
  With Cohen's h effect size for each.

T7 — Logistic Regression: Pr(positive | technology, theory, outcome)
  Multivariate test: which factors INDEPENDENTLY predict positive impact?
  Controls for confounding (e.g., is the platform-low effect just because
  platform is most-used in low-positive theories?).

OUTPUTS:
  outputs/13_statistical_tests/
    t1_direction_x_sdg/                 (chi-square, residuals, Cramér's V)
    t2_direction_x_technology/
    t3_direction_x_theory/
    t4_direction_x_outcome/
    t5_pairwise_bonferroni/
    t6_targeted_z_tests/
    t7_logistic_regression/
    summary_statistical_findings.csv     (one-row-per-finding master table)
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


# ---------------------------------------------------------------------------
# Helper: load and prep claims data (preserve null direction string)
# ---------------------------------------------------------------------------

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
    return df_claims


def _cramers_v(chi2, n, r, c):
    """Cramér's V effect size for chi-square independence."""
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1))))


def _interpret_cramers_v(v, df):
    """Cohen's interpretation thresholds for Cramér's V (depends on df)."""
    # Approximate thresholds from Cohen (1988) for tables of varying size
    small, medium, large = 0.10, 0.30, 0.50
    if v >= large:
        return "Large"
    elif v >= medium:
        return "Medium"
    elif v >= small:
        return "Small"
    else:
        return "Negligible"


def _cohens_h(p1, p2):
    """Cohen's h effect size for two proportions."""
    phi1 = 2 * np.arcsin(np.sqrt(p1))
    phi2 = 2 * np.arcsin(np.sqrt(p2))
    return float(abs(phi1 - phi2))


def _interpret_cohens_h(h):
    if h >= 0.80:
        return "Large"
    elif h >= 0.50:
        return "Medium"
    elif h >= 0.20:
        return "Small"
    else:
        return "Negligible"


# ---------------------------------------------------------------------------
# T1-T4: Chi-Square Independence Tests
# ---------------------------------------------------------------------------

def chi_square_independence(df_claims, group_col, label, out_dir, direction_col="direction_standard"):
    """Chi-square independence test for direction × group_col.

    Returns a contingency table, chi2 statistic, p-value, Cramér's V,
    standardized residuals, and a heatmap visualization.
    """
    from scipy.stats import chi2_contingency

    sub = df_claims[df_claims[group_col].notna()].copy()
    sub = sub[sub[group_col] != ""]
    contingency = pd.crosstab(sub[group_col], sub[direction_col])
    contingency = contingency.reindex(columns=DIRECTION_OPTIONS, fill_value=0)

    chi2, p_value, dof, expected = chi2_contingency(contingency.values)
    n_total = contingency.values.sum()
    cramers_v = _cramers_v(chi2, n_total, *contingency.shape)
    interp = _interpret_cramers_v(cramers_v, dof)

    # Standardized residuals: (observed - expected) / sqrt(expected)
    residuals = (contingency.values - expected) / np.sqrt(expected)
    residuals_df = pd.DataFrame(residuals, index=contingency.index, columns=contingency.columns)

    # Save outputs
    contingency.to_csv(out_dir / f"{label}_contingency_table.csv")
    residuals_df.to_csv(out_dir / f"{label}_standardized_residuals.csv")

    summary = pd.DataFrame([{
        "test": f"chi_square_direction_x_{label}",
        "n_observations": n_total,
        "chi_square_stat": round(chi2, 4),
        "df": dof,
        "p_value": round(p_value, 6) if p_value > 1e-6 else f"<1e-6",
        "cramers_v": round(cramers_v, 4),
        "effect_size_interpretation": interp,
        "is_significant_at_05": p_value < 0.05,
        "is_significant_at_01": p_value < 0.01,
        "is_significant_at_001": p_value < 0.001,
    }])
    summary.to_csv(out_dir / f"{label}_summary.csv", index=False)

    logger.info(f"\n[Chi-square: direction × {label}]")
    logger.info(f"  n = {n_total:,}, chi2 = {chi2:.2f}, df = {dof}, p = {p_value:.4g}")
    logger.info(f"  Cramér's V = {cramers_v:.4f} ({interp})")
    logger.info(f"  Significant at α=0.05: {p_value < 0.05}, α=0.001: {p_value < 0.001}")

    # Heatmap of standardized residuals
    fig, ax = plt.subplots(figsize=(11, max(5, len(contingency) * 0.4)))
    abs_max = np.abs(residuals).max()
    im = ax.imshow(residuals, cmap="RdBu_r", aspect="auto",
                   vmin=-abs_max, vmax=abs_max)
    ax.set_xticks(range(len(contingency.columns)))
    ax.set_xticklabels(contingency.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(contingency.index)))
    ax.set_yticklabels(contingency.index)
    for i in range(len(contingency.index)):
        for j in range(len(contingency.columns)):
            color = "white" if abs(residuals[i, j]) > abs_max * 0.5 else "black"
            ax.text(j, i, f"{residuals[i, j]:.1f}", ha="center", va="center",
                    color=color, fontsize=9)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Standardized residual\n(>2 = significantly more than expected;\n<-2 = significantly less)")
    ax.set_title(f"Standardized Residuals: Direction × {label.replace('_', ' ').title()}\n"
                 f"χ²({dof}) = {chi2:.1f}, p = {p_value:.3g}, Cramér's V = {cramers_v:.3f} ({interp})")
    plt.tight_layout()
    plt.savefig(out_dir / f"{label}_residuals_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "test": f"chi_square_direction_x_{label}",
        "chi2": chi2, "df": dof, "p_value": p_value,
        "cramers_v": cramers_v, "interp": interp,
        "n": n_total, "contingency": contingency,
    }


# ---------------------------------------------------------------------------
# T5: Pairwise Post-hoc with Bonferroni
# ---------------------------------------------------------------------------

def pairwise_proportion_tests(df_claims, group_col, label, out_dir,
                              direction_col="direction_standard",
                              positive_label="positive"):
    """Pairwise two-proportion z-tests with Bonferroni correction.

    Tests the % positive between every pair of groups in group_col.
    """
    from itertools import combinations
    from scipy.stats import norm

    sub = df_claims[df_claims[group_col].notna()].copy()
    sub = sub[sub[group_col] != ""]

    # Per-group: count positive and total
    group_stats = sub.groupby(group_col).apply(
        lambda x: pd.Series({
            "n_positive": (x[direction_col] == positive_label).sum(),
            "n_total": len(x),
            "p_hat": (x[direction_col] == positive_label).sum() / len(x),
        }), include_groups=False
    ).reset_index()

    groups = group_stats[group_col].tolist()
    n_groups = len(groups)
    n_pairs = n_groups * (n_groups - 1) // 2
    bonferroni_alpha = 0.05 / n_pairs if n_pairs > 0 else 0.05

    rows = []
    for g1, g2 in combinations(groups, 2):
        s1 = group_stats[group_stats[group_col] == g1].iloc[0]
        s2 = group_stats[group_stats[group_col] == g2].iloc[0]
        n1, n2 = s1["n_total"], s2["n_total"]
        x1, x2 = s1["n_positive"], s2["n_positive"]
        p1, p2 = s1["p_hat"], s2["p_hat"]
        # Pooled proportion
        p_pool = (x1 + x2) / (n1 + n2)
        # SE
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))
        if se == 0:
            continue
        z = (p1 - p2) / se
        p_value = 2 * (1 - norm.cdf(abs(z)))
        cohens_h = _cohens_h(p1, p2)
        rows.append({
            "group_1": g1, "group_2": g2,
            "n_1": int(n1), "n_2": int(n2),
            "p_hat_1": round(p1, 4), "p_hat_2": round(p2, 4),
            "diff_pp": round((p1 - p2) * 100, 2),
            "z_statistic": round(z, 4),
            "p_value_uncorrected": round(p_value, 6),
            "p_value_bonferroni": round(min(p_value * n_pairs, 1.0), 6),
            "significant_after_bonferroni": p_value * n_pairs < 0.05,
            "cohens_h": round(cohens_h, 4),
            "cohens_h_interpretation": _interpret_cohens_h(cohens_h),
        })

    df_out = pd.DataFrame(rows).sort_values("p_value_uncorrected").reset_index(drop=True)
    df_out.to_csv(out_dir / f"{label}_pairwise_bonferroni.csv", index=False)

    logger.info(f"\n[Pairwise: {label}, Bonferroni-corrected]")
    logger.info(f"  Total pairs tested: {n_pairs}")
    logger.info(f"  Bonferroni-adjusted α = {bonferroni_alpha:.6f}")
    n_sig = df_out["significant_after_bonferroni"].sum()
    logger.info(f"  Pairs significant after Bonferroni: {n_sig}/{n_pairs}")
    if n_sig > 0:
        top = df_out[df_out["significant_after_bonferroni"]].head(10)
        logger.info(f"  Top 10 significant pairs:\n{top[['group_1', 'group_2', 'diff_pp', 'p_value_bonferroni', 'cohens_h_interpretation']].to_string(index=False)}")


# ---------------------------------------------------------------------------
# T6: Targeted Two-Proportion Z-Tests (substantive hypotheses)
# ---------------------------------------------------------------------------

def targeted_z_tests(df_claims, paths):
    """Specific hypothesis tests on key substantive comparisons."""
    from scipy.stats import norm

    out_dir = paths.outputs_dir / "13_statistical_tests" / "t6_targeted_z_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    direction_col = "direction_standard"

    targeted_comparisons = [
        # (group_col, group_a, group_b, hypothesis_label)
        ("dominant_technology", "platform", "IoT",
         "Platform vs IoT — most-studied DT vs highest-impact DT"),
        ("dominant_theory", "TOE", "UTAUT",
         "TOE vs UTAUT — strategic vs acceptance theory"),
        ("dominant_theory", "Dynamic_Capabilities", "TAM",
         "Dynamic Capabilities vs TAM — strategic vs acceptance theory"),
        ("dominant_outcome", "efficiency", "inclusion",
         "Efficiency vs Inclusion — instrumental vs social-justice outcomes"),
        ("dominant_outcome", "efficiency", "equity",
         "Efficiency vs Equity — instrumental vs social-justice outcomes"),
        ("sdg_hybrid", "SDG9", "SDG5",
         "SDG9 vs SDG5 — highest-attention vs lowest-positive SDG"),
        ("sdg_hybrid", "SDG11", "SDG5",
         "SDG11 vs SDG5 — highest-positive vs lowest-positive SDG"),
    ]

    for group_col, gA, gB, label in targeted_comparisons:
        sub = df_claims[df_claims[group_col].isin([gA, gB])]
        if len(sub) == 0:
            continue

        sub_a = sub[sub[group_col] == gA]
        sub_b = sub[sub[group_col] == gB]

        n_a, n_b = len(sub_a), len(sub_b)
        if n_a < 10 or n_b < 10:
            logger.warning(f"[T6] Insufficient n for {label}: n_a={n_a}, n_b={n_b}")
            continue

        x_a = (sub_a[direction_col] == "positive").sum()
        x_b = (sub_b[direction_col] == "positive").sum()
        p_a = x_a / n_a
        p_b = x_b / n_b

        p_pool = (x_a + x_b) / (n_a + n_b)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
        z = (p_a - p_b) / se if se > 0 else 0
        p_value = 2 * (1 - norm.cdf(abs(z)))
        h = _cohens_h(p_a, p_b)

        rows.append({
            "hypothesis": label,
            "group_a": gA, "group_b": gB,
            "n_a": n_a, "n_b": n_b,
            "p_hat_a": round(p_a, 4), "p_hat_b": round(p_b, 4),
            "diff_pp": round((p_a - p_b) * 100, 2),
            "z_statistic": round(z, 4),
            "p_value": round(p_value, 6) if p_value > 1e-6 else "<1e-6",
            "cohens_h": round(h, 4),
            "cohens_h_interpretation": _interpret_cohens_h(h),
            "verdict": "REJECT H0" if p_value < 0.05 else "fail to reject H0",
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "t6_targeted_z_tests.csv", index=False)
    logger.info("\n[T6 — Targeted Z-Tests on Substantive Hypotheses]")
    logger.info("\n" + df_out.to_string(index=False))


# ---------------------------------------------------------------------------
# T7: Logistic Regression
# ---------------------------------------------------------------------------

def logistic_regression(df_claims, paths):
    """Multivariate test: which factors INDEPENDENTLY predict positive impact?

    Models: positive (1) vs not-positive (0) as a function of:
      - dominant_technology (categorical)
      - dominant_theory (categorical)
      - dominant_outcome (categorical)

    Reports coefficients, standard errors, z-statistics, p-values, and
    odds ratios with 95% CIs.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    out_dir = paths.outputs_dir / "13_statistical_tests" / "t7_logistic_regression"
    out_dir.mkdir(parents=True, exist_ok=True)

    direction_col = "direction_standard"
    df = df_claims.copy()
    df = df[df[direction_col].notna()]
    df = df[(df["dominant_technology"].notna()) &
            (df["dominant_theory"].notna()) &
            (df["dominant_outcome"].notna())]
    df = df[(df["dominant_technology"] != "") &
            (df["dominant_theory"] != "") &
            (df["dominant_outcome"] != "")]

    df["is_positive"] = (df[direction_col] == "positive").astype(int)

    feat_cols = ["dominant_technology", "dominant_theory", "dominant_outcome"]
    X = pd.get_dummies(df[feat_cols], drop_first=True)
    feature_names = X.columns.tolist()

    # Reference categories
    refs = {col: df[col].mode()[0] for col in feat_cols}
    logger.info(f"[T7] Reference categories: {refs}")
    logger.info(f"[T7] Feature dimensions: {X.shape}")

    # Use statsmodels for inferential statistics
    try:
        import statsmodels.api as sm
        X_const = sm.add_constant(X.astype(np.float64))
        y = df["is_positive"].values.astype(np.float64)
        model = sm.Logit(y, X_const).fit(disp=0, maxiter=200)

        # Coefficient table
        coefs = model.params
        ses = model.bse
        z_stats = model.tvalues
        p_values = model.pvalues
        conf_int = model.conf_int()

        rows = []
        for feat in coefs.index:
            ci_lo, ci_hi = conf_int.loc[feat, 0], conf_int.loc[feat, 1]
            rows.append({
                "feature": feat,
                "coefficient": round(coefs[feat], 4),
                "std_error": round(ses[feat], 4),
                "z_statistic": round(z_stats[feat], 4),
                "p_value": round(p_values[feat], 6) if p_values[feat] > 1e-6 else "<1e-6",
                "odds_ratio": round(np.exp(coefs[feat]), 4),
                "or_ci_lo": round(np.exp(ci_lo), 4),
                "or_ci_hi": round(np.exp(ci_hi), 4),
                "significant_at_05": p_values[feat] < 0.05,
                "significant_at_001": p_values[feat] < 0.001,
            })

        df_coefs = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
        df_coefs.to_csv(out_dir / "t7_logistic_coefficients.csv", index=False)

        logger.info("\n[T7 — Logistic Regression: Pr(positive | tech, theory, outcome)]")
        logger.info(f"Reference categories: tech={refs['dominant_technology']}, "
                    f"theory={refs['dominant_theory']}, outcome={refs['dominant_outcome']}")
        logger.info(f"n = {len(df):,}, McFadden's pseudo-R² = {model.prsquared:.4f}")
        logger.info(f"LR test: chi2 = {model.llr:.2f}, p = {model.llr_pvalue:.4g}")
        logger.info("\nTop 15 coefficients by significance:")
        logger.info("\n" + df_coefs.head(15).to_string(index=False))

        # Model fit summary
        pd.DataFrame([{
            "n_observations": len(df),
            "log_likelihood": round(float(model.llf), 4),
            "lr_chi2": round(float(model.llr), 4),
            "lr_p_value": round(float(model.llr_pvalue), 6),
            "mcfadden_pseudo_r2": round(float(model.prsquared), 4),
            "aic": round(float(model.aic), 4),
            "bic": round(float(model.bic), 4),
        }]).to_csv(out_dir / "t7_model_fit.csv", index=False)

    except ImportError:
        logger.warning("[T7] statsmodels not installed; using sklearn (no p-values)")
        logger.warning("[T7] Install: pip install statsmodels")
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X, df["is_positive"])
        coef_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": clf.coef_[0],
            "odds_ratio": np.exp(clf.coef_[0]),
        }).sort_values("coefficient", key=lambda x: x.abs(), ascending=False)
        coef_df.to_csv(out_dir / "t7_logistic_coefficients_sklearn.csv", index=False)
        logger.info("[T7] Saved sklearn coefficients (no inferential stats)")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module13(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 13 — STATISTICAL TESTS ON IMPACT FINDINGS")
    logger.info("#" * 60)

    df_claims = _load_claims(paths)
    logger.info(f"Claims loaded: {len(df_claims):,}")

    # T1-T4: Chi-square independence
    test_summaries = []
    for group_col, label in [
        ("sdg_hybrid", "sdg"),
        ("dominant_technology", "technology"),
        ("dominant_theory", "theory"),
        ("dominant_outcome", "outcome"),
    ]:
        out_dir = paths.outputs_dir / "13_statistical_tests" / f"t{[label].index(label)+1 if label in ['sdg','technology','theory','outcome'] else 1}_direction_x_{label}"
        # Simpler: just use label-based naming
        out_dir = paths.outputs_dir / "13_statistical_tests" / f"direction_x_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = chi_square_independence(df_claims, group_col, label, out_dir)
            test_summaries.append(result)
        except Exception as e:
            logger.error(f"Chi-square direction × {label} failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    # T5: Pairwise post-hoc Bonferroni for technology, theory, outcome
    for group_col, label in [
        ("dominant_technology", "technology"),
        ("dominant_theory", "theory"),
        ("dominant_outcome", "outcome"),
    ]:
        out_dir = paths.outputs_dir / "13_statistical_tests" / "t5_pairwise_bonferroni"
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            pairwise_proportion_tests(df_claims, group_col, label, out_dir)
        except Exception as e:
            logger.error(f"Pairwise {label} failed: {e}")

    # T6: Targeted z-tests
    try:
        targeted_z_tests(df_claims, paths)
    except Exception as e:
        logger.error(f"T6 failed: {e}")

    # T7: Logistic regression
    try:
        logistic_regression(df_claims, paths)
    except Exception as e:
        logger.error(f"T7 failed: {e}")

    # Master summary
    if test_summaries:
        summary_rows = []
        for r in test_summaries:
            summary_rows.append({
                "test": r["test"],
                "n_observations": r["n"],
                "chi2": round(r["chi2"], 2),
                "df": r["df"],
                "p_value": round(r["p_value"], 6) if r["p_value"] > 1e-6 else "<1e-6",
                "cramers_v": round(r["cramers_v"], 4),
                "effect_size": r["interp"],
                "verdict": "REJECT H0 (Direction depends on group)" if r["p_value"] < 0.05 else "Fail to reject H0",
            })
        df_summary = pd.DataFrame(summary_rows)
        df_summary.to_csv(paths.outputs_dir / "13_statistical_tests" / "summary_chi_square_findings.csv", index=False)
        logger.info("\n[MASTER SUMMARY — Chi-Square Independence Tests]")
        logger.info("\n" + df_summary.to_string(index=False))

    logger.info("#" * 60)
    logger.info("# MODULE 13 COMPLETE")
    logger.info("#" * 60)
    logger.info("Outputs in: outputs/13_statistical_tests/")

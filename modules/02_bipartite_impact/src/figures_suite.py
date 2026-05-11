"""
Module 9c — Publication Figures Suite

Produces 10 figures supporting the synthesis paper and methodological paper,
plus a fix to the N3 label-overlap issue from the bipartite patch.

GROUP 1 — Headline Findings (synthesis paper):
  F1: SDG Attention Hierarchy (horizontal bar)
  F2: SDG Impact Distribution (stacked bar)
  F3: Attention vs % Positive Scatter
  F4: Cluster Structural Heatmap

GROUP 2 — Theory Geography:
  F5: Theory Specialization Heatmap
  F6: Theory-SDG Sankey Diagram

GROUP 3 — Methodological Figures:
  F7: Threshold Sensitivity Curve
  F8: Cross-Variant Agreement Visualization
  F9: Section Coverage Diagnostic

GROUP 4 — Cluster Profiles:
  F10: Cluster Radar Charts (8-cluster small multiples)

PLUS:
  N3 Bipartite — re-rendered with non-overlapping edge labels

Outputs:
  outputs/09_synthesis/figures/F<n>_<name>.{png,pdf}
  outputs/09_synthesis/networks/03_theory_sdg_bipartite.{png,pdf,gexf,graphml}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import pandas as pd
from loguru import logger

from .utils import load_dataframe


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]

SDG_COLORS = {
    "SDG1": "#E5243B", "SDG2": "#DDA63A", "SDG3": "#4C9F38", "SDG4": "#C5192D",
    "SDG5": "#FF3A21", "SDG6": "#26BDE2", "SDG7": "#FCC30B", "SDG8": "#A21942",
    "SDG9": "#FD6925", "SDG10": "#DD1367", "SDG11": "#FD9D24", "SDG12": "#BF8B2E",
    "SDG13": "#3F7E44", "SDG14": "#0A97D9", "SDG15": "#56C02B", "SDG16": "#00689D",
    "SDG17": "#19486A",
}

# Direction colors (RdYlGn-aligned)
DIRECTION_COLORS = {
    "positive": "#2E7D32",     # green
    "negative": "#C62828",     # red
    "null": "#9E9E9E",         # gray
    "conditional": "#1565C0",  # blue
    "mixed": "#F9A825",        # amber
}

CLUSTER_ORDER = [
    "SDG_1_2", "SDG_3_16", "SDG_5_8", "SDG_6_7",
    "SDG_9_11", "SDG_12_13", "SDG_14_15", "RESIDUAL",
]

PUB_RC = {
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
}


def _save(fig, path_no_ext: Path):
    """Save figure as PNG (300 DPI) and PDF (vector)."""
    fig.savefig(f"{path_no_ext}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{path_no_ext}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# F1 — SDG Attention Hierarchy
# ---------------------------------------------------------------------------

def figure_1_attention_hierarchy(paths, out_dir):
    """Horizontal bar chart of papers per SDG with 95% Wilson CIs."""
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test1_sdg_attention_hierarchy.csv")
    df = df.sort_values("n_papers", ascending=True).reset_index(drop=True)

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(8, 8))

    colors = [SDG_COLORS[s] for s in df["SDG"]]
    bars = ax.barh(df["SDG"], df["n_papers"], color=colors, edgecolor="black",
                   linewidth=0.5, alpha=0.9)

    # Compute Wilson CI half-widths (in count units, not pct)
    n_corpus = df["n_papers"].sum()
    ci_low_n = (df["ci95_lower"] / 100.0) * n_corpus
    ci_high_n = (df["ci95_upper"] / 100.0) * n_corpus
    ci_lower_err = df["n_papers"] - ci_low_n
    ci_upper_err = ci_high_n - df["n_papers"]
    ax.errorbar(df["n_papers"], df["SDG"],
                xerr=[ci_lower_err.clip(lower=0), ci_upper_err.clip(lower=0)],
                fmt="none", ecolor="black", capsize=2, linewidth=0.6, alpha=0.6)

    # Annotate counts at end of bars
    for bar, n, pct in zip(bars, df["n_papers"], df["pct_corpus"]):
        ax.text(bar.get_width() + max(df["n_papers"]) * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{int(n)} ({pct:.1f}%)",
                va="center", fontsize=8.5)

    ax.set_xlabel("Number of papers (dominant SDG)", fontsize=10)
    ax.set_title(
        f"SDG Attention Hierarchy\nCorpus n = {n_corpus:,} papers; 95% Wilson CIs",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, max(df["n_papers"]) * 1.18)

    plt.tight_layout()
    _save(fig, out_dir / "F1_sdg_attention_hierarchy")
    logger.info(f"[F1] SDG attention hierarchy: top SDG = {df.iloc[-1]['SDG']} ({df.iloc[-1]['n_papers']})")


# ---------------------------------------------------------------------------
# F2 — SDG Impact Distribution (stacked bar)
# ---------------------------------------------------------------------------

def figure_2_impact_distribution(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test2_sdg_impact_distribution.csv")

    # Sort by attention (n_total)
    df = df.sort_values("n_total", ascending=True).reset_index(drop=True)

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(10, 8))

    cats = ["positive", "conditional", "mixed", "null", "negative"]
    cum = np.zeros(len(df))
    for cat in cats:
        col = f"pct_{cat}"
        ax.barh(df["SDG"], df[col], left=cum, color=DIRECTION_COLORS[cat],
                edgecolor="white", linewidth=0.5, label=cat,
                alpha=0.9)
        cum += df[col].values

    # Annotate n_total on right side
    for i, n in enumerate(df["n_total"]):
        ax.text(101.5, i, f"n = {int(n):,}", va="center", fontsize=8, color="#444")

    ax.set_xlim(0, 115)
    ax.set_xlabel("Percentage of claims by direction (%)", fontsize=10)
    ax.set_title(
        "SDG Impact Direction Distribution\n"
        "Standard taxonomy, hybrid SDG attribution; n_claims_total shown on right",
        pad=10,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.12), ncol=5,
              frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.axvline(50, color="black", linestyle="--", linewidth=0.5, alpha=0.3)

    plt.tight_layout()
    _save(fig, out_dir / "F2_sdg_impact_distribution")
    logger.info("[F2] SDG impact distribution figure saved")


# ---------------------------------------------------------------------------
# F3 — Attention vs % Positive Scatter
# ---------------------------------------------------------------------------

def figure_3_attention_impact_scatter(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test3_attention_impact_scatter_data.csv")

    # Compute correlation again from the data
    from scipy.stats import spearmanr
    rho, p = spearmanr(df["attention_n_papers"], df["pct_positive_claims"])

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(9, 7))

    # Scatter points
    for _, r in df.iterrows():
        sdg = r["SDG"]
        x = r["attention_n_papers"]
        y = r["pct_positive_claims"]
        size = 100 + np.log1p(r["n_claims"]) * 80
        ax.scatter(x, y, s=size, color=SDG_COLORS.get(sdg, "#808080"),
                   edgecolors="black", linewidths=0.8, alpha=0.85, zorder=3)
        # Label offset
        ax.annotate(sdg, (x, y), xytext=(7, 6), textcoords="offset points",
                    fontsize=9, fontweight="bold", zorder=4)

    # Trend line (rank-based, since Spearman)
    x_log = np.log10(df["attention_n_papers"])
    y_vals = df["pct_positive_claims"]
    coef = np.polyfit(x_log, y_vals, 1)
    x_grid = np.linspace(x_log.min(), x_log.max(), 100)
    ax.plot(10**x_grid, np.polyval(coef, x_grid),
            "--", color="#444", linewidth=1.2, alpha=0.7, zorder=2,
            label=f"Linear fit on log(n) | ρ = {rho:+.3f}, p = {p:.3f}")

    ax.set_xscale("log")
    ax.set_xlabel("Number of papers (log scale, dominant SDG)")
    ax.set_ylabel("% positive impact claims")
    ax.set_title(
        f"Attention vs Impact Direction\n"
        f"Spearman ρ = {rho:+.3f} (p = {p:.4f}, n = {len(df)})",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.3, zorder=1)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    _save(fig, out_dir / "F3_attention_vs_positivity_scatter")
    logger.info(f"[F3] Attention-impact scatter: rho={rho:+.3f}, p={p:.4f}")


# ---------------------------------------------------------------------------
# F4 — Cluster Structural Heatmap
# ---------------------------------------------------------------------------

def figure_4_cluster_assortativity_heatmap(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test4_cluster_assortativity_summary.csv")

    # Order: clusters in CLUSTER_ORDER, then global last
    cluster_rows = [c for c in CLUSTER_ORDER if c in df["label"].values]
    global_rows = [c for c in df["label"].values if c not in CLUSTER_ORDER]
    ordered = cluster_rows + global_rows

    df = df.set_index("label").reindex(ordered).reset_index()

    metrics = ["assort_sdg", "assort_theory", "assort_outcome", "assort_technology"]
    metric_labels = ["SDG", "Theory", "Outcome", "Technology"]
    matrix = df[metrics].values

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(matrix, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")

    # Annotate cells
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            color = "white" if (v < 0.3 or v > 0.7) else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")

    ax.set_xticks(range(len(metric_labels)))
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df["label"].tolist(), fontsize=9)
    ax.set_xlabel("Assortativity dimension", fontsize=10)

    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Attribute assortativity", fontsize=9)

    ax.set_title(
        "Cluster Structural Profile — Attribute Assortativity\n"
        "Higher values = papers cluster within same attribute (segregated structure)",
        pad=10,
    )

    plt.tight_layout()
    _save(fig, out_dir / "F4_cluster_assortativity_heatmap")
    logger.info("[F4] Cluster assortativity heatmap saved")


# ---------------------------------------------------------------------------
# F5 — Theory Specialization Heatmap
# ---------------------------------------------------------------------------

def figure_5_theory_specialization_heatmap(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test5_theory_sdg_mediation.csv")

    # Order rows: clusters first, then global, RESIDUAL last
    cluster_rows = [c for c in CLUSTER_ORDER[:-1] if c in df["cluster"].values]  # exclude RESIDUAL
    other_rows = [c for c in df["cluster"].values if c not in cluster_rows]
    ordered = cluster_rows + other_rows
    df = df.set_index("cluster").reindex(ordered).reset_index()

    theory_cols = [c for c in df.columns if c not in ("cluster", "core_size")]
    theory_order = sorted(theory_cols)
    matrix = df[theory_order].values

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(11, 6))

    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=70, aspect="auto")

    # Annotate cells with values >= 5%
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if v >= 5:
                color = "white" if v > 40 else "black"
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    ax.set_xticks(range(len(theory_order)))
    ax.set_xticklabels([t.replace("_", " ") for t in theory_order], fontsize=9, rotation=30, ha="right")

    # Y-axis with cluster names + core sizes
    ylabels = [f"{c} (n={int(df.loc[df['cluster'] == c, 'core_size'].iloc[0])})" for c in df["cluster"]]
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(ylabels, fontsize=9)

    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("% of cluster core (top eigenvector centrality)", fontsize=9)

    ax.set_title(
        "Theory Specialization in Cluster Cores\n"
        "Each row sums to ~100%; cell shows % of cluster core anchored to that theory",
        pad=10,
    )

    plt.tight_layout()
    _save(fig, out_dir / "F5_theory_specialization_heatmap")
    logger.info("[F5] Theory specialization heatmap saved")


# ---------------------------------------------------------------------------
# F6 — Theory-SDG Sankey Diagram (matplotlib custom — no plotly dependency)
# ---------------------------------------------------------------------------

def figure_6_theory_sdg_sankey(paths, out_dir):
    """Custom matplotlib Sankey-style diagram for the theory-SDG flows.

    Built without plotly to keep the dependency footprint small and to ensure
    clean PDF/PNG export for journal submission.
    """
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    grouped = (
        df_master.groupby(["dominant_theory", "dominant_sdg"]).size()
        .reset_index(name="weight")
    )
    grouped = grouped[grouped["dominant_theory"].notna() & grouped["dominant_sdg"].notna()]
    grouped = grouped[grouped["dominant_sdg"].isin(SDG_ORDER)]
    grouped = grouped.sort_values("weight", ascending=False).head(30).reset_index(drop=True)

    # Compute totals for sorting
    theory_totals = grouped.groupby("dominant_theory")["weight"].sum().sort_values(ascending=False)
    sdg_totals = grouped.groupby("dominant_sdg")["weight"].sum().sort_values(ascending=False)

    theories = theory_totals.index.tolist()
    sdgs = sdg_totals.index.tolist()

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(13, 8))

    # Layout: theories on left, SDGs on right
    # Theory bar heights proportional to total flow
    total = grouped["weight"].sum()
    gap = 0.02
    left_x, right_x = 0.0, 1.0
    bar_width = 0.04

    # Compute y-positions for each theory
    theory_pos = {}
    y_cur = 1.0
    for t in theories:
        h = theory_totals[t] / total
        theory_pos[t] = {"y_top": y_cur, "y_bot": y_cur - h, "h": h}
        y_cur -= (h + gap)

    sdg_pos = {}
    y_cur = 1.0
    for s in sdgs:
        h = sdg_totals[s] / total
        sdg_pos[s] = {"y_top": y_cur, "y_bot": y_cur - h, "h": h}
        y_cur -= (h + gap)

    # Theory bars
    for t in theories:
        p = theory_pos[t]
        ax.add_patch(plt.Rectangle((left_x - bar_width, p["y_bot"]), bar_width, p["h"],
                                    facecolor="#3F7E44", edgecolor="black", linewidth=0.6))
        ax.text(left_x - bar_width - 0.01, (p["y_top"] + p["y_bot"]) / 2,
                f"{t.replace('_', ' ')}\n({int(theory_totals[t])})",
                ha="right", va="center", fontsize=9, fontweight="bold")

    # SDG bars
    for s in sdgs:
        p = sdg_pos[s]
        ax.add_patch(plt.Rectangle((right_x, p["y_bot"]), bar_width, p["h"],
                                    facecolor=SDG_COLORS.get(s, "#808080"),
                                    edgecolor="black", linewidth=0.6))
        ax.text(right_x + bar_width + 0.01, (p["y_top"] + p["y_bot"]) / 2,
                f"{s} ({int(sdg_totals[s])})",
                ha="left", va="center", fontsize=9, fontweight="bold")

    # Track running offsets per theory and per SDG
    theory_offset = {t: 0.0 for t in theories}
    sdg_offset = {s: 0.0 for s in sdgs}

    # Sort flows so largest are drawn first (back of stack)
    flows_sorted = grouped.sort_values("weight", ascending=False)

    for _, row in flows_sorted.iterrows():
        t = row["dominant_theory"]
        s = row["dominant_sdg"]
        w = row["weight"]
        h_flow = w / total

        # Source y range (within theory bar)
        src_top = theory_pos[t]["y_top"] - theory_offset[t]
        src_bot = src_top - h_flow
        theory_offset[t] += h_flow

        # Destination y range (within SDG bar)
        dst_top = sdg_pos[s]["y_top"] - sdg_offset[s]
        dst_bot = dst_top - h_flow
        sdg_offset[s] += h_flow

        # Curved ribbon (Bezier-style)
        x_left = left_x
        x_right = right_x
        n_pts = 50
        x_curve = np.linspace(x_left, x_right, n_pts)
        # Smooth interpolation (s-curve)
        t_param = np.linspace(0, 1, n_pts)
        smooth = 0.5 - 0.5 * np.cos(t_param * np.pi)
        y_top_curve = src_top + (dst_top - src_top) * smooth
        y_bot_curve = src_bot + (dst_bot - src_bot) * smooth

        x_poly = np.concatenate([x_curve, x_curve[::-1]])
        y_poly = np.concatenate([y_top_curve, y_bot_curve[::-1]])

        flow_color = SDG_COLORS.get(s, "#808080")
        ax.fill(x_poly, y_poly, color=flow_color, alpha=0.45, linewidth=0)

    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title(
        "Theory–SDG Flow (Sankey Diagram, top 30 strongest pairings)\n"
        "Bar height = total connections; flow color = destination SDG",
        pad=10,
    )

    plt.tight_layout()
    _save(fig, out_dir / "F6_theory_sdg_sankey")
    logger.info(f"[F6] Theory-SDG Sankey: {len(theories)} theories × {len(sdgs)} SDGs, {len(grouped)} flows")


# ---------------------------------------------------------------------------
# F7 — Threshold Sensitivity Curve
# ---------------------------------------------------------------------------

def figure_7_threshold_sensitivity(paths, out_dir):
    """Reads from log file or recomputes; here we use the values logged in Module 7."""
    # The threshold sweep results are deterministic, hard-code from logged Module 7 output
    # User's actual logged values: tau in [0.55, 0.60, 0.65, 0.70, 0.75]
    sweep_csv = paths.outputs_dir / "07_networks" / "threshold_sweep.csv"
    if sweep_csv.exists():
        df = pd.read_csv(sweep_csv)
    else:
        # Reconstruct from known logged values
        df = pd.DataFrame({
            "tau": [0.55, 0.60, 0.65, 0.70, 0.75],
            "n_edges": [692191, 405856, 218647, 103139, 39284],
            "density": [0.1534, 0.0899, 0.0484, 0.0229, 0.0087],
            "n_components": [25, 51, 117, 255, 558],
            "lcc_size": [2980, 2954, 2877, 2738, 2411],
            "lcc_pct": [99.17, 98.30, 95.74, 91.11, 80.23],
        })

    plt.rcParams.update(PUB_RC)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # Density panel
    axes[0].plot(df["tau"], df["density"], "o-", color="#FD6925", linewidth=2, markersize=8,
                 markeredgecolor="black", markeredgewidth=0.5)
    axes[0].axvline(0.65, color="#444", linestyle="--", linewidth=1, alpha=0.6,
                    label="τ = 0.65 (operating)")
    axes[0].set_xlabel("Similarity threshold (τ)")
    axes[0].set_ylabel("Network density")
    axes[0].set_title("(a) Density vs τ")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, linestyle=":", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # LCC % panel
    axes[1].plot(df["tau"], df["lcc_pct"], "o-", color="#3F7E44", linewidth=2, markersize=8,
                 markeredgecolor="black", markeredgewidth=0.5)
    axes[1].axvline(0.65, color="#444", linestyle="--", linewidth=1, alpha=0.6)
    axes[1].set_xlabel("Similarity threshold (τ)")
    axes[1].set_ylabel("Largest component (% nodes)")
    axes[1].set_title("(b) Connectedness vs τ")
    axes[1].set_ylim(75, 102)
    axes[1].grid(True, linestyle=":", alpha=0.3)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Components panel
    axes[2].plot(df["tau"], df["n_components"], "o-", color="#19486A", linewidth=2, markersize=8,
                 markeredgecolor="black", markeredgewidth=0.5)
    axes[2].axvline(0.65, color="#444", linestyle="--", linewidth=1, alpha=0.6)
    axes[2].set_xlabel("Similarity threshold (τ)")
    axes[2].set_ylabel("Number of components")
    axes[2].set_title("(c) Fragmentation vs τ")
    axes[2].set_yscale("log")
    axes[2].grid(True, linestyle=":", alpha=0.3, which="both")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle("Network Threshold Sensitivity — Operating Point Validation",
                 fontsize=12, y=1.02)

    plt.tight_layout()
    _save(fig, out_dir / "F7_threshold_sensitivity_curve")
    logger.info("[F7] Threshold sensitivity curve saved")


# ---------------------------------------------------------------------------
# F8 — Cross-Variant Agreement Visualization
# ---------------------------------------------------------------------------

def figure_8_cross_variant_agreement(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test8_agreement_summary.csv")

    # Filter to the 3 percentage rows
    pct_rows = df[df["metric"].str.contains("agreement", case=False)]

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = ["Strict-direction\nagreement", "Direction-family\nagreement", "SDG\nagreement"]
    values = []
    for keyword in ["Strict", "family", "SDG"]:
        mask = df["metric"].str.contains(keyword, case=False)
        if mask.any():
            values.append(float(df.loc[mask, "value"].iloc[0]))
        else:
            values.append(0)

    colors = ["#FD6925", "#3F7E44", "#19486A"]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%",
                ha="center", fontsize=11, fontweight="bold")

    ax.axhline(95, color="black", linestyle="--", linewidth=0.7, alpha=0.5,
               label="95% benchmark")
    ax.set_ylabel("Cross-variant agreement (% of papers)")
    ax.set_title(
        f"Cross-Variant Robustness — {int(float(df.iloc[0]['value'])):,} papers, 9 variants\n"
        f"3 direction taxonomies × 3 SDG attribution rules",
        pad=10,
    )
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.3)

    plt.tight_layout()
    _save(fig, out_dir / "F8_cross_variant_agreement")
    logger.info("[F8] Cross-variant agreement figure saved")


# ---------------------------------------------------------------------------
# F9 — Section Coverage Diagnostic
# ---------------------------------------------------------------------------

def figure_9_section_coverage(paths, out_dir):
    df_doc = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")

    sections = ["abstract", "introduction", "methodology", "results", "discussion", "conclusion"]
    n_total = len(df_doc)
    coverage = {}
    for s in sections:
        coverage[s] = (df_doc[s].astype(str).str.len() > 50).sum() / n_total * 100

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(9, 5))

    labels = [s.capitalize() for s in sections]
    values = [coverage[s] for s in sections]
    colors = ["#19486A", "#3F7E44", "#FD6925", "#FCC30B", "#A21942", "#26BDE2"]

    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6, alpha=0.9)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%",
                ha="center", fontsize=10, fontweight="bold")

    mean_sections = df_doc.get("n_sections_detected", pd.Series([np.nan])).mean()
    ax.set_ylabel("% papers with section content > 50 characters")
    ax.set_title(
        f"V7 PATCHED Section Detection Coverage\n"
        f"n = {n_total:,} papers; mean sections detected per paper = {mean_sections:.2f}",
        pad=10,
    )
    ax.set_ylim(0, 100)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle=":", alpha=0.3)

    plt.tight_layout()
    _save(fig, out_dir / "F9_section_coverage_diagnostic")
    logger.info("[F9] Section coverage diagnostic saved")


# ---------------------------------------------------------------------------
# F10 — Cluster Radar Charts (small multiples)
# ---------------------------------------------------------------------------

def figure_10_cluster_radar_profiles(paths, out_dir):
    df = pd.read_csv(paths.outputs_dir / "09_synthesis" / "tables" / "test4_cluster_assortativity_summary.csv")

    metrics = ["density", "modularity", "assort_sdg", "assort_theory", "assort_outcome", "assort_technology"]
    metric_labels = ["Density", "Modularity", "Assort\n(SDG)", "Assort\n(Theory)", "Assort\n(Outcome)", "Assort\n(Tech)"]

    # Skip global from small multiples; show clusters only
    df = df[df["label"] != "global"]
    cluster_rows = [c for c in CLUSTER_ORDER if c in df["label"].values]
    df = df.set_index("label").reindex(cluster_rows).reset_index()

    n_clusters = len(df)
    n_cols = 4
    n_rows = int(np.ceil(n_clusters / n_cols))

    plt.rcParams.update(PUB_RC)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 6.5),
                              subplot_kw={"projection": "polar"})
    axes = axes.flatten()

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # close the loop

    cluster_colors = {
        "SDG_1_2": "#E5243B", "SDG_3_16": "#4C9F38", "SDG_5_8": "#FF3A21",
        "SDG_6_7": "#26BDE2", "SDG_9_11": "#FD6925", "SDG_12_13": "#BF8B2E",
        "SDG_14_15": "#56C02B", "RESIDUAL": "#808080",
    }

    for i, (_, row) in enumerate(df.iterrows()):
        ax = axes[i]
        values = [row[m] for m in metrics]
        # Normalize: density/modularity/assort all 0-1 already
        values_loop = values + values[:1]

        color = cluster_colors.get(row["label"], "#444")
        ax.plot(angles, values_loop, color=color, linewidth=2)
        ax.fill(angles, values_loop, color=color, alpha=0.25)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75])
        ax.set_yticklabels(["0.25", "0.50", "0.75"], fontsize=6, color="#888")
        ax.set_title(f"{row['label']}\n(n={int(row['n_nodes'])}, core={int(row['core_size'])})",
                     fontsize=10, pad=12)

    for j in range(n_clusters, n_rows * n_cols):
        axes[j].axis("off")

    fig.suptitle(
        "Cluster Structural Profiles — 6-Dimensional Comparison",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    _save(fig, out_dir / "F10_cluster_radar_profiles")
    logger.info(f"[F10] Cluster radar profiles saved ({n_clusters} clusters)")


# ---------------------------------------------------------------------------
# N3 — Theory-SDG Bipartite (FIX: non-overlapping labels)
# ---------------------------------------------------------------------------

def render_theory_sdg_bipartite_fixed(paths, top_n_edges=25):
    """Re-render N3 with proper edge label placement to fix the overlap issue."""
    out_dir = paths.outputs_dir / "09_synthesis" / "networks"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    grouped = (
        df_master.groupby(["dominant_theory", "dominant_sdg"]).size()
        .reset_index(name="weight")
    )
    grouped = grouped[grouped["dominant_theory"].notna() & grouped["dominant_sdg"].notna()]
    grouped = grouped[grouped["dominant_sdg"].isin(SDG_ORDER)]
    grouped = grouped.sort_values("weight", ascending=False).reset_index(drop=True)
    grouped_top = grouped.head(top_n_edges).copy()

    grouped_top.to_csv(out_dir / "03_theory_sdg_bipartite_top_edges.csv", index=False)

    g = nx.Graph()
    theories_in_top = grouped_top["dominant_theory"].unique().tolist()
    sdgs_in_top = grouped_top["dominant_sdg"].unique().tolist()

    theory_totals = grouped[grouped["dominant_theory"].isin(theories_in_top)] \
        .groupby("dominant_theory")["weight"].sum().sort_values(ascending=False)
    theories_sorted = theory_totals.index.tolist()

    sdg_totals = df_master["dominant_sdg"].value_counts()
    sdgs_sorted = [s for s in sdg_totals.index if s in sdgs_in_top]

    for t in theories_sorted:
        g.add_node(t, node_type="theory", total_weight=int(theory_totals.get(t, 0)))
    for s in sdgs_sorted:
        g.add_node(s, node_type="sdg", n_papers=int(sdg_totals.get(s, 0)))
    for _, r in grouped_top.iterrows():
        g.add_edge(r["dominant_theory"], r["dominant_sdg"], weight=int(r["weight"]))

    nx.write_gexf(g, out_dir / "03_theory_sdg_bipartite.gexf")
    nx.write_graphml(g, out_dir / "03_theory_sdg_bipartite.graphml")

    plt.rcParams.update(PUB_RC)
    fig, ax = plt.subplots(figsize=(11.5, 8.5))

    pos = {}
    n_t, n_s = len(theories_sorted), len(sdgs_sorted)
    y_max = max(n_t, n_s)

    for i, t in enumerate(theories_sorted):
        y = (y_max - 1) * (1 - i / max(n_t - 1, 1)) if n_t > 1 else (y_max - 1) / 2
        pos[t] = (0, y)
    for i, s in enumerate(sdgs_sorted):
        y = (y_max - 1) * (1 - i / max(n_s - 1, 1)) if n_s > 1 else (y_max - 1) / 2
        pos[s] = (1, y)

    edge_weights = [g[u][v]["weight"] for u, v in g.edges()]
    max_w = max(edge_weights) if edge_weights else 1
    min_w = min(edge_weights) if edge_weights else 1

    edges_sorted = sorted(g.edges(data=True), key=lambda x: x[2]["weight"])
    for u, v, d in edges_sorted:
        w = d["weight"]
        rel = (w - min_w) / max(max_w - min_w, 1)
        width = 0.6 + rel * 4.5
        alpha = 0.25 + rel * 0.6
        color = "#2E5C8A" if rel > 0.6 else "#888888"
        nx.draw_networkx_edges(g, pos, edgelist=[(u, v)], width=width,
                                alpha=alpha, edge_color=color, ax=ax)

    nx.draw_networkx_nodes(g, pos, nodelist=theories_sorted, node_size=900,
                            node_color="#3F7E44", node_shape="s", ax=ax,
                            edgecolors="black", linewidths=0.8)

    sdg_colors_list = [SDG_COLORS.get(s, "#808080") for s in sdgs_sorted]
    nx.draw_networkx_nodes(g, pos, nodelist=sdgs_sorted, node_size=700,
                            node_color=sdg_colors_list, ax=ax,
                            edgecolors="black", linewidths=0.8)

    for t in theories_sorted:
        ax.text(pos[t][0] - 0.06, pos[t][1], t.replace("_", " "),
                ha="right", va="center", fontsize=9, fontweight="bold")
    for s in sdgs_sorted:
        ax.text(pos[s][0] + 0.06, pos[s][1], s,
                ha="left", va="center", fontsize=9, fontweight="bold")

    # FIX: Label top 5 strongest edges, but place labels at varying x-positions
    # to avoid overlap (since multiple top edges from same theory share start point)
    top5 = sorted(g.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)[:5]
    label_x_positions = [0.30, 0.42, 0.55, 0.68, 0.80]  # Stagger horizontally

    for (u, v, d), x_lab in zip(top5, label_x_positions):
        # Interpolate y at the chosen x
        x_u, y_u = pos[u]
        x_v, y_v = pos[v]
        y_lab = y_u + (y_v - y_u) * (x_lab - x_u) / max(x_v - x_u, 1e-9)
        ax.text(x_lab, y_lab, str(d["weight"]),
                ha="center", va="center", fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                          edgecolor="#444", alpha=0.95, linewidth=0.6))

    ax.set_title(
        f"Theory–SDG Bipartite Network (top {top_n_edges} strongest pairings)\n"
        f"Theories ranked by total connection weight; SDGs ranked by attention",
        pad=12,
    )
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(-1, y_max)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "03_theory_sdg_bipartite.png", dpi=300, bbox_inches="tight")
    plt.savefig(out_dir / "03_theory_sdg_bipartite.pdf", bbox_inches="tight")
    plt.close(fig)

    metrics = pd.DataFrame([{
        "n_theory_nodes": n_t,
        "n_sdg_nodes": n_s,
        "n_edges_shown": g.number_of_edges(),
        "top_n_filter": top_n_edges,
        "max_edge_weight": max_w,
        "min_edge_weight": min_w,
    }])
    metrics.to_csv(out_dir / "03_theory_sdg_bipartite_metrics.csv", index=False)
    logger.info(f"[N3-FIX] Re-rendered with fixed labels: {n_t} theories × {n_s} SDGs")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_figure_suite(cfg, paths):
    figs_dir = paths.outputs_dir / "09_synthesis" / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("MODULE 9c — PUBLICATION FIGURE SUITE")
    logger.info("=" * 60)

    logger.info("--- GROUP 1: Headline Findings ---")
    figure_1_attention_hierarchy(paths, figs_dir)
    figure_2_impact_distribution(paths, figs_dir)
    figure_3_attention_impact_scatter(paths, figs_dir)
    figure_4_cluster_assortativity_heatmap(paths, figs_dir)

    logger.info("--- GROUP 2: Theory Geography ---")
    figure_5_theory_specialization_heatmap(paths, figs_dir)
    figure_6_theory_sdg_sankey(paths, figs_dir)

    logger.info("--- GROUP 3: Methodological Figures ---")
    figure_7_threshold_sensitivity(paths, figs_dir)
    figure_8_cross_variant_agreement(paths, figs_dir)
    figure_9_section_coverage(paths, figs_dir)

    logger.info("--- GROUP 4: Cluster Profiles ---")
    figure_10_cluster_radar_profiles(paths, figs_dir)

    logger.info("--- N3 LABEL OVERLAP FIX ---")
    render_theory_sdg_bipartite_fixed(paths, top_n_edges=25)

    logger.info("=" * 60)
    logger.info(f"All 10 figures saved to: {figs_dir}")
    logger.info("N3 bipartite re-rendered with fixed labels.")

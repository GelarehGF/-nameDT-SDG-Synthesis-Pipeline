"""Regenerate Module 12 figures with corrected label positioning.

The original Module 12 figures had labels overlapping with bar tips.
This script regenerates a1, a2, a3, a4, a6 with labels positioned
OUTSIDE the error bars for clean readability.

Usage:
    python pipeline/scripts/12_fix_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.utils import Paths, load_config


def _replot_horizontal_with_external_labels(df, label_col, value_col, ci_lo_col, ci_hi_col,
                                              n_col, color, title, xlabel, output_path,
                                              figsize=(11, None)):
    """Generic horizontal bar plot with labels positioned OUTSIDE the bars/error bars."""
    df_plot = df.sort_values(value_col, ascending=True).reset_index(drop=True)
    if figsize[1] is None:
        figsize = (figsize[0], max(5, 0.5 * len(df_plot)))
    fig, ax = plt.subplots(figsize=figsize)
    y_pos = np.arange(len(df_plot))

    ax.barh(y_pos, df_plot[value_col], color=color, alpha=0.8, edgecolor="black")
    err_lo = df_plot[value_col] - df_plot[ci_lo_col]
    err_hi = df_plot[ci_hi_col] - df_plot[value_col]
    ax.errorbar(df_plot[value_col], y_pos,
                xerr=[err_lo, err_hi], fmt="none", color="black", capsize=3, linewidth=1)

    # FIXED: position labels OUTSIDE the right end of the error bar, with margin
    x_max = df_plot[ci_hi_col].max()
    x_axis_max = x_max + 12  # leave room for label
    ax.set_xlim(0, x_axis_max)

    for i, row in df_plot.iterrows():
        x_pos = row[ci_hi_col] + 0.5
        ax.text(x_pos, i, f"{row[value_col]:.1f}% (n={row[n_col]:,})",
                va="center", ha="left", fontsize=9)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot[label_col])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def fix_a1_per_sdg(paths):
    print("\n[A1] Regenerating impact per SDG...")
    csv = paths.outputs_dir / "12_impact_analyses" / "a1_impact_per_sdg" / "a1_impact_per_sdg.csv"
    df = pd.read_csv(csv)
    output = paths.outputs_dir / "12_impact_analyses" / "a1_impact_per_sdg" / "a1_impact_per_sdg_bars.png"
    _replot_horizontal_with_external_labels(
        df, "SDG", "pct_positive", "ci_lo_positive", "ci_hi_positive", "n_claims_total",
        color="#2ca02c",
        title=f"DT Impact Per SDG — % Positive Claims (with 95% Wilson CIs)\n"
              f"Total claims analyzed: {df['n_claims_total'].sum():,}",
        xlabel="% of claims classified as positive impact",
        output_path=output,
    )


def fix_a2_per_technology(paths):
    print("\n[A2] Regenerating impact per technology...")
    csv = paths.outputs_dir / "12_impact_analyses" / "a2_impact_per_technology" / "a2_impact_per_technology.csv"
    df = pd.read_csv(csv)
    output = paths.outputs_dir / "12_impact_analyses" / "a2_impact_per_technology" / "a2_impact_per_technology_bars.png"
    _replot_horizontal_with_external_labels(
        df, "technology", "pct_positive", "ci_lo_positive", "ci_hi_positive", "n_claims_total",
        color="#1f77b4",
        title="DT Impact Per Technology — % Positive Claims (with 95% Wilson CIs)",
        xlabel="% of claims classified as positive impact",
        output_path=output,
    )


def fix_a3_per_theory(paths):
    print("\n[A3] Regenerating impact per theory...")
    csv = paths.outputs_dir / "12_impact_analyses" / "a3_impact_per_theory" / "a3_impact_per_theory.csv"
    df = pd.read_csv(csv)
    output = paths.outputs_dir / "12_impact_analyses" / "a3_impact_per_theory" / "a3_impact_per_theory_bars.png"
    _replot_horizontal_with_external_labels(
        df, "theory", "pct_positive", "ci_lo_positive", "ci_hi_positive", "n_claims_total",
        color="#9467bd",
        title="DT Impact Per Theoretical Lens — % Positive Claims (with 95% Wilson CIs)",
        xlabel="% of claims classified as positive impact",
        output_path=output,
    )


def fix_a4_attention_vs_positive(paths):
    print("\n[A4] Regenerating attention vs positive scatter (with offset labels)...")
    csv = paths.outputs_dir / "12_impact_analyses" / "a4_impact_concentration" / "a4_per_sdg_shares.csv"
    df = pd.read_csv(csv)
    output = paths.outputs_dir / "12_impact_analyses" / "a4_impact_concentration" / "a4_attention_vs_positive_share.png"

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.scatter(df["share_papers"], df["share_positive_claims"],
               s=120, alpha=0.7, edgecolor="black", color="#1f77b4")

    # FIX: Use adjustText-style manual offsets for crowded labels
    # First pass: identify clusters of overlapping points
    from collections import defaultdict
    pos_groups = defaultdict(list)
    for _, row in df.iterrows():
        # Round to 1pp grid to find clusters
        key = (round(row["share_papers"]), round(row["share_positive_claims"]))
        pos_groups[key].append(row["SDG"])

    # Second pass: position each label with vertical offset within cluster
    for _, row in df.iterrows():
        key = (round(row["share_papers"]), round(row["share_positive_claims"]))
        cluster = pos_groups[key]
        idx = cluster.index(row["SDG"])
        # Stagger labels vertically within cluster
        y_offset = 5 + (idx * 12)
        x_offset = 8 if idx % 2 == 0 else -8
        ha = "left" if idx % 2 == 0 else "right"
        ax.annotate(row["SDG"], (row["share_papers"], row["share_positive_claims"]),
                    fontsize=9, xytext=(x_offset, y_offset), textcoords="offset points",
                    ha=ha,
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.5, alpha=0.5))

    max_val = max(df["share_papers"].max(), df["share_positive_claims"].max()) * 1.05
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.4, label="y = x (proportional)")
    ax.set_xlim(-1, max_val)
    ax.set_ylim(-1, max_val)
    ax.set_xlabel("Share of papers (%)")
    ax.set_ylabel("Share of positive-impact claims (%)")
    ax.set_title("Attention vs Positive-Impact Concentration\n"
                 "Above diagonal: positive evidence over-represented relative to attention\n"
                 "Below diagonal: positive evidence under-represented relative to attention")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output}")


def fix_a6_per_outcome(paths):
    print("\n[A6] Regenerating impact per outcome...")
    csv = paths.outputs_dir / "12_impact_analyses" / "a6_impact_per_outcome" / "a6_impact_per_outcome.csv"
    df = pd.read_csv(csv)
    output = paths.outputs_dir / "12_impact_analyses" / "a6_impact_per_outcome" / "a6_impact_per_outcome_bars.png"
    _replot_horizontal_with_external_labels(
        df, "outcome", "pct_positive", "ci_lo_positive", "ci_hi_positive", "n_claims_total",
        color="#ff7f0e",
        title="DT Impact Per Outcome Category — % Positive Claims (with 95% Wilson CIs)",
        xlabel="% of claims classified as positive impact",
        output_path=output,
    )


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)
    print("Regenerating Module 12 figures with corrected label positioning")
    print("=" * 60)
    fix_a1_per_sdg(paths)
    fix_a2_per_technology(paths)
    fix_a3_per_theory(paths)
    fix_a4_attention_vs_positive(paths)
    fix_a6_per_outcome(paths)
    print("\n" + "=" * 60)
    print("Done. All figures regenerated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

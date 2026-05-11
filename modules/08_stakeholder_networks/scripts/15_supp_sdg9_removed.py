"""
Supplementary Analysis: Stakeholder × SDG Without SDG9 Dominance

The original Module 15 N1 heatmap shows SDG9 (Industry/Innovation) absorbing
35-64% of every stakeholder's claims. This visual dominance obscures the
substantive patterns in other SDGs.

This script produces three supplementary outputs that strip the SDG9 effect:

1. SDG9-removed row-normalized heatmap — each stakeholder's claims, with
   SDG9 excluded, re-normalized to 100% over the 16 remaining SDGs.
   Shows the "what else does each stakeholder anchor in?" pattern.

2. Top non-SDG9 SDG per stakeholder — for each of 15 stakeholders,
   identifies its strongest non-SDG9 SDG with magnitude and share.

3. Stakeholder specialization index — Herfindahl-Hirschman on
   non-SDG9 SDG distribution. Higher = more concentrated in fewer SDGs;
   lower = more diversified.

Reads:  outputs/15_stakeholder_networks/n1_stakeholder_sdg/stakeholder_x_sdg_matrix.csv
Writes: outputs/15_stakeholder_networks/n1_stakeholder_sdg/
          - stakeholder_x_sdg_NO_SDG9_normalized.csv
          - stakeholder_top_non_sdg9_focus.csv
          - stakeholder_specialization_hhi.csv
        outputs/15_stakeholder_networks/figures/
          - n1_stakeholder_sdg_heatmap_NO_SDG9.png

Usage:
    python pipeline/scripts/15_supp_sdg9_removed.py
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
GROUP_COLORS = {
    "primary": "#1f77b4",
    "secondary": "#9467bd",
    "marginalized": "#d62728",
}


def _stakeholder_group(stk: str) -> str:
    for g, cats in STAKEHOLDER_GROUPS.items():
        if stk in cats:
            return g
    return "unknown"


def main() -> int:
    cfg = load_config()
    paths = Paths.from_config(cfg)

    matrix_path = paths.outputs_dir / "15_stakeholder_networks" / "n1_stakeholder_sdg" / "stakeholder_x_sdg_matrix.csv"
    if not matrix_path.exists():
        print(f"ERROR: matrix not found at {matrix_path}")
        print("Run Module 15 first.")
        return 1

    out_dir = matrix_path.parent
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    matrix = pd.read_csv(matrix_path, index_col=0)
    print(f"Loaded original matrix: {matrix.shape}")
    print(f"Columns: {matrix.columns.tolist()}")

    # =====================================================================
    # OUTPUT 1: SDG9-removed row-normalized heatmap
    # =====================================================================
    if "SDG9" not in matrix.columns:
        print("ERROR: SDG9 column not found. Skipping.")
        return 1

    matrix_no9 = matrix.drop(columns=["SDG9"])

    # Reorder columns so SDG numbers are in natural order
    sdg_order = [f"SDG{i}" for i in range(1, 18) if f"SDG{i}" in matrix_no9.columns]
    matrix_no9 = matrix_no9[sdg_order]

    # Row-normalize (each row sums to 100%)
    row_sums = matrix_no9.sum(axis=1).replace(0, 1)
    norm_no9 = matrix_no9.div(row_sums, axis=0) * 100

    # Save
    norm_no9.round(2).to_csv(out_dir / "stakeholder_x_sdg_NO_SDG9_normalized.csv")
    print(f"\nSaved: {out_dir / 'stakeholder_x_sdg_NO_SDG9_normalized.csv'}")

    # Plot
    fig, ax = plt.subplots(figsize=(13, 9))
    im = ax.imshow(norm_no9.values, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(len(sdg_order)))
    ax.set_xticklabels(sdg_order, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_STAKEHOLDERS)))
    ax.set_yticklabels(ALL_STAKEHOLDERS)

    for i in range(len(ALL_STAKEHOLDERS)):
        for j in range(len(sdg_order)):
            val = norm_no9.values[i, j]
            if val >= 5:
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="white" if val > 30 else "black", fontsize=9)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("% of stakeholder's NON-SDG9 claims attributed to SDG\n(row-normalized over remaining 16 SDGs)")
    n_dropped = int(matrix["SDG9"].sum())
    n_remaining = int(matrix_no9.values.sum())
    ax.set_title(f"Stakeholder × SDG Bipartite Heatmap — SDG9 Removed\n"
                 f"Stripped {n_dropped:,} SDG9-classified claims; {n_remaining:,} non-SDG9 claims re-normalized per row\n"
                 f"Reveals stakeholder-specific issue ownership obscured by SDG9 dominance")

    for tick, stk in zip(ax.get_yticklabels(), ALL_STAKEHOLDERS):
        tick.set_color(GROUP_COLORS[_stakeholder_group(stk)])
        tick.set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "n1_stakeholder_sdg_heatmap_NO_SDG9.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {fig_dir / 'n1_stakeholder_sdg_heatmap_NO_SDG9.png'}")

    # =====================================================================
    # OUTPUT 2: Top non-SDG9 SDG per stakeholder
    # =====================================================================
    top_rows = []
    for stk in ALL_STAKEHOLDERS:
        if stk not in norm_no9.index:
            continue
        row = norm_no9.loc[stk]
        top_sdg = row.idxmax()
        top_pct = row.max()
        # Second and third
        sorted_row = row.sort_values(ascending=False)
        top_3 = sorted_row.head(3)
        top_rows.append({
            "stakeholder": stk,
            "group": _stakeholder_group(stk),
            "n_claims_non_sdg9": int(matrix_no9.loc[stk].sum()),
            "top_sdg": top_sdg,
            "top_sdg_pct": round(top_pct, 2),
            "top_sdg_n_claims": int(matrix_no9.loc[stk, top_sdg]),
            "second_sdg": top_3.index[1] if len(top_3) > 1 else None,
            "second_sdg_pct": round(top_3.iloc[1], 2) if len(top_3) > 1 else None,
            "third_sdg": top_3.index[2] if len(top_3) > 2 else None,
            "third_sdg_pct": round(top_3.iloc[2], 2) if len(top_3) > 2 else None,
        })

    df_top = pd.DataFrame(top_rows).sort_values("top_sdg_pct", ascending=False).reset_index(drop=True)
    df_top.to_csv(out_dir / "stakeholder_top_non_sdg9_focus.csv", index=False)
    print(f"\nSaved: {out_dir / 'stakeholder_top_non_sdg9_focus.csv'}")
    print("\nTop non-SDG9 SDG focus per stakeholder:")
    print(df_top[["stakeholder", "group", "top_sdg", "top_sdg_pct",
                  "second_sdg", "second_sdg_pct", "third_sdg", "third_sdg_pct"]].to_string(index=False))

    # =====================================================================
    # OUTPUT 3: Specialization index (HHI on non-SDG9 distribution)
    # =====================================================================
    hhi_rows = []
    for stk in ALL_STAKEHOLDERS:
        if stk not in norm_no9.index:
            continue
        row = norm_no9.loc[stk] / 100  # proportions
        hhi = float((row ** 2).sum())
        n_eff = 1 / hhi if hhi > 0 else 0  # effective number of SDGs
        # Interpretation thresholds (standard HHI conventions, adapted for proportions)
        if hhi < 0.10:
            interp = "Highly diversified"
        elif hhi < 0.18:
            interp = "Moderately diversified"
        elif hhi < 0.25:
            interp = "Moderately concentrated"
        else:
            interp = "Highly concentrated"
        hhi_rows.append({
            "stakeholder": stk,
            "group": _stakeholder_group(stk),
            "hhi": round(hhi, 4),
            "effective_n_sdgs": round(n_eff, 2),
            "interpretation": interp,
        })

    df_hhi = pd.DataFrame(hhi_rows).sort_values("hhi", ascending=False).reset_index(drop=True)
    df_hhi.to_csv(out_dir / "stakeholder_specialization_hhi.csv", index=False)
    print(f"\nSaved: {out_dir / 'stakeholder_specialization_hhi.csv'}")
    print("\nStakeholder specialization (HHI on non-SDG9 distribution):")
    print(df_hhi.to_string(index=False))

    print("\n" + "=" * 60)
    print("SUPPLEMENTARY ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"All outputs in: {out_dir}")
    print(f"Figure: {fig_dir / 'n1_stakeholder_sdg_heatmap_NO_SDG9.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

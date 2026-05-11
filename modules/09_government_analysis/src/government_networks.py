"""
Module 17: Government Network Analyses

Two networks centered on government_state:

N17.1 — Government Ego Network
    Government at center. Theories (9) and SDGs (17) as surrounding nodes.
    Edge weight = co-mention count with government claims.
    Shows: government's "preferred" theoretical lens and SDG focus.

N17.2 — Government × Theory × SDG Tripartite Network
    Three node layers: government, 9 theories, 17 SDGs.
    For each (government, theory, sdg) triple, show co-occurrence + % positive.
    Shows: which (theory, SDG) combinations government uses most positively.

Plus statistical tests:
    Per-theory: % positive in gov claims vs non-gov claims, z-test + Cohen's h
    Per-(theory, sdg) cell: positive-rate analysis with adequate sample size

OUTPUTS:
  outputs/17_government_networks/
    n17_1_government_ego/
      ego_theory_edges.csv          (government -> theory edge weights + %pos)
      ego_sdg_edges.csv             (government -> sdg edge weights + %pos)
      gov_theory_z_tests.csv        (per-theory gov vs non-gov)
    n17_2_tripartite/
      gov_theory_sdg_cells.csv      (3-way cells with n and %pos)
      tripartite_summary.csv        (highlighting strongest gov-positive combos)
    figures/
      n17_1_ego_network.png         (government at center, theories + SDGs around)
      n17_1_theory_bars.png         (gov vs non-gov %positive per theory)
      n17_2_tripartite_heatmap.png  (theory × SDG, colored by gov %pos)
      n17_2_tripartite_network.png  (3-layer force-directed graph)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from loguru import logger

from .utils import load_dataframe


SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]
THEORY_ORDER = ["TOE", "STS", "Just_Digital", "UTAUT", "Stakeholder_Theory",
                "RBV", "Dynamic_Capabilities", "TAM", "IDT"]

# Theory grouping for interpretation
THEORY_GROUPS = {
    "strategic": ["TOE", "RBV", "Dynamic_Capabilities"],
    "acceptance": ["TAM", "UTAUT", "IDT"],
    "sociotechnical": ["STS", "Just_Digital", "Stakeholder_Theory"],
}
THEORY_GROUP_COLORS = {
    "strategic": "#1f77b4",      # blue
    "acceptance": "#9467bd",     # purple
    "sociotechnical": "#2ca02c", # green
}

SDG_COLOR = "#ff7f0e"
GOV_COLOR = "#d62728"


def _theory_group(theory):
    for g, ts in THEORY_GROUPS.items():
        if theory in ts:
            return g
    return "unknown"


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
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    for col in [c for c in df.columns if c.startswith("direction_")]:
        df[col] = df[col].fillna("null").astype(str).replace("", "null")
    logger.info(f"[17] Loaded {len(df):,} claims")
    return df


# ---------------------------------------------------------------------------
# N17.1 — Government Ego Network
# ---------------------------------------------------------------------------

def network_17_1_ego(paths, df):
    logger.info("=" * 60)
    logger.info("N17.1 — Government Ego Network")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "17_government_networks" / "n17_1_government_ego"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "17_government_networks" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gov = df[df["stk_government_state"] == 1].copy()
    non_gov = df[df["stk_government_state"] == 0].copy()
    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"

    # ---- Government -> Theory edges ----
    theory_rows = []
    for theory in THEORY_ORDER:
        gov_t = gov[gov["dominant_theory"] == theory]
        non_t = non_gov[non_gov["dominant_theory"] == theory]
        n_gov = len(gov_t)
        n_non = len(non_t)
        if n_gov < 20:
            continue
        gov_pos = (gov_t["direction_standard"] == "positive").sum()
        non_pos = (non_t["direction_standard"] == "positive").sum()
        p_gov = gov_pos / n_gov
        p_non = non_pos / n_non if n_non > 0 else 0
        ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
        z, pv = _two_prop_z(gov_pos, n_gov, non_pos, n_non)
        h = _cohens_h(p_gov, p_non)
        theory_rows.append({
            "theory": theory,
            "theory_group": _theory_group(theory),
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

    df_theory = pd.DataFrame(theory_rows).sort_values("n_gov_claims", ascending=False).reset_index(drop=True)
    df_theory.to_csv(out_dir / "ego_theory_edges.csv", index=False)
    df_theory.to_csv(out_dir / "gov_theory_z_tests.csv", index=False)
    logger.info(f"\n[N17.1] Government × Theory edges (with gov vs non-gov tests):")
    logger.info("\n" + df_theory.to_string(index=False))

    # ---- Government -> SDG edges (re-computed for completeness) ----
    sdg_rows = []
    for sdg in SDG_ORDER:
        gov_s = gov[gov[sdg_col] == sdg]
        non_s = non_gov[non_gov[sdg_col] == sdg]
        n_gov = len(gov_s)
        if n_gov < 20:
            continue
        gov_pos = (gov_s["direction_standard"] == "positive").sum()
        p_gov = gov_pos / n_gov
        ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
        sdg_rows.append({
            "sdg": sdg,
            "n_gov_claims": n_gov,
            "pct_pos_gov": round(p_gov * 100, 2),
            "ci_lo_gov": round(ci_lo, 2),
            "ci_hi_gov": round(ci_hi, 2),
        })
    df_sdg = pd.DataFrame(sdg_rows).sort_values("n_gov_claims", ascending=False).reset_index(drop=True)
    df_sdg.to_csv(out_dir / "ego_sdg_edges.csv", index=False)
    logger.info(f"\n[N17.1] Government × SDG edges:")
    logger.info("\n" + df_sdg.to_string(index=False))

    # ---- Theory bar chart: gov vs non-gov ----
    fig, ax = plt.subplots(figsize=(11, 7))
    df_plot = df_theory.sort_values("diff_pp")
    y = np.arange(len(df_plot))
    colors = [THEORY_GROUP_COLORS[g] for g in df_plot["theory_group"]]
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
    ax.set_yticklabels(df_plot["theory"])
    for tick, group in zip(ax.get_yticklabels(), df_plot["theory_group"]):
        tick.set_color(THEORY_GROUP_COLORS[group])
        tick.set_fontweight("bold")
    ax.set_xlabel("Differential (%positive in gov claims) − (%positive in non-gov claims)")
    ax.set_title("Government Effect Per Theory\n"
                 "Blue = Strategic (TOE, RBV, DC) | Purple = Acceptance (TAM, UTAUT, IDT) | Green = Sociotechnical (STS, Just_Digital, Stakeholder)\n"
                 "* = significant at p<0.05")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "n17_1_theory_bars.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[N17.1] Saved theory bar chart")

    # ---- Ego network visualization (matplotlib) ----
    fig, ax = plt.subplots(figsize=(15, 11))

    n_theory = len(df_theory)
    n_sdg = len(df_sdg)

    # Government at center
    gov_x, gov_y = 0, 0
    # Theories on the left semicircle
    theory_angles = np.linspace(np.pi/2 + 0.3, 3*np.pi/2 - 0.3, n_theory)
    theory_r = 3.0
    theory_xs = theory_r * np.cos(theory_angles)
    theory_ys = theory_r * np.sin(theory_angles)
    # SDGs on the right semicircle
    sdg_angles = np.linspace(-np.pi/2 + 0.2, np.pi/2 - 0.2, n_sdg)
    sdg_r = 3.0
    sdg_xs = sdg_r * np.cos(sdg_angles)
    sdg_ys = sdg_r * np.sin(sdg_angles)

    # Edge weights for theory
    max_theory_n = df_theory["n_gov_claims"].max()
    max_sdg_n = df_sdg["n_gov_claims"].max()

    # Draw theory edges
    for (_, row), x, y in zip(df_theory.iterrows(), theory_xs, theory_ys):
        w = (row["n_gov_claims"] / max_theory_n) * 5 + 0.3
        # Color edge by gov's %positive on that theory
        col = "#2ca02c" if row["pct_pos_gov"] >= 50 else ("#ff7f0e" if row["pct_pos_gov"] >= 40 else "#d62728")
        ax.plot([gov_x, x], [gov_y, y], color=col, alpha=0.5, linewidth=w, zorder=1)

    # Draw SDG edges
    for (_, row), x, y in zip(df_sdg.iterrows(), sdg_xs, sdg_ys):
        w = (row["n_gov_claims"] / max_sdg_n) * 5 + 0.3
        col = "#2ca02c" if row["pct_pos_gov"] >= 50 else ("#ff7f0e" if row["pct_pos_gov"] >= 40 else "#d62728")
        ax.plot([gov_x, x], [gov_y, y], color=col, alpha=0.5, linewidth=w, zorder=1)

    # Draw theory nodes
    for (_, row), x, y in zip(df_theory.iterrows(), theory_xs, theory_ys):
        size = (row["n_gov_claims"] / max_theory_n) * 1500 + 200
        col = THEORY_GROUP_COLORS[row["theory_group"]]
        ax.scatter(x, y, s=size, c=col, edgecolors="black", linewidth=1.5, zorder=2)
        # Label outside the circle
        label_r = 3.6
        label_x = label_r * np.cos(theory_angles[df_theory.index.get_loc(row.name)])
        label_y = label_r * np.sin(theory_angles[df_theory.index.get_loc(row.name)])
        ha = "right" if label_x < 0 else "left"
        ax.text(label_x, label_y, f"{row['theory']}\n({row['pct_pos_gov']:.0f}%)",
                ha=ha, va="center", fontsize=9, fontweight="bold")

    # Draw SDG nodes
    for (_, row), x, y in zip(df_sdg.iterrows(), sdg_xs, sdg_ys):
        size = (row["n_gov_claims"] / max_sdg_n) * 1500 + 200
        ax.scatter(x, y, s=size, c=SDG_COLOR, edgecolors="black", linewidth=1.5, zorder=2)
        # Label outside the circle
        label_r = 3.6
        idx = df_sdg.index.get_loc(row.name)
        label_x = label_r * np.cos(sdg_angles[idx])
        label_y = label_r * np.sin(sdg_angles[idx])
        ha = "left" if label_x > 0 else "right"
        ax.text(label_x, label_y, f"{row['sdg']}\n({row['pct_pos_gov']:.0f}%)",
                ha=ha, va="center", fontsize=9, fontweight="bold")

    # Government node at center
    ax.scatter(gov_x, gov_y, s=2500, c=GOV_COLOR, edgecolors="black", linewidth=2.5, zorder=3)
    ax.text(gov_x, gov_y, "GOV", ha="center", va="center", fontsize=12,
            fontweight="bold", color="white", zorder=4)

    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Government Ego Network — Theories (left) and SDGs (right)\n"
                 "Node size ∝ n_gov_claims | Edge color = %pos (green ≥50, orange 40-50, red <40)\n"
                 "Number in parentheses = %positive within that gov×theory or gov×SDG combination")
    plt.tight_layout()
    plt.savefig(fig_dir / "n17_1_ego_network.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[N17.1] Saved ego network visualization")


# ---------------------------------------------------------------------------
# N17.2 — Government × Theory × SDG Tripartite Network
# ---------------------------------------------------------------------------

def network_17_2_tripartite(paths, df):
    logger.info("=" * 60)
    logger.info("N17.2 — Government × Theory × SDG Tripartite")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "17_government_networks" / "n17_2_tripartite"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "17_government_networks" / "figures"

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"
    gov = df[df["stk_government_state"] == 1].copy()
    non_gov = df[df["stk_government_state"] == 0].copy()

    # Per (theory, sdg) cell in government claims
    cells = []
    for theory in THEORY_ORDER:
        for sdg in SDG_ORDER:
            cell = gov[(gov["dominant_theory"] == theory) & (gov[sdg_col] == sdg)]
            non_cell = non_gov[(non_gov["dominant_theory"] == theory) & (non_gov[sdg_col] == sdg)]
            n_gov = len(cell)
            n_non = len(non_cell)
            if n_gov < 10:
                continue
            gov_pos = (cell["direction_standard"] == "positive").sum()
            non_pos = (non_cell["direction_standard"] == "positive").sum()
            p_gov = gov_pos / n_gov
            p_non = non_pos / n_non if n_non > 0 else 0
            ci_lo, ci_hi = _wilson_ci(p_gov, n_gov)
            z, pv = _two_prop_z(gov_pos, n_gov, non_pos, n_non)
            h = _cohens_h(p_gov, p_non)
            cells.append({
                "theory": theory,
                "theory_group": _theory_group(theory),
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

    df_cells = pd.DataFrame(cells).sort_values("diff_pp", ascending=False).reset_index(drop=True)
    df_cells.to_csv(out_dir / "gov_theory_sdg_cells.csv", index=False)
    logger.info(f"\n[N17.2] {len(df_cells)} (theory, SDG) cells with n_gov ≥ 10")
    logger.info(f"\n[N17.2] Top 20 cells by gov-vs-non-gov differential:")
    logger.info("\n" + df_cells.head(20).to_string(index=False))

    # Summary: best gov-positive combinations
    summary_rows = [{
        "metric": "Cells with significant gov-positive boost (p<0.05, diff>0)",
        "count": int(((df_cells["significant_05"]) & (df_cells["diff_pp"] > 0)).sum()),
    }, {
        "metric": "Cells with significant gov-positive boost AND large effect (h≥0.20)",
        "count": int(((df_cells["significant_05"]) & (df_cells["diff_pp"] > 0) & (df_cells["cohens_h"] >= 0.20)).sum()),
    }, {
        "metric": "Cells with significant gov-NEGATIVE effect (p<0.05, diff<0)",
        "count": int(((df_cells["significant_05"]) & (df_cells["diff_pp"] < 0)).sum()),
    }, {
        "metric": "Total cells analyzed",
        "count": len(df_cells),
    }]
    pd.DataFrame(summary_rows).to_csv(out_dir / "tripartite_summary.csv", index=False)
    logger.info(f"\n[N17.2] Summary:")
    for row in summary_rows:
        logger.info(f"  {row['metric']}: {row['count']}")

    # Heatmap: Theory × SDG colored by gov %positive
    heatmap = pd.DataFrame(index=THEORY_ORDER, columns=SDG_ORDER, dtype=float)
    n_matrix = pd.DataFrame(0, index=THEORY_ORDER, columns=SDG_ORDER, dtype=int)
    for _, row in df_cells.iterrows():
        heatmap.loc[row["theory"], row["sdg"]] = row["pct_pos_gov"]
        n_matrix.loc[row["theory"], row["sdg"]] = row["n_gov_claims"]

    fig, ax = plt.subplots(figsize=(14, 7))
    # Use a diverging colormap centered at ~45% (around field average)
    from matplotlib.colors import TwoSlopeNorm
    valid_vals = heatmap.values[~pd.isna(heatmap.values)]
    if len(valid_vals) > 0:
        norm = TwoSlopeNorm(vmin=20, vcenter=45, vmax=70)
        im = ax.imshow(heatmap.values.astype(float), cmap="RdYlGn", aspect="auto", norm=norm)
    else:
        im = ax.imshow(heatmap.values.astype(float), cmap="RdYlGn", aspect="auto")

    ax.set_xticks(range(len(SDG_ORDER)))
    ax.set_xticklabels(SDG_ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(THEORY_ORDER)))
    ax.set_yticklabels(THEORY_ORDER)
    for tick, theory in zip(ax.get_yticklabels(), THEORY_ORDER):
        tick.set_color(THEORY_GROUP_COLORS[_theory_group(theory)])
        tick.set_fontweight("bold")

    for i, theory in enumerate(THEORY_ORDER):
        for j, sdg in enumerate(SDG_ORDER):
            val = heatmap.iloc[i, j]
            n = n_matrix.iloc[i, j]
            if pd.notna(val):
                txt_color = "white" if val < 30 or val > 60 else "black"
                ax.text(j, i, f"{val:.0f}\n(n={n})", ha="center", va="center",
                        color=txt_color, fontsize=7)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("% positive in government claims for (theory, SDG) cell\n(red <45 = below field avg | green >45 = above)")
    ax.set_title("Government Claims: Theory × SDG Heatmap of %positive\n"
                 "Cells with n_gov < 10 left blank; n shown in each cell")
    plt.tight_layout()
    plt.savefig(fig_dir / "n17_2_tripartite_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[N17.2] Saved tripartite heatmap")

    # Tripartite force-directed network (limit to top cells by n_gov for clarity)
    try:
        import networkx as nx
    except ImportError:
        logger.warning("[N17.2] networkx not available; skipping force-directed plot")
        return

    # Only edges where n_gov >= 30 to keep visualization readable
    top_cells = df_cells[df_cells["n_gov_claims"] >= 30].copy()
    if len(top_cells) == 0:
        logger.warning("[N17.2] No cells with n_gov ≥ 30; skipping tripartite force-directed plot")
        return

    G = nx.Graph()
    G.add_node("GOV", layer="gov", color=GOV_COLOR)

    for theory in top_cells["theory"].unique():
        G.add_node(f"T_{theory}", layer="theory", color=THEORY_GROUP_COLORS[_theory_group(theory)])
        # Government -> theory edge (weight = total gov claims for that theory across all SDGs in top cells)
        wt = int(top_cells[top_cells["theory"] == theory]["n_gov_claims"].sum())
        G.add_edge("GOV", f"T_{theory}", weight=wt)

    for sdg in top_cells["sdg"].unique():
        G.add_node(f"S_{sdg}", layer="sdg", color=SDG_COLOR)
        wt = int(top_cells[top_cells["sdg"] == sdg]["n_gov_claims"].sum())
        G.add_edge("GOV", f"S_{sdg}", weight=wt)

    # Theory <-> SDG edges from top cells
    for _, row in top_cells.iterrows():
        # Color edge by gov %positive
        G.add_edge(f"T_{row['theory']}", f"S_{row['sdg']}",
                   weight=row["n_gov_claims"], pct_pos=row["pct_pos_gov"])

    # Layered layout: gov center, theories left, sdgs right
    pos = {}
    pos["GOV"] = (0, 0)
    theory_nodes = sorted([n for n in G.nodes() if n.startswith("T_")])
    sdg_nodes = sorted([n for n in G.nodes() if n.startswith("S_")])
    for i, n in enumerate(theory_nodes):
        pos[n] = (-3, (i - (len(theory_nodes) - 1) / 2) * 1.2)
    for i, n in enumerate(sdg_nodes):
        pos[n] = (3, (i - (len(sdg_nodes) - 1) / 2) * 1.2)

    fig, ax = plt.subplots(figsize=(16, 10))

    # Draw theory <-> sdg edges (colored by pct_pos)
    for u, v, d in G.edges(data=True):
        if u != "GOV" and v != "GOV":
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            pct_pos = d.get("pct_pos", 45)
            col = "#2ca02c" if pct_pos >= 50 else ("#ff7f0e" if pct_pos >= 40 else "#d62728")
            w = (d["weight"] / top_cells["n_gov_claims"].max()) * 4 + 0.3
            ax.plot([x0, x1], [y0, y1], color=col, alpha=0.4, linewidth=w, zorder=1)

    # Draw GOV -> theory and GOV -> sdg edges (gray)
    max_w = max([d["weight"] for u, v, d in G.edges(data=True) if u == "GOV" or v == "GOV"], default=1)
    for u, v, d in G.edges(data=True):
        if u == "GOV" or v == "GOV":
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            w = (d["weight"] / max_w) * 3 + 0.2
            ax.plot([x0, x1], [y0, y1], color="gray", alpha=0.3, linewidth=w, zorder=0)

    # Draw nodes
    for n in G.nodes():
        x, y = pos[n]
        color = G.nodes[n]["color"]
        if n == "GOV":
            size = 1800
        else:
            # Size by gov claim volume
            if n.startswith("T_"):
                theory = n[2:]
                wt = int(top_cells[top_cells["theory"] == theory]["n_gov_claims"].sum())
            else:
                sdg = n[2:]
                wt = int(top_cells[top_cells["sdg"] == sdg]["n_gov_claims"].sum())
            size = (wt / max_w) * 1500 + 300
        ax.scatter(x, y, s=size, c=color, edgecolors="black", linewidth=1.5, zorder=2)
        # Labels
        if n == "GOV":
            ax.text(x, y, "GOV", ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white", zorder=3)
        elif n.startswith("T_"):
            ax.text(x - 0.4, y, n[2:], ha="right", va="center", fontsize=9, fontweight="bold")
        else:
            ax.text(x + 0.4, y, n[2:], ha="left", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(-6, 6)
    ax.set_ylim(-max(len(theory_nodes), len(sdg_nodes)) * 0.7 - 1, max(len(theory_nodes), len(sdg_nodes)) * 0.7 + 1)
    ax.axis("off")
    ax.set_title("Government × Theory × SDG Tripartite Network (cells n_gov ≥ 30)\n"
                 "Theory–SDG edges: green = ≥50% pos | orange = 40-50% | red = <40%\n"
                 "Gov–node edges: gray (gov co-mention frequency)")
    plt.tight_layout()
    plt.savefig(fig_dir / "n17_2_tripartite_network.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[N17.2] Saved tripartite force-directed network")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module17(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 17 — GOVERNMENT NETWORK ANALYSES")
    logger.info("#" * 60)

    df = _load_data(paths)
    network_17_1_ego(paths, df)
    network_17_2_tripartite(paths, df)

    logger.info("#" * 60)
    logger.info("# MODULE 17 COMPLETE")
    logger.info("#" * 60)
    logger.info(f"Outputs in: outputs/17_government_networks/")

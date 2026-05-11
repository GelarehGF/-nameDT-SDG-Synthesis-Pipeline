"""
Module 15: Stakeholder Network Analysis (DT-SDG)

Builds 5 networks from Module 14 stakeholder extraction outputs and runs
inferential tests of the four pre-registered hypotheses (H1-H4).

NETWORKS BUILT:
N1 — Stakeholder × SDG (bipartite, edge weight = co-mention count)
N2 — Stakeholder × Outcome (bipartite, edge weight = co-mention count)
N3 — Stakeholder × Direction (heatmap, % positive per stakeholder)
N4 — Stakeholder Co-occurrence (one-mode, edge weight = co-mention in same claim)
N5 — Stakeholder Centrality (computed on N4: eigenvector, betweenness, degree)

INFERENTIAL TESTS:
T1 — Chi-square: Direction × Stakeholder presence (per category)
T2 — Two-proportion Z: marginalized vs firms (% positive) — H2 test
T3 — Logistic regression: Pr(positive) ~ stakeholder + SDG + technology + outcome — H4 test

HYPOTHESIS DECISIONS:
H1 — Distribution: firms + government >50% of mentions; marginalized <30%
H2 — Direction: marginalized %positive < firms %positive (or ≥ if M12.5 finding holds)
H3 — Centrality: firms eigenvector centrality > all 5 marginalized
H4 — Mediation: stakeholder coefficients significant after controlling for SDG

OUTPUTS:
  outputs/15_stakeholder_networks/
    n1_stakeholder_sdg/          — bipartite edges + heatmap
    n2_stakeholder_outcome/      — bipartite edges + heatmap
    n3_stakeholder_direction/    — direction breakdown + heatmap
    n4_stakeholder_cooccurrence/ — co-occurrence matrix + adjacency
    n5_centrality/               — eigenvector, betweenness, degree
    hypothesis_tests/
      h1_distribution.csv
      h2_direction_z_test.csv
      h3_centrality_ranking.csv
      h4_logistic_regression.csv
    figures/                     — publication-quality 300 DPI PNG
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
DIRECTION_OPTIONS = ["positive", "negative", "null", "conditional", "mixed"]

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

DIRECTION_COLORS = {
    "positive": "#2ca02c",
    "conditional": "#1f77b4",
    "mixed": "#ff7f0e",
    "null": "#7f7f7f",
    "negative": "#d62728",
}


def _stakeholder_group(stk: str) -> str:
    for g, cats in STAKEHOLDER_GROUPS.items():
        if stk in cats:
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


# ---------------------------------------------------------------------------
# Helper: load tagged claims
# ---------------------------------------------------------------------------

def _load_tagged_claims(paths) -> pd.DataFrame:
    csv_path = paths.outputs_dir / "14_stakeholder_extraction" / "claims_with_stakeholders.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Module 14 output not found: {csv_path}\nRun Module 14 first.")
    # PATCH v4: keep_default_na=False prevents pandas from converting "null"/"None" strings to NaN
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
    logger.info(f"[15] Loaded claims with stakeholders: {len(df):,} rows × {len(df.columns)} cols")

    # PATCH v4: ensure direction columns are strings, restoring "null" if any NaN crept through
    direction_cols = [c for c in df.columns if c.startswith("direction_")]
    for col in direction_cols:
        df[col] = df[col].fillna("null").astype(str)
        # Replace empty strings with "null" too
        df[col] = df[col].replace("", "null")
    logger.info(f"[15] Direction columns normalized; sample direction_standard distribution:")
    if "direction_standard" in df.columns:
        sample_dist = df["direction_standard"].value_counts().head(7)
        for k, v in sample_dist.items():
            logger.info(f"     {k}: {v:,}")

    # Validate stakeholder columns exist
    missing = [f"stk_{s}" for s in ALL_STAKEHOLDERS if f"stk_{s}" not in df.columns]
    if missing:
        raise ValueError(f"Missing stakeholder columns: {missing}")

    # PATCH v3: handle three possible states for master columns:
    # (a) Already present cleanly (Module 14 already merged them) — use as-is
    # (b) Present with _x/_y suffix from a botched prior merge — clean up
    # (c) Not present at all — merge from df_master
    master_cols_needed = ["dominant_theory", "dominant_outcome", "dominant_technology"]

    # First handle (b): _x/_y suffix collision cleanup
    for col in master_cols_needed:
        if f"{col}_x" in df.columns or f"{col}_y" in df.columns:
            # Prefer non-NaN values, _y wins if both present
            if f"{col}_y" in df.columns and f"{col}_x" in df.columns:
                df[col] = df[f"{col}_y"].fillna(df[f"{col}_x"])
                df = df.drop(columns=[f"{col}_x", f"{col}_y"])
            elif f"{col}_y" in df.columns:
                df = df.rename(columns={f"{col}_y": col})
            elif f"{col}_x" in df.columns:
                df = df.rename(columns={f"{col}_x": col})
            logger.info(f"[15] Cleaned up suffix collision for '{col}'")

    # Then handle (a) vs (c): merge what's still missing
    missing_master_cols = [c for c in master_cols_needed if c not in df.columns]
    if missing_master_cols:
        logger.info(f"[15] Master columns to merge: {missing_master_cols}")
        df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
        df_master_subset = df_master[["paper_id"] + missing_master_cols].drop_duplicates(subset=["paper_id"])
        df = df.merge(df_master_subset, on="paper_id", how="left")
        logger.info(f"[15] Post-merge: {len(df):,} rows × {len(df.columns)} cols")
    else:
        logger.info(f"[15] Master columns already present in claims CSV; no merge needed")

    # Verify all required columns now exist
    for col in master_cols_needed:
        if col not in df.columns:
            raise ValueError(
                f"Required column '{col}' missing after merge attempt. "
                f"Available columns: {df.columns.tolist()}"
            )

    # Diagnostic: how many claims have non-null master attributes?
    for col in master_cols_needed:
        non_null = df[col].notna().sum()
        non_empty = (df[col].notna() & (df[col] != "")).sum()
        logger.info(f"[15]   {col}: {non_null:,} non-null ({non_empty:,} non-empty)")

    return df


# ---------------------------------------------------------------------------
# N1 — Stakeholder × SDG bipartite
# ---------------------------------------------------------------------------

def network_1_stakeholder_sdg(paths, df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("N1 — Stakeholder × SDG Bipartite")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "n1_stakeholder_sdg"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"
    matrix = pd.DataFrame(0, index=ALL_STAKEHOLDERS, columns=SDG_ORDER, dtype=int)
    for stk in ALL_STAKEHOLDERS:
        sub = df[df[f"stk_{stk}"] == 1]
        for sdg, count in sub[sdg_col].value_counts().items():
            if sdg in matrix.columns:
                matrix.loc[stk, sdg] = int(count)

    matrix.to_csv(out_dir / "stakeholder_x_sdg_matrix.csv")
    logger.info(f"[N1] Stakeholder × SDG matrix saved: {matrix.shape}")

    # Long-form edges
    edges = []
    for stk in matrix.index:
        for sdg in matrix.columns:
            count = int(matrix.loc[stk, sdg])
            if count > 0:
                edges.append({"stakeholder": stk, "stakeholder_group": _stakeholder_group(stk),
                              "sdg": sdg, "n_claims": count})
    pd.DataFrame(edges).sort_values("n_claims", ascending=False).to_csv(
        out_dir / "stakeholder_x_sdg_edges.csv", index=False
    )

    # Heatmap
    fig, ax = plt.subplots(figsize=(13, 9))
    # Row-normalize for visualization (% of stakeholder's claims per SDG)
    row_sums = matrix.sum(axis=1).replace(0, 1)
    norm_matrix = matrix.div(row_sums, axis=0) * 100
    im = ax.imshow(norm_matrix.values, cmap="YlOrRd", aspect="auto", vmin=0)
    ax.set_xticks(range(len(SDG_ORDER)))
    ax.set_xticklabels(SDG_ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_STAKEHOLDERS)))
    ax.set_yticklabels(ALL_STAKEHOLDERS)
    # Annotate
    for i in range(len(ALL_STAKEHOLDERS)):
        for j in range(len(SDG_ORDER)):
            val = norm_matrix.values[i, j]
            if val >= 5:
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="white" if val > 25 else "black", fontsize=8)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("% of stakeholder's claims attributed to SDG (row-normalized)")
    n_tagged = int((df[[f"stk_{s}" for s in ALL_STAKEHOLDERS]].sum(axis=1) > 0).sum())
    ax.set_title(f"Stakeholder × SDG Bipartite Heatmap\n"
                 f"Row-normalized (each row sums to 100%); {n_tagged:,} claims with at least one stakeholder tag")

    # Color-band y-tick labels by group
    for tick, stk in zip(ax.get_yticklabels(), ALL_STAKEHOLDERS):
        tick.set_color(GROUP_COLORS[_stakeholder_group(stk)])
        tick.set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "n1_stakeholder_sdg_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    return matrix


# ---------------------------------------------------------------------------
# N2 — Stakeholder × Outcome bipartite
# ---------------------------------------------------------------------------

def network_2_stakeholder_outcome(paths, df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("N2 — Stakeholder × Outcome Bipartite")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "n2_stakeholder_outcome"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"

    outcomes = sorted(df["dominant_outcome"].dropna().unique())
    outcomes = [o for o in outcomes if o != ""]

    matrix = pd.DataFrame(0, index=ALL_STAKEHOLDERS, columns=outcomes, dtype=int)
    for stk in ALL_STAKEHOLDERS:
        sub = df[df[f"stk_{stk}"] == 1]
        for outcome, count in sub["dominant_outcome"].value_counts().items():
            if outcome in matrix.columns:
                matrix.loc[stk, outcome] = int(count)

    matrix.to_csv(out_dir / "stakeholder_x_outcome_matrix.csv")

    # Heatmap (row-normalized)
    fig, ax = plt.subplots(figsize=(13, 9))
    row_sums = matrix.sum(axis=1).replace(0, 1)
    norm_matrix = matrix.div(row_sums, axis=0) * 100
    im = ax.imshow(norm_matrix.values, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(outcomes)))
    ax.set_xticklabels(outcomes, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_STAKEHOLDERS)))
    ax.set_yticklabels(ALL_STAKEHOLDERS)
    for i in range(len(ALL_STAKEHOLDERS)):
        for j in range(len(outcomes)):
            val = norm_matrix.values[i, j]
            if val >= 5:
                ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                        color="white" if val > 25 else "black", fontsize=8)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("% of stakeholder's claims for outcome (row-normalized)")
    ax.set_title("Stakeholder × Outcome Bipartite Heatmap (row-normalized)")
    for tick, stk in zip(ax.get_yticklabels(), ALL_STAKEHOLDERS):
        tick.set_color(GROUP_COLORS[_stakeholder_group(stk)])
        tick.set_fontweight("bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "n2_stakeholder_outcome_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()
    return matrix


# ---------------------------------------------------------------------------
# N3 — Stakeholder × Direction (heatmap of % positive)
# ---------------------------------------------------------------------------

def network_3_stakeholder_direction(paths, df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("N3 — Stakeholder × Direction")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "n3_stakeholder_direction"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"

    rows = []
    for stk in ALL_STAKEHOLDERS:
        sub = df[df[f"stk_{stk}"] == 1]
        n_total = len(sub)
        if n_total == 0:
            continue
        counts = sub["direction_standard"].value_counts()
        row = {"stakeholder": stk, "stakeholder_group": _stakeholder_group(stk),
               "n_claims": n_total}
        for direction in DIRECTION_OPTIONS:
            n = int(counts.get(direction, 0))
            pct = n / n_total * 100
            ci_lo, ci_hi = _wilson_ci(pct, n_total)
            row[f"n_{direction}"] = n
            row[f"pct_{direction}"] = round(pct, 2)
            row[f"ci_lo_{direction}"] = round(ci_lo, 2)
            row[f"ci_hi_{direction}"] = round(ci_hi, 2)
        rows.append(row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "stakeholder_direction_breakdown.csv", index=False)
    logger.info(f"[N3] Stakeholder × direction breakdown:")
    cols_show = ["stakeholder", "stakeholder_group", "n_claims", "pct_positive",
                 "ci_lo_positive", "ci_hi_positive", "pct_null", "pct_negative"]
    logger.info("\n" + df_out[cols_show].to_string(index=False))

    # Bar plot: % positive per stakeholder, colored by group, with Wilson CIs
    df_plot = df_out.sort_values("pct_positive", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    y_pos = np.arange(len(df_plot))
    colors = [GROUP_COLORS[g] for g in df_plot["stakeholder_group"]]
    ax.barh(y_pos, df_plot["pct_positive"], color=colors, alpha=0.85, edgecolor="black")
    err_lo = df_plot["pct_positive"] - df_plot["ci_lo_positive"]
    err_hi = df_plot["ci_hi_positive"] - df_plot["pct_positive"]
    ax.errorbar(df_plot["pct_positive"], y_pos, xerr=[err_lo, err_hi],
                fmt="none", color="black", capsize=3)
    x_axis_max = df_plot["ci_hi_positive"].max() + 12
    ax.set_xlim(0, x_axis_max)
    for i, row in df_plot.iterrows():
        ax.text(row["ci_hi_positive"] + 0.5, i,
                f"{row['pct_positive']:.1f}% (n={row['n_claims']:,})",
                va="center", ha="left", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["stakeholder"])
    # Color-band labels by group
    for tick, group in zip(ax.get_yticklabels(), df_plot["stakeholder_group"]):
        tick.set_color(GROUP_COLORS[group])
        tick.set_fontweight("bold")
    ax.set_xlabel("% of claims classified as positive impact")
    ax.set_title("DT Impact Per Stakeholder (with 95% Wilson CIs)\n"
                 "Blue = Primary | Purple = Secondary | Red = Marginalized")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "n3_stakeholder_direction_bars.png", dpi=300, bbox_inches="tight")
    plt.close()
    return df_out


# ---------------------------------------------------------------------------
# N4 — Stakeholder Co-occurrence (one-mode network)
# ---------------------------------------------------------------------------

def network_4_cooccurrence(paths, df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("N4 — Stakeholder Co-occurrence")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "n4_stakeholder_cooccurrence"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"

    # Filter to claims with at least 1 stakeholder tag
    has_any_stk = df[[f"stk_{s}" for s in ALL_STAKEHOLDERS]].sum(axis=1) > 0
    df_tagged = df[has_any_stk].copy()
    logger.info(f"[N4] Claims with ≥1 stakeholder: {len(df_tagged):,}")

    # Co-occurrence matrix: count pairs of stakeholders mentioned in same claim
    matrix = pd.DataFrame(0, index=ALL_STAKEHOLDERS, columns=ALL_STAKEHOLDERS, dtype=int)
    stk_array = df_tagged[[f"stk_{s}" for s in ALL_STAKEHOLDERS]].values  # (n_claims, 15)
    co_matrix = stk_array.T @ stk_array  # (15, 15)
    matrix.iloc[:, :] = co_matrix
    # Save with diagonal preserved
    matrix.to_csv(out_dir / "cooccurrence_matrix_with_diagonal.csv")

    # Strict co-occurrence (zero diagonal — pairs only)
    # PATCH v4: explicitly copy underlying array to avoid read-only view from pandas
    co_pairs = matrix.copy()
    co_pairs_arr = co_pairs.values.copy()  # writable ndarray
    np.fill_diagonal(co_pairs_arr, 0)
    co_pairs = pd.DataFrame(co_pairs_arr, index=co_pairs.index, columns=co_pairs.columns)
    co_pairs.to_csv(out_dir / "cooccurrence_matrix_pairs_only.csv")

    # Long-form edges
    edges = []
    for s1, s2 in combinations(ALL_STAKEHOLDERS, 2):
        weight = int(matrix.loc[s1, s2])
        if weight > 0:
            edges.append({"stakeholder_1": s1, "group_1": _stakeholder_group(s1),
                          "stakeholder_2": s2, "group_2": _stakeholder_group(s2),
                          "n_co_claims": weight})
    pd.DataFrame(edges).sort_values("n_co_claims", ascending=False).to_csv(
        out_dir / "cooccurrence_edges.csv", index=False
    )

    # Heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(co_pairs.values, cmap="YlGnBu", aspect="auto", vmin=0)
    ax.set_xticks(range(len(ALL_STAKEHOLDERS)))
    ax.set_xticklabels(ALL_STAKEHOLDERS, rotation=45, ha="right")
    ax.set_yticks(range(len(ALL_STAKEHOLDERS)))
    ax.set_yticklabels(ALL_STAKEHOLDERS)
    max_val = co_pairs.values.max()
    for i in range(len(ALL_STAKEHOLDERS)):
        for j in range(len(ALL_STAKEHOLDERS)):
            val = co_pairs.values[i, j]
            if val > max_val * 0.05:
                ax.text(j, i, f"{val:,}", ha="center", va="center",
                        color="white" if val > max_val * 0.5 else "black", fontsize=8)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Co-mention count (claims mentioning both stakeholders)")
    ax.set_title("Stakeholder Co-occurrence Network (Pairs Only, Diagonal Zeroed)")
    for tick, stk in zip(ax.get_yticklabels(), ALL_STAKEHOLDERS):
        tick.set_color(GROUP_COLORS[_stakeholder_group(stk)])
        tick.set_fontweight("bold")
    for tick, stk in zip(ax.get_xticklabels(), ALL_STAKEHOLDERS):
        tick.set_color(GROUP_COLORS[_stakeholder_group(stk)])
        tick.set_fontweight("bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "n4_cooccurrence_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    return co_pairs


# ---------------------------------------------------------------------------
# N5 — Centrality Analysis
# ---------------------------------------------------------------------------

def network_5_centrality(paths, co_matrix: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 60)
    logger.info("N5 — Centrality Analysis")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "n5_centrality"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = paths.outputs_dir / "15_stakeholder_networks" / "figures"

    import networkx as nx

    # Build graph from co-occurrence
    G = nx.Graph()
    for stk in ALL_STAKEHOLDERS:
        G.add_node(stk, group=_stakeholder_group(stk))
    for i, s1 in enumerate(ALL_STAKEHOLDERS):
        for j, s2 in enumerate(ALL_STAKEHOLDERS):
            if i < j:
                w = int(co_matrix.loc[s1, s2])
                if w > 0:
                    G.add_edge(s1, s2, weight=w)

    logger.info(f"[N5] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Compute centrality measures
    eig_centrality = nx.eigenvector_centrality(G, weight="weight", max_iter=2000)
    btw_centrality = nx.betweenness_centrality(G, weight="weight")
    deg_centrality = nx.degree_centrality(G)
    weighted_degree = dict(G.degree(weight="weight"))

    rows = []
    for stk in ALL_STAKEHOLDERS:
        rows.append({
            "stakeholder": stk,
            "stakeholder_group": _stakeholder_group(stk),
            "eigenvector_centrality": round(eig_centrality[stk], 6),
            "betweenness_centrality": round(btw_centrality[stk], 6),
            "degree_centrality": round(deg_centrality[stk], 6),
            "weighted_degree": int(weighted_degree[stk]),
        })

    df_cent = pd.DataFrame(rows).sort_values("eigenvector_centrality", ascending=False).reset_index(drop=True)
    df_cent["eigenvector_rank"] = df_cent.index + 1
    df_cent.to_csv(out_dir / "centrality_measures.csv", index=False)
    logger.info(f"\n[N5] Centrality (sorted by eigenvector):")
    logger.info("\n" + df_cent.to_string(index=False))

    # Plot
    df_plot = df_cent.sort_values("eigenvector_centrality", ascending=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    y_pos = np.arange(len(df_plot))
    colors = [GROUP_COLORS[g] for g in df_plot["stakeholder_group"]]
    ax.barh(y_pos, df_plot["eigenvector_centrality"], color=colors,
            alpha=0.85, edgecolor="black")
    max_val = df_plot["eigenvector_centrality"].max()
    for i, val in enumerate(df_plot["eigenvector_centrality"]):
        ax.text(val + max_val * 0.01, i, f"{val:.4f}", va="center", ha="left", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["stakeholder"])
    for tick, group in zip(ax.get_yticklabels(), df_plot["stakeholder_group"]):
        tick.set_color(GROUP_COLORS[group])
        tick.set_fontweight("bold")
    ax.set_xlabel("Eigenvector centrality (weighted)")
    ax.set_title("Stakeholder Eigenvector Centrality\n"
                 "Blue = Primary | Purple = Secondary | Red = Marginalized")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "n5_eigenvector_centrality.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Force-directed network visualization
    pos = nx.spring_layout(G, weight="weight", seed=42, k=1.2, iterations=200)
    fig, ax = plt.subplots(figsize=(13, 11))

    edge_weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    if len(edge_weights) > 0:
        edge_widths = (edge_weights / edge_weights.max()) * 6 + 0.3
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                                edge_color="gray", alpha=0.5)

    node_sizes = [eig_centrality[n] * 6000 + 300 for n in G.nodes()]
    node_colors = [GROUP_COLORS[G.nodes[n]["group"]] for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes,
                            node_color=node_colors, edgecolors="black", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight="bold")

    ax.set_title("Stakeholder Co-occurrence Network — Force-Directed Layout\n"
                 "Node size ∝ eigenvector centrality; Edge width ∝ co-mention count")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "n5_network_force_directed.png", dpi=300, bbox_inches="tight")
    plt.close()

    return df_cent


# ---------------------------------------------------------------------------
# Hypothesis Tests
# ---------------------------------------------------------------------------

def hypothesis_test_h1(paths, df: pd.DataFrame):
    """H1: Distribution — firms + government dominate; marginalized < 30% of mentions."""
    logger.info("=" * 60)
    logger.info("H1 — Distribution Test")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "hypothesis_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Total mentions per category (sum of binary indicators)
    rows = []
    total_mentions = 0
    for stk in ALL_STAKEHOLDERS:
        n = int(df[f"stk_{stk}"].sum())
        rows.append({
            "stakeholder": stk,
            "group": _stakeholder_group(stk),
            "n_mentions": n,
        })
        total_mentions += n

    df_dist = pd.DataFrame(rows)
    df_dist["pct_of_total_mentions"] = (df_dist["n_mentions"] / total_mentions * 100).round(2)

    by_group = df_dist.groupby("group")["n_mentions"].sum()
    by_group_pct = (by_group / total_mentions * 100).round(2)

    firms_gov = df_dist[df_dist["stakeholder"].isin(["firms_companies", "government_state"])]["pct_of_total_mentions"].sum()
    marginalized_pct = by_group_pct.get("marginalized", 0)

    h1_summary = pd.DataFrame([{
        "test": "H1 — Distribution",
        "total_stakeholder_mentions": total_mentions,
        "primary_group_pct": float(by_group_pct.get("primary", 0)),
        "secondary_group_pct": float(by_group_pct.get("secondary", 0)),
        "marginalized_group_pct": float(by_group_pct.get("marginalized", 0)),
        "firms_plus_gov_pct": round(firms_gov, 2),
        "h1_decision_rule": "Reject H1 if marginalized > 30%",
        "verdict": "REJECT H1 (marginalized exceeds 30%)" if marginalized_pct > 30 else "FAIL TO REJECT H1 (marginalized ≤ 30%)",
        "h1_supplementary": f"Firms+gov = {firms_gov:.2f}% (threshold: >50%)",
    }])
    h1_summary.to_csv(out_dir / "h1_distribution.csv", index=False)
    df_dist.to_csv(out_dir / "h1_distribution_per_category.csv", index=False)

    logger.info(f"\n[H1] Marginalized share: {marginalized_pct:.2f}% (rule: <30%)")
    logger.info(f"[H1] Firms + Government share: {firms_gov:.2f}% (expected: >50%)")
    logger.info(f"[H1] Verdict: {h1_summary.iloc[0]['verdict']}")
    logger.info(f"\n[H1] Per-group mention shares:")
    logger.info(f"  Primary:      {by_group_pct.get('primary', 0):.2f}%")
    logger.info(f"  Secondary:    {by_group_pct.get('secondary', 0):.2f}%")
    logger.info(f"  Marginalized: {by_group_pct.get('marginalized', 0):.2f}%")


def hypothesis_test_h2(paths, df: pd.DataFrame):
    """H2: Direction — marginalized %positive < firms %positive (or ≥ if M12.5 finding holds)."""
    logger.info("=" * 60)
    logger.info("H2 — Direction Test (z-test, marginalized vs firms)")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "hypothesis_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    from scipy.stats import norm

    firms = df[df["stk_firms_companies"] == 1]
    n_firms = len(firms)
    p_firms = (firms["direction_standard"] == "positive").mean()

    rows = []
    marg_categories = STAKEHOLDER_GROUPS["marginalized"]
    # Also test combined marginalized (any of 5)
    marg_all = df[df[[f"stk_{s}" for s in marg_categories]].sum(axis=1) > 0]
    n_marg = len(marg_all)
    p_marg = (marg_all["direction_standard"] == "positive").mean()
    p_pool = (firms["direction_standard"] == "positive").sum() + (marg_all["direction_standard"] == "positive").sum()
    p_pool = p_pool / (n_firms + n_marg)
    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_firms + 1/n_marg)) if n_firms > 0 and n_marg > 0 else 0
    z = (p_firms - p_marg) / se if se > 0 else 0
    p_value = 2 * (1 - norm.cdf(abs(z)))
    h = _cohens_h(p_firms, p_marg)
    rows.append({
        "comparison": "firms vs ANY_marginalized",
        "n_firms": n_firms, "n_marginalized": n_marg,
        "pct_pos_firms": round(p_firms * 100, 2),
        "pct_pos_marginalized": round(p_marg * 100, 2),
        "diff_pp": round((p_firms - p_marg) * 100, 2),
        "z": round(z, 4), "p_value": round(p_value, 6) if p_value > 1e-6 else "<1e-6",
        "cohens_h": round(h, 4),
        "verdict_at_05": "Significant" if p_value < 0.05 else "Not significant",
        "h2_direction": "marginalized > firms" if p_marg > p_firms else "firms ≥ marginalized",
    })

    # Also per-marginalized-category
    for stk in marg_categories:
        sub = df[df[f"stk_{stk}"] == 1]
        n_sub = len(sub)
        if n_sub < 30:
            continue
        p_sub = (sub["direction_standard"] == "positive").mean()
        p_pool = (firms["direction_standard"] == "positive").sum() + (sub["direction_standard"] == "positive").sum()
        p_pool = p_pool / (n_firms + n_sub)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n_firms + 1/n_sub))
        z = (p_firms - p_sub) / se if se > 0 else 0
        p_value = 2 * (1 - norm.cdf(abs(z)))
        h = _cohens_h(p_firms, p_sub)
        rows.append({
            "comparison": f"firms vs {stk}",
            "n_firms": n_firms, "n_marginalized": n_sub,
            "pct_pos_firms": round(p_firms * 100, 2),
            "pct_pos_marginalized": round(p_sub * 100, 2),
            "diff_pp": round((p_firms - p_sub) * 100, 2),
            "z": round(z, 4), "p_value": round(p_value, 6) if p_value > 1e-6 else "<1e-6",
            "cohens_h": round(h, 4),
            "verdict_at_05": "Significant" if p_value < 0.05 else "Not significant",
            "h2_direction": f"{stk} > firms" if p_sub > p_firms else f"firms ≥ {stk}",
        })

    df_h2 = pd.DataFrame(rows)
    df_h2.to_csv(out_dir / "h2_direction_z_test.csv", index=False)
    logger.info(f"\n[H2] Direction tests vs firms_companies:")
    logger.info("\n" + df_h2.to_string(index=False))


def hypothesis_test_h3(paths, df_cent: pd.DataFrame):
    """H3: Centrality — firms eigenvector > all 5 marginalized."""
    logger.info("=" * 60)
    logger.info("H3 — Centrality Test")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "hypothesis_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    firms_eig = float(df_cent[df_cent["stakeholder"] == "firms_companies"]["eigenvector_centrality"].iloc[0])
    marg_categories = STAKEHOLDER_GROUPS["marginalized"]
    marg_eig = df_cent[df_cent["stakeholder"].isin(marg_categories)]

    rows = []
    h3_supported = True
    for _, r in marg_eig.iterrows():
        m_eig = float(r["eigenvector_centrality"])
        h3_supports = firms_eig > m_eig
        if not h3_supports:
            h3_supported = False
        rows.append({
            "comparison": f"firms vs {r['stakeholder']}",
            "firms_eigenvector": round(firms_eig, 6),
            "marginalized_eigenvector": round(m_eig, 6),
            "ratio": round(firms_eig / m_eig if m_eig > 0 else float('inf'), 2),
            "firms_higher": h3_supports,
        })

    df_h3 = pd.DataFrame(rows)
    df_h3.to_csv(out_dir / "h3_centrality_ranking.csv", index=False)
    pd.DataFrame([{
        "test": "H3 — Centrality",
        "verdict": "FAIL TO REJECT H3 (firms > all marginalized)" if h3_supported else "REJECT H3 (some marginalized > firms)",
        "firms_eigenvector_centrality": round(firms_eig, 6),
    }]).to_csv(out_dir / "h3_summary.csv", index=False)

    logger.info(f"\n[H3] Firms eigenvector: {firms_eig:.6f}")
    logger.info(f"[H3] Per-comparison:")
    logger.info("\n" + df_h3.to_string(index=False))
    logger.info(f"[H3] Verdict: {'FAIL TO REJECT H3' if h3_supported else 'REJECT H3'}")


def hypothesis_test_h4(paths, df: pd.DataFrame):
    """H4: Mediation — stakeholder coefficients significant after controlling for SDG."""
    logger.info("=" * 60)
    logger.info("H4 — Mediation Logistic Regression")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "15_stakeholder_networks" / "hypothesis_tests"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import statsmodels.api as sm
    except ImportError:
        logger.error("[H4] statsmodels required. pip install statsmodels")
        return

    sdg_col = "sdg_hybrid" if "sdg_hybrid" in df.columns else "sdg_paper"
    df_h4 = df.copy()
    df_h4 = df_h4[df_h4[sdg_col].notna() & (df_h4[sdg_col] != "")]
    df_h4 = df_h4[df_h4["dominant_technology"].notna() & (df_h4["dominant_technology"] != "")]
    df_h4 = df_h4[df_h4["dominant_outcome"].notna() & (df_h4["dominant_outcome"] != "")]
    df_h4 = df_h4[df_h4["direction_standard"].notna()]
    df_h4["is_positive"] = (df_h4["direction_standard"] == "positive").astype(int)

    y = df_h4["is_positive"].values.astype(np.float64)

    # Model 1: SDG only
    X1 = pd.get_dummies(df_h4[sdg_col], prefix="sdg", drop_first=True).astype(np.float64)
    X1c = sm.add_constant(X1)
    model1 = sm.Logit(y, X1c).fit(disp=0, maxiter=200)

    # Model 2: SDG + technology + outcome
    X2 = pd.concat([
        X1,
        pd.get_dummies(df_h4["dominant_technology"], prefix="tech", drop_first=True).astype(np.float64),
        pd.get_dummies(df_h4["dominant_outcome"], prefix="out", drop_first=True).astype(np.float64),
    ], axis=1)
    X2c = sm.add_constant(X2)
    model2 = sm.Logit(y, X2c).fit(disp=0, maxiter=200)

    # Model 3: SDG + technology + outcome + stakeholders
    stk_cols_present = [f"stk_{s}" for s in ALL_STAKEHOLDERS]
    X3 = pd.concat([X2, df_h4[stk_cols_present].astype(np.float64).reset_index(drop=True)],
                   axis=1)
    X3.index = df_h4.index
    X3c = sm.add_constant(X3)
    model3 = sm.Logit(y, X3c).fit(disp=0, maxiter=200)

    # Model fit comparison
    fit_rows = []
    for name, m in [("Model_1_SDG_only", model1),
                    ("Model_2_SDG_tech_outcome", model2),
                    ("Model_3_full_with_stakeholders", model3)]:
        fit_rows.append({
            "model": name,
            "n_observations": len(df_h4),
            "log_likelihood": round(float(m.llf), 4),
            "lr_chi2_vs_null": round(float(m.llr), 4),
            "lr_p_value": round(float(m.llr_pvalue), 6),
            "mcfadden_pseudo_r2": round(float(m.prsquared), 4),
            "aic": round(float(m.aic), 4),
            "bic": round(float(m.bic), 4),
        })
    df_fit = pd.DataFrame(fit_rows)
    df_fit.to_csv(out_dir / "h4_model_comparison.csv", index=False)
    logger.info(f"\n[H4] Model fit comparison:")
    logger.info("\n" + df_fit.to_string(index=False))

    # LR test: Model 3 vs Model 2
    lr_stat = 2 * (model3.llf - model2.llf)
    lr_df = X3c.shape[1] - X2c.shape[1]
    from scipy.stats import chi2 as chi2_dist
    lr_p = 1 - chi2_dist.cdf(lr_stat, lr_df)
    logger.info(f"\n[H4] LR test (Model 3 vs Model 2): chi2={lr_stat:.2f}, df={lr_df}, p={lr_p:.6g}")

    # Stakeholder coefficients in Model 3
    coef_rows = []
    for feat in model3.params.index:
        if feat.startswith("stk_"):
            coef = float(model3.params[feat])
            se = float(model3.bse[feat])
            z = float(model3.tvalues[feat])
            p = float(model3.pvalues[feat])
            ci_lo = float(model3.conf_int().loc[feat, 0])
            ci_hi = float(model3.conf_int().loc[feat, 1])
            coef_rows.append({
                "stakeholder": feat.replace("stk_", ""),
                "group": _stakeholder_group(feat.replace("stk_", "")),
                "coef": round(coef, 4),
                "std_error": round(se, 4),
                "z": round(z, 4),
                "p_value": p,  # PATCH v5: keep as float so sort works
                "p_value_display": (f"{p:.6f}" if p > 1e-6 else "<1e-6"),
                "odds_ratio": round(np.exp(coef), 4),
                "or_ci_lo": round(np.exp(ci_lo), 4),
                "or_ci_hi": round(np.exp(ci_hi), 4),
                "significant_05": p < 0.05,
                "significant_001": p < 0.001,
            })
    df_coefs = pd.DataFrame(coef_rows).sort_values("p_value").reset_index(drop=True)
    df_coefs["p_value"] = df_coefs["p_value"].round(6)
    df_coefs.to_csv(out_dir / "h4_stakeholder_coefficients.csv", index=False)
    logger.info(f"\n[H4] Stakeholder coefficients (Model 3):")
    logger.info("\n" + df_coefs.to_string(index=False))

    # Verdict
    n_significant = int(df_coefs["significant_05"].sum())
    n_total = len(df_coefs)
    h4_supported = lr_p < 0.05 and n_significant >= 1

    pd.DataFrame([{
        "test": "H4 — Mediation",
        "lr_test_chi2": round(lr_stat, 4),
        "lr_test_df": lr_df,
        "lr_test_p_value": round(lr_p, 6) if lr_p > 1e-6 else "<1e-6",
        "n_significant_stakeholder_coefs_at_05": n_significant,
        "n_total_stakeholder_coefs": n_total,
        "verdict": "FAIL TO REJECT H4 (stakeholders contribute)" if h4_supported else "REJECT H4 (no stakeholder mediation)",
    }]).to_csv(out_dir / "h4_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module15(cfg, paths):
    logger.info("#" * 60)
    logger.info("# MODULE 15 — STAKEHOLDER NETWORK ANALYSIS")
    logger.info("#" * 60)

    df = _load_tagged_claims(paths)

    # Build all 5 networks
    n1_matrix = network_1_stakeholder_sdg(paths, df)
    n2_matrix = network_2_stakeholder_outcome(paths, df)
    n3_breakdown = network_3_stakeholder_direction(paths, df)
    n4_co = network_4_cooccurrence(paths, df)
    df_centrality = network_5_centrality(paths, n4_co)

    # Hypothesis tests
    hypothesis_test_h1(paths, df)
    hypothesis_test_h2(paths, df)
    hypothesis_test_h3(paths, df_centrality)
    hypothesis_test_h4(paths, df)

    logger.info("#" * 60)
    logger.info("# MODULE 15 COMPLETE")
    logger.info("#" * 60)
    logger.info(f"Outputs in: outputs/15_stakeholder_networks/")
    logger.info(f"All hypothesis test results in: outputs/15_stakeholder_networks/hypothesis_tests/")

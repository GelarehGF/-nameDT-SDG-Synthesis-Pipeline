"""
Module 8: Structural Metrics

Computes centrality, modularity, core-periphery decomposition, and
assortativity on the operating-threshold global graph and each cluster graph.

Outputs (one set per graph):
    outputs/08_metrics/<graph_label>/df_centrality.{parquet,csv}
    outputs/08_metrics/<graph_label>/df_communities.{parquet,csv}
    outputs/08_metrics/<graph_label>/core_composition.csv
    outputs/08_metrics/<graph_label>/structural_summary.csv
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from loguru import logger


# ---------------------------------------------------------------------------
# Centrality
# ---------------------------------------------------------------------------


def compute_centrality(g: nx.Graph) -> pd.DataFrame:
    """
    Compute five centrality measures on the largest connected component.

    Computing on the LCC avoids divide-by-zero in eigenvector centrality
    on disconnected graphs.
    """
    if g.number_of_nodes() == 0:
        return pd.DataFrame()

    # LCC for centrality (NetworkX requires connected graph for eigenvector)
    components = list(nx.connected_components(g))
    if not components:
        return pd.DataFrame()
    lcc_nodes = max(components, key=len)
    g_lcc = g.subgraph(lcc_nodes).copy()

    deg = nx.degree_centrality(g_lcc)
    try:
        eig = nx.eigenvector_centrality_numpy(g_lcc, weight="weight")
    except Exception as e:
        logger.warning(f"Eigenvector centrality failed: {e}; falling back to power iteration")
        eig = nx.eigenvector_centrality(g_lcc, max_iter=1000, weight="weight")
    bet = nx.betweenness_centrality(g_lcc, weight="weight", normalized=True)
    clo = nx.closeness_centrality(g_lcc)
    pr = nx.pagerank(g_lcc, weight="weight")

    rows = []
    for node in g_lcc.nodes():
        rows.append(
            {
                "paper_id": node,
                "in_lcc": True,
                "degree_centrality": deg.get(node, 0.0),
                "eigenvector_centrality": eig.get(node, 0.0),
                "betweenness_centrality": bet.get(node, 0.0),
                "closeness_centrality": clo.get(node, 0.0),
                "pagerank": pr.get(node, 0.0),
                # Node attributes (for downstream slicing)
                "dominant_sdg": g_lcc.nodes[node].get("dominant_sdg", "unknown"),
                "dominant_theory": g_lcc.nodes[node].get("dominant_theory", "unknown"),
                "dominant_outcome": g_lcc.nodes[node].get("dominant_outcome", "unknown"),
                "dominant_technology": g_lcc.nodes[node].get("dominant_technology", "unknown"),
            }
        )

    # Add non-LCC nodes with zero centrality
    for node in g.nodes():
        if node not in g_lcc:
            rows.append(
                {
                    "paper_id": node,
                    "in_lcc": False,
                    "degree_centrality": 0.0,
                    "eigenvector_centrality": 0.0,
                    "betweenness_centrality": 0.0,
                    "closeness_centrality": 0.0,
                    "pagerank": 0.0,
                    "dominant_sdg": g.nodes[node].get("dominant_sdg", "unknown"),
                    "dominant_theory": g.nodes[node].get("dominant_theory", "unknown"),
                    "dominant_outcome": g.nodes[node].get("dominant_outcome", "unknown"),
                    "dominant_technology": g.nodes[node].get("dominant_technology", "unknown"),
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------


def detect_communities(g: nx.Graph, resolution: float, seed: int) -> pd.DataFrame:
    """
    Run Louvain community detection with python-louvain (community package).

    Operates on the LCC; non-LCC nodes get community = -1.
    """
    import community as community_louvain  # python-louvain

    if g.number_of_nodes() == 0:
        return pd.DataFrame(columns=["paper_id", "community"])

    components = list(nx.connected_components(g))
    if not components:
        return pd.DataFrame(columns=["paper_id", "community"])
    lcc_nodes = max(components, key=len)
    g_lcc = g.subgraph(lcc_nodes).copy()

    partition = community_louvain.best_partition(
        g_lcc, weight="weight", resolution=resolution, random_state=seed
    )
    modularity = community_louvain.modularity(partition, g_lcc, weight="weight")

    rows = []
    for node in g.nodes():
        rows.append(
            {
                "paper_id": node,
                "community": partition.get(node, -1),
                "in_lcc": node in g_lcc,
                "dominant_sdg": g.nodes[node].get("dominant_sdg", "unknown"),
                "dominant_theory": g.nodes[node].get("dominant_theory", "unknown"),
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["modularity"] = modularity
    df.attrs["n_communities"] = df[df["community"] >= 0]["community"].nunique()
    return df


# ---------------------------------------------------------------------------
# Core-periphery decomposition
# ---------------------------------------------------------------------------


def core_periphery(df_centrality: pd.DataFrame, core_quantile: float) -> pd.DataFrame:
    """
    Mark nodes above the core_quantile of eigenvector centrality as core.

    Returns df_centrality with an added 'is_core' column and core composition
    summary.
    """
    df = df_centrality.copy()
    if df.empty:
        df["is_core"] = False
        return df

    threshold = df["eigenvector_centrality"].quantile(core_quantile)
    df["is_core"] = df["eigenvector_centrality"] >= threshold
    return df


def core_composition(df_centrality_with_core: pd.DataFrame) -> pd.DataFrame:
    """
    Tabulate the SDG/theory/outcome/technology composition of the core.
    """
    core_df = df_centrality_with_core[df_centrality_with_core["is_core"]]
    rows = []
    for col in ["dominant_sdg", "dominant_theory", "dominant_outcome", "dominant_technology"]:
        if col not in core_df.columns:
            continue
        counts = core_df[col].value_counts()
        for label, n in counts.items():
            rows.append(
                {
                    "attribute": col,
                    "label": label,
                    "n_in_core": n,
                    "pct_of_core": n / len(core_df) if len(core_df) else 0.0,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Assortativity
# ---------------------------------------------------------------------------


def attribute_assortativity(g: nx.Graph) -> dict:
    """Compute attribute assortativity for each categorical node attribute."""
    out = {}
    for attr in ["dominant_sdg", "dominant_theory", "dominant_outcome", "dominant_technology"]:
        # Skip if attribute missing on majority of nodes
        n_with_attr = sum(1 for _, d in g.nodes(data=True) if attr in d)
        if n_with_attr < g.number_of_nodes() * 0.5:
            out[attr] = float("nan")
            continue
        try:
            r = nx.attribute_assortativity_coefficient(g, attr)
            out[attr] = float(r)
        except Exception as e:
            logger.warning(f"Assortativity for {attr} failed: {e}")
            out[attr] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Path metrics
# ---------------------------------------------------------------------------


def path_metrics(g: nx.Graph) -> dict:
    """Compute mean path length, diameter, clustering coefficient on the LCC."""
    if g.number_of_nodes() == 0:
        return {"mean_path_length": float("nan"), "diameter": float("nan"), "clustering": float("nan")}
    components = list(nx.connected_components(g))
    if not components:
        return {"mean_path_length": float("nan"), "diameter": float("nan"), "clustering": float("nan")}
    lcc_nodes = max(components, key=len)
    g_lcc = g.subgraph(lcc_nodes).copy()
    # For large graphs, exact diameter and mean path can be expensive.
    # Use approximate methods if LCC > 5000.
    n = g_lcc.number_of_nodes()
    if n > 5000:
        # Sample-based approximation
        sample_nodes = list(g_lcc.nodes())[:500]
        lengths = []
        for source in sample_nodes:
            sp = nx.single_source_shortest_path_length(g_lcc, source)
            lengths.extend(sp.values())
        mean_path = float(np.mean([l for l in lengths if l > 0])) if lengths else float("nan")
        diameter = float(np.max(lengths)) if lengths else float("nan")
        logger.info(f"Used sampled path metrics (LCC size {n})")
    else:
        try:
            mean_path = nx.average_shortest_path_length(g_lcc)
            diameter = nx.diameter(g_lcc)
        except Exception as e:
            logger.warning(f"Path metrics failed: {e}")
            mean_path = float("nan")
            diameter = float("nan")
    clustering = nx.average_clustering(g_lcc, weight="weight")
    return {
        "mean_path_length": float(mean_path),
        "diameter": float(diameter),
        "clustering": float(clustering),
    }


# ---------------------------------------------------------------------------
# Main: compute metrics for a single graph
# ---------------------------------------------------------------------------


def compute_metrics_for_graph(
    g: nx.Graph,
    label: str,
    out_dir: Path,
    cfg: dict,
) -> dict:
    """
    Compute the full Module 8 metric set for one graph.

    Returns a summary dict and writes all outputs to out_dir/<label>/.
    """
    sub_dir = out_dir / label
    sub_dir.mkdir(parents=True, exist_ok=True)

    metrics_cfg = cfg["metrics"]
    seed = cfg["reproducibility"]["random_seed"]

    # Centrality
    logger.info(f"[{label}] Computing centrality...")
    df_centrality = compute_centrality(g)
    df_centrality = core_periphery(df_centrality, metrics_cfg["core_quantile"])
    df_centrality.to_parquet(sub_dir / "df_centrality.parquet", index=False)
    df_centrality.to_csv(sub_dir / "df_centrality.csv", index=False)

    # Communities
    logger.info(f"[{label}] Detecting communities...")
    df_communities = detect_communities(
        g,
        resolution=metrics_cfg["louvain_resolution"],
        seed=seed,
    )
    modularity = df_communities.attrs.get("modularity", float("nan"))
    n_comm = df_communities.attrs.get("n_communities", 0)
    df_communities.to_parquet(sub_dir / "df_communities.parquet", index=False)
    df_communities.to_csv(sub_dir / "df_communities.csv", index=False)

    # Core composition
    df_core_comp = core_composition(df_centrality)
    df_core_comp.to_csv(sub_dir / "core_composition.csv", index=False)

    # Assortativity
    assort = attribute_assortativity(g)

    # Path metrics
    paths_m = path_metrics(g)

    # Summary
    summary = {
        "label": label,
        "n_nodes": g.number_of_nodes(),
        "n_edges": g.number_of_edges(),
        "density": nx.density(g) if g.number_of_nodes() > 1 else 0.0,
        "n_components": nx.number_connected_components(g),
        "lcc_size": (
            len(max(nx.connected_components(g), key=len))
            if g.number_of_nodes() > 0
            else 0
        ),
        "modularity": modularity,
        "n_communities": n_comm,
        "core_size": int(df_centrality["is_core"].sum()) if not df_centrality.empty else 0,
        "assort_sdg": assort.get("dominant_sdg", float("nan")),
        "assort_theory": assort.get("dominant_theory", float("nan")),
        "assort_outcome": assort.get("dominant_outcome", float("nan")),
        "assort_technology": assort.get("dominant_technology", float("nan")),
        **paths_m,
    }

    pd.DataFrame([summary]).to_csv(sub_dir / "structural_summary.csv", index=False)
    logger.info(f"[{label}] Summary: {summary}")
    return summary


# ---------------------------------------------------------------------------
# Main: iterate over global + cluster graphs
# ---------------------------------------------------------------------------


def compute_all_metrics(cfg: dict, paths) -> pd.DataFrame:
    """
    Run Module 8 on the global graph and all cluster graphs at the
    operating threshold.
    """
    out_dir = paths.outputs_dir / "08_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    network_dir = paths.outputs_dir / "07_networks"
    operating_tau = cfg["network"]["operating_threshold"]
    tau_str = f"tau{int(operating_tau * 100):02d}"

    gexf_files = sorted(network_dir.glob(f"network_*_{tau_str}.gexf"))
    if not gexf_files:
        logger.error(f"No GEXF files found in {network_dir} for {tau_str}")
        return pd.DataFrame()

    summaries = []
    for gexf_path in gexf_files:
        # Extract label: "network_global_tau65" -> "global"; "network_SDG_5_8_tau65" -> "SDG_5_8"
        stem = gexf_path.stem
        label = stem.replace("network_", "").replace(f"_{tau_str}", "")
        logger.info(f"Loading graph: {gexf_path.name}")
        g = nx.read_gexf(gexf_path)
        summary = compute_metrics_for_graph(g, label, out_dir, cfg)
        summaries.append(summary)

    df_summaries = pd.DataFrame(summaries)
    df_summaries.to_csv(out_dir / "all_graphs_summary.csv", index=False)
    logger.info(f"Wrote consolidated summary: {out_dir / 'all_graphs_summary.csv'}")
    return df_summaries

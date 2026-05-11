"""
Module 7 (v2): Network Construction

CHANGED IN v2: builds df_master_global from the configured primary_mode
classifications (default: section_weighted) and saves alternative-mode
master frames for cross-mode comparison.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from .utils import load_dataframe, save_dataframe


# ---------------------------------------------------------------------------
# Master DataFrame assembly (v2)
# ---------------------------------------------------------------------------

def build_master_dataframe(paths, cfg) -> pd.DataFrame:
    """
    Assemble df_master_global using the primary classification mode.

    Also builds df_master_global_alt with the other two modes' assignments
    appended as suffixed columns for cross-mode comparison.
    """
    primary_mode = cfg["classification"]["primary_mode"]
    logger.info(f"Building master with primary_mode = {primary_mode}")

    df_corpus = load_dataframe(paths.outputs_dir / "01_corpus_index" / "df_corpus_index")
    df_meta = load_dataframe(paths.outputs_dir / "03_embeddings" / "df_embeddings_metadata")

    # Primary-mode classification frames
    df_theory = load_dataframe(
        paths.outputs_dir / "04_theory_classification" / f"df_theory_{primary_mode}"
    )
    df_sdg = load_dataframe(
        paths.outputs_dir / "05_sdg_classification" / f"df_sdg_{primary_mode}"
    )
    df_outcomes = load_dataframe(
        paths.outputs_dir / "06_outcome_tech" / f"df_outcome_{primary_mode}"
    )
    df_tech = load_dataframe(
        paths.outputs_dir / "06_outcome_tech" / f"df_technology_{primary_mode}"
    )

    df_corpus = df_corpus[df_corpus["readable"]][
        ["paper_id", "filename", "filepath", "extension", "word_count", "quality_note"]
    ]

    keep_theory = ["paper_id", "dominant_theory", "secondary_theory", "theory_top_sim", "theory_margin"]
    keep_sdg = ["paper_id", "dominant_sdg", "secondary_sdg", "sdg_top_sim", "sdg_margin"]
    keep_outcome = ["paper_id", "dominant_outcome", "secondary_outcome", "outcome_top_sim", "outcome_margin"]
    keep_tech = ["paper_id", "dominant_technology", "secondary_technology", "technology_top_sim", "technology_margin"]

    df = (
        df_meta[["paper_id", "row_index", "n_chunks_total", "is_zero_vector", "n_sections_present"]]
        .merge(df_corpus, on="paper_id", how="left")
        .merge(df_theory[[c for c in keep_theory if c in df_theory.columns]], on="paper_id", how="left")
        .merge(df_sdg[[c for c in keep_sdg if c in df_sdg.columns]], on="paper_id", how="left")
        .merge(df_outcomes[[c for c in keep_outcome if c in df_outcomes.columns]], on="paper_id", how="left")
        .merge(df_tech[[c for c in keep_tech if c in df_tech.columns]], on="paper_id", how="left")
    )

    n_before = len(df)
    df = df[~df["is_zero_vector"]].reset_index(drop=True)
    logger.info(f"Master ({primary_mode}): dropped {n_before - len(df)} zero-vector papers, kept {len(df)}")

    save_dataframe(df, paths.outputs_dir / "master" / "df_master_global")

    # Alternative-mode master (all three modes' dominant labels for comparison)
    alt_modes = [m for m in ["section_weighted", "section_restricted", "claim_verified"]]
    alt = df[["paper_id"]].copy()
    for prefix, subdir, fname_template in [
        ("theory", "04_theory_classification", "df_theory_{}"),
        ("sdg", "05_sdg_classification", "df_sdg_{}"),
        ("outcome", "06_outcome_tech", "df_outcome_{}"),
        ("technology", "06_outcome_tech", "df_technology_{}"),
    ]:
        for mode in alt_modes:
            try:
                alt_df = load_dataframe(paths.outputs_dir / subdir / fname_template.format(mode))
                alt = alt.merge(
                    alt_df[["paper_id", f"dominant_{prefix}"]].rename(
                        columns={f"dominant_{prefix}": f"dominant_{prefix}_{mode}"}
                    ),
                    on="paper_id",
                    how="left",
                )
            except FileNotFoundError:
                logger.warning(f"Alt mode missing: {fname_template.format(mode)} in {subdir}")
    save_dataframe(alt, paths.outputs_dir / "master" / "df_master_global_alt")

    return df


# ---------------------------------------------------------------------------
# Edge construction (uses paper_mean from per-section embeddings)
# ---------------------------------------------------------------------------

def build_edge_list(
    embeddings: np.ndarray,
    paper_ids: list[str],
    threshold: float,
) -> list[tuple[str, str, float]]:
    sims = embeddings @ embeddings.T
    n = sims.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    s = sims[iu, ju]
    keep = s >= threshold
    return [
        (paper_ids[i], paper_ids[j], float(w))
        for i, j, w in zip(iu[keep], ju[keep], s[keep])
    ]


def build_graph(
    paper_ids: list[str],
    edges: list[tuple[str, str, float]],
    df_attributes: pd.DataFrame | None = None,
) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(paper_ids)
    g.add_weighted_edges_from(edges)

    if df_attributes is not None:
        attr_cols = [
            "dominant_sdg", "dominant_theory", "dominant_outcome", "dominant_technology"
        ]
        attr_cols = [c for c in attr_cols if c in df_attributes.columns]
        attr_dict = df_attributes.set_index("paper_id")[attr_cols].to_dict(orient="index")
        for node, attrs in attr_dict.items():
            if node in g:
                for k, v in attrs.items():
                    g.nodes[node][k] = str(v) if pd.notna(v) else "unknown"

    return g


def graph_summary(g: nx.Graph, label: str, threshold: float) -> dict:
    n = g.number_of_nodes()
    m = g.number_of_edges()
    if n < 2:
        return {
            "label": label, "threshold": threshold, "n_nodes": n, "n_edges": m,
            "density": 0.0, "n_components": 1 if n == 1 else 0,
            "lcc_size": n, "lcc_ratio": 1.0 if n > 0 else 0.0, "mean_degree": 0.0,
        }
    components = list(nx.connected_components(g))
    lcc_size = max((len(c) for c in components), default=0)
    return {
        "label": label, "threshold": threshold, "n_nodes": n, "n_edges": m,
        "density": nx.density(g), "n_components": len(components),
        "lcc_size": lcc_size, "lcc_ratio": lcc_size / n,
        "mean_degree": (2 * m) / n,
    }


# ---------------------------------------------------------------------------
# Cluster definition logic (unchanged)
# ---------------------------------------------------------------------------

def assign_clusters(df_master: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    cluster_cfg = cfg["network"]["clusters"]
    sdg_to_cluster: dict[str, str] = {}
    for cluster_name, info in cluster_cfg.items():
        for sdg_num in info["sdgs"]:
            sdg_to_cluster[f"SDG{sdg_num}"] = cluster_name

    def map_cluster(sdg_label):
        if pd.isna(sdg_label):
            return "RESIDUAL"
        return sdg_to_cluster.get(sdg_label, "RESIDUAL")

    df_master = df_master.copy()
    df_master["cluster"] = df_master["dominant_sdg"].apply(map_cluster)
    logger.info(f"Cluster distribution:\n{df_master['cluster'].value_counts()}")
    return df_master


# ---------------------------------------------------------------------------
# Main: build networks
# ---------------------------------------------------------------------------

def build_networks(cfg: dict, paths) -> dict:
    out_dir = paths.outputs_dir / "07_networks"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_master = build_master_dataframe(paths, cfg)
    df_master = assign_clusters(df_master, cfg)
    save_dataframe(df_master, paths.outputs_dir / "master" / "df_master_global")

    # Load paper_mean from per-section NPZ (for similarity network construction)
    npz_path = paths.outputs_dir / "03_embeddings" / "section_embeddings.npz"
    section_data = np.load(npz_path, allow_pickle=True)
    paper_mean_full = section_data["paper_mean"]
    npz_paper_ids = list(section_data["paper_ids"])

    # Align paper_mean to df_master order via row_index
    row_indices = df_master["row_index"].to_numpy()
    embeddings = paper_mean_full[row_indices]
    paper_ids = df_master["paper_id"].tolist()

    network_cfg = cfg["network"]
    sweep = network_cfg["threshold_sweep"]
    operating_tau = network_cfg["operating_threshold"]

    # Global threshold sweep
    logger.info(f"Global threshold sweep across {sweep} on n={len(paper_ids)}")
    sims = embeddings @ embeddings.T
    iu, ju = np.triu_indices(len(paper_ids), k=1)
    sims_pairs = sims[iu, ju]

    global_summaries = []
    operating_global_graph = None
    for tau in sweep:
        keep = sims_pairs >= tau
        edges = [
            (paper_ids[i], paper_ids[j], float(w))
            for i, j, w in zip(iu[keep], ju[keep], sims_pairs[keep])
        ]
        g = build_graph(paper_ids, edges, df_master)
        summary = graph_summary(g, label="GLOBAL", threshold=tau)
        global_summaries.append(summary)
        logger.info(
            f"  tau={tau:.2f}: nodes={summary['n_nodes']} edges={summary['n_edges']} "
            f"density={summary['density']:.4f} components={summary['n_components']} "
            f"LCC={summary['lcc_size']} ({summary['lcc_ratio']:.2%})"
        )
        if abs(tau - operating_tau) < 1e-9:
            operating_global_graph = g

    pd.DataFrame(global_summaries).to_csv(out_dir / "threshold_sweep_global.csv", index=False)
    if operating_global_graph is not None:
        gexf_path = out_dir / f"network_global_tau{int(operating_tau * 100):02d}.gexf"
        nx.write_gexf(operating_global_graph, gexf_path)
        logger.info(f"Saved global network: {gexf_path}")

    # Per-cluster networks
    cluster_summaries_all = []
    for cluster_name in df_master["cluster"].unique():
        mask = df_master["cluster"] == cluster_name
        cluster_paper_ids = df_master.loc[mask, "paper_id"].tolist()
        cluster_row_indices = df_master.loc[mask, "row_index"].to_numpy()
        if len(cluster_paper_ids) < 5:
            logger.warning(f"Cluster {cluster_name} has only {len(cluster_paper_ids)} papers; skipping")
            continue
        cluster_emb = paper_mean_full[cluster_row_indices]
        c_sims = cluster_emb @ cluster_emb.T
        c_iu, c_ju = np.triu_indices(len(cluster_paper_ids), k=1)
        c_sims_pairs = c_sims[c_iu, c_ju]
        cluster_master = df_master[mask].copy()
        operating_cluster_graph = None
        for tau in sweep:
            keep = c_sims_pairs >= tau
            edges = [
                (cluster_paper_ids[i], cluster_paper_ids[j], float(w))
                for i, j, w in zip(c_iu[keep], c_ju[keep], c_sims_pairs[keep])
            ]
            g = build_graph(cluster_paper_ids, edges, cluster_master)
            summary = graph_summary(g, label=cluster_name, threshold=tau)
            cluster_summaries_all.append(summary)
            if abs(tau - operating_tau) < 1e-9:
                operating_cluster_graph = g
        if operating_cluster_graph is not None:
            gexf_path = out_dir / f"network_{cluster_name}_tau{int(operating_tau * 100):02d}.gexf"
            nx.write_gexf(operating_cluster_graph, gexf_path)
            logger.info(f"Saved cluster network: {gexf_path}")

    if cluster_summaries_all:
        pd.DataFrame(cluster_summaries_all).to_csv(
            out_dir / "threshold_sweep_clusters.csv", index=False
        )

    return {
        "operating_threshold": operating_tau,
        "global_summaries": global_summaries,
        "cluster_summaries": cluster_summaries_all,
    }

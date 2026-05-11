"""
Module 11.5: Multi-Clustering Investigation & Visualization

Four diagnostic/visualization tools to validate the Louvain 8-cluster finding
before committing to synthesis paper reframing.

INVESTIGATION 1 — Hierarchical Pathology Diagnostic
  Why does hierarchical clustering put 98% of papers in one cluster?
  Tests: distance distribution, cophenetic correlation, alternative linkage
  methods (single, complete, average), distance histogram visualization.

INVESTIGATION 2 — Louvain Resolution Sensitivity Sweep
  Tests Louvain at resolution = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]. Reports
  number of communities and modularity at each resolution. Tests stability
  of the 8-cluster finding via ARI between adjacent resolutions.

INVESTIGATION 3 — Network Visualization (NEW figures)
  Two visualizations of the Louvain communities:
  (a) UMAP projection of papers, colored by Louvain community
  (b) Force-directed layout of cluster centroids, sized by n_papers,
      edge widths = inter-cluster connections

INVESTIGATION 4 — BERTopic (Strategy E from Module 11)
  Already implemented in multiclustering.py. Run via:
  python pipeline/scripts/11_run_multiclustering.py --strategies E
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from loguru import logger
import matplotlib.pyplot as plt

from .utils import load_dataframe


# ---------------------------------------------------------------------------
# Helper: Reload paper_mean from NPZ (same logic as multiclustering.py)
# ---------------------------------------------------------------------------

def _load_paper_mean(paths):
    """Load paper_mean embeddings (normalized) and df_master aligned to them."""
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")
    npz = np.load(paths.outputs_dir / "03_embeddings" / "section_embeddings.npz", allow_pickle=True)
    paper_mean = npz["paper_mean"].astype(np.float32)
    norms = np.linalg.norm(paper_mean, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    paper_mean_norm = paper_mean / norms

    paper_ids = npz["paper_ids"]
    paper_ids = paper_ids.tolist() if hasattr(paper_ids, 'tolist') else list(paper_ids)

    df_emb_index = pd.DataFrame({"paper_id": paper_ids, "row_index_emb": range(len(paper_ids))})
    cols_to_drop = [c for c in ["row_index"] if c in df_master.columns]
    df_master_clean = df_master.drop(columns=cols_to_drop) if cols_to_drop else df_master.copy()
    df_master_aligned = df_master_clean.merge(df_emb_index, on="paper_id", how="left")
    df_master_aligned = df_master_aligned.rename(columns={"row_index_emb": "row_index"})
    df_master_aligned = df_master_aligned[df_master_aligned["row_index"].notna()].reset_index(drop=True)
    df_master_aligned["row_index"] = df_master_aligned["row_index"].astype(int)
    return df_master_aligned, paper_mean_norm


# ---------------------------------------------------------------------------
# INVESTIGATION 1 — Hierarchical Pathology Diagnostic
# ---------------------------------------------------------------------------

def investigate_hierarchical_pathology(paths):
    """Why does hierarchical clustering put 98% of papers in one cluster?

    Three diagnostics:
    (a) Pairwise distance distribution (is corpus actually one tight blob?)
    (b) Cophenetic correlation (does linkage tree faithfully represent distances?)
    (c) Alternative linkage methods comparison
    """
    logger.info("=" * 60)
    logger.info("INVESTIGATION 1 — Hierarchical Pathology Diagnostic")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_5_investigation" / "hierarchical_diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)

    from scipy.spatial.distance import pdist
    from scipy.cluster.hierarchy import linkage, fcluster, cophenet

    _, paper_mean = _load_paper_mean(paths)
    n = paper_mean.shape[0]

    # Diagnostic A: distance distribution
    logger.info("[H-1a] Computing pairwise cosine distances...")
    distances = pdist(paper_mean, metric="cosine")
    logger.info(f"[H-1a] Distance statistics:")
    logger.info(f"  min:    {distances.min():.4f}")
    logger.info(f"  max:    {distances.max():.4f}")
    logger.info(f"  mean:   {distances.mean():.4f}")
    logger.info(f"  median: {np.median(distances):.4f}")
    logger.info(f"  std:    {distances.std():.4f}")

    pd.DataFrame([{
        "n_papers": n,
        "n_pairs": len(distances),
        "min_distance": round(distances.min(), 4),
        "max_distance": round(distances.max(), 4),
        "mean_distance": round(distances.mean(), 4),
        "median_distance": round(float(np.median(distances)), 4),
        "std_distance": round(distances.std(), 4),
        "pct_distance_below_0.3": round((distances < 0.3).mean() * 100, 2),
        "pct_distance_below_0.4": round((distances < 0.4).mean() * 100, 2),
        "pct_distance_below_0.5": round((distances < 0.5).mean() * 100, 2),
    }]).to_csv(out_dir / "h1a_distance_statistics.csv", index=False)

    # Plot distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(distances, bins=80, color="steelblue", edgecolor="black", alpha=0.8)
    ax.set_xlabel("Pairwise cosine distance")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Pairwise Distance Distribution (n={n} papers, {len(distances):,} pairs)")
    ax.axvline(distances.mean(), color="red", linestyle="--", label=f"mean={distances.mean():.3f}")
    ax.axvline(np.median(distances), color="orange", linestyle="--", label=f"median={np.median(distances):.3f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "h1a_distance_distribution.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Diagnostic B: alternative linkage methods
    logger.info("[H-1b] Comparing linkage methods...")
    linkage_methods = ["single", "complete", "average", "ward"]
    cluster_counts_at_k = {}
    cophenetic_correlations = {}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, method in enumerate(linkage_methods):
        try:
            if method == "ward":
                # Ward needs euclidean
                Z = linkage(paper_mean, method="ward")
            else:
                Z = linkage(distances, method=method)

            # Cophenetic correlation
            c, _ = cophenet(Z, distances)
            cophenetic_correlations[method] = c
            logger.info(f"[H-1b] {method:10s}: cophenetic_corr = {c:.4f}")

            # Cluster sizes at k=8 (matching Louvain finding)
            labels = fcluster(Z, t=8, criterion="maxclust")
            sizes = pd.Series(labels).value_counts().sort_values(ascending=False)
            top_3 = sizes.head(3).tolist()
            largest_pct = sizes.iloc[0] / len(labels) * 100
            cluster_counts_at_k[method] = {
                "n_clusters_actual": len(np.unique(labels)),
                "largest_cluster_pct": round(largest_pct, 2),
                "top_3_sizes": top_3,
                "cophenetic_corr": round(c, 4),
            }
            logger.info(f"[H-1b] {method:10s} at k=8: largest={largest_pct:.1f}%, top_3={top_3}")

            # Plot dendrogram (truncated)
            from scipy.cluster.hierarchy import dendrogram
            ax = axes[idx]
            dendrogram(Z, p=20, truncate_mode="lastp", ax=ax, no_labels=True)
            ax.set_title(f"{method.capitalize()} linkage\n(coph_corr={c:.3f}, k=8 largest={largest_pct:.1f}%)")
            ax.set_ylabel("Distance")
        except Exception as e:
            logger.warning(f"[H-1b] {method} failed: {e}")
            axes[idx].set_title(f"{method}: FAILED ({str(e)[:50]})")

    plt.suptitle("Hierarchical Linkage Method Comparison", y=1.01, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / "h1b_linkage_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    pd.DataFrame(cluster_counts_at_k).T.to_csv(out_dir / "h1b_linkage_methods.csv")

    logger.info("[H-1] Diagnostic interpretations:")
    logger.info("  - If mean distance is LOW (<0.4), embeddings are concentrated → expected single megacluster")
    logger.info("  - If cophenetic correlation is LOW (<0.5), linkage tree poorly represents distances")
    logger.info("  - 'average' or 'complete' linkage may produce more balanced trees than 'ward' with cosine")


# ---------------------------------------------------------------------------
# INVESTIGATION 2 — Louvain Resolution Sweep
# ---------------------------------------------------------------------------

def louvain_resolution_sweep(paths, threshold=0.65, resolutions=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0), seed=42):
    """Test Louvain at multiple resolution values.

    Higher resolution → more, smaller communities.
    Lower resolution → fewer, larger communities.

    Tests stability of the 8-cluster finding from default resolution=1.0.
    """
    logger.info("=" * 60)
    logger.info("INVESTIGATION 2 — Louvain Resolution Sensitivity Sweep")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_5_investigation" / "louvain_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    from sklearn.metrics import adjusted_rand_score

    _, paper_mean = _load_paper_mean(paths)
    n = paper_mean.shape[0]

    # Build graph once
    logger.info(f"[L] Building similarity graph (threshold={threshold})...")
    sim_matrix = paper_mean @ paper_mean.T
    np.fill_diagonal(sim_matrix, 0.0)
    edges_mask = sim_matrix >= threshold

    G = nx.Graph()
    G.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(edges_mask, k=1))
    edges = [(int(r), int(c), float(sim_matrix[r, c])) for r, c in zip(rows, cols)]
    G.add_weighted_edges_from(edges)
    logger.info(f"[L] Graph: {n} nodes, {G.number_of_edges()} edges")

    # Sweep resolutions
    results = []
    all_labels = {}
    for res in resolutions:
        communities = louvain_communities(G, weight="weight", resolution=res, seed=seed)
        # Filter to >=5 papers
        large_comms = [c for c in communities if len(c) >= 5]
        labels = np.full(n, -1, dtype=int)
        for cid, comm_set in enumerate(sorted(communities, key=lambda c: -len(c))):
            for node in comm_set:
                labels[node] = cid
        all_labels[res] = labels

        modularity = nx.community.modularity(G, communities, weight="weight")
        n_total = len(communities)
        n_large = len(large_comms)
        sizes = sorted([len(c) for c in large_comms], reverse=True)
        results.append({
            "resolution": res,
            "n_communities_total": n_total,
            "n_communities_5plus": n_large,
            "modularity": round(modularity, 4),
            "largest_size": sizes[0] if sizes else 0,
            "smallest_5plus_size": sizes[-1] if sizes else 0,
            "top_5_sizes": ", ".join(map(str, sizes[:5])),
        })
        logger.info(f"[L] resolution={res}: {n_large} large communities (modularity={modularity:.4f})")

    df_results = pd.DataFrame(results)
    df_results.to_csv(out_dir / "louvain_resolution_sweep.csv", index=False)
    logger.info("[L] Resolution sweep:")
    logger.info("\n" + df_results.to_string(index=False))

    # Pairwise ARI between adjacent resolutions (stability test)
    res_list = list(resolutions)
    ari_pairs = []
    for i in range(len(res_list) - 1):
        r1, r2 = res_list[i], res_list[i+1]
        ari = adjusted_rand_score(all_labels[r1], all_labels[r2])
        ari_pairs.append({
            "resolution_1": r1,
            "resolution_2": r2,
            "ari": round(ari, 4),
            "interpretation": "Stable" if ari > 0.7 else ("Partially stable" if ari > 0.4 else "Unstable"),
        })
    df_ari = pd.DataFrame(ari_pairs)
    df_ari.to_csv(out_dir / "louvain_resolution_stability.csv", index=False)
    logger.info("[L] Pairwise ARI between adjacent resolutions:")
    logger.info("\n" + df_ari.to_string(index=False))

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(df_results["resolution"], df_results["n_communities_5plus"], marker="o", color="steelblue", linewidth=2)
    ax1.set_xlabel("Louvain resolution parameter")
    ax1.set_ylabel("Number of communities (>=5 papers)")
    ax1.set_title("Number of communities vs resolution")
    ax1.axvline(1.0, color="red", linestyle="--", alpha=0.6, label="default (1.0)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(df_results["resolution"], df_results["modularity"], marker="s", color="darkorange", linewidth=2)
    ax2.set_xlabel("Louvain resolution parameter")
    ax2.set_ylabel("Modularity")
    ax2.set_title("Modularity vs resolution")
    ax2.axvline(1.0, color="red", linestyle="--", alpha=0.6, label="default (1.0)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "louvain_resolution_curves.png", dpi=200, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# INVESTIGATION 3 — Network Visualization
# ---------------------------------------------------------------------------

def visualize_louvain_communities(paths, threshold=0.65, seed=42):
    """Two visualizations of the Louvain communities:

    (a) UMAP scatter: papers projected to 2D, colored by Louvain community
    (b) Cluster meta-graph: nodes = communities, edges = inter-community
        connection counts, weighted by edge density
    """
    logger.info("=" * 60)
    logger.info("INVESTIGATION 3 — Network Visualization")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_5_investigation" / "network_visualization"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_master, paper_mean = _load_paper_mean(paths)

    # Load Louvain communities from Module 11 output
    louvain_path = paths.outputs_dir / "11_multiclustering" / "strategy_A_louvain" / "louvain_communities.csv"
    if not louvain_path.exists():
        logger.error(f"[V] Louvain output not found at {louvain_path}")
        logger.error("[V] Run Module 11 first: python pipeline/scripts/11_run_multiclustering.py --strategies A")
        return
    louvain_df = pd.read_csv(louvain_path)
    df = df_master.merge(louvain_df[["paper_id", "louvain_community_id"]], on="paper_id", how="left")
    df = df[df["louvain_community_id"].notna()].copy()
    df["louvain_community_id"] = df["louvain_community_id"].astype(int)

    # Filter to communities with >=5 papers
    sizes = df["louvain_community_id"].value_counts()
    large_comms = sizes[sizes >= 5].index.tolist()
    df_large = df[df["louvain_community_id"].isin(large_comms)].copy()
    logger.info(f"[V] Plotting {len(large_comms)} communities ({len(df_large)} papers)")

    # ----- VISUALIZATION A: UMAP scatter -----
    logger.info("[V-A] Computing 2D UMAP projection...")
    try:
        from umap import UMAP
        umap_model = UMAP(n_neighbors=15, n_components=2, min_dist=0.1,
                          metric="cosine", random_state=seed)
        # Use only papers in large communities for visualization clarity
        emb_subset = paper_mean[df_large["row_index"].values]
        emb_2d = umap_model.fit_transform(emb_subset)
        df_large = df_large.reset_index(drop=True)
        df_large["umap_x"] = emb_2d[:, 0]
        df_large["umap_y"] = emb_2d[:, 1]
    except ImportError:
        logger.warning("[V-A] UMAP not available; falling back to PCA")
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=seed)
        emb_subset = paper_mean[df_large["row_index"].values]
        emb_2d = pca.fit_transform(emb_subset)
        df_large = df_large.reset_index(drop=True)
        df_large["umap_x"] = emb_2d[:, 0]
        df_large["umap_y"] = emb_2d[:, 1]

    # Plot
    fig, ax = plt.subplots(figsize=(13, 10))
    cmap = plt.cm.tab10
    community_labels = sorted(df_large["louvain_community_id"].unique())
    for idx, cid in enumerate(community_labels):
        sub = df_large[df_large["louvain_community_id"] == cid]
        color = cmap(idx % 10)
        n = len(sub)
        # Top SDG label for legend
        top_sdg = sub["dominant_sdg"].value_counts().index[0]
        top_theory = sub["dominant_theory"].value_counts().index[0] if sub["dominant_theory"].notna().any() else "—"
        label = f"C{int(cid)} (n={n}; {top_sdg}, {top_theory})"
        ax.scatter(sub["umap_x"], sub["umap_y"], color=color, s=18, alpha=0.55,
                   label=label, edgecolors="white", linewidths=0.3)

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title(f"Louvain Communities — UMAP projection (n={len(df_large)} papers)\n"
                 f"Modularity = 0.4548; {len(community_labels)} communities")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out_dir / "v3a_umap_louvain_communities.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[V-A] Saved UMAP visualization")

    # Save UMAP coordinates for reference
    df_large[["paper_id", "louvain_community_id", "dominant_sdg", "dominant_theory",
              "umap_x", "umap_y"]].to_csv(out_dir / "v3a_umap_coordinates.csv", index=False)

    # ----- VISUALIZATION B: Cluster meta-graph -----
    logger.info("[V-B] Building cluster meta-graph...")
    import networkx as nx
    from networkx.drawing.nx_agraph import graphviz_layout

    # Build similarity graph (full corpus) and count inter-community edges
    n = paper_mean.shape[0]
    sim_matrix = paper_mean @ paper_mean.T
    np.fill_diagonal(sim_matrix, 0.0)

    # Map row_index → community
    row_to_comm = {int(r): int(c) for r, c in zip(df_large["row_index"].values,
                                                    df_large["louvain_community_id"].values)}

    # Count edges between each pair of communities
    edge_counts = {}
    rows, cols = np.where(np.triu(sim_matrix >= threshold, k=1))
    for r, c in zip(rows, cols):
        comm_r = row_to_comm.get(int(r))
        comm_c = row_to_comm.get(int(c))
        if comm_r is None or comm_c is None:
            continue
        if comm_r == comm_c:
            key = ("intra", comm_r)
        else:
            key = tuple(sorted([comm_r, comm_c]))
        edge_counts[key] = edge_counts.get(key, 0) + 1

    # Build meta-graph
    G_meta = nx.Graph()
    for cid in community_labels:
        sub = df_large[df_large["louvain_community_id"] == cid]
        n_papers = len(sub)
        top_sdg = sub["dominant_sdg"].value_counts().index[0]
        top_theory = sub["dominant_theory"].value_counts().index[0] if sub["dominant_theory"].notna().any() else "—"
        G_meta.add_node(int(cid), n_papers=n_papers, top_sdg=top_sdg, top_theory=top_theory)

    inter_cluster_data = []
    for key, count in edge_counts.items():
        if isinstance(key, tuple) and len(key) == 2 and key[0] != "intra":
            G_meta.add_edge(int(key[0]), int(key[1]), weight=count)
            inter_cluster_data.append({
                "community_a": int(key[0]), "community_b": int(key[1]), "n_edges": count
            })

    pd.DataFrame(inter_cluster_data).sort_values("n_edges", ascending=False).to_csv(
        out_dir / "v3b_intercluster_edges.csv", index=False
    )

    # Plot meta-graph
    fig, ax = plt.subplots(figsize=(11, 9))
    pos = nx.spring_layout(G_meta, seed=seed, k=2.5, iterations=100)

    node_sizes = [G_meta.nodes[n]["n_papers"] * 2 for n in G_meta.nodes()]
    node_colors = [cmap(idx % 10) for idx, n in enumerate(sorted(G_meta.nodes()))]

    edges_data = list(G_meta.edges(data=True))
    if edges_data:
        max_w = max(d["weight"] for _, _, d in edges_data)
        edge_widths = [d["weight"] / max_w * 8 for _, _, d in edges_data]
        nx.draw_networkx_edges(G_meta, pos, ax=ax, width=edge_widths,
                               edge_color="gray", alpha=0.4)
    nx.draw_networkx_nodes(G_meta, pos, ax=ax, node_size=node_sizes,
                            node_color=node_colors, edgecolors="black", linewidths=1.5)
    labels = {n: f"C{n}\n{G_meta.nodes[n]['top_sdg']}\n{G_meta.nodes[n]['top_theory']}\n(n={G_meta.nodes[n]['n_papers']})"
              for n in G_meta.nodes()}
    nx.draw_networkx_labels(G_meta, pos, labels=labels, ax=ax, font_size=8.5, font_weight="bold")

    ax.set_title("Louvain Communities — Inter-Community Connectivity Graph\n"
                 "Node size = papers in community; Edge width = inter-community connections")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "v3b_louvain_metagraph.png", dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"[V-B] Saved meta-graph visualization")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module11_5(cfg, paths, investigations=("hierarchical", "louvain_sensitivity", "visualization")):
    """Run selected investigations.

    Note: Strategy E (BERTopic) lives in module 11 itself.
    Run that separately via:
      python pipeline/scripts/11_run_multiclustering.py --strategies E
    """
    logger.info("#" * 60)
    logger.info("# MODULE 11.5 — INVESTIGATION & VISUALIZATION")
    logger.info("#" * 60)

    if "hierarchical" in investigations:
        try:
            investigate_hierarchical_pathology(paths)
        except Exception as e:
            logger.error(f"Hierarchical investigation failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    if "louvain_sensitivity" in investigations:
        try:
            louvain_resolution_sweep(paths)
        except Exception as e:
            logger.error(f"Louvain sensitivity failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    if "visualization" in investigations:
        try:
            visualize_louvain_communities(paths)
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            import traceback
            logger.error(traceback.format_exc())

    logger.info("#" * 60)
    logger.info("# MODULE 11.5 COMPLETE")
    logger.info("#" * 60)
    logger.info("Outputs in: outputs/11_5_investigation/")
    logger.info("")
    logger.info("To complete the full investigation, run BERTopic next:")
    logger.info("  python pipeline/scripts/11_run_multiclustering.py --strategies E")
    logger.info("(expected runtime ~30-60 minutes)")

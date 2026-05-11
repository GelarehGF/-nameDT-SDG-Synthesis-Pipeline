"""
Module 11: Multi-Clustering Discovery Analysis

Four independent clustering strategies, each operating on different data
representations, run as comparison/discovery analysis to test whether the
prior 7-cluster SDG-pair taxonomy reflects the actual structure of the
DT-SDG corpus.

STRATEGY A — Louvain Community Detection (graph-based)
  Input: Paper-paper similarity network (cosine, threshold 0.65)
  Method: Louvain modularity optimization
  Output: K_A emergent communities

STRATEGY B — Multi-Attribute Clustering (categorical-feature-based)
  Input: Feature vector per paper [theory, outcome, technology] -- NO SDG
  Method: K-modes or one-hot + KMeans
  Output: K_B emergent clusters organized by approach, not goal

STRATEGY D — Hierarchical Embedding Clustering (distance-based)
  Input: 384-dim paper-mean embeddings
  Method: Agglomerative hierarchical clustering, cosine distance, ward linkage
  Output: Multi-level cluster structure (cuts at 3, 6, 12, 24)

STRATEGY E — BERTopic Topic Modeling (semantic-theme-based)
  Input: full_clean_text per paper
  Method: BERTopic (UMAP + HDBSCAN + c-TF-IDF)
  Output: K_E emergent topics with keyword representations

CROSS-VALIDATION
  Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI)
  pairwise between {A, B, D, E, prior_7_cluster}.

OUTPUT STRUCTURE
  outputs/11_multiclustering/
    strategy_A_louvain/
      louvain_communities.csv (paper_id, community_id)
      louvain_summary.csv (community_id, n_papers, top_sdgs, top_theories, top_outcomes)
    strategy_B_multiattr/
      multiattr_clusters.csv
      multiattr_summary.csv
    strategy_D_hierarchical/
      hierarchical_3.csv
      hierarchical_6.csv
      hierarchical_12.csv
      hierarchical_24.csv
      hierarchical_dendrogram.png
      hierarchical_summary_per_level.csv
    strategy_E_bertopic/
      bertopic_topics.csv
      bertopic_topic_keywords.csv
      bertopic_summary.csv
    crossvalidation/
      ari_nmi_matrix.csv
      cluster_overlap_matrix.csv
      vs_prior_7clusters.csv
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from loguru import logger

from .utils import load_dataframe


SDG_ORDER = [f"SDG{i}" for i in range(1, 18)]
THEORY_OPTIONS = [
    "TAM", "UTAUT", "TOE", "RBV", "Dynamic_Capabilities",
    "IDT", "Stakeholder_Theory", "STS", "Just_Digital",
]


# ---------------------------------------------------------------------------
# Common: Build the master dataframe with all features
# ---------------------------------------------------------------------------

def _load_master_with_embeddings(paths):
    """Load master dataframe + paper-mean embeddings."""
    df_master = load_dataframe(paths.outputs_dir / "master" / "df_master_global")

    embeddings_path = paths.outputs_dir / "03_embeddings" / "section_embeddings.npz"
    npz = np.load(embeddings_path, allow_pickle=True)

    # Get paper-mean embedding (mean across non-empty sections)
    section_embs = npz["embeddings"]  # shape: (n_papers, 6_sections, 384_dim)
    section_present = npz.get("section_present")  # shape: (n_papers, 6_sections) bool

    paper_mean = []
    for i in range(section_embs.shape[0]):
        if section_present is not None:
            mask = section_present[i]
            if mask.sum() > 0:
                paper_mean.append(section_embs[i][mask].mean(axis=0))
            else:
                paper_mean.append(section_embs[i].mean(axis=0))
        else:
            paper_mean.append(section_embs[i].mean(axis=0))
    paper_mean_emb = np.vstack(paper_mean)

    # Normalize (cosine prep)
    norms = np.linalg.norm(paper_mean_emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    paper_mean_emb_normalized = paper_mean_emb / norms

    paper_ids = npz.get("paper_ids")
    if paper_ids is None:
        paper_ids = df_master["paper_id"].values
    else:
        paper_ids = paper_ids.tolist() if hasattr(paper_ids, 'tolist') else list(paper_ids)

    df_emb_index = pd.DataFrame({"paper_id": paper_ids, "row_index": range(len(paper_ids))})
    df_master = df_master.merge(df_emb_index, on="paper_id", how="left", suffixes=("", "_emb"))

    return df_master, paper_mean_emb_normalized


def _summarize_cluster_labels(df_master, labels, cluster_id_col="cluster_id"):
    """Generate per-cluster descriptive summary."""
    df = df_master.copy()
    df[cluster_id_col] = labels

    rows = []
    for cid, sub in df.groupby(cluster_id_col):
        if len(sub) == 0:
            continue

        # Skip noise cluster from HDBSCAN (label = -1)
        cluster_label = "NOISE" if cid == -1 else f"C{cid}"

        # Top SDGs
        top_sdgs = sub["dominant_sdg"].value_counts().head(3)
        top_sdgs_str = ", ".join([f"{k}({v})" for k, v in top_sdgs.items()])

        # Top theories (exclude NaN)
        theories_clean = sub["dominant_theory"].dropna()
        top_theories = theories_clean.value_counts().head(3) if len(theories_clean) > 0 else pd.Series([])
        top_theories_str = ", ".join([f"{k}({v})" for k, v in top_theories.items()]) if len(top_theories) > 0 else "(none)"

        # Top outcomes
        outcomes_clean = sub["dominant_outcome"].dropna()
        top_outcomes = outcomes_clean.value_counts().head(3) if len(outcomes_clean) > 0 else pd.Series([])
        top_outcomes_str = ", ".join([f"{k}({v})" for k, v in top_outcomes.items()]) if len(top_outcomes) > 0 else "(none)"

        # Top technologies
        techs_clean = sub["dominant_technology"].dropna()
        top_techs = techs_clean.value_counts().head(3) if len(techs_clean) > 0 else pd.Series([])
        top_techs_str = ", ".join([f"{k}({v})" for k, v in top_techs.items()]) if len(top_techs) > 0 else "(none)"

        # SDG concentration (Herfindahl index)
        sdg_dist = sub["dominant_sdg"].value_counts(normalize=True)
        herfindahl = (sdg_dist ** 2).sum()

        rows.append({
            "cluster_id": cluster_label,
            "n_papers": len(sub),
            "pct_of_corpus": round(len(sub) / len(df) * 100, 2),
            "top_sdgs": top_sdgs_str,
            "top_theories": top_theories_str,
            "top_outcomes": top_outcomes_str,
            "top_technologies": top_techs_str,
            "sdg_herfindahl_index": round(herfindahl, 4),
            "sdg_concentration": "high" if herfindahl > 0.5 else ("medium" if herfindahl > 0.2 else "low"),
        })

    return pd.DataFrame(rows).sort_values("n_papers", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# STRATEGY A — Louvain Community Detection
# ---------------------------------------------------------------------------

def strategy_A_louvain(paths, df_master, paper_emb, threshold=0.65, seed=42):
    """Build similarity graph at threshold 0.65, run Louvain, summarize communities."""
    logger.info("=" * 60)
    logger.info("STRATEGY A — Louvain Community Detection")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_multiclustering" / "strategy_A_louvain"
    out_dir.mkdir(parents=True, exist_ok=True)

    import networkx as nx

    # Build similarity matrix using sparse-friendly approach
    n = paper_emb.shape[0]
    logger.info(f"[A] Building similarity graph for {n} papers (threshold={threshold})")

    # Block-wise computation to save memory
    sim_matrix = paper_emb @ paper_emb.T  # cosine since normalized
    np.fill_diagonal(sim_matrix, 0.0)
    edges_mask = sim_matrix >= threshold

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(edges_mask, k=1))
    edges = [(int(r), int(c), float(sim_matrix[r, c])) for r, c in zip(rows, cols)]
    G.add_weighted_edges_from(edges)

    logger.info(f"[A] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    logger.info(f"[A] Density: {nx.density(G):.4f}")

    # Run Louvain
    try:
        from networkx.algorithms.community import louvain_communities
        communities = louvain_communities(G, weight="weight", resolution=1.0, seed=seed)
        logger.info(f"[A] Louvain found {len(communities)} communities")
    except ImportError:
        # Fallback: try python-louvain
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(G, weight="weight", random_state=seed)
            n_comms = max(partition.values()) + 1
            communities = [set() for _ in range(n_comms)]
            for node, comm in partition.items():
                communities[comm].add(node)
            logger.info(f"[A] Louvain (python-louvain) found {n_comms} communities")
        except ImportError:
            logger.error("[A] Neither networkx.louvain_communities nor python-louvain available")
            raise

    # Assign community IDs (sorted by size, largest = 0)
    communities_sorted = sorted(communities, key=lambda c: -len(c))
    labels = np.full(n, -1, dtype=int)
    for cid, comm_set in enumerate(communities_sorted):
        for node in comm_set:
            labels[node] = cid

    # Filter to communities with > 5 papers (drop tiny noise communities)
    sizes = pd.Series(labels).value_counts()
    valid_comms = sizes[sizes >= 5].index.tolist()
    n_valid = len(valid_comms)
    n_noise = (~pd.Series(labels).isin(valid_comms)).sum()
    logger.info(f"[A] Communities with >=5 papers: {n_valid} ({n_noise} papers in tiny communities)")

    # Save assignments
    df_results = df_master[["paper_id", "row_index", "dominant_sdg", "dominant_theory",
                            "dominant_outcome", "dominant_technology", "cluster"]].copy()
    df_results["louvain_community_id"] = labels[df_results["row_index"].values]
    df_results.to_csv(out_dir / "louvain_communities.csv", index=False)

    # Summarize each community
    summary = _summarize_cluster_labels(df_master, labels[df_master["row_index"].values], "cluster_id")
    summary.to_csv(out_dir / "louvain_summary.csv", index=False)
    logger.info(f"[A] Top 10 communities by size:")
    logger.info("\n" + summary.head(10).to_string(index=False))

    # Modularity score
    modularity = nx.community.modularity(G, communities, weight="weight")
    logger.info(f"[A] Modularity: {modularity:.4f}")
    pd.DataFrame([{
        "n_communities_total": len(communities),
        "n_communities_5plus": n_valid,
        "n_papers_in_noise": int(n_noise),
        "modularity": round(modularity, 4),
        "graph_density": round(nx.density(G), 4),
        "graph_edges": G.number_of_edges(),
    }]).to_csv(out_dir / "louvain_metrics.csv", index=False)

    return labels


# ---------------------------------------------------------------------------
# STRATEGY B — Multi-Attribute Clustering (NOT SDG-based)
# ---------------------------------------------------------------------------

def strategy_B_multiattr(paths, df_master, n_clusters_range=(4, 12), seed=42):
    """Cluster papers by approach, not goal: theory × outcome × technology."""
    logger.info("=" * 60)
    logger.info("STRATEGY B — Multi-Attribute Clustering (Theory × Outcome × Technology)")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_multiclustering" / "strategy_B_multiattr"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build feature matrix: one-hot encode theory, outcome, technology (NOT SDG)
    df = df_master.copy()
    feat_cols = ["dominant_theory", "dominant_outcome", "dominant_technology"]

    df[feat_cols] = df[feat_cols].fillna("UNKNOWN")
    feature_df = pd.get_dummies(df[feat_cols], prefix=feat_cols)
    X = feature_df.values.astype(np.float32)
    logger.info(f"[B] Feature matrix shape: {X.shape}")

    # Try multiple k via silhouette
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    silhouette_results = []
    best_k = None
    best_score = -1.0
    best_labels = None

    for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X)
        try:
            sil = silhouette_score(X, labels, sample_size=2000, random_state=seed)
        except Exception:
            sil = -1.0
        silhouette_results.append({"k": k, "silhouette": round(sil, 4)})
        logger.info(f"[B] k={k}: silhouette={sil:.4f}")
        if sil > best_score:
            best_score = sil
            best_k = k
            best_labels = labels

    pd.DataFrame(silhouette_results).to_csv(out_dir / "multiattr_silhouette.csv", index=False)
    logger.info(f"[B] Best k = {best_k} (silhouette = {best_score:.4f})")

    # Save assignments at best k
    df_results = df_master[["paper_id", "row_index", "dominant_sdg", "dominant_theory",
                            "dominant_outcome", "dominant_technology", "cluster"]].copy()
    df_results["multiattr_cluster_id"] = best_labels
    df_results.to_csv(out_dir / "multiattr_clusters.csv", index=False)

    summary = _summarize_cluster_labels(df_master, best_labels, "cluster_id")
    summary.to_csv(out_dir / "multiattr_summary.csv", index=False)
    logger.info(f"[B] Cluster summaries (k={best_k}):")
    logger.info("\n" + summary.to_string(index=False))

    pd.DataFrame([{
        "best_k": best_k,
        "best_silhouette": round(best_score, 4),
        "feature_dimensions": X.shape[1],
        "k_range_tested": f"{n_clusters_range[0]}-{n_clusters_range[1]}",
    }]).to_csv(out_dir / "multiattr_metrics.csv", index=False)

    return best_labels


# ---------------------------------------------------------------------------
# STRATEGY D — Hierarchical Embedding Clustering
# ---------------------------------------------------------------------------

def strategy_D_hierarchical(paths, df_master, paper_emb, levels=(3, 6, 12, 24), seed=42):
    """Agglomerative hierarchical clustering at multiple resolutions."""
    logger.info("=" * 60)
    logger.info("STRATEGY D — Hierarchical Embedding Clustering")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_multiclustering" / "strategy_D_hierarchical"
    out_dir.mkdir(parents=True, exist_ok=True)

    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist

    logger.info(f"[D] Computing pairwise cosine distances for {paper_emb.shape[0]} papers...")
    # Cosine distance (since embeddings are normalized, 1 - dot product)
    distances = pdist(paper_emb, metric="cosine")
    logger.info("[D] Computing Ward linkage...")
    Z = linkage(distances, method="average")

    level_summaries = []
    all_labels_dict = {}

    for k in levels:
        logger.info(f"[D] Cutting at k={k}")
        labels = fcluster(Z, t=k, criterion="maxclust")
        all_labels_dict[k] = labels

        df_results = df_master[["paper_id", "row_index", "dominant_sdg", "dominant_theory",
                                "dominant_outcome", "dominant_technology", "cluster"]].copy()
        df_results[f"hierarchical_k{k}_cluster_id"] = labels
        df_results.to_csv(out_dir / f"hierarchical_k{k}.csv", index=False)

        summary = _summarize_cluster_labels(df_master, labels, "cluster_id")
        summary.to_csv(out_dir / f"hierarchical_k{k}_summary.csv", index=False)

        level_summaries.append({
            "k": k,
            "n_clusters_actual": len(np.unique(labels)),
            "largest_cluster_pct": round(pd.Series(labels).value_counts().iloc[0] / len(labels) * 100, 2),
            "smallest_cluster_size": int(pd.Series(labels).value_counts().iloc[-1]),
        })
        logger.info(f"[D] k={k}: top cluster = {summary.iloc[0]['n_papers']} papers")

    pd.DataFrame(level_summaries).to_csv(out_dir / "hierarchical_levels_overview.csv", index=False)

    # Dendrogram visualization (top 50 leaves to keep readable)
    try:
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram
        fig, ax = plt.subplots(figsize=(14, 6))
        dendrogram(Z, p=30, truncate_mode="lastp", ax=ax)
        ax.set_title("Hierarchical Clustering Dendrogram (truncated at last 30 nodes)")
        ax.set_xlabel("Cluster index or (paper count)")
        ax.set_ylabel("Cosine distance")
        plt.tight_layout()
        plt.savefig(out_dir / "hierarchical_dendrogram.png", dpi=200, bbox_inches="tight")
        plt.close()
        logger.info("[D] Dendrogram saved")
    except Exception as e:
        logger.warning(f"[D] Dendrogram plot failed: {e}")

    # Return labels at k=12 as the "main" hierarchical assignment for cross-validation
    return all_labels_dict[12]


# ---------------------------------------------------------------------------
# STRATEGY E — BERTopic Topic Modeling
# ---------------------------------------------------------------------------

def strategy_E_bertopic(paths, df_master, paper_emb, seed=42, sample_size=None):
    """Run BERTopic on full text with pre-computed embeddings.

    Uses paper_emb directly to skip the embedding step (saves ~30 min).
    BERTopic still does UMAP + HDBSCAN + c-TF-IDF.
    """
    logger.info("=" * 60)
    logger.info("STRATEGY E — BERTopic Topic Modeling")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_multiclustering" / "strategy_E_bertopic"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        from bertopic import BERTopic
        from umap import UMAP
        from hdbscan import HDBSCAN
        from sklearn.feature_extraction.text import CountVectorizer
    except ImportError as e:
        logger.error(f"[E] Missing package: {e}")
        logger.error("[E] Install: pip install bertopic umap-learn hdbscan")
        return None

    # Load text
    df_documents = load_dataframe(paths.outputs_dir / "02_extracted_text" / "df_documents")
    df_text = df_master.merge(
        df_documents[["paper_id", "full_clean_text"]],
        on="paper_id", how="left"
    )
    df_text["text_for_modeling"] = df_text["full_clean_text"].fillna("").astype(str)
    df_text = df_text[df_text["text_for_modeling"].str.len() > 100].copy()
    logger.info(f"[E] Documents with sufficient text: {len(df_text)}")

    if sample_size and len(df_text) > sample_size:
        df_text = df_text.sample(sample_size, random_state=seed).reset_index(drop=True)
        logger.info(f"[E] Subsampled to {sample_size} for compute time")

    docs = df_text["text_for_modeling"].tolist()

    # Use pre-computed embeddings (subset by row_index to align with df_text)
    embeddings_subset = paper_emb[df_text["row_index"].values]
    logger.info(f"[E] Using pre-computed embeddings: {embeddings_subset.shape}")

    # Configure BERTopic components for stability and reproducibility
    umap_model = UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0,
        metric="cosine", random_state=seed,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=15, metric="euclidean",
        cluster_selection_method="eom", prediction_data=True,
    )
    vectorizer = CountVectorizer(
        stop_words="english", min_df=10, max_df=0.7, ngram_range=(1, 2),
    )

    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        nr_topics="auto",
        verbose=False,
    )

    logger.info("[E] Fitting BERTopic (this may take 10-30 minutes)...")
    topics, probs = topic_model.fit_transform(docs, embeddings_subset)
    df_text["bertopic_topic_id"] = topics
    logger.info(f"[E] Found {len(set(topics)) - (1 if -1 in topics else 0)} topics + noise")

    # Save assignments
    df_text[["paper_id", "row_index", "dominant_sdg", "dominant_theory",
             "dominant_outcome", "dominant_technology", "cluster", "bertopic_topic_id"]].to_csv(
        out_dir / "bertopic_topics.csv", index=False
    )

    # Save topic info
    topic_info = topic_model.get_topic_info()
    topic_info.to_csv(out_dir / "bertopic_topic_keywords.csv", index=False)

    # Cluster summary
    summary = _summarize_cluster_labels(df_text, np.array(topics), "cluster_id")
    summary.to_csv(out_dir / "bertopic_summary.csv", index=False)

    pd.DataFrame([{
        "n_topics_total": len(set(topics)),
        "n_topics_excluding_noise": len(set(topics)) - (1 if -1 in topics else 0),
        "n_papers_in_noise": (np.array(topics) == -1).sum(),
        "n_documents_modeled": len(docs),
    }]).to_csv(out_dir / "bertopic_metrics.csv", index=False)

    logger.info(f"[E] Top 15 topics:")
    logger.info("\n" + topic_info.head(15).to_string(index=False))

    return np.array(topics)


# ---------------------------------------------------------------------------
# CROSS-VALIDATION ANALYSIS
# ---------------------------------------------------------------------------

def cross_validate_clusterings(paths, df_master, labels_dict):
    """Compute pairwise ARI and NMI for all clustering strategies.

    Includes the prior 7-cluster taxonomy as a reference benchmark.
    """
    logger.info("=" * 60)
    logger.info("CROSS-VALIDATION — Adjusted Rand Index & Normalized Mutual Information")
    logger.info("=" * 60)

    out_dir = paths.outputs_dir / "11_multiclustering" / "crossvalidation"
    out_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    # Add the prior 7-cluster taxonomy
    df = df_master.copy()
    cluster_to_id = {c: i for i, c in enumerate(sorted(df["cluster"].dropna().unique()))}
    df["cluster"] = df["cluster"].fillna("UNKNOWN")
    cluster_to_id["UNKNOWN"] = len(cluster_to_id)
    prior_labels = df["cluster"].map(cluster_to_id).values
    labels_dict["PRIOR_7CLUSTER"] = prior_labels

    # Pairwise ARI/NMI
    method_names = list(labels_dict.keys())
    ari_matrix = pd.DataFrame(index=method_names, columns=method_names, dtype=float)
    nmi_matrix = pd.DataFrame(index=method_names, columns=method_names, dtype=float)

    for m1 in method_names:
        for m2 in method_names:
            l1 = labels_dict[m1]
            l2 = labels_dict[m2]
            if l1 is None or l2 is None:
                ari_matrix.loc[m1, m2] = np.nan
                nmi_matrix.loc[m1, m2] = np.nan
                continue
            # Align lengths
            n_min = min(len(l1), len(l2))
            l1 = np.array(l1)[:n_min]
            l2 = np.array(l2)[:n_min]
            ari = adjusted_rand_score(l1, l2)
            nmi = normalized_mutual_info_score(l1, l2)
            ari_matrix.loc[m1, m2] = round(ari, 4)
            nmi_matrix.loc[m1, m2] = round(nmi, 4)

    ari_matrix.to_csv(out_dir / "ari_matrix.csv")
    nmi_matrix.to_csv(out_dir / "nmi_matrix.csv")

    logger.info("[CV] Adjusted Rand Index matrix:")
    logger.info("\n" + ari_matrix.to_string())
    logger.info("[CV] Normalized Mutual Information matrix:")
    logger.info("\n" + nmi_matrix.to_string())

    # Long-form summary
    long_rows = []
    for i, m1 in enumerate(method_names):
        for m2 in method_names[i+1:]:
            ari_val = ari_matrix.loc[m1, m2]
            nmi_val = nmi_matrix.loc[m1, m2]
            if pd.notna(ari_val):
                long_rows.append({
                    "method_1": m1,
                    "method_2": m2,
                    "ARI": ari_val,
                    "NMI": nmi_val,
                    "interpretation": _interpret_clustering_agreement(ari_val),
                })

    df_long = pd.DataFrame(long_rows).sort_values("ARI", ascending=False)
    df_long.to_csv(out_dir / "pairwise_agreement_long.csv", index=False)
    logger.info("[CV] Pairwise agreement (sorted):")
    logger.info("\n" + df_long.to_string(index=False))


def _interpret_clustering_agreement(ari):
    """Interpretation of ARI values."""
    if ari >= 0.75:
        return "Very high agreement — clusterings essentially identical"
    elif ari >= 0.50:
        return "High agreement — clusterings substantially similar"
    elif ari >= 0.25:
        return "Moderate agreement — clusterings share major structure but differ in details"
    elif ari >= 0.10:
        return "Weak agreement — clusterings differ substantially"
    else:
        return "Negligible agreement — essentially independent clusterings"


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_module11(cfg, paths, strategies=("A", "B", "D", "E"), bertopic_sample=None):
    """Run all selected clustering strategies + cross-validation."""
    logger.info("#" * 60)
    logger.info("# MODULE 11 — MULTI-CLUSTERING DISCOVERY ANALYSIS")
    logger.info("#" * 60)

    df_master, paper_emb = _load_master_with_embeddings(paths)
    logger.info(f"Master: {len(df_master)} papers; Embeddings: {paper_emb.shape}")

    labels_dict = {}

    if "A" in strategies:
        try:
            labels_dict["LOUVAIN_A"] = strategy_A_louvain(paths, df_master, paper_emb)
        except Exception as e:
            logger.error(f"Strategy A failed: {e}")
            labels_dict["LOUVAIN_A"] = None

    if "B" in strategies:
        try:
            labels_dict["MULTIATTR_B"] = strategy_B_multiattr(paths, df_master)
        except Exception as e:
            logger.error(f"Strategy B failed: {e}")
            labels_dict["MULTIATTR_B"] = None

    if "D" in strategies:
        try:
            labels_dict["HIERARCHICAL_D_k12"] = strategy_D_hierarchical(paths, df_master, paper_emb)
        except Exception as e:
            logger.error(f"Strategy D failed: {e}")
            labels_dict["HIERARCHICAL_D_k12"] = None

    if "E" in strategies:
        try:
            labels_dict["BERTOPIC_E"] = strategy_E_bertopic(paths, df_master, paper_emb, sample_size=bertopic_sample)
        except Exception as e:
            logger.error(f"Strategy E failed: {e}")
            labels_dict["BERTOPIC_E"] = None

    # Cross-validation if at least 2 strategies succeeded
    valid_strategies = {k: v for k, v in labels_dict.items() if v is not None}
    if len(valid_strategies) >= 2:
        cross_validate_clusterings(paths, df_master, valid_strategies)
    else:
        logger.warning("Fewer than 2 successful strategies; skipping cross-validation")

    logger.info("#" * 60)
    logger.info("# MODULE 11 COMPLETE")
    logger.info("#" * 60)
    logger.info(f"Successful strategies: {list(valid_strategies.keys())}")
    logger.info(f"Outputs in: outputs/11_multiclustering/")

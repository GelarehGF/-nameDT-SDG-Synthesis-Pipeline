# Methodology Overview

This document provides a high-level methodology summary for the DT-SDG analysis pipeline. For module-specific implementation details, see [`MODULE_MAP.md`](MODULE_MAP.md). For reproducibility details, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Research Design

The pipeline implements a **multi-stage computational synthesis** of the DT-SDG literature using:

1. **Embedding-based semantic representation** of paper content
2. **Multi-method community detection** (Louvain, hierarchical, UMAP)
3. **Stratified impact analysis** across SDG, technology, theory, and outcome dimensions
4. **Pre-registered hypothesis testing** for stakeholder mediation
5. **Statistical inference** including chi-squared, residual analysis, and logistic regression
6. **Stakeholder-mediated network analysis** with eigenvector centrality and co-occurrence
7. **Government-specific deep-dive** with theory × SDG tripartite analysis

## Data Pipeline

```
Raw papers (2,836)
    │
    ▼
Section extraction
    │
    ▼
Claim extraction (62,241 claims)
    │
    ├──► Theory classification (9 categories)
    ├──► SDG classification (17 SDGs)
    ├──► Technology classification (9 technologies)
    ├──► Outcome classification (12 outcomes)
    ├──► Direction classification (positive / null / negative)
    └──► Stakeholder extraction (15 categories at τ=0.45)
    │
    ▼
Analytical modules (4-9)
```

## Key Methodological Choices

### Embedding model
- **Choice**: `sentence-transformers/all-MiniLM-L6-v2`
- **Justification**: Strong performance on STS benchmarks at low parameter count; 384-dim suitable for graph construction
- **Trade-off**: Smaller than newer models but ~3× faster and adequate for our similarity computation

### Similarity thresholds
- **Paper-paper τ**: 0.65 (paper-level cosine similarity for clustering)
- **Stakeholder τ**: 0.45 (claim-level for stakeholder extraction; see [Amendment 1](pre-registration/PRE_REGISTRATION_AMENDMENT_1.md))
- **Sensitivity check**: F7 threshold sensitivity curve validates that nearby thresholds produce structurally similar networks

### Community detection
- **Primary**: Louvain modularity optimization at resolution 1.0
- **Validation**: UMAP 2D projection + hierarchical (Ward linkage)
- **Result**: 8-community partition (refuted the prior 7-cluster hypothesis; see Module 04.5)

### Statistical inference

For categorical relationships:
- **Chi-squared independence tests** with standardized residuals
- **Pairwise z-tests** for proportions
- **Logistic regression** with stakeholder identity as primary predictor and SDG/technology/outcome as controls

For network analysis:
- **Eigenvector centrality** for stakeholder importance
- **Co-occurrence matrices** for stakeholder pairing
- **Two-proportion z-tests** for government effects per (theory × SDG) cell

### Pre-registration

The stakeholder analysis (Modules 07, 08) was pre-registered before extraction. Four hypotheses (H1–H4) were locked:

- **H1 (Distribution)**: Marginalized stakeholders ≥ 30% of mentions → result: FAIL TO REJECT (19.08%)
- **H2 (Direction)**: Marginalized > firms in %positive → result: MIXED (heterogeneous)
- **H3 (Centrality)**: Marginalized centrality ≥ firms centrality → result: FAIL TO REJECT (2× gap)
- **H4 (Mediation)**: Stakeholder identity mediates impact → result: SUPPORTED (LR χ²=314, p<.001)

The pre-registration document and amendment are in [`pre-registration/`](pre-registration/).

## Validation Strategy

The pipeline includes three orthogonal validation approaches:

### V1: Internal cross-validation
Multiple clustering algorithms (Louvain, hierarchical, UMAP+HDBSCAN) applied to the same embedding space. Agreement measured via adjusted Rand index.

### V2: External triangulation
Compare internal SDG attention ranking against an independent external benchmark (peer-reviewed literature trend reports). Result: **Spearman ρ = 0.593, p = 0.012, n = 17 SDGs**.

This indicates strong external concordance — the corpus's relative SDG emphases align with independent measurement of academic attention.

### V3: Variant agreement
Test the same hypothesis (H4 mediation) using multiple stakeholder extraction thresholds (τ = 0.40, 0.45, 0.50). Result: All three thresholds produce the same qualitative finding (mediation supported).

## Limitations

### Observational data
The corpus consists of published research claims, not causal estimates. We cannot claim "government causes positive DT-SDG outcomes" — only that "claims involving government have higher positive rates after controlling for SDG, technology, and outcome."

### Selection bias
The corpus may overrepresent successful DT-SDG initiatives if publication bias favors positive results. The 41% positive / 57% null / 2% negative distribution is consistent with mild positive-publication bias, but we have no causal way to estimate this from the data alone.

### Embedding model
All semantic similarity computations depend on the chosen embedding model. We tested robustness against three alternative models in pilot studies (results consistent at τ=0.65 paper-level), but a different model could produce different stakeholder counts.

### Pre-registered claims
Only H1-H4 are pre-registered. Government-specific analyses (Modules 09) were exploratory; their findings should be interpreted as hypothesis-generating rather than confirmatory.

### Geographic and temporal scope
The current pipeline does not extract country, region, or industry tags. Findings should not be over-generalized to specific geographic or industry contexts.

## Reproducibility

All random seeds locked at 42. All thresholds locked in `pipeline/config/config.yaml`. The pipeline produces identical outputs given identical inputs.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full reproducibility protocol.

## Citation Conventions

Findings are tagged with stable IDs (A1, B7, D6, J3, etc.) defined in [`findings/FINDINGS_CATALOG.md`](findings/FINDINGS_CATALOG.md). When citing in derivative work:

> "The marginalized-stakeholder paradox [C3, J1] indicates that..."

This convention makes claims traceable to their evidence anchor (module, figure, statistical test).

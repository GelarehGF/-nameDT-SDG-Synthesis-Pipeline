# Module Map

This document describes each analytical module in the DT-SDG pipeline, including purpose, inputs, outputs, and dependencies.

## Module Dependency Graph

```
Module 01 (Baseline)
       │
       ▼
Module 02 (Bipartite + Impact)
       │
       ▼
Module 03 (Validation) ──► External benchmark
       │
       ▼
Module 04 (Clustering) ──► 8-community Louvain partition
       │
       ▼
Module 05 (Impact Analysis) ──► 7 impact analyses + stakeholder proxy
       │
       ▼
Module 06 (Statistical Tests) ──► χ², residuals, logistic
       │
       ▼
Module 07 (Stakeholder Extraction) ──► 15-category extraction (τ=0.45)
       │
       ▼
Module 08 (Stakeholder Networks) ──► H1–H4 pre-registered tests
       │
       ▼
Module 09 (Government Analysis) ──► Theory × SDG tripartite
```

## Module 01: Baseline Pipeline

**Purpose**: Provide foundational utilities, configuration, and path management.

**Source files**:
- `pipeline/src/utils.py` — Paths, configuration loading, logger setup, seed management
- `pipeline/src/embedding.py` — Sentence-transformer wrapper with caching
- `pipeline/config/config.yaml` — All thresholds, model names, output paths

**Key functions**:
- `Paths.from_config(cfg)` — Resolve all output directories from config
- `load_config(path='pipeline/config/config.yaml')` — Load YAML config
- `setup_logger(paths, cfg, module_name)` — Initialize loguru logger
- `set_seeds(seed=42)` — Set random seeds for reproducibility

**Locked parameters** (do not change without re-pre-registration):
- `random_seed: 42`
- `embedding_model: sentence-transformers/all-MiniLM-L6-v2`
- `tau_paper: 0.65`
- `tau_stakeholder: 0.45`

## Module 02: Bipartite + Impact

**Purpose**: Build initial bipartite graphs (theory × SDG, technology × outcome) and compute direction-of-impact distributions.

**Source files**:
- `pipeline/src/bipartite.py` — Bipartite graph construction
- `pipeline/src/impact.py` — Direction classification (positive / null / negative)

**Outputs**:
- `outputs/09_bipartite/theory_sdg_bipartite.csv`
- `outputs/09_bipartite/technology_outcome_bipartite.csv`
- `outputs/09_impact/impact_direction_distribution.csv`

**Key findings** (see findings catalog A1-A2, B1-B3):
- SDG9 dominates 46% of all claims
- Inclusion outcomes are 33.45% positive (lowest); efficiency 49.95% (highest)

## Module 03: Validation & Triangulation

**Purpose**: Validate the internal corpus topology against an external benchmark via Spearman correlation on SDG attention ranks.

**Source files**:
- `pipeline/src/validation.py` — V1 (internal cross-validation), V2 (external triangulation), V3 (variant agreement)

**Outputs**:
- `outputs/10_validation/v2_external_triangulation.csv`
- Spearman ρ = 0.593, p = 0.012, n = 17 SDGs

## Module 04: Clustering

**Purpose**: Discover community structure in the paper-paper similarity network using Louvain modularity optimization, with hierarchical and UMAP-based validation.

**Source files**:
- `pipeline/src/multiclustering.py` — Louvain + hierarchical + UMAP clustering
- `pipeline/src/multiclustering_investigation.py` — Diagnostic for prior 7-cluster hypothesis

**Outputs**:
- `outputs/11_multiclustering/louvain_communities.csv` (8 communities)
- `outputs/11_multiclustering/cluster_assortativity.csv`
- `outputs/11_5_investigation/hierarchical_diagnostic.csv`

**Key finding** (see catalog H1): The 8-Louvain partition outperforms the prior 7-cluster hierarchical solution; the SDG_9_11 cluster is densest (n=1,018, core=153).

## Module 05: Impact Analysis

**Purpose**: Stratified impact analyses across SDG, technology, theory, and outcome dimensions, plus an initial stakeholder proxy.

**Source files**:
- `pipeline/src/impact_analyses.py` — 7 stratified impact analyses
- `pipeline/src/stakeholder_proxy.py` — Initial 5-category stakeholder proxy (later superseded by Module 07)

**Outputs**:
- `outputs/12_impact/a1_impact_per_sdg_bars.csv`
- `outputs/12_impact/a2_impact_per_technology_bars.csv`
- `outputs/12_impact/a3_impact_per_theory_bars.csv`
- `outputs/12_impact/a4_attention_vs_positive_share.csv`
- `outputs/12_impact/a5_decoupling_bars.csv`
- `outputs/12_impact/a6_impact_per_outcome_bars.csv`
- `outputs/12_5_stakeholder_proxy/stakeholder_theory_subset.csv`

**Key findings** (see catalog A5, A6, B1-B3): The attention-positivity decoupling and the efficiency-equity gap.

## Module 06: Statistical Tests

**Purpose**: Inferential statistics for the stratified analyses, including chi-squared tests, standardized residuals, pairwise comparisons, and logistic regression.

**Source files**:
- `pipeline/src/statistical_tests.py` — χ², residuals, logistic regression

**Outputs**:
- `outputs/13_statistical_tests/sdg_chi2.csv`
- `outputs/13_statistical_tests/sdg_residuals.csv`
- `outputs/13_statistical_tests/outcome_residuals.csv`
- `outputs/13_statistical_tests/technology_residuals.csv`
- `outputs/13_statistical_tests/theory_residuals.csv`
- `outputs/13_statistical_tests/logistic_coefficients.csv`

**Key findings** (catalog F2, F3): UTAUT has the worst positive-direction residual (-10.8); TAM -7.1; AI -5.3.

## Module 07: Stakeholder Extraction

**Purpose**: Extract 15 stakeholder categories (5 primary, 5 secondary, 5 marginalized) from claim text using sentence-embedding similarity at τ = 0.45.

**Source files**:
- `pipeline/src/stakeholder_extraction.py` — Extraction pipeline with ontology lookup
- `pipeline/config/stakeholder_ontology.yaml` — 15-category lexicon

**Outputs**:
- `outputs/14_stakeholder_extraction/claims_with_stakeholders.csv` (62,241 × 46)

**Pre-registration**: This module's threshold and ontology are locked in [`docs/pre-registration/PRE_REGISTRATION_AMENDMENT_1.md`](pre-registration/PRE_REGISTRATION_AMENDMENT_1.md).

## Module 08: Stakeholder Networks

**Purpose**: Build five networks (N1-N5) over the stakeholder × claim × SDG/outcome/technology structure, and test pre-registered hypotheses H1-H4.

**Source files**:
- `pipeline/src/stakeholder_networks.py` — 5 network builders + 4 hypothesis tests

**Outputs**:
- `outputs/15_stakeholder_networks/n1_stakeholder_sdg/`
- `outputs/15_stakeholder_networks/n2_stakeholder_outcome/`
- `outputs/15_stakeholder_networks/n3_direction/`
- `outputs/15_stakeholder_networks/n4_cooccurrence/`
- `outputs/15_stakeholder_networks/n5_centrality/`
- `outputs/15_stakeholder_networks/hypothesis_tests/H1_to_H4_results.csv`

**Pre-registered hypotheses** (see [`docs/pre-registration/PRE_REGISTRATION.md`](pre-registration/PRE_REGISTRATION.md)):

- **H1 (Distribution)**: Marginalized stakeholders ≥ 30% of mentions → FAIL TO REJECT (19.08%)
- **H2 (Direction)**: Marginalized stakeholders > firms in %positive → MIXED (rural ✓, women ✗)
- **H3 (Centrality)**: Marginalized stakeholders have ≥ firms centrality → FAIL TO REJECT (2× gap)
- **H4 (Mediation)**: Stakeholder identity mediates impact → SUPPORTED (LR χ²=314, p<.001)

**Supplementary**: `15_supp_sdg9_removed.py` produces a normalized heatmap excluding SDG9 to reveal stakeholder issue specialization.

## Module 09: Government Analysis

**Purpose**: Government-specific deep-dive analyses (Module 16) and government × theory × SDG tripartite networks (Module 17).

**Source files**:
- `pipeline/src/government_deepdive.py` — 6 government analyses (G1-G6)
- `pipeline/src/government_networks.py` — Government ego + tripartite networks

**Outputs (Module 16)**:
- `outputs/16_government_deepdive/g1_government_x_technology.csv`
- `outputs/16_government_deepdive/g2_government_x_outcome.csv`
- `outputs/16_government_deepdive/g3_government_x_sdg.csv`
- `outputs/16_government_deepdive/g4_logistic_with_interactions.csv`
- `outputs/16_government_deepdive/g5_gov_pair_combinations.csv`
- `outputs/16_government_deepdive/g6_gov_only_vs_combined.csv`

**Outputs (Module 17)**:
- `outputs/17_government_networks/n17_1_government_ego/ego_theory_edges.csv`
- `outputs/17_government_networks/n17_1_government_ego/ego_sdg_edges.csv`
- `outputs/17_government_networks/n17_2_tripartite/gov_theory_sdg_cells.csv`
- `outputs/17_government_networks/n17_2_tripartite/tripartite_summary.csv`

**Key findings** (catalog D1-D9, J2, J3):
- Government OR = 1.27 for positive impact (controlling for SDG/tech/outcome)
- Government boosts every marginalized SDG (SDG10 +22.8pp, SDG4 +16.4pp, etc.)
- Government rescues acceptance theories (IDT +18.5pp, TAM +16.4pp, UTAUT +8.4pp)
- 18 significant gov-positive (theory × SDG) cells, **zero** gov-negative — asymmetric effect

## Output Directory Conventions

All modules write to `outputs/<module_id>_<short_name>/` with this structure:

```
outputs/
└── <module_id>_<short_name>/
    ├── *.csv              # Tabular results
    ├── figures/           # PNG figures at 300 DPI
    │   └── *.png
    └── logs/              # Module run logs (if applicable)
```

Conventions:

- CSV files use `,` separator, UTF-8 encoding, with header row
- Figures are 300 DPI PNG with descriptive captions
- All output paths are configured in `pipeline/config/config.yaml`

## Adding a New Module

If you extend the pipeline:

1. Create source under `modules/<NN>_<name>/src/<module_name>.py`
2. Create runner under `modules/<NN>_<name>/scripts/<NN>_run_<name>.py`
3. Update `docs/MODULE_MAP.md` (this file) with the new module's description
4. Update `docs/INSTALLATION.md` with the assembly step for the new module
5. Update `CHANGELOG.md` with the version bump
6. Document new outputs in the appropriate `outputs/README.md`

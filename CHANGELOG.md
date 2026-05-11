# Changelog

All notable changes to the DT-SDG Research Pipeline are documented here.

This changelog follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) conventions and the project uses [Semantic Versioning](https://semver.org/) where applicable.

## [1.0.0] — 2026-05-10 — Complete pipeline

Initial public release. All analytical modules complete.

### Modules included

- **Module 01** (Baseline Pipeline) — Configuration, utilities, paths, embedding wrapper
- **Module 02** (Bipartite + Impact) — Initial bipartite graphs and direction-of-impact analysis
- **Module 03** (Validation + Triangulation) — V1/V2/V3 validation including external triangulation (ρ=0.593, p=0.012)
- **Module 04** (Multi-clustering) — Louvain + UMAP + hierarchical clustering with 8-community solution
- **Module 04.5** (Investigation) — Diagnostic that refuted the prior 7-cluster solution
- **Module 05** (Impact Analyses) — Seven stratified impact analyses (SDG, tech, theory, outcome)
- **Module 05.5** (Stakeholder Proxy) — Initial 5-category stakeholder proxy (superseded by Module 07)
- **Module 06** (Statistical Tests) — Chi-squared, standardized residuals, pairwise comparisons, logistic regression
- **Module 07** (Stakeholder Extraction v3) — 15-category extraction at τ=0.45 (pre-registered, see Amendment 1)
- **Module 08** (Stakeholder Networks v5) — Five networks (N1-N5) and pre-registered H1-H4 hypothesis tests
- **Module 08-supp** (SDG9-Removed Heatmap) — Supplementary normalized stakeholder × SDG heatmap
- **Module 09** (Government Deep-Dive) — Six government-specific analyses (G1-G6)
- **Module 09-net** (Government Networks) — Government ego network + theory × SDG tripartite

### Methodological additions

- **Pre-registration**: Hypotheses H1-H4 for stakeholder analysis locked before final extraction
- **Pre-registration Amendment 1**: Threshold τ=0.45 for stakeholder extraction (corresponding to per-category embedding similarity validation)
- **External triangulation (V2)**: Spearman correlation against independent SDG-attention benchmark
- **15-category stakeholder ontology**: 5 primary, 5 secondary, 5 marginalized

### Key findings catalog (64 findings across 10 categories)

See [`docs/findings/FINDINGS_CATALOG.md`](docs/findings/FINDINGS_CATALOG.md) for the complete catalog with stable cross-reference IDs.

Categories:

- **A. Structural Imbalances** (7 findings)
- **B. Equity Deficits** (7 findings)
- **C. Stakeholder Marginalization Paradox** (6 findings)
- **D. Government as Catalytic Actor** (9 findings)
- **E. Technology Heterogeneity** (5 findings)
- **F. Theoretical Heterogeneity** (6 findings)
- **G. Structural Network Gaps** (6 findings)
- **H. Methodological Findings** (5 findings)
- **I. Policy-Relevant Findings** (7 findings)
- **J. Novel Contributions** (6 findings)

Total: 64 findings, 49 robust, 15 novel/suggestive.

## [Pre-1.0 Development History]

### 2026-05-08 — Initial baseline pipeline
- Established `pipeline/` directory structure
- Implemented embedding pipeline with `sentence-transformers/all-MiniLM-L6-v2`
- Locked random seed 42 and paper-paper threshold τ=0.65

### 2026-05-08 — Module 02 (Bipartite + Impact)
- Built theory × SDG and technology × outcome bipartite graphs
- Implemented direction-of-impact classification (positive / null / negative)
- Documented attention-positivity decoupling

### 2026-05-10 — Module 03 (Validation)
- V1: Internal cross-validation across clustering variants
- V2: External triangulation against independent benchmark (ρ=0.593, p=0.012)
- V3: Multi-variant clustering agreement (~70%)

### 2026-05-10 — Module 04 (Multi-clustering)
- Louvain community detection: 8 communities at resolution 1.0
- UMAP 2D projection with community coloring
- Hierarchical clustering with Ward linkage
- Module 04.5 diagnostic refuted prior 7-cluster hypothesis

### 2026-05-10 — Module 05 (Impact Analyses)
- Seven stratified impact analyses (a1-a6 plus stakeholder proxy)
- Identified the efficiency-equity gap and attention-positivity decoupling
- Module 05.5: Initial 5-category stakeholder proxy on Stakeholder Theory subset

### 2026-05-10 — Module 06 (Statistical Tests)
- Chi-squared independence tests across SDG, technology, theory, outcome
- Standardized residual analyses (UTAUT -10.8 worst)
- Logistic regression with stakeholder identity as primary predictor

### 2026-05-10 — Module 07 (Stakeholder Extraction v3)
- Locked pre-registration with Amendment 1 (τ=0.45)
- Extracted 15-category stakeholder data for 62,241 claims
- Generated `claims_with_stakeholders.csv` (62,241 × 46)

### 2026-05-10 — Module 08 (Stakeholder Networks v5)
- Built N1-N5 networks
- Tested H1 (Distribution): FAIL TO REJECT (19.08% < 30%)
- Tested H2 (Direction): MIXED (heterogeneous)
- Tested H3 (Centrality): FAIL TO REJECT (2× gap)
- Tested H4 (Mediation): SUPPORTED (LR χ²=314, df=15, p<.001)
- Module 08-supp: SDG9-removed normalized heatmap

### 2026-05-10 — Module 09 (Government Analysis)
- Six government-specific analyses (G1 tech, G2 outcome, G3 SDG, G4 logistic interactions, G5 pairs, G6 alone-vs-multi)
- Identified government as social-impact specialist (not efficiency specialist)
- Quantified government rescue effect on marginalized SDGs and acceptance theories

### 2026-05-10 — Module 09-net (Government Networks)
- N17.1: Government ego network (gov × 9 theories × 17 SDGs)
- N17.2: Tripartite analysis (70 cells with n≥10)
- Documented asymmetric pattern: 18 significant positive, 0 significant negative

### 2026-05-10 — Findings catalog and figure inventory
- Cataloged all 64 findings across 10 thematic categories
- Inventoried 56 publication-quality figures across all modules
- Mapped each finding to its evidence anchor (module/figure) and target paper section

## Project Decisions and Pivots

The project went through several substantive analytical pivots during development. These are documented for transparency:

| Date | Pivot | Justification |
|---|---|---|
| 2026-05-10 | Clustering → Impact analysis | Identified attention-positivity decoupling as more important finding |
| 2026-05-10 | Impact → +Stakeholder Theory subset | Initial signal that stakeholder mediation matters |
| 2026-05-10 | +Full 15-category extraction | Confirmed stakeholder mediation hypothesis warranted full extraction |
| 2026-05-10 | +Government deep-dive | OR=1.27 for government in H4 logistic warranted dedicated analysis |
| 2026-05-10 | +Government × Theory × SDG | Government's catalytic role on acceptance theories needed network confirmation |

Each pivot is annotated in the corresponding module's source files with the date and rationale.

## Future Roadmap

The current pipeline is feature-complete for the synthesis paper. Future analytical extensions may include:

- **Temporal analysis**: Year-stratified impact trends (requires year tag in extraction)
- **Geographic analysis**: Country/region-stratified analysis (requires geographic extraction)
- **Industry-specific analysis**: Industry sector tags
- **Causal analysis**: Difference-in-differences or instrumental variable approaches (requires temporal data + identification strategy)
- **BERTopic supplementary**: Strategy E topic-modeling approach (designed but not run)

These are documented in the project notes but are not implemented in v1.0.0.

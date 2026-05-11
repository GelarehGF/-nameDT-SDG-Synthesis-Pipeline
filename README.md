# DT-SDG Research Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![Reproducibility](https://img.shields.io/badge/reproducibility-pre--registered-green.svg)](docs/pre-registration/)

A structural and statistical analysis pipeline for examining the relationship between Digital Transformation (DT) and the United Nations Sustainable Development Goals (SDGs) in the academic literature, with a focus on stakeholder mediation and the catalytic role of government.

## Project Overview

This pipeline analyses **62,241 evidence claims** extracted from **2,836 research papers** in the DT-SDG literature. It produces:

- **Multi-clustering analyses** (Louvain communities, hierarchical, UMAP embeddings)
- **Impact analyses** stratified by SDG, technology, theoretical framework, and outcome
- **Statistical inference** with chi-squared tests, residual analyses, and logistic regression
- **Stakeholder network analyses** across 15 stakeholder categories (primary, secondary, marginalized)
- **Government-specific analyses** including theory × SDG tripartite networks

### Key Findings

The pipeline produces 64 distinct findings across 10 thematic categories. See [`docs/findings/FINDINGS_CATALOG.md`](docs/findings/FINDINGS_CATALOG.md) for the complete catalog with cross-reference IDs (e.g., A1, D6, J3) usable as anchors in derived publications.

Headline findings:

- **Stakeholder identity dominates variance** in DT-SDG impact prediction more than SDG, technology, or outcome combined (LR χ² = 314, df = 15, p < .001)
- **The marginalized-stakeholder paradox**: Rural smallholders report the highest positive-impact rate (47.9%) but rank 14th of 15 in network centrality
- **Government rescues acceptance theories**: Government-mediated TAM/UTAUT/IDT show +8.4 to +18.5 percentage-point positive-impact boosts, reversing the field-wide null pattern
- **Asymmetric government effect**: Across 70 (theory × SDG) cells with sufficient sample size, 18 show significant government-positive shifts and **zero** show government-negative effects

## Repository Structure

```
dtsdg-research-pipeline/
├── README.md                       # This file
├── LICENSE                         # MIT License
├── CITATION.cff                    # Academic citation metadata
├── CHANGELOG.md                    # Module-by-module development history
├── requirements.txt                # Python dependencies
├── .gitignore                      # Files excluded from version control
│
├── pipeline/                       # Integrated pipeline (target structure)
│   ├── src/                        # Source modules (one .py per analytical stage)
│   ├── scripts/                    # Runner scripts (one per module)
│   └── config/                     # Configuration files (YAML)
│
├── modules/                        # Module-by-module source archive
│   ├── 01_baseline_pipeline/       # dtsdg_pipeline_v3 (initial pipeline)
│   ├── 02_bipartite_impact/        # Modules 9/9c (bipartite + impact)
│   ├── 03_validation_triangulation/ # Module 10 (V1, V2, V3 validation)
│   ├── 04_clustering/              # Modules 11, 11.5 (multi-clustering)
│   ├── 05_impact_analysis/         # Modules 12, 12.5 (impact + stakeholder proxy)
│   ├── 06_statistical_tests/       # Module 13 (chi-squared + residuals + logistic)
│   ├── 07_stakeholder_extraction/  # Module 14 v3 (15-category stakeholder extraction)
│   ├── 08_stakeholder_networks/    # Module 15 v5 (networks + H1–H4 tests)
│   └── 09_government_analysis/     # Modules 16, 17 (government deep-dive + networks)
│
├── docs/
│   ├── INSTALLATION.md             # Step-by-step assembly guide
│   ├── METHODOLOGY.md              # Detailed methodology
│   ├── REPRODUCIBILITY.md          # How to reproduce results
│   ├── MODULE_MAP.md               # What each module does
│   ├── methodology/                # Method-specific documentation
│   ├── pre-registration/           # Pre-registered hypotheses and amendments
│   └── findings/                   # Findings catalogs and tables
│
├── notebooks/                      # Jupyter notebooks (exploratory)
│
└── data/
    └── README/                     # Data structure documentation (data not included)
```

## Quick Start

### Prerequisites

- **Python**: 3.11 or higher (developed on 3.13)
- **Operating system**: macOS with Apple Silicon (developed on M-series), Linux, or Windows
- **Disk space**: ~2 GB for embeddings cache + outputs
- **RAM**: 16 GB recommended (8 GB minimum)
- **Optional**: NVIDIA GPU or Apple Silicon for accelerated embedding (MPS/CUDA)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/GelarehGF/DT-SDG-Synthesis-Pipeline.git
cd DT-SDG-Synthesis-Pipeline

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Assemble the pipeline (one-time)
# Follow the step-by-step guide in docs/INSTALLATION.md
# This copies module files into pipeline/src/ and pipeline/scripts/

# 5. Place corpus data in data/ directory
# See data/README/DATA_FORMAT.md for required structure
```

### Running the Pipeline

After assembly (see [`docs/INSTALLATION.md`](docs/INSTALLATION.md)), run modules sequentially:

```bash
# Activate environment
source venv/bin/activate

# Run baseline modules (must run in order)
python pipeline/scripts/11_run_multiclustering.py
python pipeline/scripts/12_run_impact_analyses.py
python pipeline/scripts/13_run_statistical_tests.py

# Run stakeholder analyses
python pipeline/scripts/14_run_stakeholder_extraction.py
python pipeline/scripts/15_run_stakeholder_networks.py

# Run government analyses
python pipeline/scripts/16_run_government_deepdive.py
python pipeline/scripts/17_run_government_networks.py
```

All outputs are written to `outputs/<module_id>/` with CSV result tables and PNG figures.

## Module Map

| Module | Purpose | Key Outputs |
|---|---|---|
| **01 Baseline** | Configuration, utilities, paths | `utils.py`, `config.yaml` |
| **02 Bipartite + Impact** | Initial bipartite graph + direction analysis | Direction CSVs, bipartite plots |
| **03 Validation** | V2 external triangulation (ρ=0.59, p=0.012) | External validation |
| **04 Clustering** | Louvain + UMAP + hierarchical | 8-community partition |
| **05 Impact Analysis** | 7 impact analyses + stakeholder proxy | Impact CSVs, attention-positivity decoupling |
| **06 Statistical Tests** | Chi-squared, residuals, logistic regression | Residual heatmaps, OR tables |
| **07 Stakeholder Extraction** | 15-category stakeholder extraction (τ=0.45) | `claims_with_stakeholders.csv` (62,241 × 46) |
| **08 Stakeholder Networks** | 5 networks + pre-registered H1–H4 tests | Centrality, co-occurrence, hypothesis tests |
| **09 Government Analysis** | Government deep-dive + theory × SDG networks | 18 significant positive cells, 0 negative |

See [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md) for detailed descriptions.

## Reproducibility

This project follows pre-registered hypothesis testing for the stakeholder analysis (Modules 14-15). The pre-registration document and an amendment are stored in [`docs/pre-registration/`](docs/pre-registration/) and were locked before final analyses.

Key reproducibility parameters (locked across all modules):

- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim
- **Random seed**: 42 (set in `pipeline/src/utils.py`)
- **Paper-paper similarity threshold**: τ = 0.65
- **Stakeholder extraction threshold**: τ = 0.45 (Amendment 1)
- **Sample**: 62,241 claims from 2,836 papers

External triangulation: Spearman ρ = 0.593 (p = 0.012, n = 17 SDGs) against an independent benchmark (see Module 03).

## Citation

If you use this pipeline or its outputs, please cite:

```bibtex
@misc{dtsdg2026,
  title  = {DT-SDG Research Pipeline: Stakeholder-Mediated Structural Analysis of Digital Transformation Outcomes Across the Sustainable Development Goals},
  author = {Farhadian, Gelareh and Ghodrat, Mohsen and Saeedi, Mohsen},
  year   = {2026},
  url    = {https://github.com/GelarehGF/DT-SDG-Synthesis-Pipeline},
  note   = {Pre-registered analysis pipeline}
}
```

See [`CITATION.cff`](CITATION.cff) for full citation metadata.

## Contributing

This is a research pipeline associated with active publications. Contact the authors before opening pull requests. For bug reports, please open an issue with:

1. Module name and version
2. Input data structure (do NOT include the actual data)
3. Error message and stack trace
4. Environment details (Python version, OS)

## License

MIT License — see [`LICENSE`](LICENSE) for full text.

The corpus data underlying the pipeline is **not** licensed for redistribution and is not included in this repository. See [`data/README/DATA_FORMAT.md`](data/README/DATA_FORMAT.md) for expected format if you wish to reproduce the analyses.

## Authors

- **Lead author**: Gelareh Farhadian, Fairleigh Dickinson University (FDU)
- **Co-author**: Mohsen Ghodrat, University Canada West
- **Co-author**: Mohsen Saeedi, Simon Fraser University

## Acknowledgements

Built with `sentence-transformers`, `scikit-learn`, `networkx`, `statsmodels`, `pandas`, `matplotlib`, and `loguru`. Multi-clustering methodology adapted from standard practice in computational social science.

---

**For your co-author**: Start with [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for the assembly instructions, then [`docs/MODULE_MAP.md`](docs/MODULE_MAP.md) to understand the analytical flow.

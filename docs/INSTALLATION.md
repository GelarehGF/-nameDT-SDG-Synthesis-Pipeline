# Installation and Assembly Guide

This document explains how to assemble the DT-SDG pipeline from its constituent modules. The repository is organized as a sequence of modules that must be integrated into a single `pipeline/src/` and `pipeline/scripts/` structure.

## Why Modular Distribution?

The pipeline was developed in 17 sequential modules over a research period. Each module adds new source files (`pipeline/src/*.py`) and runner scripts (`pipeline/scripts/*.py`) to the integrated pipeline. This repository preserves the module structure under `modules/` for traceability and ships an empty `pipeline/` skeleton for you to populate.

## Prerequisites

### Required

- Python 3.11+ (developed on 3.13.5)
- pip 23.0+
- Git
- ~2 GB free disk space

### Optional

- Apple Silicon Mac with MPS support (for accelerated embeddings)
- NVIDIA GPU with CUDA support (alternative acceleration)
- Jupyter for the exploratory notebooks

## Assembly Steps

### Step 1: Create the environment

```bash
# From repository root
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

Verify the installation:

```bash
python -c "import sentence_transformers, networkx, statsmodels, pandas; print('OK')"
```

### Step 2: Assemble the pipeline directory

Run the assembly script (recommended), which copies all module files into `pipeline/`:

```bash
bash scripts/assemble_pipeline.sh
```

Or assemble manually by running these commands in order:

```bash
# Module 01: Baseline
cp modules/01_baseline_pipeline/src/*.py pipeline/src/
cp modules/01_baseline_pipeline/scripts/*.py pipeline/scripts/
cp modules/01_baseline_pipeline/config/*.yaml pipeline/config/

# Module 02: Bipartite + Impact
cp modules/02_bipartite_impact/src/*.py pipeline/src/
cp modules/02_bipartite_impact/scripts/*.py pipeline/scripts/

# Module 03: Validation
cp modules/03_validation_triangulation/src/*.py pipeline/src/
cp modules/03_validation_triangulation/scripts/*.py pipeline/scripts/

# Module 04: Clustering
cp modules/04_clustering/src/*.py pipeline/src/
cp modules/04_clustering/scripts/*.py pipeline/scripts/

# Module 05: Impact Analysis
cp modules/05_impact_analysis/src/*.py pipeline/src/
cp modules/05_impact_analysis/scripts/*.py pipeline/scripts/

# Module 06: Statistical Tests
cp modules/06_statistical_tests/src/*.py pipeline/src/
cp modules/06_statistical_tests/scripts/*.py pipeline/scripts/

# Module 07: Stakeholder Extraction
cp modules/07_stakeholder_extraction/src/*.py pipeline/src/
cp modules/07_stakeholder_extraction/scripts/*.py pipeline/scripts/
cp modules/07_stakeholder_extraction/config/*.yaml pipeline/config/

# Module 08: Stakeholder Networks
cp modules/08_stakeholder_networks/src/*.py pipeline/src/
cp modules/08_stakeholder_networks/scripts/*.py pipeline/scripts/

# Module 09: Government Analysis
cp modules/09_government_analysis/src/*.py pipeline/src/
cp modules/09_government_analysis/scripts/*.py pipeline/scripts/
```

### Step 3: Place corpus data

The DT-SDG corpus is NOT included in this repository (see `data/README/DATA_FORMAT.md`). You must obtain it separately and place it in:

```
data/
├── corpus/                  # Raw paper texts (.txt or .pdf)
├── claims.csv               # Extracted claim-level data
└── papers.csv               # Paper-level metadata
```

Required schema is documented in `data/README/DATA_FORMAT.md`.

### Step 4: Verify assembly

Run the verification script:

```bash
python pipeline/scripts/verify_assembly.py
```

Expected output:

```
[OK] pipeline/src/utils.py
[OK] pipeline/src/multiclustering.py
[OK] pipeline/src/impact_analyses.py
[OK] pipeline/src/statistical_tests.py
[OK] pipeline/src/stakeholder_extraction.py
[OK] pipeline/src/stakeholder_networks.py
[OK] pipeline/src/government_deepdive.py
[OK] pipeline/src/government_networks.py
[OK] pipeline/config/config.yaml
[OK] pipeline/config/stakeholder_ontology.yaml
All checks passed. Pipeline assembled successfully.
```

### Step 5: First run

Run a small smoke test to confirm the environment works:

```bash
python pipeline/scripts/smoke_test.py
```

This loads embeddings, builds a tiny network, and prints summary statistics. Expected runtime: < 60 seconds on Apple Silicon.

## Running the Full Pipeline

After assembly, run modules in this order. Each module depends on outputs from preceding modules.

### Phase 1: Baseline structure

```bash
python pipeline/scripts/09_run_bipartite.py          # Bipartite graphs
python pipeline/scripts/10_run_validation.py          # V2 external triangulation
```

### Phase 2: Clustering

```bash
python pipeline/scripts/11_run_multiclustering.py
python pipeline/scripts/11_5_run_investigation.py
```

### Phase 3: Impact and statistics

```bash
python pipeline/scripts/12_run_impact_analyses.py
python pipeline/scripts/12_5_run_stakeholder_proxy.py
python pipeline/scripts/13_run_statistical_tests.py
```

### Phase 4: Stakeholder analyses

```bash
python pipeline/scripts/14_run_stakeholder_extraction.py
python pipeline/scripts/15_run_stakeholder_networks.py
python pipeline/scripts/15_supp_sdg9_removed.py       # Supplementary
```

### Phase 5: Government analyses

```bash
python pipeline/scripts/16_run_government_deepdive.py
python pipeline/scripts/17_run_government_networks.py
```

## Expected Runtimes

On Apple Silicon M2, 16 GB RAM:

| Phase | Module | Runtime |
|---|---|---|
| 2 | Multi-clustering | ~5 min |
| 3 | Impact analyses | ~3 min |
| 3 | Statistical tests | ~2 min |
| 4 | Stakeholder extraction | ~12 min |
| 4 | Stakeholder networks | ~4 min |
| 5 | Government deep-dive | ~3 min |
| 5 | Government networks | ~2 min |

Total: ~30 minutes from raw data to all outputs.

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'src.utils'`

Cause: Pipeline not assembled or script run from wrong directory.

Fix: Verify `pipeline/src/utils.py` exists and run scripts from the repository root.

### Issue: Embedding model download is slow

Cause: First run downloads `all-MiniLM-L6-v2` (~90 MB).

Fix: Pre-download the model:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### Issue: Out of memory on stakeholder extraction

Cause: 62,241 × 384-dim embeddings exceed RAM during batch processing.

Fix: Reduce batch size in `pipeline/config/config.yaml`:

```yaml
embedding:
  batch_size: 32       # Default 128; reduce if OOM
```

### Issue: `statsmodels` logistic regression fails to converge

Cause: Multicollinearity in dummy-encoded regressors.

Fix: Use the `drop_first=True` option in dummy encoding (already enabled in `government_deepdive.py`). If the issue persists with a different specification, increase iterations:

```python
model = sm.Logit(y, X).fit(maxiter=400)
```

## Next Steps

After successful assembly:

1. Read [`docs/MODULE_MAP.md`](MODULE_MAP.md) to understand the analytical flow.
2. Read [`docs/METHODOLOGY.md`](METHODOLOGY.md) for methodological details.
3. Read [`docs/findings/FINDINGS_CATALOG.md`](findings/FINDINGS_CATALOG.md) for results.
4. Review [`docs/pre-registration/`](pre-registration/) for the locked hypotheses.

## Getting Help

For assembly issues: open an issue on GitHub with the assembly step that failed and the error message.

For analytical questions: contact the lead author.

# Reproducibility Protocol

This document specifies the exact requirements for reproducing the DT-SDG pipeline's findings.

## Locked Parameters

These parameters are locked across all modules and **must not be changed** without re-pre-registration:

| Parameter | Value | Location |
|---|---|---|
| Random seed | 42 | `pipeline/config/config.yaml` and `pipeline/src/utils.py` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` | `pipeline/config/config.yaml` |
| Embedding dimensions | 384 | Implicit from model choice |
| Paper-paper similarity threshold (τ_paper) | 0.65 | `pipeline/config/config.yaml` |
| Stakeholder similarity threshold (τ_stakeholder) | 0.45 | `pipeline/config/config.yaml` + Amendment 1 |
| Louvain resolution | 1.0 | `pipeline/src/multiclustering.py` |
| Statistical α | 0.05 | Standard convention |

## Software Environment

### Tested configurations

| OS | Python | torch | sentence-transformers | Status |
|---|---|---|---|---|
| macOS 14 (Apple Silicon M2) | 3.13.5 | 2.0.0 | 2.5.0 | ✅ Primary development |
| macOS 14 (Intel) | 3.11.5 | 2.0.0 | 2.5.0 | ✅ Validated |
| Ubuntu 22.04 | 3.11.0 | 2.1.0 | 2.5.0 | ✅ Validated |

### Pin versions for exact reproduction

For exact reproduction, use the pinned versions:

```
pandas==2.0.3
numpy==1.24.4
sentence-transformers==2.5.0
torch==2.0.0
networkx==3.1
python-louvain==0.16
umap-learn==0.5.4
scikit-learn==1.3.0
statsmodels==0.14.0
scipy==1.11.0
matplotlib==3.7.2
pyyaml==6.0.1
loguru==0.7.0
openpyxl==3.1.2
```

Update `requirements.txt` with these pins if exact reproduction is needed.

## Data Requirements

The corpus must conform to the schema in [`data/README/DATA_FORMAT.md`](../data/README/DATA_FORMAT.md):

- **Files**: `data/claims.csv`, `data/papers.csv`
- **Claims**: 62,241 rows
- **Papers**: 2,836 rows
- **Required columns**: As specified in DATA_FORMAT.md

If your reproduction uses a different corpus (different papers or extraction protocol), reproductive concordance is not expected — only methodological reproducibility.

## Reproduction Steps

### Full reproduction from raw papers

1. Obtain the 2,836 source papers (corpus list available from corresponding author)
2. Apply the extraction protocol in `data/README/EXTRACTION_PROTOCOL.md`
3. Validate corpus statistics against expected distributions:
   - SDG9 ≈ 46% ± 5%
   - Direction: positive 41% / null 57% / negative 2% (± 3% each)
   - TOE theory ≈ 49% ± 5%
4. Run all modules in order (Phase 1–5 in `INSTALLATION.md`)
5. Compare outputs against expected results in `docs/findings/FINDINGS_CATALOG.md`

### Partial reproduction from extracted CSV

If you have `claims.csv` directly:

1. Skip Module 01 ingestion stages
2. Place `claims.csv` in `data/`
3. Run from Module 04 onwards (multiclustering through government analysis)
4. Compare H1–H4 hypothesis test outcomes against expected results

### Smoke test (no data required)

Run the smoke test to confirm the pipeline imports without errors:

```bash
python pipeline/scripts/verify_assembly.py
```

This does not run analyses but confirms all modules are correctly assembled.

## Expected Hypothesis Test Outcomes

If reproduction is correct, you should observe:

### H1 Distribution (Module 08)
- Observed marginalized share: 19.08%
- Benchmark: 30%
- Result: **FAIL TO REJECT** the null (marginalized < benchmark)
- 95% CI for proportion: approximately [18.7%, 19.5%]

### H2 Direction (Module 08)
- Heterogeneous result
- Rural smallholders: +3pp vs firms (significant)
- Women: -5.5pp vs firms (significant in opposite direction)
- Overall: **MIXED**

### H3 Centrality (Module 08)
- Marginalized eigenvector centrality range: 0.07–0.20
- Firms eigenvector centrality: 0.400
- 2× gap → **FAIL TO REJECT** the null

### H4 Mediation (Module 08)
- LR χ² = 314 (df = 15)
- p < .001
- **SUPPORTED**

## Common Reproduction Discrepancies

### Embedding-dependent results

Stakeholder counts and centrality values may shift by ±2–3% across embedding model versions. Major qualitative findings (H1 FAIL TO REJECT, H4 SUPPORTED) should be robust.

### Operating system / GPU

CPU vs MPS vs CUDA may produce minor numerical differences in embedding computation (< 1e-5 cosine similarity). These do not affect findings.

### Python version

Minor floating-point differences possible across Python versions. All qualitative findings should be robust.

## If Reproduction Fails

If your replication produces qualitatively different findings (e.g., H4 not supported, or H1 strongly rejected), check:

1. **Data**: Is your corpus the same 2,836 papers? Reproductive concordance requires the same corpus.
2. **Thresholds**: Are τ_paper=0.65 and τ_stakeholder=0.45 set correctly?
3. **Random seed**: Is seed=42 actually being applied? Print `np.random.get_state()` to verify.
4. **Embedding model**: Are you using `all-MiniLM-L6-v2` and not a different variant?
5. **Data schema**: Does `claims.csv` have exactly the columns specified in DATA_FORMAT.md?

If you've checked all of these and still see discrepancies, please open a GitHub issue with:
- Your corpus size and source description
- Your environment (`pip freeze`)
- The specific finding that doesn't replicate
- Your observed numerical values

## Citation

If you reproduce these findings, please cite the pipeline (see `CITATION.cff`) and acknowledge in your work that you used the published methodology.

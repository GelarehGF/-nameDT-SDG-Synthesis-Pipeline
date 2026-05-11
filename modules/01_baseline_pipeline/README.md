# Module 01: Baseline Pipeline

**Purpose**: Foundational utilities, configuration management, embedding wrapper, and ingestion scripts.

**Depends on**: None (entry point)

**Outputs**: embeddings/, intermediate CSVs

## Files

| File | Description |
|---|---|
| `src/utils.py` | Path resolution, config loading, logger setup, seed management |
| `src/embed.py` | sentence-transformers wrapper with caching |
| `src/ingest.py` | Read raw papers and produce paper-level metadata |
| `src/extract_sections.py` | Section-level extraction from full-text papers |
| `src/classify.py` | Theory, SDG, technology, and outcome classification |
| `src/impact.py` | Direction-of-impact classification (positive/null/negative) |
| `src/networks.py` | Build initial co-occurrence networks |
| `src/metrics.py` | Compute corpus-level descriptive statistics |
| `scripts/01_ingest.py` | Stage 1: ingest raw papers |
| `scripts/02_extract_sections.py` | Stage 2: extract sections |
| `scripts/03_embed.py` | Stage 3: produce 384-dim embeddings |
| `scripts/04_classify_theory.py` | Stage 4: classify theoretical framework |
| `scripts/05_classify_sdg.py` | Stage 5: classify primary SDG |
| `scripts/06_classify_outcome_tech.py` | Stage 6: classify outcome and technology |
| `scripts/06_5_extract_impact_claims.py` | Stage 6.5: extract direction-of-impact at claim level |
| `scripts/07_build_networks.py` | Stage 7: build initial co-occurrence networks |
| `scripts/08_compute_metrics.py` | Stage 8: compute descriptive statistics |

## Notes

Run scripts in numeric order; each depends on the previous stage's outputs.

---

See [`../../docs/MODULE_MAP.md`](../../docs/MODULE_MAP.md) for the complete module dependency graph and [`../../docs/INSTALLATION.md`](../../docs/INSTALLATION.md) for assembly instructions.

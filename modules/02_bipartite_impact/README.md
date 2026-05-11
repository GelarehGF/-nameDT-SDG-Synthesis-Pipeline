# Module 02: Bipartite + Impact

**Purpose**: Build bipartite graphs (theory × SDG, technology × outcome) and produce initial direction-of-impact distributions.

**Depends on**: Module 01 (baseline embeddings and classification)

**Outputs**: outputs/09_bipartite/, outputs/09_impact/

## Files

| File | Description |
|---|---|
| `src/figures_suite.py` | Bipartite plot generation and impact-direction figures |
| `src/impact.py` | Impact direction extraction at claim level |
| `scripts/09c_run_figure_suite.py` | Generate bipartite and impact figures |
| `scripts/06_5_extract_impact_claims.py` | Re-runnable impact extraction script |
| `config/impact_config.yaml` | Configuration for impact direction classification |

## Notes

Establishes the attention–positivity decoupling visible in F3, a4, a5 figures.

---

See [`../../docs/MODULE_MAP.md`](../../docs/MODULE_MAP.md) for the complete module dependency graph and [`../../docs/INSTALLATION.md`](../../docs/INSTALLATION.md) for assembly instructions.

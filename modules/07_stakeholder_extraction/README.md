# Module 07: Stakeholder Extraction (v3)

**Purpose**: Extract 15 stakeholder categories from 62,241 claims at τ=0.45 using sentence-embedding similarity.

**Depends on**: Module 01 (embeddings)

**Outputs**: outputs/14_stakeholder_extraction/claims_with_stakeholders.csv (62,241 × 46)

## Files

| File | Description |
|---|---|
| `src/stakeholder_extraction.py` | Extraction pipeline with ontology matching |
| `scripts/14_run_stakeholder_extraction.py` | Run stakeholder extraction |
| `config/stakeholder_ontology.yaml` | 15-category lexicon (5 primary, 5 secondary, 5 marginalized) |
| `docs/PRE_REGISTRATION_AMENDMENT_1.md` | Amendment locking τ=0.45 threshold |

## Notes

This module's outputs underpin all subsequent stakeholder analyses (Modules 08, 09).

---

See [`../../docs/MODULE_MAP.md`](../../docs/MODULE_MAP.md) for the complete module dependency graph and [`../../docs/INSTALLATION.md`](../../docs/INSTALLATION.md) for assembly instructions.

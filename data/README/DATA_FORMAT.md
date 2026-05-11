# Data Format Reference

This document describes the expected data structures for the DT-SDG pipeline. The actual data is **not included** in this repository — only the schema is documented here.

## Why Data Is Not Included

The 62,241-claim corpus is extracted from 2,836 published academic papers. The pipeline operates on extracted claim-level data, not the source papers themselves, but redistribution of even the extracted claims may infringe on the original papers' copyrights.

Researchers wishing to reproduce the analyses must either:

1. Obtain the source papers independently (via institutional access or interlibrary loan) and apply the same extraction methodology
2. Contact the corresponding author to request access to the extracted corpus under a data-sharing agreement

## Required Files

The pipeline expects the following files in the `data/` directory:

```
data/
├── corpus/                       # Source paper texts (used for extraction only)
│   ├── paper_001.txt
│   ├── paper_002.txt
│   └── ...
├── claims.csv                    # Extracted claim-level data
├── papers.csv                    # Paper-level metadata
└── README/
    ├── DATA_FORMAT.md            # This file
    └── EXTRACTION_PROTOCOL.md    # How to extract from source papers
```

## `claims.csv` Schema

The primary working file. Each row is one evidence claim from one paper.

| Column | Type | Description | Example |
|---|---|---|---|
| `claim_id` | string | Unique identifier | `c_001_15` |
| `paper_id` | string | Paper this claim is from | `p_001` |
| `paper_section` | string | Section the claim was extracted from | `Findings` |
| `claim_text` | string | The verbatim claim text | "Government adoption of digital identity systems..." |
| `sdg_paper` | string | Primary SDG of the paper (paper-level) | `SDG9` |
| `sdg_hybrid` | string | Refined SDG of the claim (if differs from paper-level) | `SDG16` |
| `dominant_theory` | string | Primary theoretical framework | `TOE` |
| `dominant_technology` | string | Primary DT technology | `platform` |
| `dominant_outcome` | string | Primary outcome category | `governance` |
| `direction_standard` | string | Standardized impact direction | `positive`, `null`, `negative` |
| `direction_raw` | string | Original extracted direction string | `improved` |
| `year_paper` | integer | Publication year of source paper | `2023` |

### Stakeholder columns (added by Module 07)

After running Module 07 (`14_run_stakeholder_extraction.py`), 15 binary columns are added:

**Primary stakeholders:**
- `stk_firms_companies`
- `stk_employees_workers`
- `stk_consumers_customers`
- `stk_investors_shareholders`
- `stk_suppliers_supply_chain`

**Secondary stakeholders:**
- `stk_government_state`
- `stk_civil_society_ngos`
- `stk_academia_researchers`
- `stk_communities`
- `stk_international_organizations`

**Marginalized stakeholders:**
- `stk_women_gender`
- `stk_low_income_poverty`
- `stk_rural_smallholders`
- `stk_youth_children`
- `stk_indigenous_disabilities`

Each is 0 or 1 indicating whether the stakeholder category was detected in the claim at the τ=0.45 threshold.

### Output schema after full extraction

After all extractions, `claims_with_stakeholders.csv` has 46 columns and 62,241 rows.

## `papers.csv` Schema

Paper-level metadata for the 2,836 papers in the corpus.

| Column | Type | Description |
|---|---|---|
| `paper_id` | string | Unique paper identifier |
| `title` | string | Paper title |
| `authors` | string | Authors (semicolon-separated) |
| `year` | integer | Publication year |
| `journal` | string | Journal or venue name |
| `doi` | string | DOI if available |
| `sdg_primary` | string | Primary SDG category |
| `theoretical_framework` | string | Primary theoretical framework |
| `corpus_path` | string | Relative path to text file in `corpus/` |
| `n_claims` | integer | Number of claims extracted from this paper |

## Allowed Values

### SDG categories

`SDG1` through `SDG17` (no spaces, capital SDG prefix).

### Theoretical frameworks (9 categories)

- `TOE` — Technology-Organization-Environment
- `STS` — Sociotechnical Systems
- `Just_Digital` — Digital Justice / Just Digital
- `UTAUT` — Unified Theory of Acceptance and Use of Technology
- `Stakeholder_Theory` — Stakeholder Theory
- `RBV` — Resource-Based View
- `Dynamic_Capabilities` — Dynamic Capabilities
- `TAM` — Technology Acceptance Model
- `IDT` — Innovation Diffusion Theory

### Technology categories (9 categories)

- `AI` — Artificial Intelligence
- `platform` — Digital platforms
- `digital_twin` — Digital twins
- `blockchain` — Blockchain / DLT
- `big_data` — Big data analytics
- `cloud` — Cloud computing
- `IoT` — Internet of Things
- `automation` — Automation / RPA
- (one residual category for novel technologies)

### Outcome categories (12 categories)

- `efficiency`
- `productivity`
- `innovation`
- `access`
- `equity`
- `inclusion`
- `governance`
- `sustainability`
- `circularity`
- `climate_mitigation`
- `resilience`
- (one residual category)

### Direction categories

- `positive` — Claim asserts DT had a positive effect
- `null` — Claim asserts DT had no effect or mixed effect
- `negative` — Claim asserts DT had a negative effect

## Data Quality Checks

The pipeline includes a verification script that runs sanity checks on the data before processing:

```bash
python pipeline/scripts/verify_data.py
```

Expected checks:

- All `claim_id` values are unique
- All `paper_id` values in `claims.csv` exist in `papers.csv`
- `direction_standard` values are in `{positive, null, negative}`
- `sdg_paper` and `sdg_hybrid` values are in `SDG1..SDG17`
- No claim_text is empty or null

## Reproducing the Corpus

If you wish to reproduce the corpus extraction:

1. Identify the 2,836 papers (list available from corresponding author)
2. Obtain full-text PDFs through institutional access
3. Apply the extraction protocol documented in `EXTRACTION_PROTOCOL.md`
4. Validate against the sample summary statistics:
   - Total claims: ~62,000 (±5%)
   - SDG distribution: SDG9 ≈ 46%, SDG6/14/15 each <1%
   - Direction distribution: positive ≈ 41%, null ≈ 57%, negative ≈ 2%
   - Theoretical framework distribution: TOE ≈ 49%

If your reproduction yields statistics outside these tolerances, the corpus may differ in scope; contact the authors to reconcile.

## Citing the Data

If you use the corpus (whether obtained from the authors or reproduced independently), please cite both:

1. The DT-SDG Research Pipeline (see `CITATION.cff`)
2. The published synthesis paper (when available)
3. Any individual source papers from which claims were extracted (standard academic practice)

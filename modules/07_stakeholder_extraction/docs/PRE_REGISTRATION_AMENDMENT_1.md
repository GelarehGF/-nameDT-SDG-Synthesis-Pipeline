# Pre-Registration Amendment 1 — Threshold Adjustment

**Date**: 2026-05-10
**Original pre-registration locked**: 2026-05-10
**Authority for amendment**: Pre-registered Problem 3 protocol
**Type of change**: Pre-authorized parameter adjustment, NOT new hypothesis

---

## Original Pre-Registration Threshold

The pre-registration document (`docs/stakeholder/PRE_REGISTRATION.md`) committed to:

> **Threshold τ**: 0.50 primary; sensitivity sweep at {0.40, 0.45, 0.50, 0.55}

with explicit Problem 3 contingency:

> **Problem 3**: Thresholds at τ=0.50 produce <30% claims with any stakeholder tag.
> **Response**: Lower threshold to τ=0.45 with explicit justification. Report sensitivity analysis showing both.

---

## Empirical Observation Triggering the Amendment

Module 14 v2 ran extraction at τ=0.50 on 62,241 claims and produced:

| Threshold | % claims with any tag | Avg categories per claim |
|---:|---:|---:|
| 0.40 | 53.14% | 2.43 (over-tagged) |
| **0.45** | **38.26%** | **1.41 (operating point)** |
| 0.50 | **26.09%** | 0.76 (74% empty — Problem 3 triggered) |
| 0.55 | 16.56% | 0.36 (severely under-tagged) |

The pre-registered Problem 3 threshold (any-tag <30%) was met at τ=0.50 (26.09%).
Per the pre-authorized response, primary threshold lowered to τ=0.45.

---

## Justification for τ=0.45 (Operating Point)

Three reasons for selecting τ=0.45 as the new primary threshold:

### 1. Coverage adequacy
At τ=0.45, 38.26% of claims have at least one stakeholder tag. This provides
sufficient base for network analysis (Module 15 requires ≥10,000 tagged claims;
τ=0.45 yields 23,811).

### 2. Multi-tagging sensibility
At τ=0.45, the average number of stakeholder categories per claim is 1.41.
This is consistent with the pre-registered multi-label assumption (claims may
mention multiple stakeholders) without over-tagging (which would signal anchor
genericness).

### 3. Per-category distribution preserved
Per-category coverage rank order is preserved across τ=0.50 and τ=0.45.
Lowering threshold inflates absolute counts but does not change which categories
dominate. Pre-registered H1 (firms + government dominance) remains testable
identically.

---

## What Did NOT Change

Five elements of the pre-registration are unchanged:

1. **The 15-category ontology** — identical
2. **Anchor sentences** — identical (no modifications)
3. **The four hypotheses (H1-H4)** — identical
4. **Decision rules for hypothesis tests** — identical
5. **The sensitivity sweep at τ ∈ {0.40, 0.45, 0.50, 0.55}** — identical

---

## What Will Be Reported

In the synthesis paper Methods §3.X (Stakeholder Extraction), the following will
be transparently reported:

1. The original pre-registered threshold (τ=0.50)
2. The empirical yield observation triggering Problem 3 protocol
3. The pre-authorized response (lower to τ=0.45)
4. The full sensitivity sweep table
5. Both extraction summaries (τ=0.50 in supplementary; τ=0.45 in main)
6. Confirmation that hypothesis decision rules are unchanged

This amendment is filed alongside the original pre-registration as
documentary evidence that the threshold change is rule-following, not
HARKing or post-hoc adjustment to favor results.

---

## File References

- Original pre-registration: `docs/stakeholder/PRE_REGISTRATION.md` (frozen, not modified)
- This amendment: `docs/stakeholder/PRE_REGISTRATION_AMENDMENT_1.md` (this file)
- Module 14 v3 source: `pipeline/src/stakeholder_extraction.py`
- Module 14 v3 ontology: `pipeline/config/stakeholder_ontology.yaml` (similarity_threshold: 0.45)
- Empirical evidence: `outputs/14_stakeholder_extraction/threshold_sensitivity.csv`

---

## Approved By

Gipsy (lead investigator), 2026-05-10, after reviewing yield diagnostics from
Module 14 v2 run.

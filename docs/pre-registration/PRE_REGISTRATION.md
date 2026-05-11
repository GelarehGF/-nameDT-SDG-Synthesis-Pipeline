# Pre-Registration: Stakeholder Analysis Hypotheses

**Project**: DT-SDG Research Pipeline (v1.0.0)
**Pre-registration date**: 2026-05-10 (locked before stakeholder extraction at τ=0.45)
**Authors**: Gelareh Farhadian et al.
**Repository**: https://github.com/GelarehGF/dtsdg-research-pipeline

This document records the pre-registered hypotheses for the stakeholder analysis (Module 08). The pre-registration was locked before the final stakeholder extraction was run at τ=0.45, and before the network analyses that test these hypotheses.

For the methodological amendment that locked τ=0.45, see [`PRE_REGISTRATION_AMENDMENT_1.md`](PRE_REGISTRATION_AMENDMENT_1.md).

## Background

Earlier analyses (Modules 04-06) identified systematic underperformance on equity-aligned SDGs and outcomes in the DT-SDG literature. We hypothesized that this underperformance may be mediated by which stakeholders are studied — that is, that the literature's empirical "blind spots" align with marginalized stakeholders whose voices are less represented in DT-SDG research.

The pre-registration tests this stakeholder mediation hypothesis quantitatively.

## Stakeholder Ontology

Fifteen categories grouped into three tiers (locked before extraction):

### Primary stakeholders (5)
- `firms_companies` — businesses, corporations, enterprises
- `employees_workers` — staff, workforce, laborers
- `consumers_customers` — end-users, buyers, clients
- `investors_shareholders` — equity holders, financial backers
- `suppliers_supply_chain` — vendors, supply chain partners

### Secondary stakeholders (5)
- `government_state` — public sector, state agencies, regulators
- `civil_society_ngos` — non-governmental organizations, civil society
- `academia_researchers` — universities, researchers, scholars
- `communities` — local communities, neighborhoods
- `international_organizations` — UN, World Bank, OECD, multilateral bodies

### Marginalized stakeholders (5)
- `women_gender` — women, gender minorities, feminist concerns
- `low_income_poverty` — poor households, low-income populations
- `rural_smallholders` — smallholder farmers, rural communities
- `youth_children` — children, youth, students
- `indigenous_disabilities` — indigenous peoples, people with disabilities

The ontology is implemented in `pipeline/config/stakeholder_ontology.yaml`.

## Pre-Registered Hypotheses

### H1: Distribution

**Statement**: Marginalized stakeholders constitute fewer than 30% of stakeholder mentions in the DT-SDG literature.

**Null hypothesis**: Marginalized stakeholder share ≥ 30%
**Alternative hypothesis**: Marginalized stakeholder share < 30%
**Test**: Single-proportion z-test, one-sided
**α**: 0.05

**Rationale**: The 30% threshold reflects a normative goal of meaningful inclusion. If marginalized stakeholders are below 30%, the literature has an underrepresentation problem.

### H2: Direction

**Statement**: Marginalized stakeholders produce a higher positive-impact rate than core stakeholders.

**Operationalization**: Compare %positive for marginalized stakeholders vs firms (the most-mentioned core stakeholder).

**Null hypothesis**: Marginalized %positive ≤ firms %positive
**Alternative hypothesis**: Marginalized %positive > firms %positive
**Test**: Per-stakeholder two-proportion z-test
**α**: 0.05 with Bonferroni correction for 5 marginalized categories

**Rationale**: If DT actually helps marginalized populations (when studied), positive rates should be higher for these stakeholders.

### H3: Centrality

**Statement**: Marginalized stakeholders have eigenvector centrality at or above the level of firms in the stakeholder co-occurrence network.

**Null hypothesis**: Marginalized centrality ≥ firms centrality
**Alternative hypothesis**: Marginalized centrality < firms centrality
**Test**: Bootstrap comparison of centrality scores

**Rationale**: Even if marginalized stakeholders are present, they may be peripheral in the discourse network. Lower centrality indicates structural marginalization.

### H4: Mediation

**Statement**: Stakeholder identity contributes meaningfully to predicting positive impact, after controlling for SDG, technology, and outcome.

**Null hypothesis**: Adding stakeholder indicators does not improve model fit
**Alternative hypothesis**: Adding stakeholder indicators significantly improves model fit
**Test**: Likelihood ratio test comparing nested logistic models
- Reduced model: positive ~ SDG + technology + outcome
- Full model: positive ~ SDG + technology + outcome + 15 stakeholder dummies
- LR statistic: 2 × (log-likelihood full − log-likelihood reduced)
- df: 15
**α**: 0.05

**Rationale**: This is the central mediation test — does stakeholder identity explain variance beyond the standard SDG/tech/outcome predictors?

## Decision Rules

| H1 | H2 | H3 | H4 | Interpretation |
|---|---|---|---|---|
| Reject | Reject | Reject | Reject | Strong representation, no stakeholder mediation |
| FTR | Reject | Reject | Reject | Underrepresentation, but no mediation |
| FTR | Mixed | FTR | Support | **Underrepresentation paradox** (predicted) |
| Reject | Support | Support | Support | Inclusion + positive impact pattern |

Where FTR = "Fail to reject the null"

## Reporting Commitment

Regardless of outcome, the authors commit to reporting:

1. All four hypothesis test results, including non-significant findings
2. Per-stakeholder statistics for all 15 categories (not just marginalized vs firms)
3. Bootstrap confidence intervals for centrality measures
4. Full logistic regression coefficient tables

Selective reporting is explicitly forbidden under this pre-registration.

## Observed Results (recorded after analysis)

Following are the observed outcomes (recorded after final analysis, for transparency):

### H1: FAIL TO REJECT
- Observed marginalized share: **19.08%** (n = 11,876 of 62,241 mentions)
- 95% CI for proportion: [18.7%, 19.5%]
- Below the 30% threshold; null rejected

### H2: MIXED
- Rural smallholders: 47.9% positive (vs firms 44.9%) — significantly higher (+3.0pp, p<.01)
- Women: 39.4% positive (vs firms 44.9%) — significantly lower (-5.5pp, p<.001)
- Low-income: 43.1% positive (vs firms 44.9%) — not significantly different
- Youth: 43.7% positive (vs firms 44.9%) — not significantly different
- Indigenous: 42.0% positive (vs firms 44.9%) — not significantly different
- **Heterogeneous outcome**, not interpretable as simple reject or fail-to-reject

### H3: FAIL TO REJECT
- Marginalized eigenvector centrality range: 0.07 (indigenous) to 0.20 (rural)
- Firms centrality: 0.400
- 2× gap — marginalized are systematically peripheral

### H4: SUPPORTED
- LR χ² = 314 (df = 15)
- p < .001
- **Stakeholder identity contributes significantly to predicting positive impact**

The combination of H1 FAIL TO REJECT, H3 FAIL TO REJECT, and H4 SUPPORTED is consistent with the **marginalized-stakeholder paradox** hypothesis (see [`findings/FINDINGS_CATALOG.md`](../findings/FINDINGS_CATALOG.md) C3, J1): marginalized stakeholders are quantitatively underrepresented and structurally peripheral, but stakeholder identity meaningfully mediates DT-SDG impact.

## Versioning

- **v1.0** (2026-05-10): Original pre-registration with τ=0.45 (locked)
- **Amendment 1** (2026-05-10): Threshold justification document for τ=0.45 (see [`PRE_REGISTRATION_AMENDMENT_1.md`](PRE_REGISTRATION_AMENDMENT_1.md))

## Citation

If you cite this pre-registration:

```
DT-SDG Research Program. (2026). Pre-Registration: Stakeholder Analysis Hypotheses (v1.0).
DT-SDG Research Pipeline. https://github.com/GelarehGF/dtsdg-research-pipeline/blob/main/docs/pre-registration/PRE_REGISTRATION.md
```

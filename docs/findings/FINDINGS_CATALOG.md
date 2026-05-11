# DT-SDG Findings Catalog

64 findings across 10 thematic categories from the DT-SDG research pipeline.

This document provides cross-reference IDs (e.g., A1, D6, J3) usable as stable anchors when citing findings in derived publications. For an Excel version with filtering, see [`DT_SDG_findings_catalog.xlsx`](DT_SDG_findings_catalog.xlsx) in this directory. For a formatted Word version, see [`DT_SDG_findings_catalog.docx`](DT_SDG_findings_catalog.docx).

## Tally

| Category | # Findings | # Robust | # Novel/Suggestive |
|---|---:|---:|---:|
| A. Structural Imbalances in the Field | 7 | 7 | 0 |
| B. Equity Deficits | 7 | 7 | 0 |
| C. Stakeholder Marginalization (Paradox) | 6 | 5 | 1 |
| D. Government as Catalytic Actor | 9 | 9 | 0 |
| E. Technology Heterogeneity | 5 | 4 | 1 |
| F. Theoretical Heterogeneity | 6 | 6 | 0 |
| G. Structural Network Gaps | 6 | 4 | 2 |
| H. Methodological Findings | 5 | 5 | 0 |
| I. Policy-Relevant Findings | 7 | 6 | 1 |
| J. Novel Contributions | 6 | 6 | — |
| **TOTAL** | **64** | **49** | **15** |

## Legend

- **Robust**: Finding has n≥30, statistical significance, or is clearly visible in a figure.
- **Suggestive**: Lower sample size or visual-only — not formally tested.
- **NOVEL**: Goes beyond confirming prior DT-SDG literature.

---

## A. Structural Imbalances in the Field

*The DT-SDG literature has uneven coverage; some objects are over-studied, others ignored.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| A1 | SDG9 (Industry/Innovation) dominates the field with 46% of all claims | Module 12, F1 attention hierarchy | Robust (n=62,241) | §4.1 Results |
| A2 | SDG6, SDG14, SDG15 each receive <1% of claims | Module 12, F1 + heatmaps | Robust | §4.1 Results, §6 Gaps |
| A3 | TOE framework dominates theoretical mentions (48.7% of theory claims, n=18,400) | Module 13 + F5 specialization heatmap | Robust | §4.2 Results |
| A4 | Acceptance theories (UTAUT, TAM, IDT) collectively underused vs TOE | Module 13 chi-squared | Robust | §4.2 Results |
| A5 | Attention–Positivity decoupling: most-researched objects don't have highest %positive | F3 scatter, a4 attention vs positive share, a5 decoupling bars | Robust (3 figures) | §5.1 Discussion |
| A6 | SDG9 has high attention but mediocre positive impact (≈46%) | F3 + a4 + a5 | Robust | §5.1 Discussion |
| A7 | Stakeholder identity contributes more variance than SDG/tech/outcome combined to predicting positive impact | Module 15 H4 logistic regression, LR χ²=314, df=15, p<.001 | Robust | §4.3 Results (headline) |

## B. Equity Deficits

*The literature systematically underperforms on equity-aligned dimensions.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| B1 | Inclusion outcomes have only 33.45% positive rate (field-wide lowest) | Module 12, a6 outcome bars | Robust | §4.4 Results |
| B2 | Equity outcomes have only 36.24% positive rate (second-lowest) | Module 12, a6 outcome bars | Robust | §4.4 Results |
| B3 | Efficiency outcomes have 49.95% positive rate (highest) — institutional bias toward measurable efficiency | Module 12, a6 outcome bars, outcome residuals heatmap | Robust | §5.2 Discussion |
| B4 | SDG5 (Gender) underperforms with standardized residual −6.2 | Module 13 sdg_residuals_heatmap | Robust (p<.001) | §4.1 Results |
| B5 | SDG10 (Inequality) underperforms field-wide | Module 12, F2 + Module 13 residuals | Robust | §4.1 Results |
| B6 | Women stakeholder claims show −5.5pp impact gap vs firms (p<.001) | Module 15 N3 stakeholder direction | Robust | §4.3 Results |
| B7 | Equity and inclusion outcomes co-occur with each other but are isolated from the efficiency cluster | Module 11 outcome co-occurrence heatmap (06) | Robust | §5.2 Discussion |

## C. Stakeholder Marginalization (the Paradox)

*Marginalized stakeholders are empirically present in the literature but analytically peripheral.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| C1 | Marginalized stakeholders constitute only 19.08% of stakeholder mentions, below 30% threshold | Module 15 H1 test | Robust | §4.3 Results |
| C2 | Core stakeholders have 2× higher eigenvector centrality than marginalized (0.41 vs 0.20) | Module 15 N5 centrality, F41 | Robust | §4.3 Results |
| C3 | Rural smallholders show highest %positive (47.9%) yet rank 14th of 15 in centrality | Module 15 N3 + N5 | Robust (NOVEL) | §5.3 Discussion (paradox) |
| C4 | Government rarely co-occurs with marginalized stakeholders: gov×women 1,847 vs gov×firms 6,709 | Module 15 N4 co-occurrence | Robust | §6 Gaps |
| C5 | Marginalized stakeholders pigeonholed into specific SDGs: rural→SDG2, youth→SDG4, women→SDG5 | Module 15 N1 supplementary heatmap (SDG9 removed) | Suggestive (not tested formally) | §4.3 Results |
| C6 | Indigenous_disabilities has lowest centrality (0.07) and lowest claim count | Module 15 N5 + N3 | Robust | §4.3 Results, §6 Gaps |

## D. Government as Catalytic Actor

*Government emerges as a uniquely positive predictor across nearly every cut of the data.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| D1 | Government has odds ratio 1.27 for positive impact, controlling for SDG/tech/outcome | Module 15 H4 logistic | Robust (p<1e-6) | §4.5 Results |
| D2 | Government ranks 4th in eigenvector centrality (0.356), behind academia, firms, intl_orgs | Module 15 N5 | Robust | §4.5 Results |
| D3 | Government boosts every equity-aligned outcome: inclusion +18.1pp\*, governance +11.9pp\*\*\*, equity +10.6pp\* | Module 16 G2, F48 | Robust | §4.5 Results |
| D4 | Government boosts every marginalized SDG: SDG10 +22.8pp\*, SDG4 +16.4pp\*, SDG7 +15.5pp\*, SDG2 +13.1pp\* | Module 16 G3, F49 | Robust | §4.5 Results |
| D5 | Government has interaction OR=1.32 with governance outcomes (amplifies) and OR=0.74 with efficiency (depresses) | Module 16 G4, F50 | Robust (logistic interaction) | §5.4 Discussion |
| D6 | Government rescues acceptance theories: IDT +18.5pp\*\*\*, TAM +16.4pp\*\*\*, UTAUT +8.4pp\*\*\* with gov | Module 17 N17.1, F52 | Robust (NOVEL) | §4.5 Results (headline) |
| D7 | Government is AI's strongest positive catalyst: +11.6pp on AI claims when gov involved | Module 16 G1, F47 | Robust | §4.5 Results |
| D8 | Across 70 (theory × SDG) cells, 18 show significant gov-positive shifts, ZERO show gov-negative | Module 17 N17.2 tripartite | Robust (NOVEL asymmetry) | §4.5 / §5.4 |
| D9 | Strongest robust gov-positive cells: Just_Digital × SDG10 (71% pos, n=45), TAM × SDG4 (75% pos, n=20), IDT × SDG9 (71% pos, n=34) | Module 17 N17.2 heatmap, F53 | Robust (n≥30) | §4.5 Results |

## E. Technology Heterogeneity

*Different technologies produce different DT-SDG outcomes.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| E1 | Platform technologies have highest %positive (≈50%) — residual +8.1 | Module 13 technology residuals | Robust | §4.4 Results |
| E2 | AI technologies underperform substantially: residual −5.3 negative direction | Module 13 + a2 | Robust | §4.4, §5.5 |
| E3 | Automation has standardized residual −4.2 on positive direction | Module 13 technology residuals | Robust | §4.4 Results |
| E4 | Digital_twin shows +6.5pp gov boost | Module 16 G1 | Robust | §4.5 Results |
| E5 | The 'AI for DT-SDG' framing is empirically weak unless paired with government involvement | Synthesis: E2 + D7 | NOVEL (derived) | §5.5 Discussion |

## F. Theoretical Heterogeneity

*Different theoretical frameworks predict different outcomes.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| F1 | TOE framework delivers field-average positive rates (≈42%) | Module 13 theory residuals | Robust | §4.2 Results |
| F2 | UTAUT has worst positive-direction residual: −10.8 standardized | Module 13 theory residuals | Robust (largest residual) | §4.2 Results |
| F3 | TAM has −7.1 residual on positive direction | Module 13 theory residuals | Robust | §4.2 Results |
| F4 | Acceptance theories (TAM, UTAUT, IDT) are silos: rarely co-occur with sociotechnical theories | Module 11 theory_cooccurrence (05) | Robust | §5.6 Discussion |
| F5 | Government-mediated UTAUT/TAM/IDT shows REVERSED pattern: +8.4 to +18.5pp boosts | Module 17 N17.1 | Robust (NOVEL) | §4.5 (with D6) |
| F6 | Stakeholder Theory and Just_Digital underutilized despite above-average %positive with gov | Module 17 N17.1 | Robust | §6 Future Directions |

## G. Structural Network Gaps

*Where the literature is empirically thin and what is missing.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| G1 | 56% of (theory × SDG × government) cells have n<10 — empirical gap region | Module 17 N17.2 heatmap white cells | Robust | §6 Gaps (headline) |
| G2 | Government rarely engages with SDG6 (n=29), SDG14 (n=35), SDG15 (n=24), SDG1 (n=32) | Module 17 N17.1 SDG edges | Suggestive (low n is the finding) | §6 Gaps |
| G3 | Acceptance theories almost never tested for water/hunger/oceans/land SDGs in government contexts | Module 17 N17.2 heatmap | Robust | §6 Gaps |
| G4 | Equity SDG cluster (SDG5, SDG10) is most isolated community in Louvain meta-graph | Module 11 v3b louvain metagraph | Suggestive (visual) | §5.7 Discussion |
| G5 | Marginalized × marginalized co-occurrence is near-zero | Module 15 N4 co-occurrence heatmap | Robust | §6 Gaps |
| G6 | Cluster_14_15 (oceans+land) is smallest of all clusters (n=63, core=10) | Module 10 F10 radar profiles | Robust | §6 Gaps |

## H. Methodological Findings

*Findings about the data and methods themselves (Methods or Limitations section).*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| H1 | 8-Louvain community partition outperforms the prior 7-cluster solution | Module 11.5 | Robust | §3 Methods |
| H2 | Threshold τ=0.65 (paper–paper) and τ=0.45 (stakeholder) produce stable networks | F7 threshold sensitivity | Robust | §3 Methods |
| H3 | External triangulation validates corpus topology: ρ=0.59, p=0.012, n=17 SDGs | V2 external | Robust | §3 Methods |
| H4 | Cross-variant agreement is partial (≈70%) — supports multi-solution reporting | F8 cross-variant agreement | Robust | §3 Methods |
| H5 | Cluster radar profiles show distinct structural fingerprints across 6 dimensions | F10 cluster radar | Robust | §3 Methods, §4.0 Results |

## I. Policy-Relevant Findings

*Findings whose primary contribution is policy implication, not new empirical content.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| I1 | DT works for marginalized SDGs (1, 2, 4, 10, 7) ONLY with government involvement | Module 16 G3 synthesis | Robust (from D4) | §7 Policy (headline) |
| I2 | Public–private division of labor empirically validated: government for equity, firms for efficiency | Module 16 G4 interactions | Robust (D5) | §7 Policy |
| I3 | Acceptance theory frameworks alone produce poor DT-SDG outcomes — need state scaffolding | Module 17 N17.1 + Module 13 residuals | Robust (F5+F2 synthesis) | §7 Policy |
| I4 | Multi-stakeholder coalitions should explicitly include marginalized actors | Module 15 H1–H4 + N4–N5 | Robust (C1–C4 synthesis) | §7 Policy |
| I5 | DT investment in AI-for-SDG without government scaffolding is empirically unsupported | Module 16 G1 + Module 13 (AI −5.3 residual) | Robust (derived) | §7 Policy |
| I6 | Cross-stakeholder collaboration should target Just_Digital × SDG10 and TAM × SDG4 patterns | Module 17 N17.2 large-effect cells | Suggestive (small-n caveat) | §7 Policy |
| I7 | Research–policy translation gap: women's experiences with DT are empirically underperformed | B4 + B6 + C5 synthesis | Robust | §7 Policy |

## J. Novel Contributions

*Findings that go beyond confirming existing literature.*

| ID | Finding | Evidence Anchor | Strength | Paper Section |
|---|---|---|---|---|
| J1 | The marginalized-stakeholder paradox: highest %positive coincides with lowest centrality | C3 | NOVEL | §8 Conclusion |
| J2 | Government rescues acceptance theories: TAM/UTAUT/IDT null pattern reverses with government | D6 + F5 | NOVEL theoretical insight | §8 Conclusion |
| J3 | Asymmetric gov × theory × SDG pattern: 18 positive cells, 0 negative cells across 70 tested | D8 | NOVEL | §8 Conclusion |
| J4 | Stakeholder identity dominates variance more than SDG/tech/outcome | A7 | NOVEL | §8 Conclusion |
| J5 | Empirically grounded public–private division of labor with distinct interaction patterns | D5 + I2 | NOVEL | §8 Conclusion |
| J6 | 56% empty-cell region documents the literature's blind spots formally | G1 | NOVEL | §8 Conclusion |

---

## Using This Catalog

When writing derivative work, cite findings using their stable IDs:

> "The marginalized-stakeholder paradox [C3, J1] suggests that stakeholders with strongest reported DT outcomes are simultaneously least represented in the research network."

> "Government rescues acceptance theories in our analysis [D6, F5, J2], with IDT showing +18.5pp positive shift when government is involved."

This convention allows reviewers and readers to trace each claim back to its module and statistical anchor without ambiguity.

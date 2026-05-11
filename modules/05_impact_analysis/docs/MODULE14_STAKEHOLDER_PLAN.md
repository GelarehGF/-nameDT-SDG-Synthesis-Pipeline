# Module 14 — Stakeholder Extraction Roadmap (Future Paper)

## Purpose

Extract stakeholder mentions from the DT-SDG corpus and quantify which
stakeholders are reported to deliver, benefit from, or be harmed by DT
in SDG contexts. **This is for a separate paper, not the current
synthesis paper.**

## Why Module 14 Is Needed (And Why It's Out of Scope for the Current Paper)

The current synthesis paper analyzes DT impact along four dimensions
already extracted: SDG, technology, theory, outcome. It does NOT extract
stakeholders because:

1. Stakeholders are mentioned at the **sentence level** in claims, not the
   paper level (where current classification happens)
2. Extraction requires a **curated stakeholder ontology** that doesn't exist yet
3. Adding extraction would require ~3 hours of build + ~1 hour of compute
   plus iterative validation, delaying the synthesis paper by 2-3 weeks

Module 12.5 (this delivery) provides a **proxy analysis** using the
Stakeholder Theory subset of claims. Module 14 (this plan) is the full
extraction approach for a future paper.

---

## Proposed Stakeholder Ontology

Based on common stakeholder classifications in sustainability / business
ethics literature (Freeman 1984; Mitchell, Agle & Wood 1997):

### PRIMARY STAKEHOLDERS (direct economic relationship)

| Category | Example terms |
|---|---|
| **Firms / Companies** | firm, company, enterprise, organization, business, corporation, SME, MSME |
| **Employees** | employee, worker, workforce, staff, labour, professional |
| **Consumers / Customers** | consumer, customer, end-user, buyer, client |
| **Investors / Shareholders** | investor, shareholder, financier, capital provider |
| **Suppliers** | supplier, vendor, contractor, supply chain partner |

### SECONDARY STAKEHOLDERS (indirect relationship)

| Category | Example terms |
|---|---|
| **Government / State** | government, state, ministry, public sector, agency, regulator |
| **Civil society / NGOs** | NGO, non-profit, civil society, advocacy group, social movement |
| **Academia / Researchers** | academic, university, researcher, scholar, scientist |
| **Communities** | community, local population, indigenous, marginalized group |
| **International organizations** | UN, OECD, World Bank, IMF, EU, regional body |

### MARGINALIZED / EQUITY-FOCUSED STAKEHOLDERS

| Category | Example terms |
|---|---|
| **Women / gender minorities** | women, female, gender, woman, girls |
| **Low-income / poverty** | poor, low-income, vulnerable, underserved |
| **Rural / smallholder** | rural, farmer, smallholder, peasant, village |
| **Youth / Children** | youth, children, young people, students |
| **Persons with disabilities** | disabled, accessibility, impaired |

---

## Proposed Extraction Method

### Step 1 — Anchor-Based Term Matching

Use the same approach as theory/outcome/technology extraction in current
pipeline. For each stakeholder category, define an anchor term list. For
each claim sentence, compute cosine similarity to each anchor.

```python
STAKEHOLDER_ANCHORS = {
    "firms_companies": [
        "firms and companies adopt digital technologies",
        "enterprises implement digital transformation",
        ...
    ],
    "employees_workers": [
        "employees use new digital tools",
        "workers experience changes in digital workplace",
        ...
    ],
    # ... 12-15 categories
}
```

### Step 2 — Multi-Label Assignment

Unlike theory/outcome/technology (single dominant label per paper), each
claim may mention MULTIPLE stakeholders. Use top-K assignment with
threshold τ.

### Step 3 — Validation

- Sample 100 claims, manually code stakeholders
- Compute precision/recall vs auto-extracted
- Adjust τ and anchor terms iteratively

---

## Proposed Module 15 — Stakeholder Network Analysis

After Module 14 extraction, build:

### N1 — Stakeholder × SDG Bipartite Network
Edge weight = number of claims mentioning stakeholder X for SDG Y.
**Answers:** Which stakeholders dominate which SDGs?

### N2 — Stakeholder × Direction Heatmap
For each stakeholder, % of claims that are positive/null/negative.
**Answers:** Which stakeholders are most associated with positive
DT-SDG impact?

### N3 — Stakeholder Co-Occurrence Network
Two stakeholders share an edge if they co-occur in claims. Edge weight
= co-occurrence count.
**Answers:** Which stakeholder coalitions emerge in DT-SDG research?

### N4 — Stakeholder Centrality Analysis
Eigenvector centrality, betweenness, degree centrality on the
stakeholder co-occurrence network.
**Answers:** Which stakeholders are structurally most central in
DT-SDG discourse?

### N5 — Stakeholder × Technology × SDG Tripartite Analysis
For each technology, which stakeholders are mentioned for which SDGs?
**Answers:** Are platform technologies associated with different
stakeholders than IoT technologies?

---

## Expected Findings (Hypotheses)

These should be written as null hypotheses pre-registered before running:

**H1 (descriptive):** Firms and governments will dominate stakeholder
mentions in DT-SDG research, while marginalized stakeholders (women,
poverty, rural) will be under-represented.

**H2 (impact-direction):** Claims mentioning marginalized stakeholders
will show lower positive-impact rates than claims mentioning firms,
consistent with the equity vs efficiency finding from Module 12 (A6).

**H3 (network):** Firms will have highest eigenvector centrality;
marginalized stakeholders will be peripheral.

**H4 (mediation):** SDG-stakeholder concentration will be strongly
correlated with attention asymmetry. Industry-anchored SDGs (9, 12)
will concentrate firm/government mentions; equity-anchored SDGs (5, 10)
will concentrate marginalized-stakeholder mentions despite low overall
attention.

If H4 confirms, the synthesis paper's "alignment with two outliers"
finding (SDG9 over, SDG4 under) gets a stakeholder explanation: SDG4
under-delivers because it concentrates more on student/teacher
stakeholders, who report different outcomes than firm stakeholders.

---

## Build Estimate

| Phase | Time | Risk |
|---|---|---|
| Anchor curation (literature-grounded) | 4 hours | Low |
| Module 14 code (extraction) | 6 hours | Medium |
| Validation (100-claim manual coding) | 6 hours | Low |
| Module 15 code (network analysis) | 8 hours | Medium |
| Visualization | 4 hours | Low |
| **TOTAL** | **~28 hours** (3-4 days work) | Mostly low |

---

## Why This Is the RIGHT Question for the Next Paper

Stakeholder analysis answers what policy makers actually care about:
**not "does DT work" but "for whom does DT work."**

Combined with the current paper's "DT delivers efficiency, not equity"
finding, the stakeholder paper would extend that to:
**"DT delivers efficiency for firms but not equity for marginalized
communities."**

This sequence — current paper sets up the macro pattern, stakeholder
paper provides the micro mechanism — would be a strong two-paper
contribution to the DT-SDG literature.

---

## What to Do Now

1. Run Module 12.5 (this delivery) for the current paper. Get
   stakeholder-adjacent findings into §4 of synthesis paper as a
   limited but transparent proxy.
2. After current paper submitted, return to this Module 14 plan.
3. Pre-register H1-H4 before running Module 14 to avoid HARKing.

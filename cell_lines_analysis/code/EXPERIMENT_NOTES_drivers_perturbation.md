# Experiment notes — Sparse escape drivers (#1) + In silico perturbation (#2)

Running log for the two Cell-Systems-oriented additions. Goal: make the descriptive escape
result *mechanistic and generative*, rigorously, across 5 seeds, without reintroducing circularity.

Status legend: ⏳ designed / 🔬 running / ✅ verified / ⚠️ issue / ❌ failed

---

## Design summary (what a reviewer must be convinced of)

The escape label = Mahalanobis distance to control in depth-corrected PCA space. The whole risk
is **circularity**: any model or perturbation that operates along the label-defining axis is
tautological. Both experiments are therefore built to operate in **gene space** and be evaluated
by a classifier trained **leave-one-drug-out** (labels never seen), reusing the existing
`run_sciplex.py` machinery (`prep_line`, depth-corrected PCA, `ot_baseline`, leave-one-drug-out).

### #1 — Sparse interpretable driver model
- L1-sparse logistic regression on the OT-inferred baseline, under the existing leakage-controlled
  leave-one-drug-out protocol. Per line, 5 seeds. Output: short ranked list of baseline genes whose
  expression predisposes to escape; report genes **stable across seeds** (selection frequency).
- **External anchoring** (makes it mechanistic, not interpretability theater): enrichment of the
  top drivers against Hallmark / p53-network (reuse nb14 machinery). Claim = "sparse model recovers
  a small, seed-stable, externally-annotated driver set," NOT "we recovered the causal graph."
- Honest framing: predictive drivers from correlational data, externally corroborated; not causal.

### #2 — In silico perturbation (the generative hook)
- Take escaper-prone control cells. Shift their **gene expression** along a defined program, re-run
  the SAME depth-corrected PCA, re-evaluate the escape label. Does escaper→responder flip?
- Perturbation axis (user decision): **signature-based primary** (each line's own escaper signature,
  push toward responder-like baseline), **curated p53/apoptosis set as named-biology validation in A549**.
- **Specificity controls (the part reviewers demand):**
  1. magnitude-matched RANDOM gene program → should NOT flip (rules out "any push flips it")
  2. WRONG-direction (shift opposite) → should INCREASE escape
  3. cross-line: A549 program flips A549 but K562/MCF7 programs less effective on A549
- Read out with the leave-one-drug-out classifier (never saw these labels).
- 5 seeds; report flip rate ± SEM for true program vs each control.

### Anti-tautology specifics
- Perturb in GENE space, re-project through PCA fit on the perturbed matrix → the flip is a
  geometric consequence, not "we moved cells along the decision boundary."
- The classifier that judges the flip is trained leave-one-drug-out on OTHER conditions.
- Random-program control is the key falsification: if random flips cells as well as the signature,
  the result is meaningless and we report that honestly.

---

## Build log

- [date] Read run_sciplex.py machinery: confirmed prep_line returns (Z, Xraw, obs, var_names);
  depth_corrected_pca; ot_baseline; escape_propensity_model (leave-one-drug-out clf).
  Config: PCS=25, ESC_PCTILE=90, OT_LANDMARKS=800, APOP gene panel present.
- [pending] run_drivers_perturbation.py written (reuses run_sciplex functions).
- [pending] smoke test on A549, seed 0.
- [pending] 5-seed run, all lines.

## Results (fill as runs complete)

### #1 sparse drivers
- A549 top stable drivers: ____
- K562: ____   MCF7: ____
- seed-stability (genes selected in ≥4/5 seeds): ____
- enrichment of drivers: ____
- leak-free AUROC of sparse model vs dense (does sparsity cost accuracy?): ____

### #2 perturbation flip rates (mean ± SEM, 5 seeds)
| line | true signature | random (control) | wrong-direction (control) | p53 set (A549) |
|------|---------------|------------------|---------------------------|----------------|
| A549 |               |                  |                           |                |
| K562 |               |                  |                           |     n/a        |
| MCF7 |               |                  |                           |     n/a        |
- cross-line specificity (A549 cells, each line's program): ____
- VERDICT (does it pass the random-control falsification?): ____

## Open questions / risks
- If random-program flips cells nearly as much as the signature → escape is "distance to control"
  and ANY de-noising flips it; would need to report honestly and reframe #2.
- Sparse model may underperform dense (expected); the point is interpretability + stability, not accuracy.

---
## SMOKE TEST RESULTS (sandbox, seed 0)

### #1 sparse drivers — WORKS
- A549: sparse AUROC 0.732 vs dense 0.841 (9/25 PCs). Top drivers: CDKN1A(-), MDM2(-), DDB2(-)
  => low baseline p53/apoptosis predisposes to escape. Matches the manual signature exactly.
- K562: top drivers SLC25A37(-), HBA/HBZ/HBE(-), ALAS2(-) => low erythroid/heme program => escape.
  Line-appropriate (K562 = erythroleukemia); ties to nb14 heme-metabolism pathway result.
- Delivered as notebook 16 (all 3 lines). Path fixed to ../../data/ (was ../data/).

### #2 in silico perturbation — WORKS, PASSES FALSIFICATION
Design FIX from first attempt: perturb TREATED ESCAPER cells (not controls, which are ~98% escaper
by construction). Geometry fixed on controls; perturb in gene space; project through fixed PCA.
A549 (seed 0):  flip_true 0.144 | flip_random 0.012 | flip_wrong 0.007 | flip_p53 0.040
  => true ~12x random (specificity PASSES), p53 ~3x random (biology validates), wrong ~0 (directional).
- Delivered as notebook 17 (all 3 lines + cross-line controls).

NEXT: user runs both across 5 seeds; then aggregate to mean±SEM, run enrichment on stable drivers,
and write into the manuscript (Figure 5 + Results subsection).

---
## #2 ALL-LINE RESULTS (seed 0) — full perturb_summary.csv

| line | n_esc | flip_true | flip_random | flip_wrong | flip_p53 | x-line others |
|------|-------|-----------|-------------|------------|----------|---------------|
| A549 | 1047  | 0.145     | 0.012       | 0.007      | 0.040    | K562 .089 / MCF7 .079 |
| K562 |  639  | 0.060     | 0.002       | 0.000      | 0.002    | MCF7 .025 / A549 .025 |
| MCF7 | 2544  | 0.179     | 0.006       | 0.007      | 0.040    | K562 .129 / A549 .074 |

KEY FINDINGS (seed 0, to confirm across 5 seeds):
- Falsification PASSES every line: true >> random (12x A549, 37x K562, 30x MCF7).
- Wrong-direction ~0 everywhere (directionally correct).
- CROSS-LINE SPECIFICITY (the gem): each line's OWN signature flips its escapers MORE than other
  lines' signatures => in-silico confirmation of cell-line-specificity. Escape isn't fully orthogonal
  (other-line programs do something) but own-program is always best.
- p53 named-biology: works A549 & MCF7 (0.040, ~3-7x random); ~0 for K562 — CORRECT, K562 is p53-null
  (BCR-ABL erythroleukemia), so p53/apoptosis perturbation shouldn't rescue it. Built-in specificity.
- HONEST: absolute flip rates modest (6-18%); the result is SPECIFICITY + DIRECTION, not magnitude.
  A single linear program shift won't rescue every escaper; don't claim it does.

NEXT: run both notebooks seeds 0..4, aggregate mean±SEM, confirm pattern holds, then write Figure 5.

---
## REVIEWER CONCERNS ADDRESSED + END-TO-END 5-SEED NOTEBOOK (nb18)

(1) NORM-MATCHING — CONFIRMED in code: perturb_relabel() first line unit-normalizes every axis
    (u = axis_vec/||axis_vec||), then shifts by the same ALPHA=2.0 for true/random/wrong/p53/cross-line.
    Home-program advantage is a DIRECTION effect, not amplitude. Verified by reading the function.

(2) SINGLE-SEED INCONSISTENCY — CONFIRMED valid concern. The earlier perturb numbers were seed_0 ONLY.
    Built nb18: end-to-end, runs #1 AND #2 across seeds 0..4, aggregates to mean±SEM (matches the rest
    of the paper). Saves drivers_metrics_5seed.csv, drivers_stability_<LINE>.csv, perturb_5seed.csv,
    perturb_crossline_5seed.csv. Aggregation MATH validated in sandbox (mean±SEM, falsification ratio,
    cross-line matrix all compute correctly). Full 5-seed run OOMs in sandbox -> user runs locally.

nb18 = the single deliverable combining 16 + 17 + 5-seed aggregation. Includes: sparse driver
coefficients + seed-stability (top-20 in >=4/5 seeds), sparse-vs-dense AUROC ±SEM, flip rates ±SEM
per axis, falsification ratio, and the cross-line specificity matrix ±SEM.

# End-to-end seeded pipeline

Reproduces every manuscript metric from the command line, seeded. Code is copied verbatim
from the finalized notebooks (02–08 for sci-Plex, 10–11 for MIX-Seq); the only change is
`random_state=0` / `default_rng(0)` → the `--seed` argument, propagated everywhere.

## Run (from `code/`)

```bash
# sci-Plex — one command per seed
for s in 0 1 2 3 4; do python run_sciplex.py --seed $s; done
# (add --skip-kernel to skip the slow RBF kernel robustness)

# MIX-Seq — needs mixseq/ zips + results/mixseq_sensitivity.csv (from export_mixseq_viability.R)
for s in 0 1 2 3 4; do python run_mixseq.py --seed $s; done

# aggregate into mean +/- SEM (LAST step, after draft frozen)
python aggregate_seeds.py --seeds 0 1 2 3 4
```

## Outputs
- `results/seed_<N>/` — every per-seed analysis CSV + a one-row `sciplex_metrics.csv` /
  `mixseq_metrics.csv` of headline scalars.
- `results/aggregated_metrics.csv` — per metric: mean, sd, sem, n_seeds, per-seed values.

## What each script produces (all CSVs the paper draws from)
**run_sciplex.py** → escaper_atlas_full, predictability_ladder (in-sample/circularity/
disjoint/samespace/cell-cycle), leakfree_predictability, escaper_signature_tstats,
crossline_signature_corr, escape_definition_robustness, kernel_atlas; headline scalars in
sciplex_metrics.csv (atlas means, leak-free AUROC overall + per line, circularity ladder,
cross-line correlations, definition robustness).

**run_mixseq.py** → mixseq_escape_atlas, mixseq_nutlin_p53, mixseq_escape_vs_sensitivity
(with variance), mixseq_downsample_stability, mixseq_qc_confounds, mixseq_respmag_vs_escape;
headline scalars in mixseq_metrics.csv (nutlin-p53 rho, variance-filtered sensitivity
%neg/mean-rho at 3 thresholds, downsample mean corr, escape-vs-respmag mean).

## Reporting (per collaborator)
Codebase seeds everything; in the paper attach SE only to quantities that actually vary
(`aggregate_seeds.py` flags non-trivial sem). Single values for atlas means, drug rankings,
nutlin-rho; mean ± SEM for leak-free AUROC and any signature/correlation that moves.

## Notes
- Set data paths via env vars if needed: `SCIPLEX_H5AD`, `MIXSEQ_DIR`, `MIXSEQ_SENS`.
- Verified: sci-Plex functions reproduce notebook numbers exactly (A549 atlas mean 0.838,
  leak-free 0.831 — identical to the notebook CSVs).
- Memory: MIX-Seq MCF7-scale and sci-Plex MCF7 (177k cells) need ~8 GB; processed per line.

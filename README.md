# coral-bleaching-decision-chain

Code and evaluation results for the manuscript:

> From thermal stress to actionable bleaching severity: calibrated ordinal image grading
> and site-level risk prediction for coral reef restoration

The manuscript is prepared for submission. This repository exists so that reviewers and
readers can check the numbers: every metric in the paper is produced by the scripts here
from public data, and the raw evaluation outputs are included as-is.

## What's here

```
paper1/
├── scripts/
│   ├── paper1_e1split.py           builds the train/holdout split of the public gold set
│   ├── paper1_accuracy_boost.py    retraining experiment (dead-class weighting), isolation protocol below
│   └── paper1_figures_full.py      generates all 12 figures of the paper
└── results/
    ├── results_final.json          gold evaluation, ablations, cross-domain, AUC, hindcast, ranking
    ├── results_hindcast.json       per-station hindcast detail
    ├── results_bootstrap.json      bootstrap CIs (4,000 resamples)
    ├── results_accuracy_boost.json inner-val sweep + one-shot holdout of the retraining experiment
    ├── results_e1split.json        split audit
    └── results_e4resnet.json       ResNet baseline
```

The figures as they appear in the manuscript are produced by `paper1_figures_full.py`
reading the files under `results/`; nothing is drawn by hand.

## Data

All inputs are public and none of the images are redistributed here:

- NOAA-ESD-CORAL bleaching dataset (NOAA PIFSC-ESD) — US Government public domain
- NOAA Coral Reef Watch 5-km daily products — US Government public domain
- The three-class public coral-health set used as the "gold" set combines the BHD dataset
  (Jamil et al. 2021, CC BY 4.0), the bleached/unbleached set of the same authors, and the
  dead-coral subset of the EILAT dataset (Shihavuddin et al. 2013, CC BY 4.0)

Running the scripts requires re-downloading these and recomputing the BioCLIP-2 features;
the cached feature files are not included because of their size.

## The retraining experiment and why the protocol is strict

The paper reports two accuracy numbers for the ordinal grader: 85.5% (first evaluation) and
86.2% (after the retraining experiment). The difference comes from doubling the loss weight
of the `dead` class, which was the weakest class (60.0% per-class accuracy before, 75.3%
after). To make sure this is a real improvement and not test-set tuning:

1. The gold set is split 80/20 (SEED=2026); the 20% holdout is never used before the final
   single evaluation.
2. Eleven candidate configurations are compared on an inner validation split taken from the
   training pool only (SEED=777).
3. The winning configuration is fixed, the model is retrained on the full training pool,
   and the holdout is evaluated exactly once.

`results_accuracy_boost.json` records both the inner-val sweep and the one-shot holdout
result, including the confusion matrix.

## Reproducing

```
python scripts/paper1_e1split.py          # rebuild split, audit overlap
python scripts/paper1_accuracy_boost.py   # retraining experiment
python scripts/paper1_figures_full.py     # figures
```

Feature caches and the trained weights are not in the repository; see the manuscript for
model details. Questions: open an issue.

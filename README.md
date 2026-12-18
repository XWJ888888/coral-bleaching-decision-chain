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
86.2% (after the retraining experiment). The retraining went through two isolated steps:

1. Loss re-weighting: eleven candidate configurations are compared on an inner validation
   split taken from the training pool only (SEED=777); the winner doubles the loss weight
   of the `dead` class. One-shot holdout: 86.2% accuracy, dead class 60.0% -> 75.3%.
2. Dead-patch augmentation: 772 dead-coral patches cropped from the public coralscapes
   semantic-segmentation dataset (EPFL-ECEO, Apache-2.0) are added to the training pool
   (never the holdout) at 30% sample weight, configuration re-selected on the inner split.
   One-shot holdout: 86.2% accuracy, macro-F1 0.853, QWK 0.827, dead class 83.5%,
   healthy 93.2%.

To make sure this is a real improvement and not test-set tuning:

1. The gold set is split 80/20 (SEED=2026); the 20% holdout is never used before each
   final single evaluation (evaluated twice in total across the two steps, once each).
2. All configuration choices are made on the inner validation split only.
3. The winning configuration is fixed, the model is retrained on the full training pool,
   and the holdout is evaluated exactly once per step.

`results_accuracy_boost.json` records the first sweep; `results_planA_summary.json` and
`results_planA_finegrain.json` record the augmentation step and the fine-grained ablation.

## Fine-grained supervision ablation

Is the six-level weak labelling actually useful? We retrained the identical architecture
with weak labels collapsed to three levels (pale/partial/mostly/full pooled into one
bleached class) under the same protocol: collapsed supervision reaches 84.6% accuracy /
QWK 0.800 on the same holdout, versus 86.2% / 0.827 with six-level ordinal supervision,
and dead-class accuracy drops from 83.5% to 72.9%. The fine-grained ordinal signal is
worth ~1.6 accuracy points and ~0.027 kappa.

## Reproducing

```
python scripts/paper1_e1split.py         # rebuild split, audit overlap
python scripts/paper1_accuracy_boost.py  # step 1: loss re-weighting sweep
python scripts/paper1_dead_expand.py     # step 2: coralscapes patch extraction + retraining
python scripts/paper1_pipeline_auto.py   # end-to-end automation (download -> patches -> both experiments)
python scripts/paper1_figures_full.py    # figures
```

Feature caches and the trained weights are not in the repository; see the manuscript for
model details. Questions: open an issue.

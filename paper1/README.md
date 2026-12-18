# coral-bleaching-decision-chain

Reproducibility package for the paper:

> **From thermal stress to actionable bleaching severity: calibrated ordinal image grading and site-level risk prediction for coral reef restoration**

All data used in the paper are public (NOAA-ESD-CORAL Bleaching Dataset v1; NOAA Coral Reef
Watch 5-km daily products; the BHD / BU / EILAT public three-class coral-health set). This
repository contains the analysis scripts and the exact evaluation outputs reported in the paper.

## Contents

```
paper1/
├── scripts/
│   ├── paper1_e1split.py           # builds the contamination-free gold train/holdout split (SEED=2026)
│   ├── paper1_accuracy_boost.py    # strictly isolated retraining protocol (inner-val selection, one-shot holdout eval)
│   └── paper1_figures_full.py      # generates all 12 paper figures from the results JSONs
└── results/
    ├── results_final.json          # headline metrics: gold evaluation, ablations, cross-domain,
    │                               # peak-vs-sustained AUC, 2024 hindcast, priority ranking, forecasts
    ├── results_hindcast.json       # per-station hindcast/forecast detail
    ├── results_bootstrap.json      # 4,000-resample bootstrap CIs for headline metrics
    ├── results_accuracy_boost.json # class-weighted retraining: inner-val sweep + one-shot holdout
    ├── results_e1split.json        # split audit (overlap/duplication checks)
    └── results_e4resnet.json       # ResNet baseline reference
```

## Key reported numbers

| Metric | Value | Source |
|---|---|---|
| Gold holdout accuracy (initial model) | 85.5% | results_final.json |
| Gold holdout accuracy (after dead-class re-weighting) | 86.2% | results_accuracy_boost.json |
| Dead-class accuracy | 60.0% → 75.3% | results_accuracy_boost.json |
| ECE after temperature scaling | 0.156 | results_final.json |
| 2024 pre-season hindcast F1 | 0.722 (persistence 0.417) | results_final.json |
| 2024 priority-ranking Spearman ρ | 0.761 (p < 0.001) | results_final.json |

## Isolation protocol (accuracy_boost)

Eleven candidate configurations (class re-weighting, stronger ordinal penalties, label
smoothing, longer schedules, dropout) are trained on cached features and compared **only on an
inner validation split carved out of the training pool**. The winning configuration (2× loss
weight on the `dead` class) is locked, and the untouched 20% holdout is evaluated **exactly
once** — no configuration choice is ever made on the evaluation split.

## Reproducing the figures

```bash
python scripts/paper1_figures_full.py   # expects results/*.json beside the figures directory
```

Figure 12 (end-to-end decision chain) renders real 2024 station forecasts, the evidence table
behind each link, and the four-stage monitoring-to-decision loop described in Section 4.4 of
the paper.

## Data & licence notes

- NOAA Coral Reef Watch 5-km products: US Government public domain.
- NOAA-ESD-CORAL bleaching dataset: US Government public domain.
- BHD (Jamil et al. 2021, CC BY 4.0), EILAT (Shihavuddin et al. 2013, CC BY 4.0).
- Figures: CC BY 4.0.

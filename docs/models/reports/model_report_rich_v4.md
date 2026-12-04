# selected: lgbm_rich

The selected flow model for the rich variant: `lgbm` with a Poisson objective, and `lgbm` quantile models at 0.1, 0.9 for the interval (widened by `interval_margins` in `selected.json`).

Trained 2026-11-30T03:57:57+00:00.

## Data

- Period: 2009-05-01 to 2026-11-29 (local dates of the training rows)
- Training rows: 2,000,000 (sampled)
- Sensors: 104 trained on, of 118 in the frame
- Never seen, holdout precincts and their neighbours: 14 sensors (31, 37, 42, 43, 44, 46, 50, 54, 70, 76, 85, 86, 87, 180)
- Trained on every fold sensor; the holdout precincts are scored here for the first time.

## Loss and cost

- Loss function (per row): Poisson deviance for the mean model; pinball loss for the interval models
- Cost function: the mean loss over the rows (sampled, 20,000 per set)

**Mean model (Poisson deviance)**

| Rows | Start | End | Change |
|---|---|---|---|
| training rows | 780 | 57.12 | -92.7% |
| holdout precincts | 533.1 | 119.7 | -77.5% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 780 | 533.1 |
| 4 | 505.5 | 494.9 |
| 40 | 121.9 | 218.4 |
| 100 | 75.7 | 137.9 |
| 200 | 64.18 | 119.3 |
| 400 | 57.12 | 119.7 |

**10% interval model (pinball loss)**

| Rows | Start | End | Change |
|---|---|---|---|
| training rows | 49.78 | 23.01 | -53.8% |
| holdout precincts | 14.77 | 103.8 | +602.7% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 49.78 | 14.77 |
| 4 | 47.51 | 13.33 |
| 40 | 34.45 | 27.61 |
| 100 | 27.88 | 68.82 |
| 200 | 24.91 | 94.46 |
| 400 | 23.01 | 103.8 |

**90% interval model (pinball loss)**

| Rows | Start | End | Change |
|---|---|---|---|
| training rows | 182.2 | 30.8 | -83.1% |
| holdout precincts | 128.7 | 63.77 | -50.5% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 182.2 | 128.7 |
| 4 | 114.6 | 111.8 |
| 40 | 41.11 | 69.37 |
| 100 | 35.74 | 66.22 |
| 200 | 32.97 | 64.53 |
| 400 | 30.8 | 63.77 |

## Learned parameters

- model: trees: 400
- model: features in: 163
- model: leaves: 37600
- model: splits: 37200
- model: learned values: 74800
- model: features used: 146
- model q10: trees: 400
- model q10: features in: 163
- model q10: leaves: 37600
- model q10: splits: 37200
- model q10: learned values: 74800
- model q10: features used: 147
- model q90: trees: 400
- model q90: features in: 163
- model q90: leaves: 37600
- model q90: splits: 37200
- model q90: learned values: 74800
- model q90: features used: 145

## Hyperparameters

Defaults from `configs/models.yaml` (not tuned in this run).

- `colsample_bytree`: 0.5141
- `learning_rate`: 0.1324
- `min_child_samples`: 130
- `n_estimators`: 400
- `num_leaves`: 94
- `reg_lambda`: 4.526
- `subsample`: 0.8
- `subsample_freq`: 1

## Scores

- `log_mae_cv`: 0.8814
- `wape_cv`: 0.6389
- `wape_cv_cal`: 0.4193
- `coverage80_cv`: 0.7753
- `log_mae_holdout`: 0.8832
- `wape_holdout`: 0.8495
- `coverage80_holdout`: 0.6578

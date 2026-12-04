# selected: lgbm_portable

The selected flow model for the portable variant: `lgbm` with a Poisson objective, and `lgbm` quantile models at 0.1, 0.9 for the interval (widened by `interval_margins` in `selected.json`).

Trained 2026-11-22T03:46:21+00:00.

## Data

- Period: 2009-05-01 to 2026-11-21 (local dates of the training rows)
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
| training rows | 774.9 | 56.96 | -92.7% |
| holdout precincts | 537.4 | 141.2 | -73.7% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 774.9 | 537.4 |
| 4 | 542.4 | 503.5 |
| 40 | 131.1 | 283.4 |
| 100 | 77.35 | 180.9 |
| 200 | 63.64 | 148.9 |
| 400 | 56.96 | 141.2 |

**10% interval model (pinball loss)**

| Rows | Start | End | Change |
|---|---|---|---|
| training rows | 49.74 | 23.33 | -53.1% |
| holdout precincts | 14.74 | 163.9 | +1012.2% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 49.74 | 14.74 |
| 4 | 47.68 | 13.48 |
| 40 | 34.89 | 43.49 |
| 100 | 28.04 | 104.7 |
| 200 | 25.19 | 151 |
| 400 | 23.33 | 163.9 |

**90% interval model (pinball loss)**

| Rows | Start | End | Change |
|---|---|---|---|
| training rows | 181.2 | 29.64 | -83.6% |
| holdout precincts | 129 | 69.6 | -46.1% |

By trees (0 is before the first tree):

| trees | training rows | holdout precincts |
|---|---|---|
| 0 | 181.2 | 129 |
| 4 | 122.8 | 113.2 |
| 40 | 40.04 | 76.43 |
| 100 | 34.3 | 72.29 |
| 200 | 31.61 | 70.74 |
| 400 | 29.64 | 69.6 |

## Learned parameters

- model: trees: 400
- model: features in: 152
- model: leaves: 44000
- model: splits: 43600
- model: learned values: 87600
- model: features used: 136
- model q10: trees: 400
- model q10: features in: 152
- model q10: leaves: 44000
- model q10: splits: 43600
- model q10: learned values: 87600
- model q10: features used: 136
- model q90: trees: 400
- model q90: features in: 152
- model q90: leaves: 44000
- model q90: splits: 43600
- model q90: learned values: 87600
- model q90: features used: 136

## Hyperparameters

Defaults from `configs/models.yaml` (not tuned in this run).

- `colsample_bytree`: 0.5414
- `learning_rate`: 0.1122
- `min_child_samples`: 184
- `n_estimators`: 400
- `num_leaves`: 110
- `reg_lambda`: 2.941
- `subsample`: 0.8
- `subsample_freq`: 1

## Scores

- `log_mae_cv`: 0.8792
- `wape_cv`: 0.6344
- `wape_cv_cal`: 0.4186
- `coverage80_cv`: 0.7793
- `log_mae_holdout`: 0.9959
- `wape_holdout`: 1.004
- `coverage80_holdout`: 0.5896

# Flow model

The flow model predicts the hourly pedestrian count on a path segment. It is trained on the Melbourne counts and can predict any segment with features, so it covers the whole network, not only the sensors. Code is in `src/models/flow/`, settings in `configs/models.yaml` (`flow`), and every run is logged to MLflow as described in `experiment_tracking.md`.

## Models

| Model | What it uses | Role |
|---|---|---|
| `baseline_betweenness` | Shortest-path betweenness at 1600 m | Ladder rung 1 |
| `baseline_space_syntax` | Every Space Syntax-style metric: metric betweenness, closeness, reach, junctions, angular choice and integration, at 400, 800 and 1600 m | Ladder rung 2, and the bar the gate measures against |
| `hgb_<variant>` | scikit-learn `HistGradientBoostingRegressor`, Poisson loss | Candidate |
| `lgbm_<variant>` | LightGBM, Poisson objective | Candidate |
| `xgb_<variant>` | XGBoost, `count:poisson`, histogram trees | Candidate |
| `rf_<variant>` | Random forest, Poisson splitting; intervals from HistGradientBoosting quantile models | Candidate (opt-in) |

Space Syntax gives movement potential per segment, not hourly counts, and needs calibrating against counts. So both baselines take the same form: the typical log count for each hour of the week, plus a ridge regression of the remainder on the rung's network terms (log1p), both fitted on the training sensors. The network terms are constant per sensor, so the ridge is fitted on one row per sensor, with its penalty chosen by leave-one-out over the sensors. A held-out sensor is predicted from its network terms alone, the same way the candidates predict it.

Each candidate is trained in two variants, which differ only in features (`src/features/schema.py` marks each one):
- `rich`: every feature, including the Melbourne-only layers (CLUE jobs and floor space, City business data, canopy, the footpath-steepness survey).
- `portable`: only features any city has (OSM network and amenities, DEM slope, shade, weather, calendars, events). This is the variant for NYC and Boston.

The baselines use only network features, which both variants share, so they run once.

## Folds

Rows and features come from the training frame (`src/features/training_frame.py`, `docs/features/training_frame.md`): located outdoor sensors, outage hours dropped. Folds come from its `splits.parquet`:
- sensors are grouped so that every member of a group is within 200 m of every other (complete linkage), and a group is never split between training and testing;
- the three holdout precincts (UniMelb edge, Carlton, North Melbourne) and their neighbours are in no fold, so no model trains on them before the final evaluation (CLAUDE.md core rule 2).

A sensor just outside a group can still be close to one of its members and land in another fold (64 of the 191 pairs closer than 200 m did). So each fold's training rows leave out every other fold's sensor within 200 m of one of its test sensors (`data.neighbours_of_folds`), which drops 9 to 19 of 76 to 86 training sensors per fold. The buffer is recorded as `buffer_m` in `candidates.json` and in the `stoa.plan` tag, so the gate never compares buffered and unbuffered runs.

Each fold's training rows are a 600,000-row sample of the other folds, drawn once per fold, so every candidate and baseline trains on exactly the same rows. Every model then predicts its fold's sensors, which gives out-of-fold predictions for every fold sensor.

## Metrics

All scoring is in `src/models/flow/evaluate.py`, named as in `experiment_tracking.md`. Every model is scored on the hours after each sensor's calibration window (`scored_mask`), so calibrated and uncalibrated scores cover the same hours. `*_fold<k>` is one location fold and `*_cv` is the mean over the folds (`cv_metrics`, which refuses holdout rows).

| Metric | Meaning |
|---|---|
| `log_mae_cv` | MAE on log1p counts: the success criterion and the selection metric |
| `wape_cv`, `wape_fold0..4` | Sum of absolute errors over sum of counts, overall and per fold |
| `mae_cv`, `rmse_cv` | On raw counts |
| `bias_cv` | Predicted total over counted total, minus one |
| `sensor_rank_corr_cv` | Spearman correlation of sensors' mean predicted and mean counted volume |
| `log_mae_cv_cal`, `wape_cv_cal` | After scaling each sensor to its first 28 days of counts (`calibrated_cv_metrics`) |
| `coverage80_cv`, `coverage80_fold<k>` | Share of counts inside the widened 10 to 90% interval (`cv_coverage`; selected model only) |
| `coverage80_raw_cv` | The same for the quantile models' interval before widening |
| `interval_margin_low`, `interval_margin_high` | The widening, on log1p counts (also in `selected.json`) |
| `interval_width_ratio` | Median of (1 + upper) / (1 + lower) for the widened interval |
| `log_mae_holdout`, `wape_holdout` | On the holdout precincts, once (selected model only). The current champions' results, by precinct and sensor: [holdout_precincts.md](holdout_precincts.md) |
| `coverage80_holdout`, `coverage80_raw_holdout` | The final interval models' coverage on the holdout precincts, after and before widening (selected model only) |
| `log_mae_<part>`, `wape_<part>` | Event days, other days and each era of `configs/bias.yaml`, scored apart (`standard_parts`, `score_parts`; selected model only) |
| `worst_slice_ratio` | Worst bias-slice WAPE over overall WAPE (selected model only) |

## Hyperparameters

Defaults live in `configs/models.yaml`. With `--tune`, an Optuna TPE search (30 trials) runs per family and variant before training. Trials are scored by log MAE on four inner folds over the fold sensors, split by spatial group and buffered like the outer folds, on 200,000-row samples. With two inner folds the search chose models that underfit ([accuracy_target.md](accuracy_target.md)). Each trial is a nested MLflow run under `tune_<family>_<variant>`, and the parent logs the best values and Optuna's estimate of each parameter's importance (hyperparameter sensitivity).

| Family | Searched |
|---|---|
| hgb | `learning_rate` 0.03 to 0.15 (log), `max_iter` {200, 400}, `max_leaf_nodes` 31 to 127, `min_samples_leaf` 50 to 300, `l2_regularization` 0.5 to 5 (log) |
| lgbm | `learning_rate` 0.03 to 0.15 (log), `n_estimators` {200, 400}, `num_leaves` 31 to 127, `min_child_samples` 50 to 300, `reg_lambda` 0.5 to 5 (log), `colsample_bytree` 0.5 to 1 |
| xgb | `learning_rate` 0.03 to 0.15 (log), `n_estimators` {200, 400}, `max_depth` 4 to 10, `min_child_weight` 1 to 100 (log), `reg_lambda` 0.5 to 5 (log), `colsample_bytree` 0.5 to 1 |
| rf | `n_estimators` {100, 200}, `max_depth` 10 to 24, `min_samples_leaf` 20 to 200, `max_features` 0.2 to 0.6, `max_samples` 0.3 to 0.8 |

`rf` is opt-in: it has `default: false` in `configs/models.yaml`, so `train.py` trains it only when named, for example `--families hgb lgbm xgb rf`. It adds about 2 to 4 minutes per fold, and on data version c19f3fdf it scored outside the selection tolerance in both variants. scikit-learn's random forest has no quantile loss, so `rf`'s interval models are HistGradientBoosting quantile models with its `max_depth` and `min_samples_leaf`. Its interval therefore doesn't come from the forest, and could even miss the forest's own prediction. That would need revisiting if `rf` ever came within the selection tolerance.

The inner folds draw on the same sensors the `*_cv` metrics score, so tuned `*_cv` numbers are slightly optimistic. The inner folds apply the same 200 m neighbour buffer as the outer folds: an inner fold's training side leaves out every sensor within 200 m of one of its test sensors (`data.close_sensors`, `tune.inner_plan`). Holdout precincts are never seen. Untuned runs (the monthly default) don't have this issue.

## Selection, after the bias check

`src.models.flow.select`, per variant:
1. Rank the candidates by `log_mae_cv`.
2. Shortlist those within 3% of the best.
3. For each shortlisted candidate, measure WAPE per slice of its out-of-fold predictions, on the hours after each sensor's calibration window (as every other score and `mitigate` do). The slices are the ones in `configs/bias.yaml` (time of day, rain, temperature, slope, precinct, era, volume and amenity tiers, AFL days and their crosstabs), and the code is `src/bias`'s: Fairlearn `MetricFrame` with sensor-bootstrap intervals. A candidate's worst slice is its largest group-to-overall WAPE ratio, among groups with at least five sensors.
4. The candidate with the smallest worst slice wins, so a slightly more accurate model can't win while failing one group.

Then, for the winner:
- 10% and 90% quantile models of the same family are trained on the same folds, and their interval is widened from its out-of-fold misses (conformalized quantile regression, below), which gives `coverage80_cv`;
- the model and its two interval models are fitted on up to 2 million rows from every fold sensor;
- the holdout precincts are scored for the first time: uncalibrated, and calibrated on one or two of each precinct's sensors (one scale from their first 28 days, applied to the others). The UniMelb edge is split at the Metro Tunnel opening. Results for the current champions are in [holdout_precincts.md](holdout_precincts.md);
- the calibration curve: one site-wide scale from k = 1, 3, 5, 10, 20 random sensors, applied to the rest, 20 draws each. In Melbourne this mostly shows that one scale can't fix errors that differ by sensor: the model trained there, so there is no city-wide offset to remove. It's meant for a new city such as NYC, where there is one;
- feature importance: mean |SHAP| (TreeExplainer) on a 2,000-row sample, with permutation importance as the fallback.

The selected run (`stoa.role = selected`) holds the three models, `features.json`, and a `selection/` folder: `ranking.csv`, `slices.csv`, `bias_check.csv`, `holdout_precincts.csv`, `parts.csv`, `calibration_curve.csv` and `feature_importance.csv`, with charts of the model comparison, the calibration curve and the feature importance.

### Prediction intervals

The quantile models learn the spread of counts at the sensors they trained on. At a new location most of the error is in the sensor's overall level, which can be off by a factor of three either way, so their raw interval covers far less than 80% of out-of-fold counts. `select.interval_margins` measures, on log1p counts, how far out-of-fold counts fall below the 10% bound and above the 90% bound. It picks each side's margin so that 10% of counts stay outside that side. Prediction widens the interval by those margins (`select.widen`) using the values in `selected.json`. `coverage80_cv` widens each fold with margins from the other folds only, so the margins never saw the sensors they are scored on.

`coverage80_cv` measures the per-fold quantile models, trained on 600,000-row samples, but prediction uses the final ones, trained on 2 million rows and widened by the same margins. `coverage80_holdout` checks those final, widened intervals on the holdout precincts (`select.holdout_coverage`; `coverage80_raw_holdout` before widening). It is reported, not gated.

The widened interval describes a location with no local counts. After calibrating on a site's own counts, most of the level error is gone and the interval is conservative.

### Training reports

Every model trained gets a Markdown report (`src/models/flow/report.py`), written to `data/models/<variant>/reports/<model>.md` (the baselines' to `data/models/baselines/reports/`) and logged to its MLflow run as `model_report.md`. Each run of `train` and `select` rewrites them. A report lists:
- the data: the period of the training rows, how many rows and sensors, and which sensors the model never saw (each fold's, and the holdout precincts);
- the loss function (per row: Poisson deviance for the mean models, pinball loss for the interval models, squared error on log counts for the baselines) and the cost function (its mean over a set of rows), with the cost before the first tree and after the last, on training rows and on rows the model never saw. Boosted models also add an L2 penalty on leaf values during training, which the reported costs leave out so they compare across families;
- the learned parameters: trees, leaves, splits and features used (for the baselines, the hour-of-week profile and the ridge coefficients);
- the hyperparameters, and whether they were tuned and over what search space.

The reports aren't tracked in git, because writing tracked files during a run would mark the run's later models as trained on uncommitted code. Copy them into `docs/` for a submission.

The reports of the two selected models registered as v2 (`stoa_train` run `ci__20261116T043438`, 16 November 2026) are in [reports/](reports/): [rich](reports/model_report_rich_v2.md) and [portable](reports/model_report_portable_v2.md). Their hyperparameter section says "Defaults from `configs/models.yaml`", but that run took its values from the previous run's search (`--params-from`). For rich LightGBM they match the config. For portable LightGBM they come from that search.

The current champions' reports sit next to them: [rich v4](reports/model_report_rich_v4.md) (trained 30 November 2026, counts to 29 November) and [portable v3](reports/model_report_portable_v3.md) (trained 22 November 2026, counts to 21 November). They were copied from the runs' MLflow artifacts, and their scores match the published release `rich-v4_portable-v3_t0a0bad2d`. The same note applies to their hyperparameters. Rich v4's values match `configs/models.yaml`. Portable v3's values are v2's, from that earlier search.

After selection, `src.models.flow.mitigate` retrains the selected model with sensor-equal and volume-tier weights and calibrates it, all scored on the same slices. Results, the trade-offs and the gate's bias limit are in [model_bias.md](../bias/model_bias.md).

## Gate, registry and rollback

`src.models.flow.registry --check` compares the latest selected run of each variant with the latest `baseline_space_syntax` run on the same data version (`stoa.dvc.processed`) and fold plan (`stoa.plan`). A variant passes when:
- its `log_mae_cv` is at least 10% below Space Syntax's (the team lowered it from 15% on 16 November 2026; [accuracy_target.md](accuracy_target.md));
- its `coverage80_cv` is between 0.75 and 0.85;
- its worst slice is under `gates.max_worst_slice_ratio`, 2.25 times the overall WAPE ([model_bias.md](../bias/model_bias.md)).

If `rich` fails, the command exits 1, nothing is registered, and the team gets an email listing each variant's gate result and reasons. `portable` is registered only if it passes. The team lowered the gate from 15% to 10% on 16 November 2026. On buffered folds the rich model is 14.3% to 15.5% below Space Syntax across three seeds and the portable model 13.1% to 13.8%, so both pass 10% on every seed. The runs, what we tried to close the gap to 15%, and the decision are in [accuracy_target.md](accuracy_target.md).

Because the gate reads the latest selected run, an experiment logged to `stoa-flow` becomes the run the gate checks. Set `MLFLOW_EXPERIMENT_NAME` for anything that isn't a candidate for release.

Each variant is its own registered model, `stoa-flow-rich` and `stoa-flow-portable`, and versions are tracked with aliases rather than MLflow's deprecated stages:
- `--promote` points `champion` (the served version) at the new version, and `previous` at the one it replaced, but only if the new version is no worse than the current champion (below);
- without `--promote`, the new version gets `challenger`;
- `--rollback --variant rich` points `champion` back at `previous`, and `previous` at the version before that. Each champion records the version it replaced (tag `stoa.previous_champion`), so rollback can be repeated one version at a time. `--rollback` with both variants changes neither unless both have a `previous`.

**What is registered.** The selected run's `bundle` (`src/models/flow/bundle.py`, tag `stoa.bundle_uri`): one MLflow pyfunc model holding the mean model, the 10% and 90% quantile models and the interval margins. `mlflow.pyfunc.load_model("models:/stoa-flow-rich@champion").predict(features)` returns `predicted`, `lower` and `upper` per row, the Predictions interface in CLAUDE.md. The bounds are stretched to include `predicted` where the mean falls outside them. Runs from before the bundle register their mean model (`stoa.model_uri`).

**A retrain never replaces a better model.** Passing the gate isn't enough to be served: with `--promote`, the new version's `log_mae_cv` is compared with the current champion's (read from the run the champion was registered from). If it is worse by more than `gates.champion_tolerance` (0, so any worse score), the new version is registered as `challenger`, `champion` stays where it is, and the email says so. This is the automatic rollback: a worse model is kept in the registry for inspection but never served. A tie replaces the champion, since it was trained on newer data. `--rollback` is still there to undo a promotion by hand.

Scores are compared only on the same test. When the champion was scored on another fold plan or data version (the buffered folds, for example, are harder: Space Syntax scores 1.024 on them against 0.980 on the unbuffered ones), each model's `log_mae_cv` is divided by that of the Space Syntax run on its own data version and fold plan, and those ratios are compared instead. The registry manifest records which was used (`champion_check_basis`). If either baseline run is missing, the raw scores are compared, as before.

Each command writes what it did to `data/models/registry.json`, including the champion comparison.

## Notifications

`stoa_train` emails `STOA_ALERT_EMAILS` (the same settings as the pipeline alerts, [README](../../README.md#validation-anomalies-and-alerts)) in three cases:

| When | Email |
|---|---|
| A task fails | `[Stoa] stoa_train: <task> failed`, with a link to the log |
| The gate blocks registration (`check_gates`) | `[Stoa] stoa_train: gate failed, nothing registered`, with each variant's score, improvement over Space Syntax, coverage and reasons |
| The run finishes (`notify_team`) | `[Stoa] stoa_train finished: model registered` (or `new model held back, champion kept`), with each variant's version, alias, the version it replaced and its metrics |

`src.models.flow.notify` builds the last two; `src/pipeline/alerts.py` sends them. A failed send is logged and never fails the run.

## Outputs

| Where | What |
|---|---|
| MLflow, experiment `stoa-flow` | Every candidate, baseline, tuning and selected run, with code and data versions |
| `data/models/<variant>/oof.parquet` | Out-of-fold predictions of every model, one column each |
| `data/models/<variant>/candidates.json` | Each model's run id, parameters, metrics and the fold plan |
| `data/models/<variant>/selected.json`, `selected/` | The winner, its model URIs, metrics and selection tables |
| `data/models/registry.json` | The last gate check, registration or rollback |

`data/models/` is git-ignored and not DVC-tracked: the models and their history live in MLflow.

## Commands

```bash
docker compose up -d mlflow                     # the tracking server (localhost:5001)
.venv/bin/python -m src.models.flow.train       # candidates and baselines, both variants
.venv/bin/python -m src.models.flow.select      # bias check, intervals, final fit, holdouts
.venv/bin/python -m src.models.flow.mitigate    # reweighting and calibration, scored on the slices
.venv/bin/python -m src.models.flow.registry --check     # gates only
.venv/bin/python -m src.models.flow.registry --promote   # gate, register, champion
.venv/bin/python -m src.models.flow.figures              # copy the latest results into docs/models/figures
```

`figures` reads the latest selected run of each variant and the tuning and mitigation runs of the same training, and writes their charts (model comparison and bias check, calibration curve, SHAP importance, mitigations, hyperparameter importance, tuning history) and a `summary.json` with the run ids and metrics behind them. Run it with a tunnel to the VM open (`ops/vm/vm.sh tunnel`); if a local `mlflow` container also holds port 5001, stop it or set `MLFLOW_TRACKING_URI` to another forwarded port. Editing `figures.py` doesn't start a training run.

Quick runs: `train --folds 2 --max-trees 40 --train-rows 200000` and `select --final-train-rows 300000`. `train --tune` runs the search first, and `--families hgb lgbm` limits the candidates.

`train --train-start 2022-01-01` trains only on hours from that date (`flow.train_start`). Each fold's rows are all still predicted and scored, and `select` and `mitigate` read the start from `candidates.json`. Without `--tune`, each family trains with the values of the search of 12 November 2026, per variant (`flow.candidates.<family>.tuned` in `configs/models.yaml`), which every reported result uses; a family without them uses its `params`. `train --params-from data/models` reuses an earlier run's parameters instead, so a later search carries over. The comparison of start years is in [training_periods.md](training_periods.md).

In Airflow, the `stoa_train` DAG runs these steps and then emails the team the result (train_candidates, select_model, mitigate_bias, check_gates, register_model, notify_team). The GitHub workflow `.github/workflows/train.yml` starts it on the VM when model code is pushed, on the 2nd of each month, or by hand (`tune` option); see [cloud_vm.md](../pipeline/cloud_vm.md#training-from-ci). The daily pipeline never trains.

## Decay monitoring

Once serving, the champion is checked every Monday, as the last task of `stoa_pipeline`, on the holdout precincts' newest counts. A rise of more than 20% over its training-time holdout error, two weeks in a row, triggers `stoa_train` with reason `decay`. Such a run can also replace the champion when it is clearly better on the same recent holdout rows. Details: [monitoring.md](monitoring.md).

## Not included yet

Ladder rung 3 in `docs/PROJECT_CONTEXT.md`, hand-weighted costs, is left out for now, so the ladder runs from betweenness to Space Syntax to the learned candidates. The NYC cross-city test is a separate step: it needs the portable model's predictions joined to NYC's count periods.

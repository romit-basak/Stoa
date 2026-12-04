# Model card: flow model, portable variant (`stoa-flow-portable` v3)

The portable flow model predicts the hourly number of pedestrians on a path segment, with an 80% interval, from features any city has: OpenStreetMap, terrain, weather, calendars and events. It is trained on Melbourne only. It is the model used for the NEU Boston demonstration and the New York transfer test. The Melbourne-rich variant has [its own card](flow_rich.md).

The structure follows Mitchell et al., "Model Cards for Model Reporting" (2019). Every number comes from a tracked document, named under each table. Some of those documents are on branches waiting to merge for the submission; the branch is given where that applies.

## Model details

| | |
|---|---|
| Registered model | `stoa-flow-portable`, version 3, alias `champion` |
| Serving release | `rich-v4_portable-v3_t0a0bad2d` (with `stoa-flow-rich` v4) |
| Trained | 22 November 2026, by the `stoa_train` DAG on the team's GCP VM (code `029a275`) |
| MLflow run | `5652ec10fe9c4f17ad9d690c3dde47d7`, experiment `stoa-flow` |
| Training counts | 1 May 2009 to 21 November 2026 (Melbourne dates) |
| Data version | Recorded on the MLflow run (`stoa.dvc.processed`); not stated in the tracked docs |
| Algorithm | LightGBM with a Poisson objective for the mean; LightGBM quantile models at 0.1 and 0.9 for the interval, widened by margins fitted on out-of-fold misses (conformalized quantile regression) |
| Size | 400 trees per model; 152 features in, 136 used by the mean model |
| Hyperparameters | `num_leaves` 110, `learning_rate` 0.1122, `min_child_samples` 184, `colsample_bytree` 0.5414, `reg_lambda` 2.941, `subsample` 0.8. These come from the tuning search of v1, carried over with `--params-from`. The report's line "Defaults from `configs/models.yaml`" is wrong for this variant |
| What is registered | One MLflow pyfunc bundle (`src/models/flow/bundle.py`): the mean model, both quantile models and the interval margins. `predict(features)` returns `predicted`, `lower` and `upper` |
| Code | `src/models/flow/` (train, select, registry, bundle); features in `src/features/` |
| Code licence | No licence file in the repository yet. Dependencies are permissive (MIT, BSD, Apache) by project rule, because the API image may be distributed |
| Other versions | v1 (16 November, unbuffered folds), v2 (16 November, buffered, never promoted), v4 (30 November, `challenger`: log MAE 0.891 against v3's 0.879, so the champion check kept v3) |

Sources: README "The current champions" (branch `romit/model-docs`); [model_report_portable_v3.md](../reports/model_report_portable_v3.md) and [flow_model.md](../flow_model.md) (branch `romit/nyc-claims`); [holdout_precincts.md](../holdout_precincts.md) (branch `romit/holdout-calibration-analysis`).

## Intended use

- **Users:** planners at sites outside Melbourne (the NEU Boston campus demonstration), and researchers testing how a pedestrian model transfers between cities.
- **Uses:** a ranking of streets by expected hourly volume where no local counts exist, and the base prediction for what-if scenarios at those sites.
- **Calibrate wherever possible.** Absolute levels away from Melbourne are unreliable (below). Local counts are needed to set them, and even then one city-wide scale did not fix New York.

## Out of scope

- **Crowd safety.** Predictions and anything built on them are planning guidance. They never certify that a crowd is safe (core rule 7).
- **Venue interiors.** The model covers outdoor streets and paths only.
- **A claim that the model generalizes.** It missed both New York goals. Nothing here supports a claim beyond Melbourne's held-out precincts as measured (core rule 10).
- **Absolute counts in New York, Boston or any other new city.** In New York it predicts Midtown's busiest blocks 6 to 12 times too low and quiet outer-borough streets 4 to 6 times too high.
- **Store visits.** Counts are passers-by. Exposure scores are visible impressions, not customers (core rule 8).
- **Amenity what-ifs as forecasts.** Shops open where people already walk, so amenity features partly reflect traffic instead of causing it. Adding or removing a shop or café in a scenario is rough guidance (core rule 8).
- **Melbourne predictions when the rich model is available.** The rich model is more accurate in Melbourne's held-out precincts (0.883 against 0.996 log MAE).

## Training data

| Source | Use | Licence |
|---|---|---|
| City of Melbourne Pedestrian Counting System | Labels: hourly counts at 104 training sensors | CC BY 4.0 |
| OpenStreetMap (an OSM-derived Melbourne graph, so a new city is measured on the same kind of graph) | Walking network, network metrics, amenities, opening hours | ODbL |
| Terrain (Geoscience Australia 5 m DEM) and land cover (ESA WorldCover) | Slope, shade, surface | CC BY 4.0 |
| ERA5 weather via Open-Meteo | Hourly temperature, rain and related features | CC BY 4.0; free API tier is non-commercial |
| `holidays` package and `configs/calendars/` | Public holidays, school and university terms | MIT; dates are facts |
| AFL fixtures (Squiggle) and attendance (AFL Tables) | Event features | Facts, credited |

- **Rows:** 2,000,000 sampled sensor-hours from the fold sensors. 14 sensors in three held-out precincts, with their neighbours, are never trained on.
- **Features:** only columns marked `portable` in `src/features/schema.py`. The groups are network structure (Space Syntax style metrics on the OSM graph), amenities within network walking distance with an "open now" variant, slope and shade, weather, time of day and day of week, calendars and event proximity. The City of Melbourne layers (CLUE, business counts, canopy polygons, the footpath steepness survey) and the Metro Tunnel features are left out.
- **What is excluded:** no sensor IDs, location IDs or raw coordinates, and no calendar month or day of year; physical quantities such as temperature and sun elevation stand in for season, because Melbourne's seasons are reversed from Boston's (core rule 9). No personal or individual-level data of any kind (core rule 6).
- **New York data was never used for training.** NYC DOT's counts are evaluation only. Training on them would void the test.

Sources: [data_licenses.md](../../data_licenses.md); [training_frame.md](../../features/training_frame.md); [model_report_portable_v3.md](../reports/model_report_portable_v3.md).

## Evaluation data and splits

- **Location folds.** Sensors within 200 m of each other share a group, and five folds hold out whole groups. The folds are buffered: each test sensor's neighbours are dropped from training (core rule 2). Each sensor's first 28 days are left out of scoring.
- **Holdout precincts.** The UniMelb edge (3 sensors on Swanston St), Carlton (5) and North Melbourne (6) are in no fold and are scored once per training run, after selection. The UniMelb edge is split at the Metro Tunnel opening (30 November 2025).
- **Event days** are scored separately from other days.
- **New York.** NYC DOT's bi-annual counts at 97 street locations since 2022. They are period totals from two days a year, so each count window's total is compared with the sum of the predicted hours. Rank correlation is reported separately from absolute error.
- **NEU Boston** has no local counts. Predictions there are a demonstration and are not validated.
- **Baselines** on the same folds and locations: Space Syntax metrics with calibration, and shortest-path betweenness.

## Metrics

- **log MAE:** mean absolute error on log1p(count). The headline metric and the registry gate.
- **WAPE:** total absolute error over total count. Used for the bias slices.
- **80% interval coverage:** the share of counts inside the widened 10 to 90% interval.
- **Rank correlation (Spearman)** across sensors in Melbourne and across locations in New York.

## Results

### Overall (Melbourne location folds)

| | Portable v3 |
|---|---|
| log MAE, location folds | 0.879 |
| Space Syntax log MAE, same folds | 1.023 |
| Below Space Syntax (gate: 10%) | **14.0%** |
| Below betweenness (1.090) | 19.3% |
| WAPE, location folds | 0.634 |
| WAPE calibrated to 28 days of each sensor's counts | 0.419 |
| Sensor rank correlation, uncalibrated / calibrated | 0.59 / 0.95 |
| 80% interval coverage, location folds (gate: 0.75 to 0.85) | 0.779 |
| log MAE, event days / other days | 0.905 / 0.873 |
| log MAE after the Metro Tunnel opened | 0.844 |
| Worst slice (quiet sensors), times overall WAPE (gate: 2.25) | 1.55 |

Source: README "The current champions" (branch `romit/model-docs`).

**Against the original target.** The team's first target was 15% below Space Syntax. On 16 November 2026 it lowered the gate to 10%. Across three seeds of the buffered run, the portable model was 13.1% to 13.8% below Space Syntax (mean 13.5%). Source: [accuracy_target.md](../accuracy_target.md).

### Holdout precincts (within-Melbourne transfer)

| | Portable v3 |
|---|---|
| log MAE, holdout precincts | 0.996 |
| Space Syntax log MAE, holdout precincts (refitted) | 1.251 |
| WAPE, holdout precincts | 1.004 |
| 80% interval coverage, holdout precincts | 0.590 |
| The same before widening | 0.206 |

log MAE by precinct, uncalibrated and calibrated on 1 or 2 of the precinct's sensors (mean over every choice):

| Precinct | Period | None | 1 sensor | 2 sensors | Interval coverage |
|---|---|---|---|---|---|
| Carlton | all | 0.896 | 0.932 | 0.901 | 0.783 |
| North Melbourne | all | 1.164 | 0.717 | 0.676 | 0.531 |
| UniMelb edge | before the Metro Tunnel opening | 1.014 | 0.930 | 0.907 | 0.339 |
| UniMelb edge | after the opening | 1.022 | 0.753 | 0.717 | 0.254 |

Source: [holdout_precincts.md](../holdout_precincts.md) (branch `romit/holdout-calibration-analysis`).

- The portable model loses more in these precincts than the rich model: 0.996 against 0.879 on the folds, mostly in North Melbourne and at the UniMelb edge. The Melbourne-only layers carry part of the rich model's transfer.
- This 13% gap is the better guide to what to expect in a new area, since the portable model is the one used outside Melbourne.
- Both models over-predict 13 of the 14 holdout sensors.
- The intervals are much too narrow away from the training area, down to 25% coverage at the UniMelb edge after the opening.

### New York (cross-city transfer)

Run on 2 December 2026 with v3, on the 97 street locations with counts since 2022:

| | Portable v3 | Space Syntax | Betweenness |
|---|---|---|---|
| Rank correlation across locations (goal: 0.6) | **0.37** | 0.21 | -0.12 |
| MAE on log totals, uncalibrated | 0.865 | 0.852 | 0.796 |
| After one city-wide scale from 5 locations (goal: half the uncalibrated error) | 0.820 | 0.831 | 0.812 |
| Median log ratio, predicted against observed | -0.48 | -0.39 | -0.26 |
| Share of totals inside the summed 80% bounds | 0.83 | | |

Source: [nyc_transfer.md](../nyc_transfer.md) (branch `romit/nyc-claims`).

- **Both goals were missed.** The model ranks New York's streets better than either baseline, but well short of 0.6. Five local counts cut its error by about 5%, not half.
- **It compresses New York's range.** Midtown's busiest blocks come out 6 to 12 times too low and quiet outer-borough streets 4 to 6 times too high. One city-wide scale can't fix that.
- **A follow-up study tried five fixes** under rules written before scoring, with New York's locations split into a half for choosing and a half scored once. Every form of calibration tried made the held-back half worse. GHSL built-up volume with monotone constraints helped on every seed, but it was found after looking, so it needs a fresh test on another city ([nyc_fixes.md](../nyc_fixes.md), branch `romit/nyc-claims`). No registered model uses GHSL.
- **This tests demand only:** how many people use each street. Where a given crowd walks is the simulation layer's job, tested on its own evidence.

### NEU Boston (demonstration, not validated)

There are no local counts at NEU, so the predictions there can't be checked. The case study reads them as a ranking of streets that is better than network structure alone and still weak, with levels that may be off by a factor of several. On the campus top list, the peak hour's upper bound is 2.3 to 8.5 times the prediction (median 5.5) and its lower bound 0.16 to 0.47 times. Given the holdout coverage above, even those intervals are probably too narrow. Source: [neu_boston.md](../../case_studies/neu_boston.md) (branch `romit/neu-intervals`).

### Bias slices

On the buffered run of 15 November (seed 7), the portable model showed the same pattern as the rich model, with nine groups clearly worse than overall. Its worst were quiet sensors (1.67 times overall WAPE, 29 sensors) and Carlton (1.55 times, on one sensor), then Southbank, low amenity, the City's "Remainder" precinct, public holidays, the COVID era and night. Source: [model_bias.md](../../bias/model_bias.md). These slices were not recomputed for v3; its worst slice, quiet sensors at 1.55 times overall WAPE, is from the run's own metrics (table above).

- **Mitigation chosen: calibration**, which cut WAPE to 0.419 on the location folds (table above).
- **Reweighting was not adopted.** On the v2 run, weighting the volume tiers equally lowered the worst slice from 1.65 to 1.44 for 0.7% more log MAE. That was the cheapest trade any weighting gave, and it needs more seeds before the team decides.

## Caveats

- **Few sensors behind the transfer numbers.** The holdout precincts have 3, 5 and 6 sensors. Differences under about 0.1 log MAE between precincts or calibration choices shouldn't be read as real.
- **One seed.** v3 is a single training run. The three-seed study on the same setup is in [accuracy_target.md](../accuracy_target.md).
- **Campus surges aren't learned.** Melbourne's training data has no campus paths, and the hourly features don't know a timetable. The university-term flag carries semester rhythm only (core rule 10). This matters most for NEU.
- **Ice isn't learned.** Melbourne never freezes. Boston winters are outside the training data, and the model has no ice rule.
- **Seasons come from physical quantities.** Temperature and sun elevation replace calendar month so the model can be applied in the northern hemisphere. Whether those relationships hold in Boston isn't tested.
- **Sensor placement.** Training sensors are mostly busy CBD streets. Expect uncalibrated predictions in quieter areas to be too high.
- **The Metro Tunnel opening (30 November 2025)** changed flows near the UniMelb edge. The portable model has no tunnel feature, so its post-opening scores there reflect that gap.
- **Monitoring.** The champion is scored each Monday on the holdout precincts' newest counts, and a sustained rise of more than 20% triggers a retrain ([monitoring.md](../monitoring.md)).

## Reproducing

```bash
# Data and features (DVC data pulled first)
.venv/bin/python -m src.features.training_frame

# Train, select, gate (needs the MLflow service: docker compose up -d mlflow)
.venv/bin/python -m src.models.flow.train
.venv/bin/python -m src.models.flow.select
.venv/bin/python -m src.models.flow.registry --check

# Or trigger the stoa_train DAG in Airflow, which also registers and publishes

# The holdout breakdown and the New York test from the served release
.venv/bin/python -m src.analysis.holdout_precincts --release <release dir> --out <dir>
.venv/bin/python -m src.models.flow.transfer_nyc --model-uri <release>/portable/model
```

Each MLflow run records the git commit, the DVC version of each data folder and the training frame's spec. The registered version points at its run, so any number above can be traced from the registry to the commit and data version ([experiment_tracking.md](../experiment_tracking.md)). The New York settings are in `configs/transfer.yaml`.

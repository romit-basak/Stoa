# Model card: flow model, rich variant (`stoa-flow-rich` v4)

The rich flow model predicts the hourly number of pedestrians on a path segment in Melbourne, with an 80% interval. It uses every feature the training frame has, including layers that only the City of Melbourne publishes. It is the model behind Melbourne predictions in the API, the planning agent and the store-siting view. The portable variant, for other cities, has [its own card](flow_portable.md).

The structure follows Mitchell et al., "Model Cards for Model Reporting" (2019). Every number comes from a tracked document, named under each table. Some of those documents are on branches waiting to merge for the submission; the branch is given where that applies.

## Model details

| | |
|---|---|
| Registered model | `stoa-flow-rich`, version 4, alias `champion` |
| Serving release | `rich-v4_portable-v3_t0a0bad2d` (with `stoa-flow-portable` v3) |
| Trained | 30 November 2026, by the `stoa_train` DAG on the team's GCP VM (code `9e5e456`) |
| MLflow run | `4d7fe2178cf94d4ea8230cf972fd976a`, experiment `stoa-flow` |
| Training counts | 1 May 2009 to 29 November 2026 (Melbourne dates) |
| Data version | `b76c8073` (`stoa.dvc.processed`, the VM's DVC version, named by the release) |
| Algorithm | LightGBM with a Poisson objective for the mean; LightGBM quantile models at 0.1 and 0.9 for the interval, widened by margins fitted on out-of-fold misses (conformalized quantile regression) |
| Size | 400 trees per model; 163 features in, 146 used by the mean model |
| Hyperparameters | `num_leaves` 94, `learning_rate` 0.1324, `min_child_samples` 130, `colsample_bytree` 0.5141, `reg_lambda` 4.526, `subsample` 0.8 (the values in `configs/models.yaml`, from the 12 November tuning search) |
| What is registered | One MLflow pyfunc bundle (`src/models/flow/bundle.py`): the mean model, both quantile models and the interval margins. `predict(features)` returns `predicted`, `lower` and `upper` |
| Code | `src/models/flow/` (train, select, registry, bundle); features in `src/features/` |
| Code licence | No licence file in the repository yet. Dependencies are permissive (MIT, BSD, Apache) by project rule, because the API image may be distributed |
| Earlier versions | v1 (16 November, unbuffered folds), v2 (16 November, buffered, never promoted), v3 (22 November, replaced by v4) |

Sources: README "The current champions" (branch `romit/model-docs`); [model_report_rich_v4.md](../reports/model_report_rich_v4.md) (branch `romit/nyc-claims`); [holdout_precincts.md](../holdout_precincts.md) (branch `romit/holdout-calibration-analysis`); [flow_model.md](../flow_model.md).

## Intended use

- **Users:** city and campus planners, event organisers looking at outdoor approach streets, and store owners comparing candidate sites in Melbourne.
- **Uses:** the expected hourly volume on any Melbourne segment, the base prediction for what-if scenarios (closures, new entrances, event days), and hourly pass-by at a candidate storefront.
- **Best with local counts.** Most of the remaining error is each place's overall level. A few weeks of counts at or near a site set that level (calibration), and the model supplies the daily and weekly shape.

## Out of scope

- **Crowd safety.** Predictions and anything built on them are planning guidance. They never certify that a crowd is safe (core rule 7).
- **Venue interiors.** The model covers outdoor streets and paths only.
- **Other cities.** The rich model depends on City of Melbourne layers that other cities don't have. Use the portable model elsewhere, and read its card first.
- **Absolute counts in a new area without calibration.** On the held-out precincts the model over-predicts 13 of 14 sensors, by up to about three times.
- **Store visits.** Counts are passers-by. Exposure scores are visible impressions, not customers (core rule 8).
- **Amenity what-ifs as forecasts.** Shops open where people already walk, so amenity features partly reflect traffic instead of causing it. Adding or removing a shop or café in a scenario is rough guidance (core rule 8).
- **Short closures taken at face value.** The model reads a less connected network as a less walked one, so around a closure the area loses more walks than the closed path carried. The agent's runtime holds trips fixed around a closure for this reason ([closures.md](../../features/closures.md)).

## Training data

| Source | Use | Licence |
|---|---|---|
| City of Melbourne Pedestrian Counting System | Labels: hourly counts at 104 training sensors | CC BY 4.0 |
| OpenStreetMap | Walking network, network metrics, amenities, opening hours | ODbL |
| City of Melbourne layers (CLUE land use, business establishments, canopy, footpath steepness survey, network) | Rich-only features | CC BY 4.0 |
| Terrain (Geoscience Australia 5 m DEM) and land cover (ESA WorldCover) | Slope, shade, surface | CC BY 4.0 |
| ERA5 weather via Open-Meteo | Hourly temperature, rain and related features | CC BY 4.0; free API tier is non-commercial |
| `holidays` package and `configs/calendars/` | Public holidays, school and university terms | MIT; dates are facts |
| AFL fixtures (Squiggle) and attendance (AFL Tables) | Event features | Facts, credited |

- **Rows:** 2,000,000 sampled sensor-hours from the fold sensors. 14 sensors in three held-out precincts, with their neighbours, are never trained on.
- **Features:** every column's role and portability is declared in `src/features/schema.py`. The groups are network structure (Space Syntax style metrics on the OSM graph), amenities within network walking distance with an "open now" variant, slope and shade, weather, time of day and day of week, calendars, event proximity, and the Melbourne-only layers above (including `post_metro_tunnel` and recent station distance).
- **What is excluded:** no sensor IDs, location IDs or raw coordinates, and no calendar month or day of year; physical quantities such as temperature and sun elevation stand in for season (core rule 9). No personal or individual-level data of any kind (core rule 6).

Sources: [data_licenses.md](../../data_licenses.md); [training_frame.md](../../features/training_frame.md); [model_report_rich_v4.md](../reports/model_report_rich_v4.md).

## Evaluation data and splits

- **Location folds.** Sensors within 200 m of each other share a group, and five folds hold out whole groups. The folds are buffered: each test sensor's neighbours are dropped from training, so a model can't lean on the sensor next door (core rule 2). Each sensor's first 28 days are left out of scoring, so the calibrated scores use the same hours.
- **Holdout precincts.** The UniMelb edge (3 sensors on Swanston St), Carlton (5) and North Melbourne (6) are in no fold and are scored once per training run, after selection. The UniMelb edge is split at the Metro Tunnel opening (30 November 2025).
- **Event days** are scored separately from other days.
- **Baselines** are scored on the same folds: Space Syntax metrics with calibration, and shortest-path betweenness.

## Metrics

- **log MAE:** mean absolute error on log1p(count). The headline metric and the registry gate.
- **WAPE:** total absolute error over total count. Used for the bias slices.
- **80% interval coverage:** the share of counts inside the widened 10 to 90% interval.
- **Rank correlation across sensors**, uncalibrated and calibrated.

## Results

### Overall

| | Rich v4 |
|---|---|
| log MAE, location folds | 0.881 |
| Space Syntax log MAE, same folds | 1.023 |
| Below Space Syntax (gate: 10%) | **13.8%** |
| Below betweenness (1.090) | 19.1% |
| WAPE, location folds | 0.639 |
| WAPE calibrated to 28 days of each sensor's counts | 0.419 |
| Sensor rank correlation, uncalibrated / calibrated | 0.54 / 0.95 |
| 80% interval coverage, location folds (gate: 0.75 to 0.85) | 0.775 |
| log MAE, event days / other days | 0.911 / 0.876 |
| log MAE after the Metro Tunnel opened | 0.850 |
| Worst slice (quiet sensors), times overall WAPE (gate: 2.25) | 1.72 |

Source: README "The current champions" (branch `romit/model-docs`).

**Against the original target.** The team's first target was 15% below Space Syntax. On 16 November 2026 it lowered the gate to 10%, because no fair attempt reached 15%: across three seeds of the buffered run the rich model was 14.3% to 15.5% below (mean 14.8%), and resampling the spatial groups puts each run's gain at roughly 5% to 25%. The write-up reports the 15% target as missed. Source: [accuracy_target.md](../accuracy_target.md).

### Holdout precincts (within-Melbourne transfer)

| | Rich v4 |
|---|---|
| log MAE, holdout precincts | 0.883 |
| Space Syntax log MAE, holdout precincts (refitted) | 1.251 |
| WAPE, holdout precincts | 0.850 |
| 80% interval coverage, holdout precincts | 0.658 |
| The same before widening | 0.315 |

log MAE by precinct, uncalibrated and calibrated on 1 or 2 of the precinct's sensors (mean over every choice):

| Precinct | Period | None | 1 sensor | 2 sensors | Interval coverage |
|---|---|---|---|---|---|
| Carlton | all | 0.855 | 0.971 | 0.934 | 0.824 |
| North Melbourne | all | 0.905 | 0.654 | 0.636 | 0.614 |
| UniMelb edge | before the Metro Tunnel opening | 0.908 | 0.834 | 0.827 | 0.443 |
| UniMelb edge | after the opening | 0.940 | 0.670 | 0.659 | 0.321 |

Source: [holdout_precincts.md](../holdout_precincts.md) (branch `romit/holdout-calibration-analysis`).

- The model does about as well in these precincts as on unseen sensors in the training area (0.883 against 0.881).
- It over-predicts 13 of the 14 holdout sensors, the quietest most, by 1.2 to 3.2 times.
- Calibrating on one or two local sensors helps where the sensors share an offset (North Melbourne, the UniMelb edge after the opening). It hurts in Carlton, where one sensor is under-predicted and the rest over-predicted.
- Once a precinct is calibrated, Space Syntax does about as well in Carlton, North Melbourne and the UniMelb edge after the opening.
- The intervals are too narrow away from the training area. Read them as a lower bound on the uncertainty there.

### Bias slices

On the buffered run of 15 November (the same parameters as v4, seed 7), six groups had a clearly higher WAPE than overall (0.632):

| Group | WAPE | Ratio to overall | Sensors |
|---|---|---|---|
| Quiet sensors | 1.08 | 1.70 | 29 |
| Southbank | 0.83 | 1.29 | 6 |
| Low amenity | 0.74 | 1.15 | 33 |
| Public holidays | 0.70 | 1.10 | 103 |
| Night | 0.69 | 1.07 | 104 |
| Carlton | 0.78 | 1.22 | 1 |

Source: [model_bias.md](../../bias/model_bias.md). These slices were not recomputed for v4; its worst slice, quiet sensors at 1.72 times overall WAPE, is from the run's own metrics (table above).

- **Mitigation chosen: calibration.** Scaling each sensor to its first 28 days of counts halved the quiet sensors' error (1.08 to 0.57) and cut overall WAPE from 0.632 to 0.420.
- **Reweighting was rejected.** Sensor-equal weights lowered the worst slice from 1.70 to 1.56 but raised log MAE by 4%.
- **Quiet streets without local counts** can be off by more than their own volume. Rankings and changes under a scenario hold up better there than absolute counts.

### Outside Melbourne

Not evaluated for the rich model, which needs Melbourne-only layers. The cross-city test uses the portable model ([flow_portable.md](flow_portable.md)).

## Caveats

- **Few sensors behind the transfer numbers.** The holdout precincts have 3, 5 and 6 sensors, so their scores describe those 14 sensors, not precincts in general. Differences under about 0.1 log MAE between precincts or calibration choices shouldn't be read as real.
- **One seed.** v4 is a single training run. The three-seed study on the same parameters is in [accuracy_target.md](../accuracy_target.md).
- **The Metro Tunnel opening (30 November 2025) is a structural break.** The model has a `post_metro_tunnel` feature, and results are split at the date. One year at three sensors can't separate a tunnel effect from ordinary year-to-year change.
- **Campus surges aren't learned.** The training data has no interior campus paths, and the university-term flag carries semester rhythm only, not class-change surges (core rule 10).
- **Ice isn't learned.** Melbourne never freezes, so any ice effect would have to be a labelled hand-set rule. The flow model has none.
- **Sensor placement.** Training sensors are mostly busy CBD streets. Expect uncalibrated predictions in quieter areas to be too high.
- **Monitoring.** The champion is scored each Monday on the holdout precincts' newest counts. A rise of more than 20% over its training-time holdout error, two weeks running, triggers a retrain. The thresholds were backtested on v3, not v4 ([monitoring.md](../monitoring.md), branch `romit/model-docs`).

## Reproducing

```bash
# Data and features (DVC data pulled first)
.venv/bin/python -m src.features.training_frame

# Train, select, gate (needs the MLflow service: docker compose up -d mlflow)
.venv/bin/python -m src.models.flow.train
.venv/bin/python -m src.models.flow.select
.venv/bin/python -m src.models.flow.registry --check

# Or trigger the stoa_train DAG in Airflow, which also registers and publishes

# The holdout breakdown from the served release
.venv/bin/python -m src.analysis.holdout_precincts --release <release dir> --out <dir>
```

Each MLflow run records the git commit, the DVC version of each data folder and the training frame's spec. The registered version points at its run, so any number above can be traced from the registry to the commit and data version ([experiment_tracking.md](../experiment_tracking.md)).

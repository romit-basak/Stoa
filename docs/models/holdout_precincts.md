# Holdout precincts: the within-Melbourne transfer test

Three precincts are held out whole, with their neighbours, so no model trains on them (`docs/PROJECT_CONTEXT.md` section 7.1, CLAUDE.md core rule 2). They are unlike the CBD sensors most of the training data comes from. `select` scores them once per training run, after the model is chosen. This page reports those scores for the current champions, `stoa-flow-rich` v4 and `stoa-flow-portable` v3 (release `rich-v4_portable-v3_t0a0bad2d`), and adds a breakdown by sensor and by choice of calibration sensor.

**Short version.** The rich model does about as well on the holdout precincts as on unseen sensors in the training area (log MAE 0.883 against 0.881). The portable model loses more (0.996 against 0.879), mostly in North Melbourne and at the UniMelb edge. Both models over-predict 13 of the 14 holdout sensors, by up to three times, so most of the error is in the level. Calibrating on one or two of a precinct's sensors removes much of it in North Melbourne but not in Carlton, where one sensor is under-predicted and the rest over-predicted. Once a precinct is calibrated, the Space Syntax baseline does about as well as the learned models in Carlton, North Melbourne and the UniMelb edge after the Metro Tunnel opening; the learned models stay well ahead only at the UniMelb edge before it. The 80% intervals cover 66% (rich) and 59% (portable) of holdout hours. With 3, 5 and 6 sensors per precinct, these numbers describe these 14 sensors, not precincts in general.

## The test

| Precinct | Sensors | Counts from |
|---|---|---|
| UniMelb edge | 42 (Grattan St-Swanston St), 43 (Monash Rd-Swanston St), 44 (Tin Alley-Swanston St) | 2015 |
| Carlton | 31, 37, 50 (Lygon St), 46 (Pelham St), 54 (Lincoln-Swanston) | 2013 to 2018 |
| North Melbourne | 70, 87 (Errol St), 86 (Queensberry St-Errol St), 76, 85, 180 (Macaulay Rd) | 2020 to 2025 |

The sensor lists are in `configs/bias.yaml` (`holdout_precincts`). The UniMelb edge sensors sit on Swanston St at the campus boundary, so they are campus-like, not campus paths. Each precinct is scored three ways, always on the hours after each sensor's first 28 days (`evaluate.scored_mask`):
- **uncalibrated:** the model's predictions as they are;
- **calibrated on 1 or 2 sensors:** one scale, counts over predictions on the chosen sensors' first 28 days within the part being scored, applied to the precinct's other sensors. The score is the mean over every choice of 1 (or 2) sensors;
- the UniMelb edge is scored before and after the Metro Tunnel opening (2025-11-30) separately, as two parts.

Two things about the calibration matter for reading the tables:
- **The scale comes from each sensor's first 28 days, often years before the hours it is scored on.** For Carlton and the UniMelb edge before the opening, those days fall in 2013 to 2018. The test asks whether a short count at one sensor, taken once, sets the level of its neighbours for years afterwards.
- **After the Metro Tunnel opening, the UniMelb edge is calibrated on its first 28 days after the opening** (from 30 November to late December 2025), and scored on all its post-opening hours, those 28 days included for the sensors not chosen. Those days fall in the university's summer break, when the model over-predicts the campus most: the scales are 0.18 to 0.37 (rich 0.22 to 0.34), against a post-opening over-prediction of about 2 times. `select.holdout_scores` in the training runs still uses each sensor's first 28 days overall, which for this part are all in 2015, so the runs' logged tables leave it uncalibrated (scale 1). The per-part rule is in `src.analysis.holdout_precincts`; the same change to `select.py` is held on the branch `romit/holdout-calibration-select` until after the submission, because changing `select.py` starts a retrain.

`log_mae_cv_cal` on the location folds is not the same calibration: there each sensor is scaled to its own first 28 days. It is a best case for local counts and is not comparable with the precinct numbers below.

## Where the numbers come from

- **The precinct tables and the run's metrics** come from the champions' own MLflow runs: `selection/holdout_precincts.csv`, `selection/ranking.csv` (the cross-validation and Space Syntax scores) and `model_report.md`, read from the MLflow artifact store (`gs://stoa-dvc-data/mlflow-artifacts/2/<run id>/artifacts/`). Rich v4 is run `4d7fe2178cf94d4ea8230cf972fd976a` (trained 30 November 2026, counts to 29 November). Portable v3 is run `5652ec10fe9c4f17ad9d690c3dde47d7` (trained 22 November, counts to 21 November). They come from different training runs.
- **Everything else** (the spread over calibration sensors, the per-sensor and per-precinct breakdowns, the interval coverage per precinct, `coverage80_raw_holdout` and Space Syntax on the holdout precincts) was recomputed with the release's own model bundles by `python -m src.analysis.holdout_precincts`. It calls `select.holdout_scores` and `select.holdout_coverage`, and checks that its per-choice scores average to theirs on every part except the UniMelb edge after the opening, where the calibration rules differ (see "The test").
- **Data for the recomputation:** the local training frame, `data/processed.dvc` md5 `961075e6`, with the Melbourne feature tables replaced by the release's copies. Its counts end on 2026-11-20 03:00 (Melbourne). The release names data version `b76c8073` (`stoa.dvc.processed`), which is the VM's and isn't in git. **The local data is therefore not the release's version:** it lacks the last 9 days of counts the rich run had, and the last day of the portable run's. As a check, the recomputed precinct tables match the logged ones to within 0.0004 log MAE everywhere except the UniMelb edge after the opening, where those missing days fall (0.007 lower for rich, 0.001 for portable). Overall holdout log MAE is 0.8830 recomputed against 0.8832 logged (rich) and 0.9958 against 0.9959 (portable).
- **Space Syntax on the holdout precincts** isn't part of the run. It was refitted for this page: the `baseline_space_syntax` rung (`baselines.NetworkBaseline`) fitted on the same 2 million rows of fold sensors as the final model (`data.final_rows`, seed 7), then scored by `holdout_scores`. It uses network features only, so it is the same for both variants.

## Results

### Overall

| | Rich v4 | Portable v3 |
|---|---|---|
| log MAE, location folds (`log_mae_cv`) | 0.881 | 0.879 |
| log MAE, holdout precincts (`log_mae_holdout`) | 0.883 | 0.996 |
| Space Syntax log MAE, location folds | 1.023 | 1.023 |
| Space Syntax log MAE, holdout precincts (refitted) | 1.251 | 1.251 |
| Below Space Syntax, location folds | 13.8% | 14.0% |
| Below Space Syntax, holdout precincts | 29.4% | 20.4% |
| WAPE, location folds (`wape_cv`) | 0.639 | 0.634 |
| WAPE, holdout precincts (`wape_holdout`) | 0.850 | 1.004 |
| 80% interval coverage, location folds (`coverage80_cv`) | 0.775 | 0.779 |
| 80% interval coverage, holdout precincts (`coverage80_holdout`) | 0.658 | 0.590 |
| The same before widening (`coverage80_raw_holdout`, recomputed) | 0.315 | 0.206 |

Both models are further ahead of Space Syntax on the holdout precincts than on the folds, mostly because Space Syntax does badly at the UniMelb edge (log MAE 1.63 before the opening).

### By precinct: log MAE

From the runs' `holdout_precincts.csv`. "None" is uncalibrated; "1" and "2" are the mean over every choice of 1 or 2 calibration sensors.

| Precinct | Period | Sensors | Rich: none | 1 | 2 | Portable: none | 1 | 2 |
|---|---|---|---|---|---|---|---|---|
| Carlton | all | 5 | 0.855 | 0.971 | 0.934 | 0.896 | 0.932 | 0.901 |
| North Melbourne | all | 6 | 0.905 | 0.654 | 0.636 | 1.164 | 0.717 | 0.676 |
| UniMelb edge | before the opening | 3 | 0.908 | 0.834 | 0.827 | 1.014 | 0.930 | 0.907 |
| UniMelb edge | after the opening | 3 | 0.940 | 0.670 | 0.659 | 1.022 | 0.753 | 0.717 |

The calibrated figures after the opening are recomputed with the per-part rule (see "The test"); the runs' logged tables have them uncalibrated, at 0.938 and 0.934 (rich) and 1.020 and 1.015 (portable).

### By precinct: WAPE

| Precinct | Period | Rich: none | 1 | 2 | Portable: none | 1 | 2 |
|---|---|---|---|---|---|---|---|
| Carlton | all | 0.841 | 1.204 | 1.041 | 0.857 | 0.992 | 0.889 |
| North Melbourne | all | 0.894 | 0.563 | 0.528 | 1.422 | 0.660 | 0.583 |
| UniMelb edge | before the opening | 0.806 | 0.773 | 0.759 | 1.018 | 1.006 | 0.901 |
| UniMelb edge | after the opening | 1.197 | 0.521 | 0.502 | 1.280 | 0.572 | 0.534 |

### How much the calibration sensor matters

The tables above average over every choice of calibration sensor. The spread over those choices (recomputed; median and range of log MAE):

| Precinct | Calibrated on | Choices | Rich: median | range | Portable: median | range |
|---|---|---|---|---|---|---|
| Carlton | 1 | 5 | 0.811 | 0.774 to 1.613 | 0.821 | 0.739 to 1.482 |
| Carlton | 2 | 10 | 0.855 | 0.715 to 1.291 | 0.844 | 0.661 to 1.321 |
| North Melbourne | 1 | 6 | 0.619 | 0.513 to 0.916 | 0.670 | 0.568 to 1.096 |
| North Melbourne | 2 | 15 | 0.600 | 0.513 to 0.848 | 0.637 | 0.564 to 0.924 |
| UniMelb edge, before | 1 | 3 | 0.697 | 0.661 to 1.145 | 0.706 | 0.700 to 1.385 |
| UniMelb edge, before | 2 | 3 | 0.920 | 0.635 to 0.925 | 0.980 | 0.647 to 1.095 |
| UniMelb edge, after | 1 | 3 | 0.734 | 0.464 to 0.812 | 0.874 | 0.505 to 0.880 |
| UniMelb edge, after | 2 | 3 | 0.565 | 0.456 to 0.956 | 0.514 | 0.497 to 1.139 |

In Carlton and at the UniMelb edge, the choice of sensor moves the calibrated score more than calibrating does on average. In Carlton, calibrating on Lygon St sensor 31 multiplies the rich model's predictions by 2.5 and sends log MAE to 1.61; any other single sensor gives 0.77 to 0.87, around or below the uncalibrated 0.855. At the UniMelb edge before the opening, calibrating on sensor 43 alone makes things worse (rich 1.145), and on 42 or 44 better (0.66 to 0.70). After the opening it's the other way round: 43 alone gives the best score (rich 0.464), and the pair 42 and 44 the worst (0.956).

### By sensor (uncalibrated)

Recomputed. "Pred/count" is the sum of predictions over the sum of counts: above 1 means over-predicted.

| Precinct | Sensor | Mean count/h | Rich: pred/count | log MAE | Portable: pred/count | log MAE | Space Syntax: pred/count |
|---|---|---|---|---|---|---|---|
| Carlton | 31 | 239 | 0.66 | 0.72 | 0.82 | 0.71 | 1.23 |
| Carlton | 37 | 128 | 2.00 | 0.84 | 1.54 | 0.72 | 2.37 |
| Carlton | 46 | 80 | 3.16 | 1.44 | 3.48 | 1.66 | 3.76 |
| Carlton | 50 | 221 | 1.16 | 0.69 | 1.40 | 0.73 | 1.64 |
| Carlton | 54 | 143 | 1.41 | 0.67 | 1.82 | 0.83 | 2.00 |
| North Melbourne | 70 | 158 | 1.33 | 0.79 | 1.80 | 1.03 | 1.75 |
| North Melbourne | 76 | 64 | 3.21 | 1.33 | 3.77 | 1.50 | 3.15 |
| North Melbourne | 85 | 93 | 1.47 | 0.64 | 1.82 | 0.86 | 1.76 |
| North Melbourne | 86 | 60 | 2.83 | 1.12 | 4.45 | 1.48 | 4.70 |
| North Melbourne | 87 | 114 | 1.47 | 0.63 | 1.87 | 0.91 | 2.44 |
| North Melbourne | 180 | 61 | 1.68 | 0.81 | 2.60 | 1.20 | 1.78 |
| UniMelb edge, before | 42 | 197 | 1.79 | 0.97 | 2.16 | 1.13 | 2.98 |
| UniMelb edge, before | 43 | 159 | 1.24 | 0.75 | 1.19 | 0.76 | 2.54 |
| UniMelb edge, before | 44 | 77 | 2.20 | 1.02 | 2.50 | 1.17 | 4.46 |
| UniMelb edge, after | 42 | 168 | 2.64 | 1.24 | 2.84 | 1.37 | 3.50 |
| UniMelb edge, after | 43 | 168 | 1.47 | 0.62 | 1.29 | 0.58 | 2.44 |
| UniMelb edge, after | 44 | 83 | 2.37 | 0.92 | 2.68 | 1.10 | 4.24 |

Every sensor but Lygon St 31 is over-predicted by both models. The worst are the quietest: Pelham St (46), Macaulay Rd (76) and Queensberry St (86), all under 80 people an hour, predicted at 170 to 280. The training sensors are mostly busier CBD sensors, which is the sensor placement bias in `docs/PROJECT_CONTEXT.md` section 7.1.

### Against Space Syntax, after calibration

Recomputed. Space Syntax is the hour-of-week profile plus a ridge on network metrics (`flow_model.md`), calibrated the same way.

| Precinct | Period | Space Syntax: none | 1 | 2 | Rich: none | 1 | 2 | Portable: none | 1 | 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| Carlton | all | 1.054 | 0.903 | 0.904 | 0.855 | 0.971 | 0.934 | 0.896 | 0.932 | 0.901 |
| North Melbourne | all | 1.180 | 0.655 | 0.617 | 0.905 | 0.654 | 0.636 | 1.164 | 0.717 | 0.676 |
| UniMelb edge | before the opening | 1.629 | 1.126 | 1.134 | 0.908 | 0.834 | 0.827 | 1.014 | 0.930 | 0.907 |
| UniMelb edge | after the opening | 1.546 | 0.654 | 0.631 | 0.940 | 0.670 | 0.659 | 1.022 | 0.753 | 0.717 |

Uncalibrated, both models beat Space Syntax in every precinct. Calibrated, they draw level with it or fall behind in Carlton and North Melbourne. Comparing the same choice of calibration sensor, rich beats Space Syntax in 0 of 5 single-sensor choices in Carlton and 4 of 6 in North Melbourne, in every choice at the UniMelb edge before the opening, and in 2 of 3 after it. Portable beats it in 2 of 5, 3 of 6, 2 of 3 and 1 of 3. Once a precinct's level is set from its own counts, the learned models add little over the hour-of-week profile in Carlton, North Melbourne and the UniMelb edge after the opening. Their lead there comes from the level they predict with no local counts. Space Syntax's uncalibrated error after the opening (1.546) falls to 0.654 when it is calibrated on one sensor, so its large miss at the UniMelb edge is mostly level too.

### Interval coverage by precinct

Recomputed, for the widened 10 to 90% interval the bundle serves (target 0.80).

| Precinct | Period | Rich | Portable |
|---|---|---|---|
| Carlton | all | 0.824 | 0.783 |
| North Melbourne | all | 0.614 | 0.531 |
| UniMelb edge | before the opening | 0.443 | 0.339 |
| UniMelb edge | after the opening | 0.321 | 0.254 |

Coverage is near 80% only in Carlton. Where the level is off by two or three times, the interval misses most hours: Macaulay Rd 76 has 9% of hours inside the rich interval. The margins that widen the interval are fitted on the location folds, whose level errors are smaller.

### The Metro Tunnel opening

The UniMelb edge has just under a year of counts after the opening (30 November 2025 to 19 November 2026 in the local data), 24,365 sensor-hours. Rich log MAE is 0.940 after the opening against 0.908 for all hours from 2015 to the opening, and 0.855 for the hours from January 2024 to the opening (a one-off check with the same scoring). Portable: 1.022, 1.014 and 0.968.

Most of the change is at Grattan St (42). After the opening the rich model predicts 443 people an hour there, against 352 before, while counts fell from 197 to 168. At 43 and 44 counts rose a little and the error fell. The "before" means span 2015 to 2025, COVID included, so treat that comparison as rough. One year at three sensors can't separate a Metro Tunnel effect from ordinary year-to-year change.

## What it says about within-city transfer

- **The rich model carries over to these precincts about as well as to unseen sensors in the training area** (0.883 against 0.881). The portable model doesn't: 0.996 against 0.879, with North Melbourne (1.164) and the UniMelb edge (1.014) behind. The Melbourne-only layers (CLUE jobs, business counts, canopy, the footpath survey) carry part of the transfer. The portable model is the one used outside Melbourne, so its 13% gap is the better guide to what to expect in a new area.
- **Most of the error is the level, and it leans one way.** 13 of 14 sensors are over-predicted, by 1.2 to 3.2 times (rich). In a quieter area than the CBD, expect uncalibrated predictions to be too high.
- **Calibrating on one or two local sensors helps when the precinct's sensors share an offset, and can hurt when they don't.** North Melbourne improves from 0.905 to 0.636 (rich, two sensors), and the UniMelb edge after the opening from 0.940 to 0.659, even though its calibration days fall in the summer break. Carlton gets worse on average (0.855 to 0.934), because one of its five sensors is under-predicted and the rest over-predicted.
- **After calibration, Space Syntax is as good in two of the three precincts, and at the UniMelb edge after the opening.** The learned models' advantage in these precincts is mostly the uncalibrated level, plus the UniMelb edge before the opening, where calibrated Space Syntax is still far off (1.13 against 0.83 for rich).
- **The intervals are too narrow away from the training area** (66% and 59% against 80%), and much too narrow at the UniMelb edge.

## How much weight these numbers can bear

- **Few sensors.** The precincts have 3, 5 and 6 sensors, 14 in all. Hours are many (about 900,000), but a sensor's hourly errors are strongly correlated, so the number that matters is the sensors. One sensor moves a precinct's score a lot: Pelham St (46) alone has log MAE 1.44, against 0.67 to 0.84 for Carlton's other four.
- **Overlapping choices.** The calibrated means average 3 to 15 choices that share sensors, so they aren't independent draws. Differences under about 0.1 between the two models in one precinct, or between calibrated and uncalibrated, shouldn't be read as real.
- **Different histories.** Carlton's sensors date from 2013 to 2018, North Melbourne's from 2020 to 2025 (sensor 180 only from April 2025). The precincts are scored on different years, so they aren't strictly comparable with each other.
- **Not campus.** The UniMelb edge is three sensors on Swanston St. It says nothing about paths inside a campus, or about class-change surges.
- **One run each.** These are single training runs on one seed. The rich v2 and v1 models scored 0.878 on the holdout precincts and the portable ones 1.017 ([accuracy_target.md](accuracy_target.md)), close to these.
- **Local data for the breakdown.** The recomputed tables use slightly older counts than the release (see "Where the numbers come from"). That shifts the UniMelb edge after the opening by up to 0.007 and everything else by under 0.001.

## Reproducing

```bash
# The logged tables, for any selected run (read-only)
gsutil cp gs://stoa-dvc-data/mlflow-artifacts/2/<run id>/artifacts/selection/holdout_precincts.csv .

# The breakdown, from a release folder with rich/ and portable/ (as the API downloads it),
# or from the registered champions without --release
.venv/bin/python -m src.analysis.holdout_precincts --release <release dir> --out <dir>
```

The script writes, per variant: `holdout_precincts.csv` (in the form `select` logs it, with the per-part calibration), `per_choice.csv` and `spread.csv` (each calibration choice and the spread), `per_sensor.csv`, `per_precinct.csv` (with interval coverage), the same for Space Syntax, and `summary.json`. Both variants take a few minutes on a laptop. The default output folder is `data/processed/analysis/holdout_precincts/`.

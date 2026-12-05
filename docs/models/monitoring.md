# Model decay monitoring

Once a flow model is serving, the city keeps changing. This check asks every week whether the serving model, the registry's `champion`, has got worse on the newest counts, and starts a retrain when it has. Code: `src/models/flow/monitor.py` and `src/models/flow/retrain_trigger.py`. Settings: `flow.monitor`, `flow.retrain_trigger` and `flow.gates.decay_margin` in `configs/models.yaml`. Schedule: the last tasks of `stoa_pipeline`, on Mondays.

## What it compares

The champion is scored on the **14 holdout sensors**, in the Carlton, North Melbourne and UniMelb edge precincts. These sensors never enter training, so the check needs no new test set. The score covers the latest 28 days of their counts, using only hours after the champion's training run started, so none of those hours can be in its training data.

The score is compared with the same model's `log_mae_holdout`, which `select` logged at training time:
- **The same sensors.**
- **The same metric:** log MAE of the mean prediction, with no per-sensor calibration, pooled over all rows.
- **The same rows rule:** each sensor's first 28 days are left out.

Only the hours are new, so a rise means the city changed, not the test. The other 104 sensors were in training: their error on new hours would look better than it is.

A backtest confirmed the measurement. Run on the champions' own data, the method gives exactly the logged values: 0.8804 for rich v3 and 0.9959 for portable v3, the champions when it ran (29 November 2026).

## The thresholds and why

The error moves from month to month even when nothing is wrong. To set the thresholds, we scored the champions of 29 November, rich v3 and portable v3, on every 28-day window of the holdout sensors, stepped weekly from 2013 to November 2026, and divided each window by the training-time value.

Rich v4 replaced rich v3 on 30 November. The thresholds are ratios to each model's own training-time value (0.8832 for rich v4), so they carry over, but the backtest wasn't rerun on v4. Rich v4 has the same parameters and features as v3 and 8 more days of counts, so the ratios should move little.

![28-day holdout log MAE over the training-time value, rich and portable](figures/decay_ratio_28d.png)

| Last 3 years (157 windows) | Rich, median | Rich, max | Portable, median | Portable, max |
|---|---|---|---|---|
| Outside the summer break (124) | 0.97 | 1.08 | 1.01 | 1.13 |
| Touching Dec 15 to Jan 31 (33) | 1.13 | 1.36 | 1.17 | 1.37 |

**Summer break.** Every year since 2015, windows that touch Dec 15 to Jan 31 jump to 1.2–1.4. The cause is the UniMelb edge: the model over-predicts the campus while it's empty (ratio 1.74 against 0.96 the rest of the year). A retrain doesn't fix that, so these windows are logged as `report_only` and never trigger one.

**Other big rises are real shifts the check should catch.** COVID lockdowns reached 1.5–1.6 (April 2020, the Stage 4 lockdown in Aug–Sep 2020), and the 2021 lockdowns 1.2–1.4. The Metro Tunnel opening shows no visible effect.

**Windows before 2020 aren't used.** Ratios of 0.6–0.85 there come from having only 1–8 holdout sensors, not from a better model.

The settings that follow from this:

| Setting | Value | Why |
|---|---|---|
| `max_increase` | 0.20 | No normal window in 3 years went above +8% (rich) or +13% (portable), so 20% gives 7–12 points of headroom. Over those 3 years it gives 0 false alarms in 124 windows (about 31 independent 28-day blocks) |
| `report_only` | Dec 15 to Jan 31 | Above |
| `summer_alert_ratio` | 1.45 | A summer window above this is still emailed: the worst summer in the backtest was 1.36 (rich) and 1.37 (portable) |
| `min_days` | 21 days with weather | With 14 days, the ratio moves by up to 0.07 from chance alone; with 21, by 0.04 |
| `min_sensors`, `min_sensor_share` | 12 of 14, each with half the window's hours | Dropping 2 sensors moves the ratio by up to 0.08. With only 10 sensors it moves by 0.13, most of the margin |
| every precinct present | all 3 | Losing a whole precinct moves the ratio by up to 0.17 |
| two checks in a row | 2 weeks | One bad week, such as a broken sensor, can't start a retrain on its own |
| `retrain_trigger.cooldown_days` | 14 | A retrain that can't beat the champion isn't repeated every week. Shared with any other monitor |
| `gates.decay_margin` | 0.05 | How much better on the recent window a decay retrain must be to replace the champion (below) |

**The window ends at the last day with weather.** Weather data comes about 5 days late. The newest rows already exist without it, and the model still predicts them, but not the way it was scored at training.

## What happens each week

The check is part of the nightly `stoa_pipeline`, after everything else, and runs on Mondays only:
1. **`check_decay`** runs `python -m src.models.flow.monitor`. It comes after `validate`, so it only runs on data that passed that night's checks. It scores both variants and logs one run each to the MLflow experiment `stoa-flow-monitor`: the window's log MAE, the training value, the change, and the days, sensors and hours. Each run is tagged with its status: `ok`, `decayed`, `report_only` or `skipped`. A chart of `increase` in that experiment shows the error over time.
2. **A variant that decayed this week and also in the previous week's check** asks for a retrain. It writes a request through `src/models/flow/retrain_trigger.py`. The team gets an email whenever a variant has decayed, and also for a summer window above `summer_alert_ratio`.
3. **`request_retrain`** is the one trigger every monitor shares, so a data-drift monitor can ask the same way. Two monitors asking on the same night start one retrain. It starts `stoa_train` only if a request was made that night and no training run or earlier trigger started in the last 14 days. Otherwise it exits with code 99, which Airflow shows as skipped. When it triggers, it emails the team, and **`retrain`** starts `stoa_train` with `reason` set to `decay` (or `drift`).
4. **`stoa_train`** retrains on the latest data and re-runs every gate. A new model replaces the champion if its all-years `log_mae_cv` is no worse (`champion_tolerance`).
   - All-years error barely moves when only the last few weeks changed. So **a run with reason `decay` gets a second comparison**: both models are scored on the same holdout rows, and the new one replaces the champion if it is at least `decay_margin` (5%) lower on the recent window and no worse on every holdout hour (`champion_tolerance`).
   - Runs for other reasons never use that path. The 10% gate against Space Syntax applies either way.
   - `registry.json` and `stoa_train`'s email record the reason and both comparisons. A failed comparison keeps the champion.

`stoa_train` also still runs monthly on its own schedule. The decay check is what can start a retrain sooner.

## Running it by hand

```bash
ops/vm/vm.sh tunnel                                  # the champions are in the VM's MLflow
.venv/bin/python -m src.models.flow.monitor          # check both variants, log and report
.venv/bin/python -m src.models.flow.monitor --variant rich
```

Stop the local Docker stack first: the tunnel needs port 5001. A run by hand isn't counted as the previous week's check: that has to be 5 to 10 days older.

To show a trigger in a demo, lower `max_increase` and `min_days` and run the check twice, a week apart. Or write a request with `retrain_trigger.request("decay", ...)` and run `python -m src.models.flow.retrain_trigger`. Put the settings back afterwards.

## Limits

- **The first live result is months away.** The current champions were trained on counts up to 29 November 2026 (rich v4) and 21 November 2026 (portable v3), so the first windows with 21 days of new counts and weather end in mid to late December. That falls in the summer break, and every 28-day window touches it until one starts on 1 February, so the first window that can trigger a retrain ends around 1 March 2027.
- **The backtest overlaps training time.** The champion trained on the other sensors over the same years. Truly new months may drift more, so treat +20% as a lower bound and recheck it after a few live months.
- **The sensor set has changed over time.** The full set of 14 holdout sensors has existed only since April 2025 (sensor 180), and the training-time value pools 2013–2026. If sensors are added or lost, the ratio's centre moves.
- **Two weeks in a row was a review decision, not backtested.** Because of it, a real shift is acted on a week later.
- **`decay_margin` (5%) is an initial value.** It hasn't been measured against the noise between two retrains on the same rows.
- **Not tested:** alarms per precinct. Data drift can use the shared trigger, but no drift monitor asks it yet.
- **The summer error deserves its own fix.** The academic-term features should be handling the UniMelb edge in the break, and they don't (ratio 1.74 there).

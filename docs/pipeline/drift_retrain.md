# Retraining on data drift

When the latest data has shifted from what the model learned from, `stoa_pipeline` starts
`stoa_train` by itself and emails the team why. This covers deployment guideline 5.3
(a threshold on data shift that triggers retraining) and the retraining notice in 5.5.

| | |
|---|---|
| Code | `src/pipeline/drift_trigger.py` |
| Settings | `retrain_trigger` in `configs/validation.yaml` |
| Pipeline tasks | `drift_decision` and `trigger_retrain` in `dags/stoa_pipeline.py`, after `dvc_push` |
| History | `data/processed/validation/melbourne/retrain_triggers.jsonl` |
| Tests | `tests/pipeline/test_drift_trigger.py` |

## Why a separate check

`validate` already scores each feature against the training reference
(`drift: against the training reference`), but as configured it can't see a shift in recent
data, for two reasons:

- The reference is the latest training frame, built from the same hourly table, so the check
  compares the data with itself. Every score in its report is 0.0. It catches a change in how
  features are built, which is what it was meant for.
- Even with an older reference, it scores every row back to 2009, so one new month barely
  moves the distribution.

A one-month window scored against all years has the opposite problem: calendar and season
features (school terms, sun elevation, exams, temperature) always look shifted, because one
month never looks like a whole year.

## How the shift is measured

The latest **28 days** are compared with **the same 28 days 52 weeks earlier**. That earlier
window is training data the model learned from, and 52 weeks keeps the weekdays, the season,
the school calendar and that time of year's events aligned, so they cancel out. What's left is
a real shift. 28 days is four whole weeks, so every weekday appears equally often in both
windows.

Each monitored feature, and the hourly count itself (on a log scale), gets a **population
stability index (PSI)**:

PSI = Σ (current share − reference share) × ln(current share / reference share)

summed over bins. A feature with many values is cut into 10 bins at the earlier window's
quantiles, so each bin holds about a tenth of it. A feature with 10 or fewer distinct values
(a yes/no flag such as `post_metro_tunnel`) is compared value by value instead; quantile bins
would put all of a flag's values in one bin and score a complete switch as 0. Empty shares get
a floor of 0.0001 so the logarithm stays finite. A feature needs at least 2,000 rows on each
side to get a score.

The rows are those a model may use (`eligible` in `src/features/training_frame.py`), read
from the hourly table, with only the columns the check compares, so it needs well under 1 GB
of memory.

## The thresholds

All in `retrain_trigger`, `configs/validation.yaml`:

| Setting | Value | Meaning |
|---|---|---|
| `window_days` | 28 | Length of the recent window |
| `lag_weeks` | 52 | How far back the comparison window is |
| `bins` | 10 | Quantile bins per feature |
| `min_rows` | 2000 | Rows needed on each side for a score |
| `psi_threshold` | 0.25 | A feature above this has drifted. 0.1 to 0.25 is usually read as a moderate shift and above 0.25 as a significant one |
| `target` | `pedestriancount` | The hourly count, scored on a log scale |
| `min_features` | 4 | Inputs that must drift together to retrain |
| `features` | weather (8), `slope_pct`, `elevation_m`, `post_metro_tunnel` | The inputs monitored. Slope and elevation change when a different set of sensors reports |
| `cooldown_days` | 14 | At most one drift retrain in this many days |

**Decision rule.** Retrain when the hourly count drifts, or when at least `min_features`
inputs drift, unless a drift retrain was triggered within `cooldown_days`. One drifting input
alone, such as an unusually windy month, isn't enough: the model already uses weather as an
input. The cooldown matters because retraining takes over an hour on the VM, and a lasting
shift would otherwise trigger it every day.

## What happens

1. `dvc_push` versions the day's data.
2. `drift_decision` runs `python -m src.pipeline.drift_trigger`. It scores the features,
   decides, and appends the decision (both windows, every score, the drifted features and the
   reason) to the history file, so drift can be followed over time.
3. **If it retrains:** it emails the team ("[Stoa] retraining triggered by data drift", with
   the windows and the drifted features) and exits 0, so `trigger_retrain` starts
   `stoa_train`. `stoa_train` retrains on the latest data, validates the new model, and only
   replaces the champion if it's better; otherwise the champion keeps serving. It emails the
   result when it finishes.
4. **If not:** it exits 99, which marks `trigger_retrain` as skipped. Nothing else changes.

On a fresh clone, `stoa_train` is paused, so a triggered run waits until someone unpauses it.

## Running it by hand

```bash
python -m src.pipeline.drift_trigger --dry-run   # decide and print; no record, no email
python -m src.pipeline.drift_trigger             # decide, record, and email if retraining
```

## Example: 16 October to 12 November 2026

Against 17 October to 13 November 2025:

| Feature | PSI | Reading |
|---|---|---|
| `post_metro_tunnel` | 18.4 | Every recent hour is after the tunnel opened (30 November 2025); none of last year's window was |
| `wx_apparent_temperature` | 0.45 | A different spring from last year |
| `wx_cloud_cover` | 0.45 | |
| `wx_temperature_2m` | 0.32 | |
| wind, rain, humidity, radiation | 0.04 to 0.10 | Stable |
| `slope_pct`, `elevation_m` | about 0.003 | The same sensors are reporting |
| `pedestriancount` | 0.0008 | The counts themselves haven't shifted |

Four inputs drifted, so the decision was to retrain. The Metro Tunnel is the real shift: only
about 11% of training rows are after the tunnel opened, but every hour the model now serves
is, and the training-period study found that newer data helps exactly those hours.

## Limits

- **The Metro Tunnel flag drifts only until early December 2026.** After that both windows
  are after the opening. The first retrain it triggers is the useful one.
- **Event and shade features aren't covered.** They're built in the training frame, not the
  hourly table this check reads.
- **No prediction drift yet.** The prediction API doesn't log its predictions, so their
  distribution can't be compared.
- **Accuracy (model decay) isn't measured here.** This step watches the inputs and the counts;
  a daily check of the champion's error on new counts would be the matching decay monitor.
- `validate`'s own reference could point at the champion's `frame_spec.json` instead of the
  latest frame (`drift.training_reference`), so its check compares new data with what the
  serving model saw.

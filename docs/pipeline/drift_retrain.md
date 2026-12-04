# Data-drift monitor

Every day, after the data is versioned, `drift_decision` compares the latest weeks with the
same weeks of earlier years. When the hourly counts themselves have drifted, it asks the
shared retrain trigger for a retrain. When only inputs have drifted, it emails an alert and
doesn't retrain. This covers deployment guidelines 5.2 (detecting data shift against the
training data) and, with the decay check, 5.3 (thresholds that trigger retraining). A second
check, [prediction drift](#prediction-drift), watches what the deployed API predicts and
only alerts.

| | |
|---|---|
| Code | `src/pipeline/drift_trigger.py` |
| Settings | `drift_monitor` in `configs/validation.yaml` |
| Pipeline task | `drift_decision` in `dags/stoa_pipeline.py`, upstream of `request_retrain` |
| Report | `data/processed/validation/melbourne/drift_report.json` (each run's scores and decision) |
| Tests | `tests/pipeline/test_drift_trigger.py` |

## Why a separate check

`validate` already scores each feature against the training reference
(`drift: against the training reference`), but as configured it can't see a shift in recent
data:

- The reference is the latest training frame, built from the same hourly table, so the check
  compares the data with itself. Every score in its report is 0.0. It catches a change in how
  features are built, which is what it was meant for.
- Even with an older reference, it scores every row back to 2009, so one new month barely
  moves the distribution.

A one-month window scored against all years has the opposite problem: calendar and season
features always look shifted, because one month never looks like a whole year.

## How the shift is measured

The latest **28 days** are compared with **the same 28 days in each of the three years
before** (52, 104 and 156 weeks earlier), pooled. Those weeks are training data the model
learned from. Whole years back keep the weekdays, the season, the school calendar and that
time of year's events aligned, so they cancel out, and pooling three years keeps one unusual
year from setting the bar. 28 days is four whole weeks, so every weekday appears equally
often.

Each monitored input, and the hourly count itself (on a log scale), gets a **population
stability index (PSI)**:

PSI = Σ (current share − reference share) × ln(current share / reference share)

summed over bins. A feature with many values is cut into 10 bins at the earlier weeks'
quantiles. A feature with 10 or fewer distinct values is compared value by value. Empty
shares get a floor of 0.0001 so the logarithm stays finite. A feature needs at least 2,000
rows on each side to get a score. The rows are those a model may use (`eligible` in
`src/features/training_frame.py`), and only the compared columns are read, so the check
needs well under 1 GB of memory.

## What is monitored, and what happens

A retrain can only fix some kinds of drift, so the two kinds lead to different actions:

| What drifted | What it means | What happens |
|---|---|---|
| **The hourly counts** (`pedestriancount`, PSI above 0.25) | People walk differently from what the model learned | Asks for a retrain: `retrain_trigger.request("drift", reason, out)` |
| **Only inputs** (3 or more above 0.25) | Different weather, or a different set of sensors reporting | An alert email, at most once every 7 days. No retrain: it can't change the weather, and the model already takes weather as an input |
| Fewer inputs, counts stable | Normal variation | Nothing |

The inputs are one column per quantity: temperature, precipitation, cloud cover, wind,
radiation and humidity, plus slope and elevation, which move when a different set of sensors
reports. `wx_rain` is left out (it equals `wx_precipitation`), and so is
`wx_apparent_temperature` (it follows temperature, humidity and wind). Calendar flags such as
`post_metro_tunnel` and `covid_period` aren't monitored: they drift by definition after their
date.

**The retrain itself** goes through the one trigger every monitor shares
(`src/models/flow/retrain_trigger.py`, [docs/models/monitoring.md](../models/monitoring.md)).
`request_retrain` runs after the decay check and this monitor. It starts `stoa_train` when a
request is fresh and no training run or earlier trigger started within 14 days, emails the
team why, and passes the reason to `stoa_train`. So the drift and decay monitors can never
both start training, and `stoa_train` still replaces the champion only with a better model.

**When a task fails.** `drift_decision` and `check_decay` wait for `build_dashboard`, but
run as long as `validate` passed (`all_done_min_one_success`), so a failed simulation or
dashboard doesn't silence them. `request_retrain` runs once both have finished, whatever
happened to them (`all_done`), so a failed monitor can't drop the other one's request. A
failed task still emails the team.

## The thresholds

All in `drift_monitor`, `configs/validation.yaml`:

| Setting | Value | Meaning |
|---|---|---|
| `window_days` | 28 | Length of the recent window |
| `years_back` | [1, 2, 3] | The earlier years whose same weeks are pooled as the reference |
| `bins` | 10 | Quantile bins per feature |
| `min_rows` | 2000 | Rows needed on each side for a score |
| `psi_threshold` | 0.25 | A feature above this has drifted. 0.1 to 0.25 is usually read as a moderate shift and above 0.25 as a significant one |
| `target` | `pedestriancount` | The counts: their drift asks for a retrain |
| `features` | 6 weather columns, `slope_pct`, `elevation_m` | The inputs monitored |
| `alert_min_inputs` | 3 | Inputs that must drift together for an alert |
| `alert_every_days` | 7 | At most one input alert in this many days |

The retrain cooldown isn't here: it's the shared trigger's (`flow.retrain_trigger` in
`configs/models.yaml`).

## Running it by hand

```bash
python -m src.pipeline.drift_trigger --dry-run   # score and decide; no report, request or email
python -m src.pipeline.drift_trigger             # also writes the report, and requests or alerts
```

## Prediction drift

The deployed API logs a summary of every prediction it makes, and `prediction_drift` checks
those summaries every day for a shift in what the model predicts. It only sends an alert.
This covers deployment guidelines 5.1 (monitoring the deployed model over time) and the
serving side of 5.2 (a shift in what the deployed model is asked and predicts; the monitor
above covers the data). With the uptime check and alert policies in
[docs/api/deployment.md](../api/deployment.md#logs-and-monitoring) it also covers 6.5 (logs
and monitoring after deployment).

| | |
|---|---|
| Code | `src/pipeline/prediction_drift.py`; the logs come from `src/api/prediction_log.py` |
| Settings | `prediction_drift` in `configs/validation.yaml` |
| Pipeline task | `prediction_drift` in `dags/stoa_pipeline.py`, after `build_dashboard`, beside `drift_decision`; nothing waits on it |
| Report | `data/processed/validation/melbourne/prediction_drift_report.json` |
| Tests | `tests/pipeline/test_prediction_drift.py`, `tests/api/test_prediction_log.py` |

**What the API logs.** Every `POST /predict`, `POST /storefronts/compare` and agent run
(`run_prediction`) writes one JSON line with `message` `prediction_summary`. It holds the
variant, the release (`STOA_RELEASE`), the model version, the site and the endpoint; the
number of rows, segments and hours; whether the scenario had closures or entrances
(`edited`); a histogram of log1p(predicted) in 22 fixed bins of 0.5 from 0 to 11; and the
means of log1p(predicted) and of log1p(upper) − log1p(lower). Values outside the edges count
in the end bins. It holds no request text, segment IDs, places or times.

**How the shift is measured.** The check reads the summaries of the last 35 days from Cloud
Logging. For each site and variant it takes the release now serving, sums the histograms of
the last **7 days**, sums those of the **28 days** before, and scores the two with the same
PSI as above (bins from the log, floor 0.0001). Records from other releases are left out on
both sides, so a new release starts its reference afresh: until it has served long enough
there is no score, and a new model is never flagged for differing from the old one. Each side
needs 2,000 predicted rows in at least 20 records. Scenario runs with closures or entrances
are skipped: they are what-ifs, and the check compares base forecasts.

**Why it only alerts.** The predictions follow the queries. A week of storefront checks on
quiet side streets, or of dashboard users looking at the CBD at night, moves the histogram
with no change in the model or in how people walk. So the email names the drifted variants
with their PSI and mean log prediction before and after, and asks to check what was queried
before reading it as decay. Retraining stays with the two checks that compare against
measured counts: the data-drift monitor above and the decay check
([docs/models/monitoring.md](../models/monitoring.md)).

| Setting | Value | Meaning |
|---|---|---|
| `histogram` | 0 to 11, width 0.5 | The bins the API logs in. Entries logged with other bins are skipped |
| `window_days` | 7 | The recent window, ending at the start of today (UTC) |
| `reference_days` | 28 | The window before it |
| `min_rows`, `min_requests` | 2000, 20 | Needed on each side for a score |
| `psi_threshold` | 0.25 | Above this, a variant has drifted |
| `skip_edited` | true | Leave out runs with closures or entrances |
| `alert_every_days` | 7 | At most one alert in this many days |
| `project`, `service` | `stoa-511822`, `stoa-api` | Where the logs are (`STOA_GCP_PROJECT` and `STOA_API_SERVICE` override them) |

**Access.** The check reads the logs through the Logging API with the Airflow containers'
credentials (the `stoa-airflow-dvc` key), which need `roles/logging.viewer`;
`ops/gcp/monitoring_setup.sh` grants it. Without credentials or the role it exits 99 and
Airflow shows it as skipped. It reads Cloud Logging, so it runs with `all_done`: a failed
data step doesn't stop it.

```bash
python -m src.pipeline.prediction_drift --dry-run   # read, score and decide; no report or email
python -m src.pipeline.prediction_drift             # also writes the report and alerts
```

## Limits

- **Event and shade features aren't covered.** They're built in the training frame, not the
  hourly table this monitor reads.
- **Prediction drift only alerts.** The check below can't tell a model that went wrong from
  users who asked different questions, so it never retrains on its own.
- **Count drift isn't confirmed by the decay check yet.** Both feed the same trigger and
  cooldown; requiring the champion's error to have risen as well would stop a count shift
  the model already handles from asking for a retrain.
- `validate`'s own reference could point at the champion's `frame_spec.json` instead of the
  latest frame (`drift.training_reference`).

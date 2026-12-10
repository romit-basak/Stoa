# Stoa
  
**Live demo (Explore):** [https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore). Pick Melbourne, Boston or Manhattan, or draw a box anywhere, then run an ordinary day, an event or store siting from the presets. Recorded replays of the case studies, which play without live calls: [Red Sox](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore?replay=redsox-2026-09-22), [Boston Marathon](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore?replay=boston-marathon-2026), [Melbourne store siting](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore?replay=melbourne-store-siting).

Stoa predicts where people walk, how many, and when, on every path of a site. Planners can test a change ("close this path", "add an entrance", "it's game day") before building it, and store owners can see the hourly pass-by at a candidate storefront and how many of those people can see it.

We train on the City of Melbourne's pedestrian sensors: 118 sensors, hourly counts from 2009 to today, 7.4 million sensor-hours. This repo holds two pipelines, both run by Airflow in Docker:
- **The data pipeline** (`stoa_pipeline`) pulls those counts and everything around them (weather, calendars, the street network, terrain), turns them into one clean hourly table, checks it, measures bias in it, and versions it.
- **The model pipeline** (`stoa_train`) trains the flow model on that versioned data, picks the best candidate on accuracy and bias, validates it on sensors and whole precincts it never saw, checks it against gates, and registers it in MLflow with promotion and rollback. See [The model pipeline](#the-model-pipeline).

IE7374 MLOps, Northeastern University, Fall 2026. *Formerly DesireLine.*

**Team:** Romit Basak · Arshmehar Kaur · Bimbasri Paduru · Puneet Singh Puri · Shubham Madhusudan Hadawle

## Where each requirement lives

### Data pipeline

| Course requirement | Where to look |
|---|---|
| Data acquisition | `src/ingest/`, sources listed in `configs/data.yaml`. See [Running steps by hand](#running-steps-by-hand) |
| Preprocessing and features | `src/features/`. Steps in [Preprocessing](#preprocessing); the hourly table is described in [docs/features/counts_hourly.md](docs/features/counts_hourly.md), the street features in [docs/features/osm_features.md](docs/features/osm_features.md) and [docs/features/segment_context.md](docs/features/segment_context.md), and the training frame in [docs/features/training_frame.md](docs/features/training_frame.md). Every column is declared in `src/features/schema.py` |
| Airflow DAG | `dags/stoa_pipeline.py`, plus four smaller DAGs. See [The pipeline](#the-pipeline) |
| Data versioning (DVC) | `data/*.dvc`, `dvc.yaml`, `dvc.lock`. See [Data versioning with DVC](#data-versioning-with-dvc) |
| Schema and statistics | `src/pipeline/validate.py`, `configs/schemas/counts_hourly.yaml`. See [Validation, anomalies and alerts](#validation-anomalies-and-alerts) |
| Anomaly detection and alerts | Same section; every check is listed in [docs/pipeline/validation.md](docs/pipeline/validation.md) |
| Logging and error handling | [Logging and error handling](#logging-and-error-handling) |
| Bias detection and mitigation | `src/bias/`. Summary in [Bias detection and mitigation](#bias-detection-and-mitigation), full write-up in [docs/bias/bias_slicing.md](docs/bias/bias_slicing.md) |
| Pipeline optimization (Gantt) | [Pipeline optimization](#pipeline-optimization) |
| Tests | `tests/`, which mirrors `src/`; CI in `.github/workflows/`. See [Tests and lint](#tests-and-lint) |
| Reproducibility | [Quickstart](#quickstart) |
| Folder structure | [Repository layout](#repository-layout) |
| Code style (PEP 8) | `pyproject.toml` (ruff settings). See [Tests and lint](#tests-and-lint) |

### Model pipeline

Numbers in the first column are the sections of the model development guidelines.

| Course requirement | Where to look |
|---|---|
| 2.1, 8.2 Loading data from the data pipeline | `src/models/flow/data.py`. See [Loading the data](#loading-the-data) |
| 2.2, 8.3 Training and selecting the best model | `src/models/flow/train.py`, `candidates.py`, `baselines.py`, `select.py`. See [Models, and how the best one is chosen](#models-and-how-the-best-one-is-chosen) |
| 2.3, 8.4 Validation on held-out data | `src/models/flow/evaluate.py`, `select.py`. See [Validation](#validation) and [Results](#results) |
| 2.4, 2.5, 6.1, 6.2, 8.5 Bias detection with slicing (Fairlearn), and the code that checks it | `src/models/flow/select.py` (`bias_check`), slices from `src/bias/slices.py` and `configs/bias.yaml`. See [Bias in the model](#bias-in-the-model) |
| 6.3, 6.4 Bias mitigation, documented with its trade-offs | `src/models/flow/mitigate.py`; [docs/bias/model_bias.md](docs/bias/model_bias.md) |
| 8.6 Model selection after the bias check | `select.py` (`select_variant`). See [Models, and how the best one is chosen](#models-and-how-the-best-one-is-chosen) |
| 2.6, 8.7 Pushing the model to a registry | `src/models/flow/registry.py`, `bundle.py`: the MLflow model registry, which on the team's GCP VM keeps its model files in Cloud Storage. See [Registry, promotion and rollback](#registry-promotion-and-rollback) |
| 3 Hyperparameter tuning (search space and process) | `src/models/flow/tune.py`. See [Hyperparameter tuning](#hyperparameter-tuning) |
| 4 Experiment tracking | `src/models/tracking.py` and the `mlflow` service. See [Experiment tracking](#experiment-tracking) |
| 4 Results and model selection charts | [Results](#results); charts in `docs/models/figures/` |
| 5 Sensitivity analysis (SHAP, hyperparameters) | `select.py` (`importance`), `tune.py`. See [Sensitivity analysis](#sensitivity-analysis) |
| 7.1 Training triggered by a code push | `.github/workflows/train.yml` starts `stoa_train` (`dags/stoa_train.py`) on the GCP VM on a push to main that changes the model code, monthly, or by hand. See [CI/CD and notifications](#cicd-and-notifications) |
| 7.2, 7.3 Automated validation and bias check that block a bad model | `check_gates` in `stoa_train` (`registry.py --check`) |
| 7.4 Automated registry push | `register_model` in `stoa_train` (`registry.py --promote`) |
| 7.5 Notifications | `notify_team` in `stoa_train` (`src/models/flow/notify.py`): an email with the result of every run, the gate's reasons when it fails, and a failure email from any failed task. See [CI/CD and notifications](#cicd-and-notifications) |
| 7.6 Rollback | `registry.py`: a retrain worse than the champion is never promoted, and `--rollback` restores earlier versions. See [Registry, promotion and rollback](#registry-promotion-and-rollback) |
| 8.1 Docker | `Dockerfile` and `docker-compose.yaml`: both DAGs and the MLflow server run in containers. See [Running it](#running-it) |

### Deployment

Numbers in the first column are the sections of the model deployment guidelines. The full write-up is [docs/api/deployment.md](docs/api/deployment.md).

| Course requirement | Where to look |
|---|---|
| 2, 3.1 Cloud deployment and the service used | Google Cloud Platform, **Cloud Run** (project `stoa-511822`, `us-east1`): the prediction API `stoa-api` is a container with the model release baked in. Why Cloud Run, and the service's settings: [docs/api/deployment.md](docs/api/deployment.md#why-cloud-run-and-why-bake-the-model-in) |
| 3.2 Deployment automation: pull the latest model, deploy or update it, log the status | `ops/gcp/deploy_api.sh`. It pulls the release that `stoa_train` published from the MLflow registry's champions (`src/serving/publish.py`, `gs://stoa-dvc-data/serving/melbourne/CURRENT`), builds `ops/gcp/api.Dockerfile` (locally or on Cloud Build), deploys a revision with no traffic, smoke-tests it (`ops/gcp/smoke_api.sh`), moves traffic, checks the live URL and rolls back on failure. Each run writes a summary and emails the team |
| 3.3 Connection to the repository (CI/CD) | `.github/workflows/deploy-api.yml`: runs the same script when `stoa_train` publishes a new champion, on a push to main that changes the API's code or image, every 6 hours as a fallback, and by hand. `.github/workflows/train.yml` starts training on the VM when model code changes. See [How a new model reaches production](docs/api/deployment.md#how-a-new-model-reaches-production) |
| 3.4 Replication steps: set up, deploy, verify | [Deploying it on a fresh machine](#deploying-it-on-a-fresh-machine) below, and [Replicating the deployment](docs/api/deployment.md#replicating-the-deployment) for the one-time project setup and rollback |
| 5.1 Monitoring for model decay | `check_decay` in `stoa_pipeline` (`src/models/flow/monitor.py`): every Monday it scores each champion on the holdout sensors over the latest 28 days against its training-time score. [docs/models/monitoring.md](docs/models/monitoring.md) |
| 5.2 Detecting data shift | `drift_decision` (`src/pipeline/drift_trigger.py`): a population stability index for each monitored input and for the counts, the latest 28 days against the same weeks in earlier years; plus prediction drift from the API's logged summaries. [docs/pipeline/drift_retrain.md](docs/pipeline/drift_retrain.md) |
| 5.3 Thresholds for retraining | Decay: more than 20% above the training-time error on two weekly checks in a row (`monitor` in `configs/models.yaml`). Drift: PSI above 0.25 in the counts (`drift_monitor` in `configs/validation.yaml`). Input drift alone only alerts |
| 5.4 Automated retraining and redeployment | `request_retrain` (`src/models/flow/retrain_trigger.py`) starts `stoa_train`, which retrains on the latest versioned data, runs the gates, and promotes the new model only if it beats the champion; otherwise the champion keeps serving. A promotion publishes a release, and `deploy-api.yml` deploys it |
| 5.5 Notifications | Emails when retraining is triggered and why, when training ends, when a new model is deployed (old and new versions) and when a deploy fails. [Notifications](docs/api/deployment.md#notifications) |
| 6.1 Deployment scripts | `ops/gcp/deploy_api.sh`, `rollback_api.sh`, `smoke_api.sh`, `deploy_lock.sh`; the other services' scripts are in `ops/gcp/` ([Explore services](docs/api/deployment.md#explore-services)) |
| 6.4 Environment configuration | `ops/gcp/api.Dockerfile` and `ops/gcp/api-requirements.txt` (the API image); `Dockerfile` and `docker-compose.yaml` (Airflow, MLflow and the pipelines) |
| 6.5 Logs and monitoring | JSON logs to Cloud Logging with a summary of every prediction (`src/api/prediction_log.py`); Cloud Monitoring uptime check, alert policies and log-based metrics set up by `ops/gcp/monitoring_setup.sh` (`ops/gcp/monitoring/`). [Logs and monitoring](docs/api/deployment.md#logs-and-monitoring) |
| 7 Video | The deployment from a fresh Debian container, recorded with the steps below: [youtu.be/fd6JroflzLE](https://youtu.be/fd6JroflzLE) |
| Rollback, tested | `ops/gcp/rollback_api.sh`; a staged test on 4 December 2026 showed a bad candidate never taking traffic, and one that failed live rolled back in 19 s ([Staged bad-canary test](docs/api/deployment.md#staged-bad-canary-test-4-december-2026)) |

## Quickstart

Give Docker at least 8 GB of memory (Docker Desktop → Settings → Resources). You don't need any credentials: every input comes from public sources, so the first run downloads and builds everything itself.

```bash
git clone https://github.com/romit-basak/Stoa.git && cd Stoa
echo "AIRFLOW_UID=$(id -u)" >> .env    # Linux only, so the containers can write to data/
docker compose up -d --build           # the first build takes a few minutes
```

Open http://localhost:8080 (no login locally) and unpause `stoa_pipeline`. On a fresh clone, unpausing starts the first run by itself, so there's no need to press Trigger (a Trigger would queue a second run behind it); use Trigger for later runs. When you're done, run `docker compose down` (add `-v` to also wipe Airflow's database).

**How long it takes.** The first run takes about 22 minutes (measured on a clean clone on 25 October 2026: about 6 minutes to download and build the data, then 16 for `bias_errors`). Most of that is `bias_errors` (about 16 minutes, because it trains 15 models), pulling the counts (including a 171 MB copy from the Internet Archive, which is often slow), and building the street network once. Later runs reuse what's already there and take about 2 minutes; `bias_errors` retrains only once a week. A task that runs for several minutes isn't stuck: click it, then Logs, to watch its progress. Don't mark it as success to move on: Airflow stops a running task when it's marked, so its results are never written.

**Training the model.** Once `stoa_pipeline` has finished its first run, unpause and trigger `stoa_train` (an hour or more; see [The model pipeline](#the-model-pipeline)). Its runs and registered models appear in MLflow at http://localhost:5001, which `docker compose up` also starts.

**What you'll see without credentials.** `pull_minute_feed` and `dvc_push` need access to the team's bucket, so on your machine they show as skipped (pink). The run still succeeds and no failure email goes out. Leave the second DAG, `stoa_minute_feed`, paused: it only feeds the team's per-minute archive.

The repo is mounted into the containers, so code changes apply on the next run. Changes to dependencies in `pyproject.toml` need `docker compose up -d --build`. Data is written to `data/` on your machine.

## Setup for local development

To run modules or tests outside Docker, you need Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

On macOS, LightGBM and XGBoost also need the OpenMP runtime: `brew install libomp` (without it, their tests fail with `Library not loaded: @rpath/libomp.dylib`, and on some setups `tests/models/test_flow_mitigate.py` crashes when the whole file runs). Linux and the Docker image don't need it.

Without uv, `pip install -r requirements.txt` (Python 3.11) installs the exact versions we tested with. `pyproject.toml` is the source of truth. After changing its dependencies, regenerate the pins with `uv pip compile pyproject.toml --extra dev --python-version 3.11 -o requirements.txt`.

## The pipeline

One Airflow DAG, `stoa_pipeline` (`dags/stoa_pipeline.py`), runs the Melbourne pipeline in Docker every day. It runs daily to keep the table current; if a day is missed, the next run picks it up. Each task runs one module from `src/` exactly as you would by hand.

```
pull_counts ──────────────────────────────────────────────────────────────────────┐
pull_osm ─► osm_extract ─► osm_graph ─► osm_segment_features ─► osm_sensor_match ─┤
pull_static_layers ─► sensor_steepness ───────────────────────────────────────────┤
pull_weather ─────────────────────────────────────────────────────────────────────┼─► join_all ─┐
pull_calendars ───────────────────────────────────────────────────────────────────┘             ├─► validate
pull_minute_feed ───────────────────────────────────────────────────────────────────────────────┘

validate ─┬─► osm_shade ─► training_frame ─► bias_slices ─┬─► bias_errors ──────┐
          │                                               │                     ├─► dvc_push
          └─► minute_profiles ────────────────────────────┴─► minute_coverage ──┘
```

`pull_counts` also feeds `osm_sensor_match` and `sensor_steepness`, which need the sensor locations, and `pull_static_layers` also feeds `bias_slices`. `osm_graph` also feeds `osm_shade`, which waits for `validate` so that on a first run it doesn't build (about 3 minutes) while the hourly table is in memory. `pull_events` (AFL games) also feeds `training_frame`; `pull_events` and `osm_sensor_match` also feed `minute_profiles`.

The same DAG in Airflow's graph view, after a run on 5 November 2026 (3 min 11 s). The data was the committed version (what `dvc pull` fetches), so the street-network and shade steps found their outputs up to date, and `bias_errors` had retrained earlier that day, so it wasn't due. The containers had no `.env` or `.secrets/`, so `pull_minute_feed` and `dvc_push` skipped (pink) as described in the [Quickstart](#quickstart); every other task succeeded.

![stoa_pipeline graph view after a successful run](docs/pipeline/dag_graph_run.png)

| Task | What it does |
|---|---|
| `pull_counts` | Hourly counts and sensor locations from the City of Melbourne portal |
| `pull_weather` | Hourly weather (ERA5 via Open-Meteo) |
| `pull_calendars` | Public holidays, plus the school and university terms kept in `configs/calendars/` |
| `pull_static_layers` | Footpath-steepness survey, 5 m terrain model and CLUE areas (the City's precincts), each fetched only if it isn't already on disk |
| `pull_events` | AFL crowds (AFL Tables) and fixtures (Squiggle) for the current season and any season not held, one page each |
| `pull_osm`, `osm_*` | The OpenStreetMap extract, the walking graph, per-segment features (network metrics, amenities, transit, land cover, slope, canopy, jobs, event venues), building shade for each sun position, and each sensor's matching segment |
| `sensor_steepness` | Footpath slope and elevation at each sensor |
| `pull_minute_feed` | Copies the per-minute counts archive from the bucket into `data/raw` |
| `join_all` | Builds the hourly table, `counts_hourly.parquet`: one row per sensor and hour, with time, weather, calendar, slope and street features |
| `validate` | Checks the table's schema, values, anomalies and drift. Fails the run on errors |
| `training_frame` | The rows, features and location splits every model trains from, with each feature's reference distribution for drift checks |
| `bias_slices` | How much data each group (place, time, weather, era...) has |
| `bias_errors` | A baseline model's error for each group, with and without mitigations. Retrains weekly |
| `minute_profiles` | How people spread across each hour in 5-minute blocks, from the per-minute archive |
| `minute_coverage` | Which groups the per-minute profiles under-cover, and the pooled profiles that fix it |
| `dvc_push` | Saves the result as a new DVC version |

How it's set up:
- Each task retries twice, five minutes apart. The exception is `validate`: bad data fails the same way every time, so retrying would only delay the alert.
- `validate` runs even when `pull_minute_feed` is skipped, but not when an earlier task fails.
- `catchup` is off, because the next run's merge covers a missed day. Only one run goes at a time, since two would write the same files.
- The bias tasks run after `validate`, so they only see data that passed. Running them side by side also ran out of memory (see [Pipeline optimization](#pipeline-optimization)).

What a daily run re-does:
- **Counts:** only the days from two before the latest date we hold, merged into the rows we already have on (location, date, hour). The fixed 2009–2022 archive is kept. To re-fetch everything: `python -m src.ingest.melbourne_portal --only pedestrian-counting-system-monthly-counts-per-hour --full`.
- **Weather:** only the last two years (`--full` re-fetches all of it).
- **OpenStreetMap:** the extract is pinned. Each OSM stage skips itself unless one of its inputs changed: the extract, `configs/features.yaml`, the code in `src/features/`, the sensor locations, or `configs/sensor_overrides.yaml`. Settings and code that only later steps read (the hourly table, the training frame, the minute profiles) don't count. A skipped OSM chain takes a couple of seconds.
- **AFL games:** only the current season, one page from each source.

To move to a newer OSM extract, trigger the DAG with `refresh_osm` set to true (Trigger, then advanced options). That renumbers the graph's segments, so `osm_sensor_match` fails until any sensor overrides that point at old segments are fixed.

### Other DAGs

| DAG | When | What |
|---|---|---|
| `stoa_train` | Triggered (set `tune` for the Optuna search); on the team VM by GitHub Actions on a push to model code and monthly | Trains, selects, checks, registers and reports the flow model on the data `stoa_pipeline` last built. See [The model pipeline](#the-model-pipeline) |
| `stoa_site_build` | Triggered, with `site` | A site's graph and features without counts: NEU Boston (the demonstration) and NYC (the transfer test, clipped around its 114 count locations). See [docs/pipeline/site_build.md](docs/pipeline/site_build.md) |
| `stoa_minute_feed` | Every 15 minutes | Archives the per-minute counts into the bucket (see [The per-minute counts](#running-steps-by-hand)); leave it paused unless you poll for the team |
| `stoa_osm_watch` | Weekly | Reports OSM path changes near the sensors since the pinned extract, without replacing it |

## Preprocessing

`join_all` (`src/features/counts_hourly.py`) turns the downloads into the hourly table, one row per sensor and hour. In order:

1. **One source per hour.** The counts come from three copies of the City's table: the 2009–2022 archive, the live table (a rolling window of about two years) and an Internet Archive copy of the portal's export, which fills November 2022 to October 2024. Each hour is taken from exactly one of them, the Internet Archive copy only where neither of the others has it. The live table is merged into the rows already held, never overwritten, because the portal drops its oldest rows.
2. **Cleaning.**
   - In September 2010 the archive stamps every hour as midnight. The rows are still in hour order, so each sensor-day's 24 rows are renumbered 0–23 (12,240 rows).
   - Any other duplicate sensor-hour is dropped and counted.
   - The archive has rows for the hour the clocks skip each October; they're dropped (370 rows).
   - The 18 retired sensors get their locations from the October 2022 copy of the sensor table.
   - A run of 3 or more zero hours that reaches into the daytime is flagged `suspect_outage_zero`, since it's more likely a sensor fault than an empty street. Missing hours stay missing and are never filled with zeros.
3. **Time.** Hour, weekday and every calendar column use Melbourne's local clock, daylight saving included, because people follow the clock. Weather is joined on UTC (Open-Meteo's files are fixed at UTC+10 all year), and sun elevation is computed for the middle of each hour.
4. **Features.** Weather (ERA5), public holidays, school and university terms, footpath slope and elevation per sensor (`sensor_steepness`), and the street features of each sensor's OSM segment (`osm_sensor_match`).

The street features come from the OSM steps (`src/features/osm.py`, run as `osm_extract`, `osm_graph`, `osm_segment_features` and `osm_sensor_match`). The walkable network is split into segments, with edges added across plazas and crossings inferred where OSM maps sidewalks apart from the road; entrances join a separate routing graph. Each segment gets network metrics at 400, 800 and 1,600 m, counts of amenities within 100–400 m along the network, the network distance to the nearest tram stop, bus stop and train station, opening hours by hour of the week, land cover, slope, canopy and jobs nearby, and building shade for each sun position (`osm_shade`).

`training_frame` (`src/features/training_frame.py`) then joins the hourly table, the segment features, the shade for each hour's sun position and the event features (AFL games from `pull_events` and the sourced log in `configs/events.yaml`) into what every model trains from, with the location splits ([docs/features/training_frame.md](docs/features/training_frame.md)).

Each step is its own function or module with its settings in `configs/features.yaml`, so a step can be changed or rerun on its own ([Running steps by hand](#running-steps-by-hand)). `validate` checks the hourly table before the training frame is built. The column dictionaries and the reasoning behind each step are in [docs/features/counts_hourly.md](docs/features/counts_hourly.md), [docs/features/osm_features.md](docs/features/osm_features.md) and [docs/features/segment_context.md](docs/features/segment_context.md); every column is declared in `src/features/schema.py`.

## Data versioning with DVC

Data isn't in git. DVC versions `data/raw`, `data/interim` and `data/processed` as whole folders and stores them in the `gs://stoa-dvc-data` bucket on the team's GCP project. Git holds only the pointer files (`data/*.dvc`) and `dvc.lock`.

**Getting the team's data** needs access to the bucket (ask Romit):

```bash
gcloud auth application-default login   # once, with the account added to the project
.venv/bin/dvc pull                      # downloads data/ at the version this commit points to
```

No access? Skip this. The first Airflow run builds the same data from public sources, and it covers the same years as ours plus whatever the portal has published since.

**Every good run becomes a version.** The last task, `dvc_push` (`src/pipeline/dvc_push.py`), runs `dvc add` on the three folders, `dvc commit` to record each stage's inputs in `dvc.lock`, then `dvc push`. It runs after `validate`, so only data that passed the checks is versioned. It doesn't commit to git: when the data changed, its log ends with the `git add data/*.dvc dvc.lock && git commit` command to run. Until someone commits those files, teammates' `dvc pull` still fetches the previous version.

To make a version by hand after changing data:

```bash
.venv/bin/dvc add data/raw data/interim data/processed
.venv/bin/dvc commit --force dvc.yaml   # record each stage's inputs in dvc.lock
.venv/bin/dvc push
git add data/*.dvc dvc.lock && git commit -m "..."
```

**Stages (`dvc.yaml`).** There's one stage per Airflow task, with its command and inputs: its code, configs and the data it reads. `dvc.lock` records the exact version of every input, so any data version can be traced back to the code and settings that produced it.

```bash
.venv/bin/dvc status   # which stages' inputs changed, e.g. "validate: changed deps: modified: configs/validation.yaml"
.venv/bin/dvc dag      # the stages
```

Don't use `dvc repro`; run the pipeline with Airflow. The stages list no outputs, because DVC doesn't allow a stage output inside a folder that's tracked as a whole, so DVC can't work out the order on its own. The download stages always show as changed, since they fetch new data on every run.

**Protecting the bucket.** Soft delete keeps a deleted object for 7 days, and object versioning (on since 25 October 2026) keeps up to 3 older versions of each file for 30 days, since the per-minute archive rewrites its day files every 15 minutes. A project owner set it up with:

```bash
gcloud storage buckets update gs://stoa-dvc-data --versioning
cat > /tmp/stoa-lifecycle.json <<'JSON'
{"rule": [
  {"action": {"type": "Delete"}, "condition": {"isLive": false, "numNewerVersions": 3}},
  {"action": {"type": "Delete"}, "condition": {"isLive": false, "daysSinceNoncurrentTime": 30}}
]}
JSON
gcloud storage buckets update gs://stoa-dvc-data --lifecycle-file=/tmp/stoa-lifecycle.json
gcloud storage buckets describe gs://stoa-dvc-data --format="yaml(versioning_enabled,lifecycle_config)"   # check
```

Count days that have left the portal's window, the pinned OSM extracts and the validation history exist only in our copies. Where a second copy should live is still a team decision.

**Credentials for `dvc_push`.** The containers log in to the bucket as the `stoa-airflow-dvc` service account, using a key file in `.secrets/` (git-ignored; each person makes their own). Once, with `gcloud` signed in to an account on the project:

```bash
mkdir -p .secrets
gcloud iam service-accounts keys create .secrets/stoa-airflow-dvc.json \
  --iam-account=stoa-airflow-dvc@stoa-511822.iam.gserviceaccount.com
```

Without that key, `dvc_push` falls back to your `gcloud auth application-default login`, then to the service account of a Google Cloud VM. With no credentials at all it's skipped, with a warning in its log. On team machines, add `STOA_REQUIRE_DVC_PUSH=1` to `.env`: then a missing key fails the task and sends the failure email instead.

## Validation, anomalies and alerts

`validate` (`src/pipeline/validate.py`) checks the hourly table after `join_all` builds it and before anything is versioned. It uses a Great Expectations suite for the column checks and our own code for the anomaly checks:
- **Schema:** the columns and their types match `configs/schemas/counts_hourly.yaml`, which is generated from `src/features/schema.py`, where every column is declared with its type, role and whether it transfers to other cities. When we add a feature, we declare it there, run `python -m src.features.schema --write` and commit both; `validate --schema-diff` shows how a table differs.
- **Values:** one row per sensor-hour; no missing values except where documented; values in physical ranges; categories from an allowed list.
- **Anomalies:** new per-sensor outliers, stuck sensors, gaps in the last week's daytime hours, stale data, and too many outage zeros.
- **Drift:** row count, sensor count, missing values and mean count compared with the last good run, and each feature's distribution against the training frame's reference (population stability index).
- **Data drift:** after the data is versioned, `drift_decision` compares the latest 28 days with the same weeks of the three years before (population stability index per input and for the counts). Drifted counts ask the shared retrain trigger for a retrain; drifted inputs alone send an alert. Thresholds: [docs/pipeline/drift_retrain.md](docs/pipeline/drift_retrain.md).
- **Prediction drift:** `prediction_drift` compares the deployed API's logged predictions of the last 7 days with the 28 days before, per variant and release (population stability index on a histogram of log predictions). It only alerts, because the queries people send move the predictions too ([docs/pipeline/drift_retrain.md](docs/pipeline/drift_retrain.md#prediction-drift)).
- **The per-minute archive:** missing days, late polls, duplicate rows, sensors that never publish part of the hour, and minutes that don't add up to the hourly counts.

**Statistics over time.** Every run writes a statistics profile of each column and a report of every check to `data/processed/validation/melbourne/`. Each good run adds a summary line to a history file, and the next run's drift checks compare against it. A failed run doesn't join the history, so bad data never becomes the baseline. These files sit under `data/processed/`, so DVC versions them with the data they describe.

**Errors and warnings.**
- **Errors** (a broken schema, duplicate or negative counts, lost rows) fail the task without retrying. The team gets the failure email, and `dvc_push` doesn't run, so bad data never becomes a version.
- **Warnings** (a new outlier, a quiet sensor, stale data) are logged as `WARN` lines and emailed to the team, and the run carries on. All per-minute checks are warnings.

The warning email from the run of 26 October 2026 (`scheduled__2026-10-26`): sensor 37 reported only 87% of its daytime hours in the last week, and the per-minute archive's minutes didn't add up to the hourly counts for 28.9% of sensor-hours. That second warning was the archive's partial first hour (it began at 00:55 on 25 October), which the check now leaves out. The run carried on and versioned the data. The sender's address is blurred.

![Validation warning email](docs/pipeline/alert_email_warnings.png)

Thresholds are in `configs/validation.yaml`. [docs/pipeline/validation.md](docs/pipeline/validation.md) describes every check and how we tested each one against planted errors.

**Setting up the alert emails.** When a task fails after its last retry, Airflow emails the team the task, the run and a link to the log. Validation warnings use the same settings. They live in `.env` in the repo root, which is git-ignored; without it, alerts are off. The sender needs a Gmail [App Password](https://myaccount.google.com/apppasswords) (this requires 2-Step Verification), not the account password:

```bash
STOA_SMTP_USER=you@gmail.com
STOA_SMTP_PASSWORD=abcdefghijklmnop          # 16-character App Password, no spaces
STOA_ALERT_EMAILS=a@northeastern.edu,b@northeastern.edu
```

Run `docker compose up -d` after editing `.env` to apply it.

## Logging and error handling

- Every module logs with Python's `logging` (set up once in `src/ingest/common.py`): each download with its size, retries, skipped steps and row counts.
- In Airflow, open a run, click a task and choose Logs. The same logs are written to `logs/` in the repo (git-ignored), one folder per DAG, run and task, so you can read or `grep` them without the UI. For example: `logs/dag_id=stoa_pipeline/run_id=<run>/task_id=pull_counts/attempt=1.log`.
- Every download writes a `MANIFEST.json` next to its files, with the URL, SHA-256, retrieval time and license.
- `download()` retries rate limits, server errors, dropped connections, timeouts, and empty or cut-short files, with backoff. It writes to a `.part` file first, so a failed download never replaces the last good copy. If every try fails, it raises `DownloadError` naming the URL. The task then fails, Airflow retries it twice, and the failure email links to the log.
- Without bucket credentials, `pull_minute_feed` and `dvc_push` exit with code 99, which Airflow treats as a skip rather than a failure. `prediction_drift` does the same without access to the API's logs.
- The prediction API on Cloud Run writes JSON log lines, including one `prediction_summary` per prediction, which Cloud Logging indexes by field ([docs/api/deployment.md](docs/api/deployment.md#logs-and-monitoring)).

## Bias detection and mitigation

Our data has no people in it. The counts are anonymous totals per sensor and hour, so there's no age or gender to slice on, by design. For a pedestrian model, the groups that can be served worse are places, times and conditions: a model trained mostly on busy city-centre streets in fine weather can look accurate overall and still be poor on a quiet street, at night or in the rain.

We slice the hourly table 20 ways, including precinct, how busy the sensor is, nearby amenities, slope, time of day, holidays, rain, temperature, era (before, during and after COVID) and AFL match days. The slices are defined in `configs/bias.yaml`.

1. **How much data each group has** (`bias_slices`). Each group's share is compared with a fair reference: hours in the study period for time and weather, walkable network for precincts, and footpath length for slope. Place is the most uneven: the city centre has five times its share of sensors, while Carlton, North Melbourne, Parkville and Kensington have about a third of theirs or less.
2. **Where a model does worse** (`bias_errors`). A gradient-boosting baseline stands in for the flow model here, so the data stage doesn't depend on it; the flow model's own check, mitigation and gate are in [Bias in the model](#bias-in-the-model) and [docs/bias/model_bias.md](docs/bias/model_bias.md). It's trained in 5 folds with whole sensors held out (since 15 November, whole spatial groups, which raises the overall WAPE to 0.60 and clears Kensington; the rest of the picture holds). We measure its relative error (WAPE) per group with Fairlearn's `MetricFrame`, with 95% intervals from resampling sensors. On the run of 25 October, which the write-up describes, overall WAPE is 0.53. Nine groups are clearly worse, including quiet sensors, sensors with few amenities nearby, Southbank, night and late evening, public holidays and the COVID era. Most thin outer precincts are not, apart from Kensington's 2 sensors.
3. **Mitigation.** Reweighting the training rows (two ways) didn't lower the overall error and moved error from some weak groups onto others, so we rejected it. Calibrating each sensor to four weeks of its own counts cut the overall error by about 30% (WAPE 0.53 to 0.38) and fixed the quiet, low-amenity, Southbank and Kensington sensors. Night and COVID are still worse: their error is in the shape of the pattern, which needs changes to the model, not the weights. The rerun on 5 November, with eleven more days of counts, gave 0.53 before calibration and 0.37 after.
4. **The per-minute data** (`minute_coverage`). The same slices showed the per-minute profiles under-cover quiet hours, so quiet hours are pooled by volume tier. On the run of 13 November (18 days of minutes) that raised coverage from 71% to 92% of sensor-hours (quiet sensors from 60% to 97%, night from 33% to 92%). Carlton and Parkville stay the least covered (63% and 65%), because three of their sensors never publish the first 5 minutes of each hour.

[docs/bias/bias_slicing.md](docs/bias/bias_slicing.md) has every number, the trade-offs we accepted, and the next steps.

## Pipeline optimization

We used Airflow's Gantt chart (open a run, then Gantt) to find the slow tasks, and made three changes.

**1. Download only the new counts.** The first Gantt chart showed `pull_counts` taking 229 of the run's 234 seconds. Everything after the OSM chain waited for it, because it re-downloaded the whole two-year table (1.6M rows) and the 42 MB 2009–2022 archive every day just to add one day. It now asks the portal only for rows from two days before the latest date we hold (the portal fills in the current day hour by hour, and older rows don't change).

| Task | Before (s) | After (s) |
|---|---|---|
| `pull_counts` | 229.3 | 5.0 |
| Other ingest tasks | 7.1 | 7.2 |
| OSM stages (skipped, inputs unchanged) | 2.9 | 2.6 |
| `join_all` | placeholder | 22.5 |
| **Whole run** | **233.6** | **31.5** |

| Before (run of 2026-10-17 00:00 UTC) | After (run `after_incremental_counts_2`) |
|---|---|
| ![Gantt before](docs/pipeline/gantt_before.png) | ![Gantt after](docs/pipeline/gantt_after.png) |

Along the way we found that the portal's `id` isn't unique. It glues together location, hour and date, so location 4 at hour 20 and location 42 at hour 2 share an id. Merging on it had silently dropped about 4.5% of rows. We now merge on (location, date, hour).

**2. Run `validate` and `bias_slices` one after the other.** They used to run side by side. Once the table reached 7.4M rows, together they needed about 7.7 GB (`validate` 3.3 GB, `bias_slices` 2.9 GB, plus about 1.5 GB for Airflow). That's more than Docker Desktop's default 8 GB can give, and `validate` was killed on a fresh-clone run. In sequence the peak is about 5 GB, and each task runs close to its solo time because they no longer compete for CPU.

**3. Speed up Great Expectations.** Profiling `validate` showed the Great Expectations suite was most of it: about 28 s, against 6 s for every other check together and 1 s to read the table. Two things in GX 1.x made it slow: its fast range check only runs on columns that are exactly `int64` or `float64` (ours are `int8`, `int32` and `float32`, so it fell back to a Python call per row), and before each check it copied the whole frame. Now each expectation gets a frame with just its own columns, widened to 64-bit. The suite takes 17 s instead of 28 and peaks at 3.9 GB instead of 5.0, with the same results (`run_expectations` in `src/pipeline/validate.py`).

**The pipeline today.** Two runs on 25 October 2026 (7,416,763 rows, Docker Desktop's default 8 GB, every task green on its first try) show a normal day and a day when `bias_errors` retrains:

| Task | Daily run (`bias_errors` skipped) | Weekly run (`bias_errors` trains) |
|---|---|---|
| `bias_errors` | 1 s | 950 s |
| `validate` | 41 s | 47 s |
| `join_all` | 40 s | 34 s |
| `bias_slices` | 29 s | 32 s |
| `pull_counts` | 6 s | 6 s |
| `dvc_push` | 4 s | 6 s |
| Other ingest and OSM tasks (OSM skipped) | 3 s or less each | 3 s or less each |
| **Whole run** | **127 s** | **1,081 s** |

![Gantt with bias_errors](docs/pipeline/gantt_bias_errors.png)

A daily run takes about 2 minutes. Once a week, `bias_errors` adds about 16 minutes and is the whole bottleneck. That's fine for a weekly fairness report. If it needs to be faster, the next step is fewer folds or mitigations per run, or giving it a schedule of its own. These runs came before the minute, shade, event and training-frame tasks were added. On 5 November 2026, with all of them, a daily run took 3 min 11 s: `join_all` 49 s, `validate` 47 s, `training_frame` 32 s, `bias_slices` 31 s, and a few seconds for each of the others.

## The model pipeline

The flow model predicts the hourly pedestrian count on a path segment, with an 80% interval. It trains on the Melbourne sensors and can predict any segment that has features, so it covers the whole network, not only the sensors. It has to work on sensors and precincts it has never seen, so every score comes from whole sensors held out, never from held-out hours of a sensor it trained on. The code is in `src/models/flow/`, the settings in `configs/models.yaml` (`flow`), and the full method in [docs/models/flow_model.md](docs/models/flow_model.md).

A second Airflow DAG, `stoa_train` (`dags/stoa_train.py`), runs it in the same Docker image as the data pipeline, on the training frame that `stoa_pipeline` last built. On the team's GCP VM, GitHub Actions starts it on a push to main that changes the model code and once a month ([CI/CD and notifications](#cicd-and-notifications)); anyone can also trigger it by hand. The daily data pipeline never trains.

```
train_candidates ─► select_model ─► mitigate_bias ─► check_gates ─► register_model ─► notify_team
```

| Task | Module | What it does |
|---|---|---|
| `train_candidates` | `train.py` (and `tune.py`) | Loads the training frame, then trains the two baselines and three model families, each in two feature sets, on the location folds. Every model goes to MLflow with its out-of-fold predictions. With `tune` set, an Optuna search per family runs first; otherwise it reuses the parameters of the last run, or the first time those in `configs/models.yaml` |
| `select_model` | `select.py` | Checks the near-best candidates for bias and picks the fairest, fits its 80% interval, fits it on every fold sensor, scores the holdout precincts for the first time, and logs the result with charts, a report and the model bundle |
| `mitigate_bias` | `mitigate.py` | Retrains the selected model with reweighted rows, and calibrates it, scored on the same slices and hours |
| `check_gates` | `registry.py --check` | Fails the run, and emails the reasons, if the model doesn't beat Space Syntax by 10%, its intervals miss 75 to 85% coverage, or one slice's error is over 2.25 times the overall |
| `register_model` | `registry.py --promote` | Registers the model in the MLflow model registry and makes it `champion`, unless the current champion is better |
| `notify_team` | `notify.py` | Emails the team what was registered, each variant's metrics, and whether the champion changed |

### Running it

```bash
docker compose up -d --build        # Airflow (http://localhost:8080) and MLflow (http://localhost:5001)
```

In Airflow, trigger `stoa_train` after `stoa_pipeline` has built the training frame (set `tune` to true for the Optuna search). On the team's GCP VM, `ops/vm/vm.sh train` (add `--tune` for the search) does the same as the CI job: deploy main, then trigger the DAG. `ops/vm/vm.sh tunnel` opens the VM's Airflow and MLflow at the same local addresses. Or run the steps by hand:

```bash
.venv/bin/python -m src.models.flow.train            # --tune for the search, --seed to change the seed
.venv/bin/python -m src.models.flow.select
.venv/bin/python -m src.models.flow.mitigate
.venv/bin/python -m src.models.flow.registry --check     # then --promote, or --rollback --variant rich
```

On an Apple M4 laptop (10 cores, 16 GB), for both variants: `train` takes about 21 minutes (73 with `--tune`), `select` 16 to 19, `mitigate` 16 to 18, and the gate a few seconds. A `stoa_train` run takes about an hour, or close to two with tuning.

### Loading the data

`src/models/flow/data.py` loads the training frame that `stoa_pipeline` built and DVC versioned (`training_frame`, [docs/features/training_frame.md](docs/features/training_frame.md)). That frame has the located outdoor sensors with outage hours dropped, the features declared in `src/features/schema.py`, and the location splits, so the model gets exactly the pipeline's transformations and never redoes them. Every MLflow run is tagged with the DVC version of `data/raw`, `data/interim` and `data/processed` and with the frame's spec (input hashes, OSM extract, row and sensor counts). A run can therefore be traced to its exact data (`git checkout` the commit, then `dvc checkout`), and the gate only compares runs on the same data version.

### Models, and how the best one is chosen

| Model | What it is |
|---|---|
| `baseline_betweenness` | Shortest-path betweenness at 1,600 m, calibrated to counts: rung 1 of the baseline ladder |
| `baseline_space_syntax` | Every Space Syntax metric at 400, 800 and 1,600 m, calibrated to counts: rung 2, and the bar the gate measures against |
| `hgb`, `lgbm`, `xgb` | scikit-learn histogram gradient boosting, LightGBM and XGBoost, all with a Poisson loss, since the target is a count |
| `rf` | A random forest with Poisson splitting. Opt-in (`--families ... rf`), so `stoa_train` doesn't train it: on an earlier data version it scored outside the selection tolerance in both variants |

Each family is trained twice. `rich` uses every feature, including Melbourne-only layers (the land use survey, business data, canopy, the footpath steepness survey). `portable` uses only features any city has (OpenStreetMap, terrain, weather, calendars, events) and is the one for NYC and Boston.

Selection (`select.py`) happens after the bias check. It takes the candidates within 3% of the best log MAE and compares their error on each bias slice, and the one whose worst slice is closest to its overall error wins. A slightly more accurate model therefore can't win while failing one group. The winner's 10% and 90% quantile models give its interval, widened by margins measured on out-of-fold misses (conformalized quantile regression). Then it is refitted on all fold sensors (2 million rows).

### Validation

Validation uses only sensors the model never trained on (CLAUDE.md, core rule 2):
- **Location folds.** Sensors within 200 m of each other form a group, and a group is never split between training and testing. Each fold also drops from its training rows any sensor within 200 m of one of its test sensors, so no model trains right next to a sensor it's scored on. Five folds give an out-of-fold prediction for every fold sensor.
- **Holdout precincts.** The UniMelb edge, Carlton and North Melbourne, with their neighbours, are in no fold. Only the final model scores them, once, both uncalibrated and calibrated on one or two of their sensors. The current champions' results are in [docs/models/holdout_precincts.md](docs/models/holdout_precincts.md).
- **Calibration.** Each fold sensor is also scored after scaling the model to that sensor's first 28 days of counts (`*_cal` metrics), and a calibration curve shows how one site-wide scale from k sensors changes the error on the rest.

The main metric is MAE on log counts (`log_mae_cv`, the team's success criterion). WAPE, bias, sensor rank correlation, 80% interval coverage and the calibrated errors are reported with it. Event days, other days and each era (before, during and after COVID, and after the Metro Tunnel opened) are scored separately.

### Results

Run on 15 November 2026 on data version `961075e6`, with the parameters from the last tuning search ([Hyperparameter tuning](#hyperparameter-tuning)), in the MLflow experiment `stoa-flow-buffer`. Space Syntax scores a log MAE of 1.023 and betweenness 1.090. Over three seeds:

| Seed | Rich: selected | log MAE | Below Space Syntax | Portable: selected | log MAE | Below Space Syntax |
|---|---|---|---|---|---|---|
| 7 | lgbm | 0.865 | 15.5% | lgbm | 0.883 | 13.7% |
| 8 | xgb | 0.874 | 14.6% | xgb | 0.889 | 13.1% |
| 9 | lgbm | 0.877 | 14.3% | xgb | 0.882 | 13.8% |
| Mean | | 0.872 | 14.8% | | 0.885 | 13.5% |

All three families beat both baselines in every run. The two models selected at seed 7, in more detail:

| Metric | Rich | Portable |
|---|---|---|
| log MAE, location folds | 0.865 | 0.883 |
| WAPE | 0.632 | 0.643 |
| Sensor rank correlation | 0.53 | 0.57 |
| log MAE, calibrated on 28 days of each sensor's counts | 0.603 | 0.609 |
| WAPE, calibrated | 0.420 | 0.420 |
| 80% interval coverage | 0.782 | 0.780 |
| log MAE, holdout precincts | 0.881 | 1.067 |
| log MAE, event days / other days | 0.888 / 0.856 | 0.906 / 0.872 |
| log MAE after the Metro Tunnel opened | 0.846 | 0.852 |
| Worst slice (quiet sensors), times overall WAPE | 1.70 | 1.67 |

What this shows:
- **The model beats both baselines** by 13 to 16% (Space Syntax) and about 20% (betweenness), so every run clears the 10% gate the team set on 16 November. Resampling the 49 spatial groups puts each seed's gain over Space Syntax at roughly 5 to 25% (95% range). The original 15% target sits inside that uncertainty: one seed passes it and two don't ([docs/models/accuracy_target.md](docs/models/accuracy_target.md)).
- **Most of the remaining error is each sensor's overall level**, not its daily and weekly pattern. Calibrating on four weeks of a sensor's counts cuts log MAE from 0.865 to 0.603, and rank correlation rises from 0.53 to 0.95. That's the plan in CLAUDE.md ("Generalization"): the general model learns the pattern, and local counts set the volume. A single site-wide scale doesn't help in Melbourne (the calibration curve chart), because the model already trained there and has no city-wide offset to remove.
- **Unfamiliar precincts.** The rich model holds up on the holdout precincts (0.881 against 0.865 on the folds). The portable model drops to 1.067, so features only Melbourne has carry part of that transfer.
- The intervals hit 78% coverage on the folds. On the holdout precincts they're too narrow: the current champions' intervals hold 0.658 (rich v4) and 0.590 (portable v3) of hours (`coverage80_holdout`, [docs/models/holdout_precincts.md](docs/models/holdout_precincts.md)), which is the cost of moving to a new area.

![Candidates, baselines and the bias check behind the selection](docs/models/figures/model_comparison_rich.png)

*Left: log MAE of every candidate and baseline (seed 7, rich). Right: the bias check on the shortlist. XGBoost was a hair more accurate (0.864 against 0.865), but LightGBM's worst slice was closer to its overall error (1.70 against 1.77), so LightGBM was selected.*

![Calibration curve](docs/models/figures/calibration_curve_rich.png)

*One site-wide scale fitted on k sensors' first four weeks, applied to every other sensor (median and interquartile range over 20 draws). In Melbourne it doesn't lower the error. It's meant for a new city such as NYC, where the model will have an offset to correct.*

The charts, tables and a training report (data, loss and cost, learned parameters, hyperparameters) are logged with each selected run in MLflow and written to `data/models/<variant>/selected/`. `python -m src.models.flow.figures` copies the latest selected run's charts, and the tuning and mitigation charts of the same training, into `docs/models/figures/` with a `summary.json` of the run ids and metrics behind them; the charts here came from the seed-7 run above.

### In New York: the cross-city test

The portable model, trained only on Melbourne, was scored on NYC DOT's bi-annual counts (evaluation only, never training), last on 2 December 2026 with the champion `stoa-flow-portable` v3: the 97 street locations with counts since 2022, each count window's total against the sum of predicted hours. The full write-up, with the first run on v2 (0.36, 0.865 and 0.823), is [docs/models/nyc_transfer.md](docs/models/nyc_transfer.md).

| | Portable model | Space Syntax | Betweenness |
|---|---|---|---|
| Rank correlation across locations (goal: 0.6) | **0.37** | 0.21 | -0.12 |
| MAE on log totals, uncalibrated | 0.865 | 0.852 | 0.796 |
| After one city-wide scale from 5 locations (goal: half the uncalibrated error) | 0.820 | 0.831 | 0.812 |

- **Both goals are missed.** The model ranks New York's streets better than network structure alone, but well short of 0.6, and 5 local counts cut its error by about 5%, not half.
- **It compresses New York's range.** Midtown's busiest blocks come out 6 to 12 times too low and quiet outer-borough streets 4 to 6 times too high. Midtown's volumes per sidewalk are close to Melbourne's busiest sensors, so the model isn't extrapolating; its features don't pick out those blocks as busy. One city-wide scale can't fix that spread.
- **So the write-up can't claim the model works in other cities as it stands** (CLAUDE.md, core rule 10). What it supports: a learned model transfers its ranking of streets better than Space Syntax, and absolute volumes in a new city need more than a few counts.
- **A follow-up study tried five fixes** under rules written before scoring, with NYC's locations split into a half for choosing and a half scored once ([docs/models/nyc_fixes.md](docs/models/nyc_fixes.md)). The fixes helped Melbourne's held-out precincts but not New York's ranking. Every form of calibration tried made the held-back half worse. The one change that helped on every seed, GHSL built-up volume with monotone constraints, was found after looking, so it needs a fresh test on another city.
- **This tests the demand layer only:** how many people use each street. Where a given crowd walks, and how it moves, is a separate layer built on physical rules. It's tested on its own evidence ([docs/simulation/](docs/simulation/)), and those first tests don't support a transfer claim either. They show what to fix ([PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md), 7.1).

### The first registered models (v1)

This section and the next are history: the models that serve now are rich v4 and portable v3 ([The current champions](#the-current-champions)).

The first models in the registry came from the first `stoa_train` run on the team's GCP VM, on 16 November 2026: run `ci__20261116T005046`, data version `961075e6`, code `607c7b1`, with `tune` on. All six gate checks passed, and both variants were registered as `stoa-flow-rich` v1 and `stoa-flow-portable` v1, alias `champion`. The team got the "model registered" email at 03:58 UTC.

| | Rich | Portable |
|---|---|---|
| Selected | LightGBM (shortlist: LightGBM, XGBoost) | LightGBM (shortlist: LightGBM) |
| log MAE, location folds | 0.874 | 0.878 |
| Below Space Syntax (0.980) | **10.8%** (gate: 10%) | **10.3%** |
| Below betweenness (1.073) | 18.5% | 18.2% |
| WAPE | 0.648 | 0.644 |
| Sensor rank correlation, uncalibrated / calibrated | 0.55 / 0.94 | 0.58 / 0.95 |
| 80% interval coverage (gate: 0.75 to 0.85) | 0.774 | 0.785 |
| log MAE, holdout precincts | 0.878 | 1.017 |
| log MAE, event days / other days | 0.859 / 0.842 | 0.869 / 0.850 |
| log MAE after the Metro Tunnel opened | 0.833 | 0.841 |
| Worst slice (quiet sensors), times overall WAPE (gate: 2.25) | 1.99 | 1.87 |
| WAPE calibrated to 28 days of each sensor's counts | 0.402 | 0.406 |

This run used the code of 16 November before the buffered folds (`607c7b1`): its folds don't leave out each test sensor's neighbours, and its search used two inner folds. That's why its gain over Space Syntax (10.8%) is smaller than in the seed study above (14.8%). The model scores about the same (0.874 against 0.872); without the buffer, Space Syntax gets an easier test (0.980 against 1.023), since its calibration can lean on sensors next to the one it predicts. The next run, on buffered folds, is [below](#the-buffered-retrain).

![Candidates, baselines and the bias check of the registered rich model](docs/models/figures/registered_2026-11-16/model_comparison_rich.png)

*Left: every candidate and baseline (rich). Tuned HGB (0.921) trails LightGBM (0.874) and XGBoost (0.878). Right: the bias check on the shortlist. LightGBM was both more accurate and fairer (worst slice 1.99 against about 2.2 for XGBoost), so it was selected.*

![Feature importance of the registered rich model (mean |SHAP|)](docs/models/figures/registered_2026-11-16/feature_importance_rich.png)

*The same ranking as in the seed study: the hour of day dominates, then the COVID period, harmonic closeness at 800 m, sun elevation, weekday and daylight, then street and place features.*

![Mitigations for the registered rich model](docs/models/figures/registered_2026-11-16/mitigation_rich.png)

*Reweighting changes little (WAPE 0.648 to 0.634 or 0.658) and makes the worst slice worse (2.05 and 2.10). Calibration cuts WAPE to 0.402 and the worst slice to 1.80. Same conclusion as [Bias in the model](#bias-in-the-model).*

![Error by group for the registered rich model](docs/models/figures/registered_2026-11-16/fairness_by_group_rich.png)

*The registered rich model's WAPE in each of the 60 groups of the 18 bias slices (`configs/bias.yaml`), with 95% intervals from resampling sensors; the dashed line is the overall WAPE, 0.617 (scored, like the bias check, on the hours after each sensor's first 28 days). Seven groups are clearly worse, their whole interval above the line. Quiet sensors are furthest (WAPE 1.23, 1.99 times overall, the slice the gate checks against its 2.25 limit), then Southbank (1.33 times), Melbourne (Remainder) (1.26 times), sensors with few amenities nearby (1.22 times) and the COVID era (1.10 times). Carlton and West Melbourne (Residential) are also above, but on 1 and 4 sensors, too few to count (grey). Time of day, weekdays, holidays, weather, AFL days and slope all sit on the overall error. For the portable model (`fairness_by_group_portable.png`), ten groups are worse, led by the same quiet sensors (1.87 times) and night (1.11 times).*

The portable model's charts, the calibration curves and `summary.json` (the run ids, metrics and tuned values behind every number here) are in [`docs/models/figures/registered_2026-11-16/`](docs/models/figures/registered_2026-11-16/).

### The buffered retrain

The second `stoa_train` run on the VM, `ci__20261116T043438` (16 November 2026, code `9396ec0`, the same data version, `tune` off), was the first on main with the buffered folds. It reused the registered run's searched parameters (`--params-from`), passed every gate check, and registered v2 of both models. Neither was promoted. The champion check compares raw log MAE, and v2's is a little higher than v1's (rich 0.8775 against 0.8742, portable 0.8877 against 0.8785), so v2 has the alias `challenger` and `champion` stays on v1.

| | Rich v2 | Portable v2 |
|---|---|---|
| Selected | LightGBM | LightGBM |
| log MAE, location folds (v1) | 0.877 (0.874) | 0.888 (0.878) |
| Below Space Syntax (1.024) | **14.3%** (gate: 10%) | **13.3%** |
| Below betweenness (1.090) | 19.5% | 18.6% |
| WAPE | 0.639 | 0.645 |
| Sensor rank correlation, uncalibrated / calibrated | 0.52 / 0.95 | 0.57 / 0.95 |
| 80% interval coverage, location folds (gate: 0.75 to 0.85) | 0.772 | 0.780 |
| 80% interval coverage, holdout precincts (not gated) | 0.645 | 0.600 |
| log MAE, holdout precincts | 0.878 | 1.017 |
| log MAE, event days / other days | 0.902 / 0.873 | 0.913 / 0.886 |
| log MAE after the Metro Tunnel opened | 0.851 | 0.863 |
| Worst slice (quiet sensors), times overall WAPE (gate: 2.25) | 1.64 | 1.65 |
| WAPE calibrated to 28 days of each sensor's counts | 0.424 | 0.419 |

- **v2 is essentially v1, scored on a harder test.** Both final models are fitted on every fold sensor, with the same data and the same parameters (rich LightGBM's are the 12 November values, which v1's search also picked; portable's come from v1's search). Their holdout-precinct scores match to three decimals (0.878 and 1.017). The buffer changes only the folds that score them: dropping each test sensor's neighbours from training raises the model's fold error a little (rich 0.874 to 0.877) and Space Syntax's a lot (0.980 to 1.024). The gain over Space Syntax goes from 10.8% to 14.3% (rich) and from 10.3% to 13.3% (portable). A check on raw log MAE across two fold plans can't see that. Comparing each model's gain over the Space Syntax run scored on its own folds would, and since 21 November the check does that (`6eb2401`). v2 was never promoted; the next retrain replaced v1 directly.
- **XGBoost was more accurate for rich** (0.868, which would also have beaten v1's 0.874). It was on the shortlist with LightGBM, within 3%, and LightGBM had the smaller worst slice, so selection after the bias check picked LightGBM.
- **The intervals are too narrow in the holdout precincts.** The margins that widen the final models' intervals are fitted on the location folds. In the holdout precincts, which this code is the first to score for coverage, the intervals hold 64% (rich) and 60% (portable) of hours, not 80%. Intervals for an area unlike the training sensors should be read as too narrow.
- **Mitigations.** Calibration cuts WAPE from 0.639 to 0.424 (rich). Weighting sensors equally lowers rich's worst slice from 1.64 to 1.52 for 1.2% more log MAE. For portable, weighting the volume tiers equally lowers it from 1.65 to 1.44 for 0.7% more log MAE, with WAPE unchanged (0.643 against 0.645). That's the cheapest trade any weighting has given so far ([docs/bias/model_bias.md](docs/bias/model_bias.md)).

### The current champions

Two later `stoa_train` runs on the VM, both on buffered folds with the same LightGBM parameters per variant, replaced v1:
- **22 November 2026** (code `029a275`, the first with the champion check that compares gains over each model's own Space Syntax run). Both variants were promoted: `stoa-flow-rich` v3 and `stoa-flow-portable` v3, trained on counts to 21 November (Melbourne dates).
- **30 November 2026** (code `9e5e456`). Rich v4 (counts to 29 November) replaced rich v3. Portable v4 didn't pass the champion check against portable v3 (log MAE 0.891 against 0.879), so it is registered as `challenger` and portable v3 stays the champion.

The serving release is `rich-v4_portable-v3_t0a0bad2d`. From the two runs' MLflow metrics (rich v4 run `4d7fe217`, portable v3 run `5652ec10`):

| | Rich v4 | Portable v3 |
|---|---|---|
| Selected | LightGBM | LightGBM |
| log MAE, location folds | 0.881 | 0.879 |
| Below Space Syntax (1.023) | **13.8%** (gate: 10%) | **14.0%** |
| Below betweenness (1.090) | 19.1% | 19.3% |
| WAPE | 0.639 | 0.634 |
| Sensor rank correlation, uncalibrated / calibrated | 0.54 / 0.95 | 0.59 / 0.95 |
| 80% interval coverage, location folds (gate: 0.75 to 0.85) | 0.775 | 0.779 |
| 80% interval coverage, holdout precincts (not gated) | 0.658 | 0.590 |
| log MAE, holdout precincts | 0.883 | 0.996 |
| log MAE, event days / other days | 0.911 / 0.876 | 0.905 / 0.873 |
| log MAE after the Metro Tunnel opened | 0.850 | 0.844 |
| Worst slice (quiet sensors), times overall WAPE (gate: 2.25) | 1.72 | 1.55 |
| WAPE calibrated to 28 days of each sensor's counts | 0.419 | 0.419 |

The holdout precincts, broken down by precinct, sensor and choice of calibration sensor, are in [docs/models/holdout_precincts.md](docs/models/holdout_precincts.md). The portable model loses more there than rich (0.996 against 0.883), mostly in North Melbourne and at the UniMelb edge, and both over-predict 13 of the 14 holdout sensors.

### Hyperparameter tuning

`train --tune` (or `tune` in the DAG) runs an Optuna search (TPE sampler, a form of Bayesian optimisation) of 30 trials per family and variant before training. Trials are scored by log MAE on four inner folds of the fold sensors, split by spatial group and buffered like the outer folds, on 200,000-row samples. The holdout precincts never enter. Each trial is a nested MLflow run under `tune_<family>_<variant>`, and the parent run logs the best values and Optuna's estimate of each parameter's importance. Without `--tune`, `train` uses the 12 November values below, which are checked into `configs/models.yaml` per family and variant (`tuned`), or an earlier run's parameters with `--params-from`, which is what `stoa_train` does.

The search space (`flow.candidates.<family>.search` in `configs/models.yaml`):

| Family | Searched |
|---|---|
| hgb | `learning_rate` 0.03 to 0.15 (log), `max_iter` {200, 400}, `max_leaf_nodes` 31 to 127, `min_samples_leaf` 50 to 300, `l2_regularization` 0.5 to 5 (log) |
| lgbm | `learning_rate` 0.03 to 0.15 (log), `n_estimators` {200, 400}, `num_leaves` 31 to 127, `min_child_samples` 50 to 300, `reg_lambda` 0.5 to 5 (log), `colsample_bytree` 0.5 to 1 |
| xgb | `learning_rate` 0.03 to 0.15 (log), `n_estimators` {200, 400}, `max_depth` 4 to 10, `min_child_weight` 1 to 100 (log), `reg_lambda` 0.5 to 5 (log), `colsample_bytree` 0.5 to 1 |

The results above use the parameters from the search of 12 November. For rich LightGBM those were 400 trees, a learning rate of 0.13, 94 leaves, at least 130 rows per leaf, `reg_lambda` 4.5 and 51% of features per tree. That search ran before the inner folds were buffered, so we checked it on 15 November:
- **Two buffered inner folds** (the setting then) picked more cautious values (learning rate 0.03, XGBoost trees 4 deep), which scored worse on the outer folds: rich log MAE 0.886 (13.4% below Space Syntax) and 1.148 on the holdout precincts. With two inner folds each trial trains on about half the fold sensors, minus their neighbours, which seems to reward models that underfit.
- **Four buffered inner folds** (rich, LightGBM and XGBoost) picked values close to the 12 November ones (learning rate 0.075, 96 leaves; XGBoost 7 deep) and matched them: 0.866, 15.4% below Space Syntax.

So the search now uses four inner folds, and the reported model keeps the 12 November parameters, which do as well on the folds and better on the holdout precincts (0.881 against 0.958). The details are in [docs/models/accuracy_target.md](docs/models/accuracy_target.md).

**The search in the registered run.** The `stoa_train` run of 16 November ran the full search in the pipeline: 180 trials (30 per family and variant, two unbuffered inner folds), each a nested MLflow run in `stoa-flow`. It took about 80 minutes on 8 vCPUs. For rich LightGBM it picked exactly the 12 November values above, since the search is seeded and saw the same sample. Best inner-fold log MAE per family: XGBoost 0.869, LightGBM 0.880, HGB 0.927 (rich); 0.891, 0.908 and 0.955 (portable). The best inner score didn't pick the winner: on the outer folds LightGBM (0.874) beat XGBoost (0.878), and tuned HGB did worse than the untuned HGB of 13 November (0.921 against 0.892), the underfitting that led to four inner folds.

![Tuning history of the registered run](docs/models/figures/registered_2026-11-16/tuning_history_rich.png)

*Each dot is one trial, and the lines the best so far. Most of the gain comes in the first 10 trials; HGB keeps improving to trial 16.*

### Experiment tracking

Every model run is logged to MLflow, the `mlflow` service in `docker-compose.yaml` (http://localhost:5001; `docker compose up -d mlflow` starts it alone). `src.models.tracking.run(...)` records the parameters, the metrics, the model, the git commit (and whether the tree had uncommitted changes), the DVC version of each data folder and the training frame's spec. The flow model's runs are in the `stoa-flow` experiment:
- one run per candidate and baseline, with its parameters, its fold and overall metrics, the model and a training report;
- one nested run per tuning trial, under a parent per family and variant;
- one `selected` run per variant, with its three models, the bundle, the selection tables, the charts and `model_report.md`;
- one run per bias mitigation.

Model versions live in the MLflow model registry ([below](#registry-promotion-and-rollback)). Side studies, such as the seeds above, go to their own experiment (`MLFLOW_EXPERIMENT_NAME`), so the gate never picks them up. `python -m src.models.tracking --smoke` checks the setup. More detail: [docs/models/experiment_tracking.md](docs/models/experiment_tracking.md).

<!-- TODO before submitting: add a screenshot of the stoa-flow experiment in the MLflow UI (runs compared on log_mae_cv) and one of a successful stoa_train run in Airflow's graph view, saved under docs/models/figures/. -->

### Sensitivity analysis

**Features.** `select` computes the mean absolute SHAP value of each feature (TreeExplainer on 2,000 sampled rows, on the model's log scale), and falls back to permutation importance for a model SHAP can't explain. For the selected rich model:

![Feature importance (mean |SHAP|)](docs/models/figures/feature_importance_rich.png)

The hour of day dominates (0.87), then the COVID period (0.17), harmonic closeness at 800 m (0.13), sun elevation, weekday and daylight. Next come the street and place features: junction density at 800 m, the distance to a train station, elevation, and jobs within 400 m (City of Melbourne's land use survey). The time features shape each sensor's day, and the street features set its level. Those level features are weaker, which matches where the error is.

**Hyperparameters.** Optuna's parameter importance (`param_importance.json` on each tuning parent run; Optuna 5's default estimator, PED-ANOVA) shows which settings moved the trial score. Across the 30 trials, rich LightGBM ranged from 0.871 to 1.071 log MAE, so the settings matter:

![Hyperparameter importance](docs/models/figures/hyperparameter_importance_rich.png)

For LightGBM, the number of leaves, the share of features per tree and the minimum rows per leaf matter most; for XGBoost, the share of features and the minimum child weight; for HistGradientBoosting, the number of leaves. The number of trees (200 or 400) barely matters.

The registered run's search (180 trials) agrees on the main points:

![Hyperparameter importance in the registered run](docs/models/figures/registered_2026-11-16/hyperparameter_importance_rich.png)

*Rich variant. The share of features per tree (`colsample_bytree`) matters most for LightGBM and XGBoost, then the learning rate (LightGBM) and tree depth (XGBoost); for HGB, the L2 penalty and the number of leaves. The number of trees doesn't matter in any family. Which setting ranks first moves between searches, since 30 trials per family is a small sample; the share of features and the tree size are the settings that matter in both.* We also tested much larger leaves by hand (1,000 to 30,000 rows): see [docs/models/accuracy_target.md](docs/models/accuracy_target.md).

### Bias in the model

The model uses the same 20 slices as the data stage: precinct, time of day, holidays, rain, temperature, slope, era, volume tier, amenity tier, missing hours and AFL days, plus crosstabs (`configs/bias.yaml`). The data has no people in it, so the groups that can be served worse are places, times and conditions. The check runs on out-of-fold predictions, after each sensor's first 28 days. It reports WAPE per group with Fairlearn's `MetricFrame` and 95% intervals from resampling sensors, and a group is **worse** when its whole interval is above the overall WAPE.

The check is used three times:
1. **In selection**, to choose between the near-best candidates (above).
2. **In mitigation**, where `mitigate.py` retrains the selected model with sensor-equal and volume-tier-equal weights, and calibrates it, on the same folds and slices.
3. **In the gate**, which blocks a model whose worst slice (among groups with at least 5 sensors) is over 2.25 times its overall error. In `stoa_train` that fails `check_gates`, so the model isn't registered, and the team gets an email listing the reasons.

For the selected rich model (seed 7), six groups are worse than the overall WAPE of 0.632: quiet sensors (WAPE 1.08, 1.70 times overall, 29 sensors), Southbank (1.29 times), Carlton (1.22 times, 1 sensor), sensors with few amenities nearby (1.15 times), public holidays (1.10 times) and night (1.07 times). The worst slice, quiet sensors, is under the gate's 2.25. Quiet sensors aren't missed by a bigger factor than busy ones. WAPE divides by the count, and the same miss is a larger share of a small count.

| Mitigation | log MAE | WAPE | Worst slice | Groups worse | Quiet sensors | Night | COVID era |
|---|---|---|---|---|---|---|---|
| None (selected model) | 0.865 | 0.632 | 1.70, quiet | 6 | 1.08 | 0.69 | 0.68 |
| Sensors weighted equally | 0.899 | 0.660 | 1.56, quiet | 6 | 1.02 | 0.69 | 0.70 |
| Volume tiers weighted equally | 0.895 | 0.652 | 1.65, quiet | 5 | 1.09 | 0.70 | 0.69 |
| Calibrated to 28 days of each sensor's counts | 0.603 | 0.420 | 1.69, Melbourne (Remainder) | 15 | 0.57 | 0.65 | 0.67 |

![Mitigations: overall WAPE and worst slice](docs/models/figures/mitigation_rich.png)

- **Reweighting** trades accuracy for a little fairness. Weighting every sensor equally brings the worst slice down from 1.70 to 1.56, but costs 4% in log MAE and raises the overall WAPE, and the quiet sensors only improve from 1.08 to 1.02. We keep the selected model unweighted.
- **Calibration is the mitigation we use.** Scaling each sensor to its first four weeks of counts halves the quiet sensors' error (1.08 to 0.57) and cuts the overall WAPE by a third. It's also the product's design: a site with a few weeks of local counts gets calibrated predictions. More groups count as "worse" afterwards, but only because the overall error they're compared with fell so far: 59 of the 60 groups improve in absolute terms (the exception is Parkville, with one sensor). What's left (the City's "Remainder" precinct, the COVID era, night, Docklands) is error in the daily pattern, which needs better features rather than weights or scales.
- **Trade-off we accept:** a site with no local counts keeps the uncalibrated errors, so the app should say that absolute counts on quiet streets can be off by more than their own volume, and that comparisons and rankings hold up better there.

The full write-up, with every group and the trade-offs: [docs/bias/model_bias.md](docs/bias/model_bias.md).

### Registry, promotion and rollback

`registry.py` uses the MLflow model registry, with one registered model per variant (`stoa-flow-rich`, `stoa-flow-portable`):
- **What's registered** is the selected run's bundle (`src/models/flow/bundle.py`): the mean model, the two quantile models and the interval margins as one MLflow model. `mlflow.pyfunc.load_model("models:/stoa-flow-rich@champion").predict(features)` returns `predicted`, `lower` and `upper` for each segment-hour, the count and bounds of the Predictions interface in CLAUDE.md. The current champions, rich v4 and portable v3, are bundles. Only v1 of each, registered by code from before the bundle, holds the mean model alone and returns `predicted` only.
- **Gate.** `--check` compares the latest selected run of each variant with the Space Syntax run on the same data version and fold plan. The rich variant must pass; the portable one is registered only if it passes.
- **Promotion.** `--promote` registers a model that passed the gate and moves the `champion` alias to it, unless its `log_mae_cv` is worse than the current champion's (`gates.champion_tolerance`, 0). Then it's registered as `challenger`, the champion keeps serving, and the run's email says so. This is the automatic rollback: a worse retrain is kept for inspection but never served. A tie replaces the champion, since the new model saw newer data. If the champion was scored on another fold plan or data version, the check compares each model's `log_mae_cv` divided by its own Space Syntax baseline's, since a harder fold plan raises both.
- **Rollback by hand.** `--rollback --variant rich` moves `champion` back to the version it replaced. Each champion records its predecessor, so rollback can be repeated one version at a time. With `--variant both`, nothing changes unless both variants can roll back.
- Each command writes what it did to `data/models/registry.json`.

**Where the registry lives.** On a laptop, it's the `mlflow` service in `docker-compose.yaml`. On the team's GCP VM, which runs the same stack and is where CI trains, the registry and runs are in the VM's Postgres, and every model file (the bundle, the quantile models, charts and reports) is stored in Cloud Storage at `gs://stoa-dvc-data/mlflow-artifacts` ([docs/pipeline/cloud_vm.md](docs/pipeline/cloud_vm.md)). We don't push models to GCP Artifact Registry: promotion and rollback need each version's lineage (its run, metrics and data version), which MLflow records and Artifact Registry doesn't. The serving image will go there when the API is built (Cloud Run, CLAUDE.md "Infrastructure").

### CI/CD and notifications

- **Every pull request and push to main** runs GitHub Actions (`.github/workflows/`): ruff, the unit tests, and the DAG tests in a freshly built Airflow image. The model tests run the whole path on synthetic data against a throwaway MLflow store: train, select, mitigate, gate, register, promote, refuse a worse model and roll back (`tests/models/`).
- **Training on a code push.** `.github/workflows/train.yml` ("Train flow model") runs on a push to main that changes `src/models/**`, `configs/models.yaml`, `dags/stoa_train.py` or the training frame's code, on the 2nd of each month, and by hand (with an optional Optuna search). A GitHub runner can't hold the 7.4-million-row frame, so the job starts the team's GCP VM, connects through Identity-Aware Proxy, deploys main and triggers `stoa_train` there (`ops/vm/train.sh`). It authenticates with a service-account key in the repo secret `GCP_CI_KEY`, and without the secret it logs a warning and does nothing. Details: [docs/pipeline/cloud_vm.md](docs/pipeline/cloud_vm.md), "Training from CI".
- **Validation, the bias check and registration** then run automatically in `stoa_train`. A model that fails validation or the bias check fails `check_gates`, so nothing is registered. A model worse than the champion is registered but not promoted.
- **Notifications.** `notify_team` emails the team when a run finishes: what was registered, each variant's metrics, and whether the champion changed or was kept. A failed gate emails its reasons, and any other failed task sends the failure email, with the same settings as the data pipeline's alerts ([Validation, anomalies and alerts](#validation-anomalies-and-alerts)).

### Where the model stands

- **The gate.** The team set it at 10% below Space Syntax on 16 November 2026, down from the original 15%. On the buffered folds both variants clear it on every seed: rich 14.3% to 15.5%, portable 13.1% to 13.8%. At seed 7 both also pass the other two checks (coverage 0.782 and 0.780; worst slice 1.70 and 1.67, limit 2.25).
- **What's registered.** `stoa-flow-rich` v4 and `stoa-flow-portable` v3 are the champions ([The current champions](#the-current-champions)): 13.8% and 14.0% below Space Syntax on buffered folds, all gate checks passed, from the retrains of 30 and 22 November 2026. They serve as release `rich-v4_portable-v3_t0a0bad2d`. Earlier versions: v1 (16 November, unbuffered folds, [The first registered models](#the-first-registered-models-v1)), v2 (the buffered retrain the same night, never promoted, [The buffered retrain](#the-buffered-retrain)), rich v3 (22 November, replaced by v4) and portable v4 (30 November, `challenger`). The seed study above is in the side experiment `stoa-flow-buffer`.
- **Outside Melbourne.** On NYC's counts the portable model (v3) ranks streets at 0.37 (goal 0.6), better than Space Syntax (0.21), and 5 local counts barely help ([In New York](#in-new-york-the-cross-city-test)).
- **Next for the model:** features that carry scale between cities (residential and job density, transit ridership), and calibration finer than one city-wide scale.

## Serving predictions

`src/api/` serves the registered model over HTTP (FastAPI) with CORS restricted via `STOA_CORS_ORIGINS` (defaulting to the live `stoa-dashboard` origin and local dev dashboard). `POST /predict` takes segments and local hours and returns the predicted pedestrians per hour with an 80% range; `GET /health` and `GET /model` report service readiness, model version, timezone, and map center; and `GET /locations` lists searchable valid `segment_id`s (prioritizing sensor segments). The dashboard's map layers and the planning agent's sessions are under `/map/...` and `/agent/...` ([docs/api/agent_api.md](docs/api/agent_api.md)). The model's 163 inputs are built from the segment and hour with the training code itself, and `tests/api/test_parity.py` checks on 3,000 real training rows that every column matches what training built. Weather is Open-Meteo's forecast instead of the archive, the one known difference. Details, the example request and how to run it locally: [docs/api/serving.md](docs/api/serving.md). It is deployed on Cloud Run: `stoa_train` publishes each new champion as a release in the bucket, and `.github/workflows/deploy-api.yml` builds an image with it baked in, smoke-tests the new revision before moving traffic to it, and rolls back on failure ([docs/api/deployment.md](docs/api/deployment.md)). Cloud Monitoring watches it (deployment guidelines 5.1, 5.2 and 6.5): an uptime check on `/health`, email alerts when it fails or when 5xx responses pass 5% of requests, log-based metrics on a summary the API logs with every prediction, and a daily prediction-drift check that alerts without retraining. `ops/gcp/monitoring_setup.sh` sets it up ([docs/api/deployment.md](docs/api/deployment.md#logs-and-monitoring)).

### Deploying it on a fresh machine

The deployment needs only git, Python 3, curl and the Google Cloud CLI, plus Docker for a local image build. It needs no project Python packages, data or model files: the script downloads the published release. The one-time project setup (APIs, service accounts, the image registry) is done once by the project owner and is listed in [docs/api/deployment.md](docs/api/deployment.md#1-one-time-setup-project-owner). On a clean Debian or Ubuntu machine:

```bash
# 1. Install the dependencies
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg git python3
curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
  | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
  > /etc/apt/sources.list.d/google-cloud-sdk.list
apt-get update && apt-get install -y google-cloud-cli

# 2. Get the code and log in (an account with Editor on stoa-511822)
git clone https://github.com/romit-basak/Stoa.git && cd Stoa
gcloud auth login --no-launch-browser
gcloud config set project stoa-511822

# 3. Deploy
ops/gcp/deploy_api.sh --plan                 # what would be deployed; changes nothing
ops/gcp/deploy_api.sh --force --cloud-build  # build on Cloud Build, canary, then move traffic

# 4. Verify
URL=$(gcloud run services describe stoa-api --region us-east1 --format='value(status.url)')
ops/gcp/smoke_api.sh "$URL"                  # health, release, a prediction from each model
curl -s "$URL/model"                         # release, commit, model versions, training metrics
SEG=$(curl -s "$URL/model" | python3 -c 'import json,sys; print(json.load(sys.stdin)["example_segment_id"])')
curl -s "$URL/predict" -H 'content-type: application/json' \
  -d "{\"variant\":\"rich\",\"segment_ids\":[\"$SEG\"],\"hours\":[\"2026-12-10T08:00\",\"2026-12-10T17:00\"]}"
```

`hours` are Melbourne clock times within the weather forecast (the past 92 days to about 16 days ahead), so pick a date in that window. `$URL/docs` has the interactive API docs. A deploy takes about 10 minutes, mostly the build. The script takes a lock so two deploys never overlap, and if the new revision fails its checks, the old one keeps serving. Without `--cloud-build` the image is built locally with Docker. To deploy elsewhere without touching `stoa-api`, set `STOA_API_SERVICE=<name>` (and delete that service afterwards).

In normal running nobody types these commands: `deploy-api.yml` runs the same script whenever a new champion is published.

### Interactive live dashboard and hourly forecast playback

The main demo is the Explore page at [/explore](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore) ([docs/dashboard/explore.md](docs/dashboard/explore.md)). It runs the four live case studies from presets (the Red Sox at Fenway, Fall Fest on the NEU campus, the Boston Marathon finish and a Melbourne store-siting comparison), with walkers animated on the map, a JuPedSim run at one chokepoint, and replays recorded from real API runs. The write-ups are in [docs/case_studies/](docs/case_studies/). The page described below, at the root of the same service, is the forecasting dashboard.

The live web dashboard is hosted on Cloud Run at [https://stoa-dashboard-v7azbc7y7a-ue.a.run.app](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app) (`src/dashboard/`). It connects directly to the live `stoa-api` service (auto-discovered via `/api-config.json` from `STOA_API_URL` in `src/dashboard/serve.py`) and ships with no hardcoded default predictions, dates, or landmarks:

- **On-demand user forecasting:** Users choose a **Date** within Open-Meteo's forecast window (past 92 days to next 16 days), **Time Window** (single hour, custom hour range, or full 24-hour forecast playback), **Location(s)** (click markers on the interactive OpenStreetMap Leaflet map, search/toggle sensor or segment chips from `GET /locations`, or enter custom `segment_id`s), and **Model Variant** (`rich` or `portable` from `GET /model`), then run live `POST /predict` requests directly against `stoa-api`.
- **Interactive forecast playback & outputs:** Displays live KPI cards, animated OpenStreetMap hourly forecast playback (play/pause, playback speed, hour scrubber, proportional markers, and popups), a click-to-inspect **Forecast + 80% Confidence Interval** chart per location, a searchable/sortable **Live Predictions Table** with CSV export, live **API Provenance** metadata, and **Pipeline Bias & Health** diagnostics.
- **Dynamic prediction CLI:** `src/simulation/marauders_map/predict.py` automatically selects the latest complete 24-hour date with weather coverage when `--date` is omitted.
- **Deployment:** `ops/gcp/deploy_dashboard_cloudrun.sh` (and `docker-compose.yaml` locally) auto-discovers the live `stoa-api` Cloud Run URL and wires `STOA_API_URL` into `stoa-dashboard`.

## Tests and lint

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check src tests && .venv/bin/ruff format src tests
```

CI runs on every pull request (`.github/workflows/`): ruff and the unit tests on a clean checkout, where tests that need data skip themselves, and the DAG tests in a freshly built Airflow image when the DAGs, the image or the dependencies change.

The tests use small made-up tables and cover ingestion, features, validation (including planted errors such as negative counts, duplicate rows and dropped columns), bias, DVC versioning, the model and the DAGs. The model tests (`tests/models/`) run the whole model pipeline on a synthetic frame against a throwaway MLflow store: train, select, mitigate, the gate, registering, promoting, keeping a better champion and rolling back step by step. They also check the folds (no sensor trains next to one it's scored on), the interval bundle and the report. They also test edge cases: empty inputs (no per-minute archive yet, an empty poll), missing values and the cases where they're allowed, the daylight-saving changes, outage zeros, cut-short or empty downloads, and missing credentials.

The DAG tests (`tests/dags/`) need Airflow, so they're skipped in `.venv`. To run them in the Airflow image (no Postgres needed; the override gives the run a throwaway database):

```bash
docker compose run --rm --no-deps \
  -e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/airflow.db airflow-init \
  bash -c "pip install -q pytest && cd /opt/stoa && python -m pytest tests/dags"
```

The code follows PEP 8: ruff checks pycodestyle errors and warnings and PEP 8 naming on top of its defaults, and the formatter keeps the layout consistent (settings in `pyproject.toml`).

## Running steps by hand

Every task in the DAG is a module you can run yourself. Each source is configured in `configs/data.yaml`, and each script writes to `data/raw/<source>/` with a `MANIFEST.json`.

```bash
# Melbourne (training)
.venv/bin/python -m src.ingest.melbourne_portal   # counts + archive, network, buildings, trees, POIs (~570 MB)
.venv/bin/python -m src.ingest.osm                # BBBike Melbourne extract (~90 MB)
.venv/bin/python -m src.ingest.dem                # GA 5 m LiDAR DEM clip + 30 m comparisons
.venv/bin/python -m src.ingest.worldcover         # ESA WorldCover 2021, clipped
.venv/bin/python -m src.ingest.weather            # hourly ERA5 via Open-Meteo, 2009–now
.venv/bin/python -m src.ingest.events             # AFL fixtures (Squiggle)
.venv/bin/python -m src.ingest.afl_attendance     # AFL crowd figures (AFL Tables)
.venv/bin/python -m src.ingest.calendars          # public holidays per site + Vic Important Dates (--site for one)
.venv/bin/python -m src.ingest.minute_feed --sync # per-minute counts archived in the bucket since 25 Oct 2026
.venv/bin/python -m src.ingest.train_counts      # train boardings per station and service (Transport Victoria), ~8.5 GB streamed

# NEU Boston (demonstration)
.venv/bin/python -m src.ingest.dem --site neu_boston          # USGS 3DEP 1 m clip
.venv/bin/python -m src.ingest.boston_buildings               # footprints with heights
.venv/bin/python -m src.ingest.imagery                        # NAIP 2023 clip + MassGIS 2025 tiles (~310 MB)
.venv/bin/python -m src.ingest.mbta_gated                     # MBTA gated entries at Ruggles, Mass Ave, Symphony (CC0, ~0.5 MB)

# NYC (cross-city transfer test only)
.venv/bin/python -m src.ingest.nyc                            # NYC DOT counts (~150 MB)
.venv/bin/python -m src.ingest.dem --site nyc                 # USGS 3DEP 10 m, fetched in tiles

# Stanford Drone Dataset (route-choice validation only; CC BY-NC-SA 3.0)
.venv/bin/python -m src.ingest.stanford_drone                 # 60 annotation files from a Kaggle mirror, no video (~45 MB)
.venv/bin/python -m src.ingest.stanford_drone --parse         # tracks and per-minute counts tables

# OSM, land cover and weather for the other sites
.venv/bin/python -m src.ingest.osm --site neu_boston          # likewise worldcover, weather; and --site nyc
```

Useful options:
- `melbourne_portal --only <dataset-id> ...` fetches specific datasets; `--large` also fetches the multi-GB 2018 surface model and point cloud.
- The live counts table is a rolling two-year window, so new pulls are merged into the rows we hold, never written over them.
- `osm`, `dem`, `worldcover` and `weather` take `--site` (`melbourne`, `neu_boston` or `nyc`).
- `osm` keeps an existing extract, because graph segment IDs belong to one extract; `--refresh` downloads the latest.
- `weather` re-fetches only missing years and the last two; `--full` re-fetches every year.
- School terms and university teaching periods are maintained by hand in `configs/calendars/`.

Then build the features and bias reports:

```bash
.venv/bin/python -m src.features.osm --site melbourne     # OSM graph, segment features, shade, sensor matching (~6 min)
.venv/bin/python -m src.features.osm_tables --site melbourne   # venue outlines, transit lines, walker destinations, so serving needs no extract (~12 s)
.venv/bin/python -m src.features.sensor_steepness         # footpath slope and elevation per sensor (~5 s)
.venv/bin/python -m src.features.counts_hourly            # hourly table: counts + time + weather + calendars + slope (~30 s)
.venv/bin/python -m src.pipeline.validate                 # checks on the hourly table (~45 s)
.venv/bin/python -m src.features.training_frame           # rows, features and location splits for every model (~30 s)
.venv/bin/python -m src.bias.representation               # how much data each bias slice has (~40 s)
.venv/bin/python -m src.bias.slice_errors                 # baseline error per slice and mitigations (~16 min)
.venv/bin/python -m src.features.minute_profiles          # within-hour profiles from the per-minute archive (seconds)
.venv/bin/python -m src.bias.minute_coverage              # bias in the per-minute data, and pooled profiles (seconds)
```

Other sites (what `stoa_site_build` runs):

```bash
.venv/bin/python -m src.features.osm --site neu_boston                 # graph, features, shade (~25 s; NYC ~20 min)
.venv/bin/python -m src.features.osm_tables --site neu_boston          # the tables serving reads in place of the extract
.venv/bin/python -m src.pipeline.validate_segments --site neu_boston   # checks on the site's segment table
```

The NEU Boston case study ([docs/case_studies/neu_boston.md](docs/case_studies/neu_boston.md)), on the portable model, an unvalidated transfer:

```bash
.venv/bin/python -m src.analysis.site_day --site neu_boston --model-uri <portable model>       # normal-day maps and checks
.venv/bin/python -m src.simulation.campus_event --config fall_fest_2026 --model-uri <portable model>   # Fall Fest walkers over the grid (~20 s)
```

Path segmentation for the NEU campus (needs the `segmentation` extra, in a separate environment: with torch installed, the flow-model tests crash on macOS). The full sequence for the final model, with timings, is in [docs/models/segmentation.md](docs/models/segmentation.md) ("Reproducing the final model"):

```bash
.venv/bin/python -m src.models.segmentation.prepare --naip            # mosaic at 30 cm, OSM labels, block splits (~2 min)
.venv/bin/python -m src.models.segmentation.extra_imagery             # 12 more MassGIS tiles for the wider area (227 MB)
.venv/bin/python -m src.models.segmentation.prepare --site boston_ext # the 20-tile grid
.venv/bin/python -m src.models.segmentation.baseline                  # per-pixel LightGBM baseline, own process (~27 min)
.venv/bin/python -m src.models.segmentation.train --site boston_ext --seed 0   # U-Net on MPS (~30 min); seeds 1, 2
.venv/bin/python -m src.models.segmentation.evaluate --site boston_ext        # held-out blocks; --ensemble ... --as NAME averages seeds
.venv/bin/python -m src.models.segmentation.vectorize --model NAME --threshold T # candidates -> detected_paths.parquet
.venv/bin/python -m src.models.segmentation.augment                   # separate graph copy with unconfirmed candidates
.venv/bin/python -m src.models.segmentation.audit                     # crops of the top held-out candidates for a visual check
```

Outputs go to `data/interim/osm/<site>/` (GeoParquet layers and the graph) and `data/processed/features/<site>/`:
- `counts_hourly.parquet` is the hourly training table, one row per sensor and hour. [docs/features/counts_hourly.md](docs/features/counts_hourly.md) explains it, including how it handles daylight saving.
- `sensor_osm_features.parquet` joins onto the counts on `location_id`. Columns and caveats: [docs/features/osm_features.md](docs/features/osm_features.md).
- `sensor_steepness.parquet` gives each outdoor sensor its footpath slope and elevation, which the hourly table carries.

**The per-minute counts.** The portal also publishes per-minute counts (every minute at 42 sensors, every 5 minutes at the other 57), but only for the current day: it keeps them from 00:55 Melbourne time until a reset at about 02:00 the next morning. So the `stoa_minute_feed` DAG polls every 15 minutes and merges each poll into one parquet file per Melbourne day in `gs://stoa-dvc-data/minute_feed/`. One poll has to land between Melbourne midnight and the reset (about 11 am Boston time, 10 am from 1 November), or the end of the previous day and the first hour of the new one are lost. A Slurm job on Northeastern's Explorer cluster runs the same poll around the clock ([ops/hpc/README.md](ops/hpc/README.md)). Writes are checked against the file's version, so several machines can poll without overwriting each other. More in [docs/data_cards/melbourne_minute_feed.md](docs/data_cards/melbourne_minute_feed.md).

## Repository layout

The course's example structure maps onto ours like this:

| Course example | This repo |
|---|---|
| `Data-Pipeline/` | The repo root |
| `dags/` | `dags/` |
| `data/` | `data/` (`raw/`, `interim/`, `processed/`; tracked by DVC) |
| `scripts/` | `src/` |
| `tests/` | `tests/` |
| `logs/` | `logs/` |
| `dvc.yaml` | `dvc.yaml` |
| `README.md` | `README.md` |

The code lives in `src/` rather than `scripts/` because it's a Python package: modules import each other and run with `python -m src.<module>`. The Docker mounts and DVC paths are built around this layout.

```
configs/data.yaml        data sources and site bounding boxes
configs/calendars/       hand-maintained school terms and university teaching periods
configs/features.yaml    feature settings (walk filter, POI categories, radii, graph, shade, events, sensor matching)
configs/events.yaml      sourced log of non-AFL events near the sensors
configs/sensor_overrides.yaml  hand-checked sensor-to-segment matches
configs/validation.yaml  validation thresholds; configs/schemas/ holds the expected table schema
configs/bias.yaml        bias slices: precincts, time and weather bins, eras, thresholds
configs/analysis.yaml    parameters for src/analysis/
configs/models.yaml      model settings: MLflow, the flow model's families, features, folds, tuning
                         search space, gates and selection
dags/                    Airflow DAGs (stoa_pipeline, stoa_train, stoa_site_build, stoa_minute_feed,
                         stoa_osm_watch);
                         Dockerfile and docker-compose.yaml run them
data/                    raw/, interim/, processed/ (git-ignored; versioned with DVC)
dvc.yaml, dvc.lock       pipeline stages with their inputs, and the input versions behind the committed data
logs/                    Airflow task logs (written by the containers, git-ignored)
src/ingest/              downloads (common.py has the download and manifest helpers)
src/features/            feature building (osm.py runs extract -> graph -> features -> shade -> sensors;
                         schema.py declares every column; training_frame.py builds what models see)
src/pipeline/            validation (validate, validate_segments, minute_checks), DVC versioning, osm_watch
src/bias/                bias slices, representation report, per-slice errors, per-minute coverage
src/analysis/            one-off analyses (new_openings: before/after study feasibility; site_day: normal-day predictions for a served site)
src/models/              model code (tracking.py: MLflow runs with code and data versions)
src/models/flow/         the flow model: data, baselines, candidates, tune, train, evaluate, select,
                         mitigate, bundle, registry, report
src/api/                 FastAPI inference service (POST /predict, GET /health, GET /model, GET /locations)
src/serving/             champion release bundle export and loading for Cloud Run serving
src/dashboard/           interactive live forecasting & hourly playback web dashboard (build.py, serve.py, template.html)
src/simulation/          crowd simulation and dynamic prediction scripts (marauders_map, observed egress, campus_event)
tests/                   mirrors src/; tests/dags/ checks the DAG (run in the Airflow image)
ops/gcp/                 Cloud Run deployment scripts for stoa-api, stoa-dashboard, and stoa-minute-feed
ops/hpc/                 the cluster job that polls the per-minute feed
ops/mlflow/              the MLflow tracking server image (docker-compose service `mlflow`)
ops/vm/                  the team's GCP VM: create, deploy, train, idle stop (docs/pipeline/cloud_vm.md)
notebooks/               exploration only; the pipeline doesn't run them (below)
docs/data_cards/         one card per dataset: schema, coverage, known issues
docs/features/           feature tables: how they're built, column dictionaries, joins
docs/pipeline/           validation checks, site builds, Gantt charts, the gaps review
docs/bias/               bias analysis and figures
docs/models/             the flow model, experiment tracking, the accuracy target, training periods;
                         figures/ holds the selection charts
docs/analysis/           write-ups of one-off analyses
docs/case_studies/       the case studies (NEU Boston: normal day and Fall Fest)
docs/data_licenses.md    license register; check it before adding a dataset
docs/PROJECT_CONTEXT.md  the reasoning behind decisions, scope tiers, validation plan
docs/scoping/            project scoping document (LaTeX source)
.github/workflows/       CI: lint, unit tests, DAG tests; train.yml starts training on the GCP VM
requirements.txt         pinned versions generated from pyproject.toml
CLAUDE.md                project rules and conventions
```

### Notebooks are not the pipeline

We wrote each notebook while working out a step. That step now lives in `src/`, where the DAG runs it and `tests/` tests it. Airflow doesn't run the notebooks, and nothing the pipeline produces depends on them.

| Notebook | What it explored | Where the pipeline does it | DAG task |
|---|---|---|---|
| `01_download` | Downloading the counts, sensor tables, footpath steepness, terrain and weather | `src/ingest/melbourne_portal.py`, `weather.py`, `dem.py` | `pull_counts`, `pull_weather`, `pull_static_layers` |
| `02_combine` | Merging the archive, live table and Internet Archive copy; the September 2010 fix; daylight saving; retired sensors' locations; the weather join | `src/features/counts_hourly.py`, `sensor_match.py` | `join_all`, `osm_sensor_match` |
| `03_preprocess` | Footpath slope with a terrain fallback; outage zeros; quality checks | `src/features/sensor_steepness.py`, `counts_hourly.py`, `src/pipeline/validate.py` | `sensor_steepness`, `join_all`, `validate` |
| `04_bias_slicing` | Figures for the bias write-up, drawn from the pipeline's bias outputs | reads `data/processed/bias/` | `bias_slices`, `bias_errors` |
| `05_bias_stage1` | The representation check on the notebooks' own dataset | `src/bias/representation.py` | `bias_slices` |

The notebooks' tables differ from the pipeline's in a few ways: UTC-only time, four weather variables, and a different rule for outage zeros (see `notebooks/README.md`). Use the pipeline's tables (`dvc pull` or a DAG run) for anything that feeds a model.

## Data and licenses

| Source | Coverage | License |
|---|---|---|
| Melbourne pedestrian counts | 2009-05 → 2022-10 (archive), 2022-11 → 2024-10 (the City's export as saved by the Internet Archive), 2024-10 → now (live, rolling window). Directional counts only after the archive. Metro Tunnel break from 2025-11-30. | CC BY 4.0 (portal-wide terms) |
| Melbourne per-minute counts | Archived by us since 25 Oct 2026 | CC BY 4.0 (portal-wide terms) |
| City of Melbourne layers (pedestrian network, footpath slope, buildings, trees, businesses, toilets, fountains, …) | Municipality | CC BY 4.0 |
| OpenStreetMap | Melbourne metro | ODbL 1.0 |
| GA 5 m LiDAR DEM | Study area (land voids stored as 0) | CC BY 4.0 |
| ESA WorldCover 2021 | Study area | CC BY 4.0 |
| Weather (ERA5 via Open-Meteo) | 2009 → now, hourly | CC BY 4.0; the free API is non-commercial |
| AFL games (Squiggle) and crowds (AFL Tables) | 2009 → now | No published licence (facts; credit both) |
| Event log (`configs/events.yaml`): cricket, concerts, football, Halloween | 63 events, each with a source and an archived copy | Facts; each row cites its source |
| Holidays and calendars | Holidays 2007–2027; Vic school terms 2009–2026; UniMelb 2015–2026; NEU 2026–27 | `holidays` (MIT); Vic Gov CC BY 4.0; facts |
| NEU Boston: USGS 3DEP 1 m, Boston buildings, NAIP 2023, MassGIS 2025 orthos | Campus + ~400 m | Public domain; buildings PDDL |
| NYC DOT pedestrian counts | 114 locations, 2007 → May 2026, period totals | NYC Open Data Law (no use restrictions). **Evaluation only** |
| NYC: USGS 3DEP 10 m, WorldCover | The area around the count locations | Public domain; CC BY 4.0 |
| Stanford Drone Dataset (annotations only, from a Kaggle mirror) | 8 scenes, 60 videos, 10.6M track points | CC BY-NC-SA 3.0 (the original's licence): validation and academic demonstration only; no model fine-tuned on it is shipped or distributed, and no feature code reads it |

Details and caveats are in [`docs/data_cards/`](docs/data_cards/) and [`docs/data_licenses.md`](docs/data_licenses.md).

**Attribution:** Source: City of Melbourne Open Data · © OpenStreetMap contributors · © Commonwealth of Australia (Geoscience Australia) · © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) · Weather data by Open-Meteo.com (ERA5, Copernicus/ECMWF) · AFL data via Squiggle and AFL Tables · © State of Victoria · USGS 3DEP · USDA FSA NAIP · MassGIS (Bureau of Geographic Information), Commonwealth of Massachusetts EOTSS · City of Boston · NYC Department of Transportation, via NYC Open Data.

## Project status

| Site | Role |
|---|---|
| Melbourne | Training and validation. All accuracy claims rest here. |
| Melbourne precincts (UniMelb edge, Carlton, North Melbourne) | Within-city transfer test: held out whole |
| New York City | Cross-city transfer test on NYC DOT's open counts (evaluation only, never training) |
| NEU Boston campus | Demonstration (no local ground truth) |
| Event scenario | Demonstration. Melbourne event days (centred on Marvel Stadium) are evaluated separately. |
| Marathons (stretch) | Melbourne Marathon (validation) and Boston Marathon (demonstration) |

**Done:**
- Data: ingestion for all three sites; the walking graph with plazas, entrances and inferred crossings; street, shade, event and surroundings features; the hourly table and the training frame for Melbourne; graph and features for NEU Boston and NYC; the Airflow pipelines with validation, drift, alerts, bias slicing and DVC versioning; the per-minute archive (including a 15-minute Cloud Run Job + Cloud Scheduler); CI. The state of each gap from the pipeline review is in [docs/pipeline/gaps_and_changes.md](docs/pipeline/gaps_and_changes.md).
- Model: the flow model with its baseline ladder, tuning, selection on accuracy and bias, holdout precincts, the NYC cross-city test, the calibration curve, bias mitigation, gates, the MLflow registry with promotion and rollback, result emails, and training from GitHub Actions (`stoa_train`).
- Serving & Dashboard: FastAPI inference service (`stoa-api`) deployed on Cloud Run with CI deploy, smoke tests, and rollback ([docs/api/deployment.md](docs/api/deployment.md)); interactive live forecasting & map simulation dashboard (`stoa-dashboard`) live on Cloud Run, with the Explore page as the main demo ([https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore](https://stoa-dashboard-v7azbc7y7a-ue.a.run.app/explore)).
- Infrastructure: a shared Airflow and MLflow server on a GCP VM ([docs/pipeline/cloud_vm.md](docs/pipeline/cloud_vm.md)) and serverless Cloud Run services (`stoa-api` for Melbourne, `stoa-api-boston`, `stoa-api-manhattan`, `stoa-api-sandbox` for boxes drawn on the map, `stoa-microsim`, `stoa-dashboard`, `stoa-minute-feed`).
- Simulation: observed crowds leaving Melbourne Park after concerts, route-sampling walkers fitted to them, and a JuPedSim microsimulation around one sensor ([docs/simulation/observed_egress.md](docs/simulation/observed_egress.md)).

- Path segmentation (NEU campus): a U-Net trained from scratch on OSM-derived labels over MassGIS 2025 leaf-off imagery, evaluated on held-out blocks, with detected paths written as unconfirmed candidates and an augmented graph copy. The informal-path recall criterion (>= 0.7) is not met (0.45); the default graph stays OSM-only ([docs/models/segmentation.md](docs/models/segmentation.md)).

- Simulation and visibility beyond Melbourne Park: forecast-mode walkers for events, zone walkers for campus fairs and races, JuPedSim at a chosen chokepoint on Cloud Run, and the viewshed engine behind store siting ([docs/case_studies/](docs/case_studies/)).
- LLM intake: a planner's event description becomes a structured event spec with evidence for every value, evaluated at 97.9% field accuracy ([docs/agents/eval_set_plan.md](docs/agents/eval_set_plan.md)); local knowledge becomes an adjustment whose strength the planner picks.

**Not built:** the planning assistant (an LLM that runs scenarios by calling the tools in turn) is Tier 2 and wasn't started; the chat answers with intake only, and narration of results isn't wired into the pages.

## Ground rules

The full list is in [`CLAUDE.md`](CLAUDE.md). The short version:

- Numbers come from models; the LLM only parses input and narrates results.
- Split by location, not by time. Never evaluate on sensors, areas or tiles seen in training.
- No personal data, no phone tracking, no manual people-counting.
- Non-commercial datasets are for validation and academic demonstration only; no model fine-tuned on them is shipped or distributed.
- Features must transfer: no location IDs, no calendar month. Effects Melbourne can't teach (ice, class-change surges) are labeled assumptions or left out.
- Outputs, including crowd simulations, are planning guidance, not crowd-safety certification. Amenity what-ifs and user-entered local knowledge are labeled as assumptions.

## Contributing

- Keep PRs small and focused, and say which module and interface each one touches.
- New features need tests. Model changes need an eval run.
- Config goes in `configs/`. No hard-coded paths, credentials or API keys.
- Before starting work, check its tier: Tier 1 deliverables come before Tier 2 stretch goals (`docs/PROJECT_CONTEXT.md` §11).

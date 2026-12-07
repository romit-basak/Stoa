# Deploying the prediction API

The prediction API (`src/api/`, [serving.md](serving.md)) runs on **Google Cloud Run** in project `stoa-511822`, region `us-east1`, as the service `stoa-api`. Each Cloud Run revision is a Docker image with one model release baked in. Deployment is automated end to end: a promotion in `stoa_train` publishes a release, and a GitHub workflow builds it, tests it and moves traffic to it.

## Why Cloud Run, and why bake the model in

- **Cloud Run** (serverless containers) rather than GKE, Cloud Functions or Vertex AI. The API is a stateless FastAPI container that answers in under a second. Cloud Run scales it to zero when nobody calls it, so an idle API costs nothing. It needs no cluster to run, and it has revisions and traffic splitting built in. Vertex AI endpoints bill per node-hour even when idle, and Cloud Functions would have to load ~90 MB of tables on every cold start without the container's control over startup.
- **The model is in the image**, not loaded from MLflow at startup. MLflow runs on the training VM (`stoa-ops`), which is off most of the day, so the API can't depend on it. With the model inside the image, a revision *is* a model version: rolling back the model means moving traffic to an older revision, and nothing can change under a running revision.

## How a new model reaches production

```
stoa_train (VM)                         GitHub Actions: deploy-api.yml                     Cloud Run
───────────────                         ──────────────────────────────                     ─────────
register_model
  └ champion moves only if the new
    model beats the current one
publish_champion ──── release ────►  gs://stoa-dvc-data/serving/melbourne/
  (src/serving/publish.py)              releases/<release>/ + CURRENT
        │                                         │
        └── workflow_dispatch ────►  1. read CURRENT; skip if the live API serves it
            (or the 6-hourly check)  2. download the release, build ops/gcp/api.Dockerfile
                                     3. push to Artifact Registry  ─────────────────────►  us-east1-docker.pkg.dev/
                                                                                              stoa-511822/stoa/stoa-api
                                     4. deploy a revision with no traffic ──────────────►  revision (tag: candidate)
                                     5. smoke test the candidate's own URL
                                     6. move 100% of traffic to it ─────────────────────►  serving
                                     7. smoke test the live URL; on failure, move
                                        traffic back to the previous revision
                                     8. remove the candidate tag
```

1. **Retraining keeps the better model.** `register_model` promotes a new version to `champion` only when it beats the current champion on the same footing (`src/models/flow/registry.py`). Otherwise the new version stays a `challenger`, the champion doesn't change, and nothing is deployed.
2. **`publish_champion`** (`python -m src.serving.publish`, the next `stoa_train` task) downloads each variant's `@champion` from MLflow. It loads each one and checks it against the columns the API builds, so a model the API can't serve stops here. Then it writes a release to the bucket:

   ```
   gs://stoa-dvc-data/serving/melbourne/
     CURRENT                                   the release to serve (its name)
     releases/rich-v3_portable-v3_teaae2634/
       rich/model/  rich/model.json            the MLflow model and its registry version, metrics, run id
       portable/model/  portable/model.json
       files/data/processed/features/melbourne/...   segment features, steepness, shade, gazetteer, ...
       files/data/interim/osm/melbourne/...          the graph and OSM layers the agent routes read
       files/data/raw/...                             holidays, AFL attendance, past weather, jobs and businesses
       files/data/viewshed/...                        the storefront visibility tables
       release.json                            versions, files, commit, DVC data version, time
       COMPLETE                                written last
   ```

   `table_paths` in `src/serving/publish.py` lists the files. The prediction tables, the graph and the OSM layers the agent routes read (including the build's venue outlines and transit lines, so the image needs no OSM extract) are required: a missing one stops the publish. The rest is published when present: shade, venue distances, AFL attendance, the gazetteer, the CLUE jobs and business points, the past weather, and the storefront tables.

   **The storefront tables aren't DVC-tracked.** They're built on a laptop with the `viewshed` extra (`python -m src.viewshed.links`, [storefronts.md](storefronts.md)), and the API reads only `face_points.parquet`, `visibility_links.parquet` and `links_meta.json` of the area `configs/viewshed.yaml` names under `serving.<site>`, plus `<site>/direction_splits.parquet`. Upload those to the same paths under `gs://stoa-dvc-data/viewshed/` (for example `gcloud storage cp data/viewshed/melbourne_cbd/face_points.parquet gs://stoa-dvc-data/viewshed/melbourne_cbd/`). Publishing downloads any that are missing on the VM (`sync_viewshed`). Without the three area files, the release goes out without them and `POST /storefronts/compare` answers 503.

   The release name is the two champion versions plus a hash of the tables. Publishing the same thing twice is a no-op, and a new champion (or refreshed tables) makes a new release. `CURRENT` moves only after `COMPLETE` is written, so a half-uploaded release is never served.

   **The past weather is published but isn't in the hash.** The weather ingest re-downloads the current year on every run, so hashing the weather files would make a new release, a rebuild and a "deployed" email after every retrain, even when the champions and tables hadn't changed. The archive only serves agent runs on days older than the forecast's reach: the API and the agent take the forecast first, which covers the past 92 days and the next 16, and fall back to the archive (`covering` in `src/api/weather.py`). A release keeps the archive it was first built with; `release.json` records where it ends (`weather_archive_ends`). An hour that neither covers, once a release is about three months old, is refused with the dates each source covers, never predicted without weather.
3. **`deploy-api.yml`** (its deploy step runs `ops/gcp/deploy_api.sh`) runs when publishing starts it (a `workflow_dispatch` naming the release, if the VM has `STOA_GITHUB_DISPATCH_TOKEN`), every 6 hours as a fallback check, on a push to `main` that changes the API's code or image, and by hand. It asks the live API's `GET /model` which release and commit it serves, and does nothing if they already match. A release name from a trigger reaches the script only through `env:`, and it must match `rich-vN_portable-vM_t<8 hex>`.
4. **The new revision gets traffic only after it passes `ops/gcp/smoke_api.sh`:** `/health` lists both variants, `/model` reports the expected release, and `/predict` returns a sane prediction from each variant for tomorrow, for the sensor segment `/model` names (`example_segment_id`, read from the served tables, because segment IDs change with the OSM extract). Then it checks the routes that read the graph and OSM layers: it creates an agent session and runs one hour on that segment (no LLM, no network edit), and checks that `/map/segments` (a small box around the site's centre), `/map/venues` and `/storefronts/compare` answer. Closures and walkers are left out, because they take minutes. `STOA_SMOKE_STOREFRONTS=0` skips the storefront check for a site without storefront tables. If the smoke test fails, the job fails and the old revision keeps serving. If the check after the traffic switch fails, the job moves traffic back to the previous revision. Either way the failed revision is left with no traffic and no URL; Cloud Run doesn't let the newest revision be deleted. `rollback_api.sh` tests any revision before giving it traffic, so it skips that one. The `candidate` tag is removed after every run. Every deploy passes `--set-env-vars` with only the thread counts, which replaces anything set on the service earlier, so each revision runs the settings in its image plus those.

   **The image build compiles the scenario engine.** After the release is copied in, `python -m src.api.warmup` runs one closure and one added entrance on the release's own tables. That fills the numba cache inside the image, so a new instance doesn't compile on its first closure, and it fails the build when the release lacks a table the agent routes read. It adds a few minutes to the build.

   A release that fails is retried at each 6-hourly check, emailing each time, until it's fixed or `CURRENT` moves (for example, by a rollback, below).

## Service settings

| Setting | Value | Why |
|---|---|---|
| CPU / memory | 4 vCPU, 8 GiB (`STOA_API_CPU`, `STOA_API_MEMORY`) | A closure or entrance recompute is parallel numba code: 2 to 6 minutes on 1 or 2 vCPU on a laptop, with a peak of 3 to 4 GB. The tables and both models alone take ~640 MiB |
| Timeout | 900 s | A recompute, plus any wait behind another one: one runs at a time per instance |
| Concurrency | 4 | Light requests take under a second; 4 bounds the queue behind a recompute, so a fifth request goes to another instance |
| Session affinity | on | Agent sessions live in one instance's memory. It's best effort: an instance that scales in, or a new revision, loses its sessions |
| Instances | min 0 (`STOA_API_MIN_INSTANCES`), max 2 | Zero cost when idle; a cap on a public URL. For a demo or a grading window, deploy with `STOA_API_MIN_INSTANCES=1` so one instance stays warm; it bills all the time at 4 vCPU and 8 GiB, so set it back to 0 afterwards |
| Threads | `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` = vCPUs | Set by the deploy, so numba and LightGBM don't start more threads than the instance has |
| numba | `NUMBA_CACHE_DIR=/app/.numba-cache`, `NUMBA_CPU_NAME=generic`, `NUMBA_THREADING_LAYER=omp` (image `ENV`) | The cache filled at build time is valid on any CPU; the OpenMP layer, since the workqueue layer aborts on concurrent use. Generic code has no AVX instructions, so a closure may run slower on Cloud Run than the laptop times: time one after each rollout (Verify, below) |
| Startup CPU boost | on | Loads in ~3 s locally |
| Access | public (`--allow-unauthenticated`) | A planning demo; no personal data (CLAUDE.md core rule 6) |
| Runtime account | Compute Engine default | The API calls nothing in GCP; the weather forecast is a public HTTP API |
| Labels | `stoa-release`, `stoa-commit` | What each revision carries |

The measurements behind these values, per endpoint and thread count, are in [resource_use.md](resource_use.md).

## Logs and monitoring

This section covers deployment guidelines 6.5 (logs and monitoring after deployment), and with the drift checks, 5.1 and 5.2.

- **Request logs and errors:** Cloud Run sends the container's stdout and every request to Cloud Logging: [stoa-api logs](https://console.cloud.google.com/run/detail/us-east1/stoa-api/logs?project=stoa-511822). The API writes its own lines as JSON (`severity`, `message` and fields), so Cloud Logging files them under `jsonPayload` with the right severity (`src/api/prediction_log.py`). It logs each model it loads, anything it couldn't load, and errors with their stack trace. uvicorn's access lines stay plain text.
- **One summary per prediction:** every `POST /predict`, `POST /storefronts/compare` and agent run logs a `prediction_summary` line: variant, release, model version, site, endpoint, rows, segments, hours, whether the scenario was edited, a histogram of log1p(predicted) in 0.5-wide bins from 0 to 11, and the mean log prediction and range width. It holds no request text, segment IDs or places. The fields are listed in [docs/pipeline/drift_retrain.md](../pipeline/drift_retrain.md#prediction-drift).
- **Log-based metrics:** `stoa_api_predictions` counts the summaries by variant, endpoint and release, and `stoa_api_mean_log_prediction` is the distribution of each prediction's mean log1p(predicted), by variant and endpoint. Both can be charted in Metrics Explorer as `logging.googleapis.com/user/<name>`.
- **Uptime check:** `stoa-api /health` calls `/health` every 5 minutes from three US regions, with a 60 s timeout for cold starts. It passes only on a 2xx with `"status":"ok"`, which `/health` sends once a model is loaded.
- **Alerts:** two policies email the team (`STOA_ALERT_EMAILS`) through Cloud Monitoring: *uptime check failing* (failing from more than one region for 10 minutes) and *5xx above 5% of requests* (over 10 minutes; with little traffic a single error can cross it). Each alert says where to look and how to roll back.
- **Latency, request count, 4xx/5xx, instances, memory:** the service's Metrics tab in Cloud Run, from Cloud Monitoring.
- **Deployments:** each `deploy-api.yml` run writes a summary: release, commit, image, new and previous revision, URL, result. `ops/gcp/rollback_api.sh --list` lists the revisions with their release.
- **Model quality after deployment** (decay against new counts, and the retrain it triggers): [docs/models/monitoring.md](../models/monitoring.md). **Prediction drift** (the logged histograms, last 7 days against the 28 before, alerts only): [docs/pipeline/drift_retrain.md](../pipeline/drift_retrain.md#prediction-drift).

Reading the summaries:

```bash
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="stoa-api"
  AND jsonPayload.message="prediction_summary"' \
  --project stoa-511822 --freshness 1d --limit 20 \
  --format 'table(timestamp, jsonPayload.endpoint, jsonPayload.variant, jsonPayload.release, jsonPayload.rows, jsonPayload.mean_log_pred)'
```

**Setting it up.** `ops/gcp/monitoring_setup.sh` creates the metrics, the uptime check, an email channel per address in `STOA_ALERT_EMAILS` (read from `.env` when unset; an existing channel for an address is reused) and the two policies (`ops/gcp/monitoring/`). It also grants `roles/logging.viewer` to the `stoa-airflow-dvc` account, so the VM's prediction-drift check can read the logs. Rerunning it updates what exists and creates no duplicates. It needs gcloud, python3 and curl, an Owner (for the IAM grant) and a deployed service.

```bash
ops/gcp/monitoring_setup.sh --plan   # what it would create or update
ops/gcp/monitoring_setup.sh          # do it
```

## Notifications

Every retrain and every deployment emails the team (`STOA_ALERT_EMAILS`, from the same Gmail account as the other Stoa emails):

| Email | Sent by | When |
|---|---|---|
| **Retraining triggered (decay)** | `stoa_pipeline`, `src/models/flow/retrain_trigger.py` | The decay check asked for a retrain and the cooldown allows it ([monitoring.md](../models/monitoring.md)) |
| **Retraining triggered (code change / monthly / by hand)** | `train.yml`, `src/pipeline/ci_notify.py` | `stoa_train` was queued on the VM; *couldn't be started* if the VM or SSH failed |
| **Training result** | `stoa_train`'s `notify_team`, `src/models/flow/notify.py` | The run ended: which versions were registered, and whether each became `champion` |
| **New model deployed** | `deploy-api.yml`, `src/pipeline/ci_notify.py` | A new release is live: old → new versions, holdout error, revisions, URL, rollback command. When only the code or the tables changed, the subject says *redeployed (code change / refreshed tables, same models)* |
| **Deploy failed** | `deploy-api.yml` | A check failed: which revision still serves (nothing changed for users), and the run's log |

The emails sent from GitHub Actions need three repo secrets: `STOA_ALERT_EMAILS`, `STOA_SMTP_USER` and `STOA_SMTP_PASSWORD` (the same values as the VM's `.env`). Without them the workflows log that nothing was sent and pass.

## Replicating the deployment

### 1. One-time setup (project owner)

```bash
gcloud services enable run.googleapis.com artifactregistry.googleapis.com --project stoa-511822
gcloud artifacts repositories create stoa --repository-format=docker --location=us-east1 --project stoa-511822

SA=stoa-ci-trigger@stoa-511822.iam.gserviceaccount.com
for role in roles/run.admin roles/artifactregistry.writer; do
  gcloud projects add-iam-policy-binding stoa-511822 --member "serviceAccount:$SA" --role $role
done
# Deploy as the runtime account, and read the releases.
gcloud iam service-accounts add-iam-policy-binding 993920967496-compute@developer.gserviceaccount.com \
  --member "serviceAccount:$SA" --role roles/iam.serviceAccountUser --project stoa-511822
gcloud storage buckets add-iam-policy-binding gs://stoa-dvc-data \
  --member "serviceAccount:$SA" --role roles/storage.objectViewer
# Create and delete the deploy lock (ops/gcp/deploy_lock.sh) under serving/locks/, nothing else.
gcloud storage buckets add-iam-policy-binding gs://stoa-dvc-data \
  --member "serviceAccount:$SA" --role roles/storage.objectUser \
  --condition='expression=resource.name.startsWith("projects/_/buckets/stoa-dvc-data/objects/serving/locks/"),title=stoa-deploy-lock'
```

Deploying by hand needs the same roles. A project **Editor** can deploy Cloud Run services but can't set who may call them (`run.services.setIamPolicy`, in `roles/run.admin`), so `--allow-unauthenticated` only warns and the service answers 403. The smoke test then fails, and nothing is served by mistake. To smoke-test a private service, set `STOA_SMOKE_TOKEN=$(gcloud auth print-identity-token)`.

The repo secret `GCP_CI_KEY` holds this account's JSON key (it already exists for `train.yml`; see [docs/pipeline/cloud_vm.md](../pipeline/cloud_vm.md)). For the emails ([Notifications](#notifications)), also add the repo secrets `STOA_ALERT_EMAILS`, `STOA_SMTP_USER` and `STOA_SMTP_PASSWORD`, copied from the VM's `.env`.

Optional, for a deploy straight after publishing rather than at the next 6-hourly check: create a fine-grained GitHub token on this repo with only **Actions: read and write**. That lets it start `deploy-api.yml` (a `workflow_dispatch`) but not push code. Add it to the VM's `/srv/stoa/.env` as `STOA_GITHUB_DISPATCH_TOKEN=...`, then run `ops/vm/vm.sh deploy`.

### 2. Publish a release

On the VM this is `stoa_train`'s `publish_champion` task. By hand, from a machine with the tunnel open (`ops/vm/vm.sh tunnel`) and the bucket key:

```bash
MLFLOW_TRACKING_URI=http://localhost:5001 \
GOOGLE_APPLICATION_CREDENTIALS=$PWD/.secrets/stoa-airflow-dvc.json \
  .venv/bin/python -m src.serving.publish            # --dry-run builds it in data/serving/ only
```

### 3. Deploy

Automatic after a publish. By hand, either **Actions → Deploy prediction API → Run workflow** (optionally a release name, or *force* to redeploy the same one), or run the same script the workflow runs from any machine:

```bash
# A fresh machine needs only: git, the gcloud CLI, python3 and curl, plus Docker (running) for a local build. With --cloud-build, Docker isn't needed.
# Google Cloud Shell has all of them.
git clone https://github.com/romit-basak/Stoa.git && cd Stoa
gcloud auth login                      # an account with the roles in step 1
ops/gcp/deploy_api.sh --plan           # what would be deployed; changes nothing
ops/gcp/deploy_api.sh                  # deploy CURRENT (add --force to redeploy it)
```

**One change at a time.** The workflow's `concurrency` group only queues GitHub runs, so `deploy_api.sh` and `rollback_api.sh` also take a lock in the bucket, `gs://stoa-dvc-data/serving/locks/<service>` (`ops/gcp/deploy_lock.sh`). It's created only if absent, so exactly one run holds it. A run started while another holds it prints who has it and waits (up to 30 minutes; a deploy takes about 5), and then plans against what is live once the first run is done. Without the lock, two runs would tag each other's revisions and could roll back to the wrong one. The lock is deleted on exit. A lock more than an hour old is left from a killed run and is broken. `--plan` takes no lock.

`ops/gcp/deploy_api.sh` needs no Python packages, data or model files: it downloads the release from the bucket, builds the image (about 3 minutes; for `linux/amd64`, also on an Apple-silicon Mac), and pushes it. It then deploys a revision with no traffic, smoke-tests it, moves traffic, checks the live URL and rolls back if that fails, as described [above](#how-a-new-model-reaches-production). `--release <name>` deploys a named release. `STOA_API_SERVICE=<name>` deploys to another service, for a trial run that leaves `stoa-api` alone; delete that service afterwards. `--no-promote --tag <name>` deploys a revision on its own tagged URL and stops there: it is smoke-tested, traffic never moves, and the tag stays until you remove it (`gcloud run services update-traffic stoa-api --remove-tags <name>`); `STOA_API_EXTRA_ENV`, `STOA_API_THREADS` and `STOA_API_EXECUTION_ENV` change that revision's settings, which is how the variants in [resource_use.md](resource_use.md#where-the-time-goes-on-cloud-run) were measured. `--cloud-build` builds the same image on Cloud Build when Docker isn't available, and `--image <tag>` deploys an image already pushed. The script's own help is `ops/gcp/deploy_api.sh --help`, and its tests are `tests/ops/test_deploy_api.py`.

To build and run the same image on your own machine, from a dry-run release:

```bash
.venv/bin/python -m src.serving.publish --dry-run
R=$(ops/gcp/build_api_context.sh data/serving/<release> /tmp/apictx)
docker build -f /tmp/apictx/ops/gcp/api.Dockerfile --build-arg STOA_RELEASE=$R -t stoa-api /tmp/apictx
docker run --rm -p 8080:8080 stoa-api
ops/gcp/smoke_api.sh http://localhost:8080 $R
```

### 4. Verify

```bash
URL=$(gcloud run services describe stoa-api --region us-east1 --project stoa-511822 --format='value(status.url)')
ops/gcp/smoke_api.sh "$URL"                       # health, release, a prediction per variant
curl -s "$URL/model"                              # release, commit, versions, training metrics
curl -s "$URL/predict" -H 'content-type: application/json' \
  -d '{"variant":"rich","segment_ids":["715181647-2"],"hours":["2026-12-01T08:00","2026-12-01T13:00"]}'
open "$URL/docs"                                  # interactive docs
```

`hours` are local Melbourne clock times within the forecast (the past 92 and the next ~16 days).

After a rollout that changes the image, time one closure on the live service. The build log has the warm-up's closure time, but on the runner's CPU, and the image's numba code is built for a generic CPU (Service settings):

```bash
SID=$(curl -s -X POST "$URL/agent/sessions" -H 'content-type: application/json' \
  -d '{"site":"melbourne"}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')
curl -s -X POST "$URL/agent/sessions/$SID/annotations" -H 'content-type: application/json' \
  -d '{"kind":"close","segment_ids":["715181647-2"]}' > /dev/null
time curl -s -X POST "$URL/agent/sessions/$SID/run" -H 'content-type: application/json' \
  -d '{"segment_ids":["715181647-2"],"date":"2026-12-10","from_hour":17,"to_hour":19}' > /dev/null
```

Use a date within the forecast and a segment `/model` names (`example_segment_id`). Record the time in [resource_use.md](resource_use.md); the service's 900 s timeout assumes a recompute of 2 to 4 minutes.

### Rolling back

```bash
ops/gcp/rollback_api.sh --list        # revisions and their releases
ops/gcp/rollback_api.sh               # to the newest older revision that passes its test
ops/gcp/rollback_api.sh <revision>    # to a named one
```

The script:
1. **Smoke-tests the target first,** through a temporary tag URL, while the serving revision keeps all traffic. A named target that fails changes nothing. With no name, it tries the older revisions newest first (up to 3) and takes the first that passes, skipping revisions left behind by failed deploys.
2. **Moves traffic** to the target and checks the live URL.
3. **Pins `CURRENT`** to the target's release, so the 6-hourly check doesn't put the newer release back.

`CURRENT` moves again at the next `stoa_train` publish of a different champion. To keep the older model served after a retrain, also roll back the registry on the VM: `python -m src.models.flow.registry --rollback`. Running the script needs `run.admin` and write access to the bucket.

## Explore services

The Explore map (`/explore` on the dashboard, [docs/dashboard/explore.md](../dashboard/explore.md)) talks to five services besides the dashboard. All run in `stoa-511822`, `us-east1`, from images in the `stoa` Artifact Registry repository.

| Service | Serves | Size | Access | Deployed by |
|---|---|---|---|---|
| `stoa-api` | Melbourne, both models | 4 vCPU, 8 GiB | public | `deploy-api.yml` (push, publish, 6-hourly) or `deploy_api.sh` |
| `stoa-api-boston` | Boston, portable model | 4 vCPU, 12 GiB (`serve_resources`) | public | `deploy_cities.sh`, which starts `deploy-api.yml` with `site=boston` |
| `stoa-api-manhattan` | Manhattan, portable model | 4 vCPU, 12 GiB | public | the same, `site=manhattan` |
| `stoa-api-sandbox` | Melbourne at its root, drawn boxes under `/sites` (`STOA_SANDBOX=1`) | 4 vCPU, 8 GiB, CPU always allocated | public; runs as `stoa-sandbox@` | `deploy_sandbox.sh` |
| `stoa-microsim` | JuPedSim chokepoint runs ([chokepoint.md](../simulation/chokepoint.md)) | 2 vCPU, 4 GiB, concurrency 1, timeout 300 s, x86 | private: `roles/run.invoker` for the API accounts | `deploy_microsim.sh` |
| `stoa-dashboard` | the dashboard and the Explore page | 1 vCPU, 512 MiB | public with `STOA_DASHBOARD_PUBLIC=1` | `deploy_dashboard_cloudrun.sh` |

All of them scale to zero (min 0, max 2) until `demo_day.sh up` says otherwise.

**Wiring.** Every API deploy goes through `deploy_api.sh`, by hand or from the workflow. It looks up `stoa-microsim` and `stoa-dashboard` and sets three variables on the revision:
- `STOA_MICROSIM_URL`: where the chokepoint route sends runs;
- `STOA_MICROSIM_AUDIENCE`: the audience of the ID token it sends there (`src/api/service_auth.py`);
- `STOA_CORS_ORIGINS`: both of the dashboard's addresses, plus `http://localhost:8501` and `http://127.0.0.1:8501` for the page run locally.

`STOA_API_MICROSIM_URL` and `STOA_API_CORS_ORIGINS` override the lookups, and `STOA_EXPLORE_WIRING=0` turns them off for a trial service. A service that isn't found leaves its variables unset: the chokepoint route then answers 503 and the API's default origins apply. An API deployed before the microsim or the dashboard existed picks them up at its next deploy. The dashboard's `STOA_EXPLORE_CONFIG` (sites, `sandbox_url`, optional `replay_url` from `STOA_EXPLORE_REPLAY_URL`) is built from the services deployed at the time, so the dashboard goes last. It goes in through `--env-vars-file`, since the JSON holds commas.

**ID token.** The microsim is private, so the API has to send an ID token for it. That takes one change in `src/api/chokepoint_routes.py`'s `call_service`: `requests.post(..., timeout=timeout_s, headers=service_auth.auth_headers())`. Until that change is deployed, deploy the microsim with `STOA_MICROSIM_PUBLIC=1`. Each request carries its own geometry and no personal data, and `--concurrency 1` with max 2 instances caps the bill.

### One-time IAM (project owner)

The block pastes into zsh as it is: its comments have no apostrophes, which zsh would read as an opening quote when `interactivecomments` is off. It grants the deploy permission to the account gcloud is logged in as; set `DEPLOYER` to someone else's address if they will run `deploy_sandbox.sh`.

A new account can take a minute to reach Cloud Storage. If the bucket binding answers that the account does not exist, wait and run that one command again.

```bash
P=stoa-511822
# The sandbox runtime account: read and write gs://stoa-dvc-data/sandbox/, nothing else.
gcloud iam service-accounts create stoa-sandbox --display-name "Stoa sandbox API" --project $P
SBX=stoa-sandbox@$P.iam.gserviceaccount.com
cat > sandbox-condition.yaml <<'YAML'
title: stoa-sandbox-cache
description: Objects under sandbox/, and listing that prefix
expression: >-
  resource.name.startsWith("projects/_/buckets/stoa-dvc-data/objects/sandbox/") ||
  (resource.name == "projects/_/buckets/stoa-dvc-data" &&
   api.getAttribute("storage.googleapis.com/objectListPrefix", "").startsWith("sandbox/"))
YAML
gcloud storage buckets add-iam-policy-binding gs://stoa-dvc-data \
  --member "serviceAccount:$SBX" --role roles/storage.objectUser \
  --condition-from-file=sandbox-condition.yaml
# Whoever runs deploy_sandbox.sh deploys as that account.
DEPLOYER=$(gcloud config get-value account)
gcloud iam service-accounts add-iam-policy-binding $SBX --project $P \
  --member "user:$DEPLOYER" --role roles/iam.serviceAccountUser
```

`deploy_microsim.sh` grants `roles/run.invoker` on `stoa-microsim` to the default compute account and to `stoa-sandbox` itself, once the service exists. By hand, after the first microsim deploy, that is:

```bash
P=stoa-511822
for sa in 993920967496-compute@developer.gserviceaccount.com stoa-sandbox@$P.iam.gserviceaccount.com; do
  gcloud run services add-iam-policy-binding stoa-microsim --region us-east1 --project $P \
    --member "serviceAccount:$sa" --role roles/run.invoker
done
```

If the sandbox pre-fills BBBike extracts from the bucket, keep them under `sandbox/` too: it is the only prefix the sandbox's account can read. `stoa-ci-trigger` needs nothing new: `run.admin` covers the lookups.

### Bringing everything up

In this order, from a checkout of `main` with gcloud logged in:

```bash
ops/gcp/deploy_microsim.sh --cloud-build             # 1. the microsim (STOA_MICROSIM_PUBLIC=1 until the ID token ships)
gh workflow run deploy-api.yml -f force=true          # 2. Melbourne, to pick up the wiring
# 3. Boston and Manhattan: publish each release on the VM (ops/vm/vm.sh ssh), then
#    cd /srv/stoa && sudo docker compose exec -T airflow-scheduler \
#      bash -c 'cd /opt/stoa && python -m src.serving.publish --site boston'   (and manhattan)
ops/gcp/deploy_cities.sh --force                      #    starts deploy-api.yml for each
ops/gcp/deploy_sandbox.sh --cloud-build               # 4. the sandbox
STOA_DASHBOARD_PUBLIC=1 ops/gcp/deploy_dashboard_cloudrun.sh   # 5. the dashboard, last
ops/gcp/demo_day.sh up                                # 6. on the day; `down` after grading
```

Each deploy smoke-tests what it deployed: `smoke_api.sh` for the APIs (for the sandbox, `/health`, which fails when it can't write `data/`, and its `/sites` routes, since it serves no site at its root) and `smoke_microsim.sh` for the microsim (`/health`, then five walkers along a 60 m corridor). Their tests, with gcloud faked, are in `tests/ops/test_explore_ops.py`.

### Demo day and costs

`ops/gcp/demo_day.sh up` keeps one instance of each service warm with CPU always allocated; `down` puts them back to min 0 with throttled CPU; `status` shows each service's settings and what `up` costs.
- Minimum instances use the service-level setting (gcloud's `--min`). It needs no new revision and survives a redeploy, since `deploy_api.sh` only sets the revision's own minimum (`STOA_API_MIN_INSTANCES`, 0).
- CPU allocation is a revision setting. The script changes it only when the latest revision is the one serving: a failed candidate or a rollback would otherwise become the template of the new revision. A redeploy keeps whichever setting the service has.
- `down` leaves the sandbox's CPU always allocated. Its boxes build after `POST /sites` has answered, and with min 0 an idle sandbox costs nothing.
- API services are changed under the deploy lock, so the script never races a deploy.

Warm, CPU always allocated (instance-based billing, Tier 1 prices: $0.000018 per vCPU-second and $0.000002 per GiB-second, before the free tier):

| Service | Size | Per hour |
|---|---|---|
| `stoa-api`, `stoa-api-sandbox` | 4 vCPU, 8 GiB | $0.317 each |
| `stoa-api-boston`, `stoa-api-manhattan` | 4 vCPU, 12 GiB | $0.346 each |
| `stoa-microsim` | 2 vCPU, 4 GiB | $0.158 |
| `stoa-dashboard` | 1 vCPU, 512 MiB | $0.068 |
| All six | | about $1.55 an hour, $37 a day |

A second instance under load bills on top while it runs. After `down`, idle services cost nothing; images and the sandbox cache cost storage only.

## Staged bad-canary test (4 December 2026)

A deploy that would serve a broken revision never leaves it serving. We checked both ways a candidate can fail, on a throwaway service (`stoa-api-canary`, same region, same script as CI, deleted afterwards). `stoa-api` was not touched. Each bad revision was a deliberate fault in a working copy of `main` at `d888824`. The faults were never committed.

| Run | Fault injected in `src/api/app.py` | What `deploy_api.sh` did | Traffic afterwards |
|---|---|---|---|
| Baseline | none | Candidate `00002` passed its smoke test; traffic moved; live check passed | 100% on the new revision |
| Canary A | `/predict` answers 500 for the portable variant | Candidate `00008` **failed its smoke test on the tag URL**; traffic never moved; candidate tag removed; exit 1 | 100% on `00005` (the previous good revision); live smoke test passed |
| Canary B | `/predict` answers 500 except through the `candidate---` tag URL, so it passes as a candidate and breaks under live traffic | Candidate `00010` passed; traffic moved to it; **the live check failed and the script moved traffic back** to `00005`; candidate tag removed; exit 1 | 100% on `00005`; live smoke test passed |

From the Cloud Run audit log, canary B served live traffic for **19 seconds** (23:47:35 to 23:47:54 UTC): the time the live smoke test takes to fail after its retries. The candidate tag was removed 5 seconds later. Canary A never served live traffic.

To repeat it (an Editor account needs a token, because the new service can't be made public):

```bash
export STOA_SMOKE_TOKEN=$(gcloud auth print-identity-token)
STOA_API_SERVICE=stoa-api-canary ops/gcp/deploy_api.sh --force   # baseline
# inject a fault in predict() in src/api/app.py, do not commit it, then:
STOA_API_SERVICE=stoa-api-canary ops/gcp/deploy_api.sh --force   # expect exit 1, old revision serving
gcloud run services describe stoa-api-canary --region us-east1 --format='yaml(status.traffic)'
gcloud run services delete stoa-api-canary --region us-east1 --quiet
gcloud artifacts docker images delete us-east1-docker.pkg.dev/stoa-511822/stoa/stoa-api-canary --delete-tags --quiet
```

The script prints a note when the working tree has uncommitted changes under `src/`, so an image built from a fault is visibly not `main`. The same rollback path is unit-tested in `tests/ops/test_deploy_api.py`.

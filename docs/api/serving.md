# The prediction API

`src/api/` serves the registered flow model over HTTP. A caller sends street segments and local hours. It gets back the predicted pedestrians per hour with an 80% range, in the Predictions interface from CLAUDE.md: `(segment_id, hour, predicted_count, lower, upper, model_version)`. It serves the training site (Melbourne) with both variants. It runs locally against MLflow (below) or on Cloud Run with the champion baked into the image ([deployment.md](deployment.md)).

## Endpoints

| | |
|---|---|
| `GET /health` | 200 with the loaded variants once a model is loaded, 503 before. For Cloud Run and smoke tests |
| `GET /model` | Which registered version serves each variant (`stoa-flow-rich v4`), its feature count and training metrics |
| `POST /predict` | Predictions for every segment at every hour |
| `GET /docs` | Interactive documentation (FastAPI) |

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "variant": "rich",
  "segment_ids": ["715181647-2"],
  "hours": ["2026-11-23T08:00", "2026-11-23T13:00"]
}'
```

```json
{
  "site": "melbourne",
  "variant": "rich",
  "model_version": "stoa-flow-rich v4",
  "predictions": [
    {"segment_id": "715181647-2", "hour": "2026-11-23T08:00", "predicted_count": 1091.1, "lower": 365.8, "upper": 3964.3, "model_version": "stoa-flow-rich v4"},
    {"segment_id": "715181647-2", "hour": "2026-11-23T13:00", "predicted_count": 3675.0, "lower": 1297.8, "upper": 12480.5, "model_version": "stoa-flow-rich v4"}
  ],
  "sources": {
    "weather": "Open-Meteo forecast (CC BY 4.0)",
    "calendar_years_not_covered": [],
    "steepness": {"715181647-2": "sensor"},
    "segment_features": "OpenStreetMap (ODbL) and City of Melbourne open data"
  },
  "note": "Planning guidance: predicted passersby per hour with an 80% range, not a measured count."
}
```

- `hours` are whole local clock hours at the site (`HH:00`), without a UTC offset. A time with an offset, a time that isn't on the hour (08:45) and the spring-forward hour, which doesn't exist on the clock, are refused rather than guessed. The repeated autumn hour is taken as the first (daylight-saving) one, as in training.
- `variant`: `rich` uses Melbourne's own layers. `portable` uses only features any city has; it is the variant meant for other cities.
- Limits: 500 segments, 168 hours (a week) and 20,000 segment-hours per request.
- Errors: an unknown `segment_id` returns 404 with the unknown IDs. A bad hour (above), an hour without forecast weather, or a request over the limits returns 422. A variant that isn't loaded, or a weather forecast that can't be fetched or lacks a variable, returns 503.
- `sources` says where the inputs came from (core rule 3). `steepness` gives each segment's method: `sensor` (a count sensor's own values), `footpath_steepness` (the nearest survey section) or `ga_dem_5m` (terrain from the DEM).
- Predictions are planning guidance (core rule 7). On quiet streets the uncalibrated model can overshoot several times over: it predicted 357 against an actual 40 at a quiet Flinders Street crossing. Busy streets are much closer: at Town Hall it predicted 3,722 against an average of 3,272. That is the error pattern in the README's "Bias in the model".

## How a prediction's inputs are built

The model needs 163 features (rich) or 152 (portable), but a request names only a segment and an hour. `src/api/features.py` builds the rest **with the training code itself**, so served and trained features can't drift apart:

| Features | Source when serving |
|---|---|
| 134 segment features (network, amenities, land use, built form) | `osm_segment_features.parquet`, the table training's per-sensor features are rows of |
| Calendar, sun elevation, COVID and Metro Tunnel flags | `counts_hourly.time_features`, with the same holiday CSV and calendar YAMLs |
| 9 weather variables | Open-Meteo's forecast, joined by `counts_hourly.weather_for_counts` |
| Shade, events | `training_frame.shade_columns` and `event_columns` |
| Slope, local mean slope, elevation (rich) | `segment_steepness.parquet` (below) |
| Metro Tunnel stations' distance before they opened | The cap from `training_frame.design_matrix` |

`tests/api/test_parity.py` samples 3,000 real training rows and builds their features twice: through training's own path (`eligible`, `add_derived`, `Frame.matrix`) and through the API's, from only each row's segment and hour. Every column of both variants must match. Weather comes from the same archive on both sides, so the test isolates the feature code. It was checked by breaking the code on purpose: a one-hour weather shift, a dropped Metro Tunnel cap and a zeroed street feature each made it fail. It needs the DVC data, so it skips in CI and runs locally.

Loading a model also checks that it expects exactly the columns the API builds for its variant, so a schema change in training stops the API from starting instead of feeding a model the wrong columns. An alias such as `@champion` is resolved to its version number before loading, so `model_version` always names the model actually loaded, even if a promotion moves the alias at the same moment.

### Slope and elevation for every segment

Training reads slope and elevation per count sensor (`src/features/sensor_steepness.py`), but a prediction can be for any of the 111,465 segments. `src/features/segment_steepness.py` (DVC stage and DAG task `segment_steepness`) gives every segment the same values, the same way, at its midpoint:
- **the segments with a count sensor on them** (112 when first built, on 21 November 2026; the count follows the sensor match) take that sensor's values, so served features equal trained ones there;
- **40,520** take the nearest footpath-steepness section within 25 m, and the length-weighted mean within 25 m;
- **70,833** take elevation and terrain slope from the GA 5 m DEM.

DEM slope is terrain steepness, not footpath grade, as for the few sensors that use it. Most segments rely on it, so the rich model's slope features are less exact away from the surveyed footpaths.

### Weather: the one known difference

Training uses Open-Meteo's ERA5 archive, a reanalysis that lags real time by days. Serving uses Open-Meteo's forecast: the same provider and variables, but a forecast. The API asks for the past 92 and next 16 days, in GMT so the timestamps are UTC, and keeps the table for an hour. An hour is served only if every variable has a value for it, joined as training joins it (rain, precipitation and radiation from the next hour's row). The forecast's last few hours come back empty, so hours at the far end are refused, with the range that is covered in the message, rather than predicted with the weather missing. The forecast is the API's only outside call per hour; everything else is loaded at startup.

## Running it locally

```bash
uv pip install --python .venv/bin/python -e ".[api]"
ops/vm/vm.sh tunnel        # in another terminal: MLflow at localhost:5001
MLFLOW_TRACKING_URI=http://localhost:5001 \
GOOGLE_APPLICATION_CREDENTIALS=$PWD/.secrets/stoa-airflow-dvc.json \
  .venv/bin/uvicorn src.api.app:app --port 8000
open http://localhost:8000/docs
```

It needs the DVC data (`dvc pull`) and, for a site served with the rich model, `segment_steepness.parquet` (`python -m src.features.segment_steepness`, or the pipeline). A site served portable only (`sites.<site>.serve_variants: [portable]`) doesn't need it: its release leaves the table out, and the image's warm-up loads the portable model. The bucket key is needed because the model files are in `gs://stoa-dvc-data/mlflow-artifacts`.

| Setting | Default |
|---|---|
| `STOA_MODEL_URI_RICH`, `STOA_MODEL_URI_PORTABLE` | `models:/stoa-flow-<variant>@champion`. Any MLflow model URI, a local folder with a saved bundle, or a published variant folder (`model/` + `model.json`, what the Cloud Run image uses). Set one to `""` to skip that variant |
| `STOA_SITE` | the training site (`counts_hourly.site`) |

Only bundles can be served (`src/models/flow/bundle.py`: the mean model plus the 80% interval). The v1 versions are the mean model alone. The current champions, `stoa-flow-rich` v4 and `stoa-flow-portable` v3 (release `rich-v4_portable-v3_t0a0bad2d`), are bundles, so the defaults work.

On 21 November 2026, with v2 of both variants loaded, 96 segment-hours took 0.43 s.

## Sandbox mode

With `STOA_SANDBOX=1` the API serves no site of its own. Visitors draw a box of at most 1 km² on the Explore map, the service builds a site from it, and then serves that site under `/sites/{site_id}/` (`src/api/sandbox.py`; the routes are in [explore_api.md](explore_api.md), "Drawn boxes (sandbox only)").

- `POST /sites {"bbox": [...]}` checks the box with no network call (422 for one that's too big, crosses the antimeridian or is near a pole) and answers 202. The build (`src/sites/build.py`) runs in a pool of two threads, so a third build answers 409. The two builds take turns at the network metrics: numba's parallel kernels share one process-wide lock (`KERNEL_LOCK` in `src/features/network_metrics.py`, also held by closure recomputes), because numba's workqueue threading layer, the one left on macOS, aborts the process when two threads launch them at once. A box built before answers `ready` at once.
- `GET /sites/{site_id}` reports the status, the current stage, each finished stage's seconds and details (the OSM source, for one) and the metering. Progress is kept in memory and in the site's `build.json`, so a restarted instance still reports finished boxes, and reports a build it cut short as failed.
- Every route of a site's API works under `/sites/{site_id}/` once the box is ready. Each box gets its own app from `create_app`, with its own tables, weather and sessions and the shared portable model. The apps are made on first use and the three most recently used are kept in memory (`configs/sandbox.yaml`).
- The build covers the box plus 1.7 km, so the network measures of paths in the box are complete. Paths in that margin are cut off at its edge, so a box serves only the segments with `in_feature_mask` true: the map, `/predict`, `/run` and the animations cover the drawn box only. `GET /site` returns the drawn box, the unvalidated-site caveat and the box caveats.
- Weather comes from the Open-Meteo forecast at the box's centre, as on a prebuilt site; the archive holds only the recent days the build fetched.
- With `STOA_SANDBOX_BUCKET` set, a finished box's tables are uploaded to `gs://<bucket>/sandbox/<site_id>/`, and a box that isn't on local disk is downloaded from there when it's asked for.

Run it locally with the release's portable model:

```bash
STOA_SANDBOX=1 STOA_AGENT_LLM=off STOA_SITE_DIR=$PWD/data/sites \
STOA_MODEL_URI_RICH="" STOA_MODEL_URI_PORTABLE=<release>/serving/portable \
  .venv/bin/uvicorn src.api.app:app --port 8000
```

Measured on 5 December 2026 on an Apple M4 laptop, with a 0.89 km² box near Northeastern (2,012 segments in the box, 27,537 in the build):

| Step | Seconds |
|---|---|
| `POST /sites` | 0.03 |
| Build, from the POST to `ready` (OSM 16.0 from the BBBike Cambridge extract, features 24.2) | 49.8 |
| The same box after a restart (`ready` at once) | 0.11 |
| First `GET /sites/{id}/site` (loads the box) | 0.18 |
| `GET /map/segments` for the whole box (526 kB, 62 kB gzipped) | 0.17 |
| Session, then the event form (1,000 guests, two gates, 60% walk and 40% bus) | 0.04, 0.05 |
| `POST /walkers` | 28.9 |
| Walker animation (4,088 routes, 906 segments in the box) | 1.8 |
| `/run` for the whole box, 0 to 24 h | 0.86 |
| Run animation | 0.54 |

The process held about 800 MB after these steps.

## Known limitations

- **Upcoming events.** The event features know AFL games from past results and other events from the hand-kept log, so a future game that isn't in the log looks like no event. That doesn't matter in the off-season; adding the season's fixtures matters from March.
- **Event files per request.** `event_columns` reads the event log and venue distances on every call, as training's code does. It is fast enough (96 segment-hours in 0.43 s); caching them is a later optimisation.
- **Away from the surveyed footpaths,** slope comes from the DEM (above).

## Next

- Other sites (portable model and that site's tables), monitoring and drift checks.

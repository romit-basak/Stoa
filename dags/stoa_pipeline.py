"""Stoa data pipeline: pull the Melbourne sources, build OSM features, join the hourly table,
report how much data each bias slice has, validate it, and save it as a new DVC version.

Each task runs an existing `src` module as-is, from the repo mounted at /opt/stoa.

The OSM extract is pinned: a daily run keeps the file it has, and the OSM stages skip
themselves (--if-stale) unless the extract, the feature config or code, the sensor
locations or the sensor overrides changed. To move to a newer extract, trigger the DAG with
refresh_osm = true. That renumbers graph segments, so re-check the sensor overrides
afterwards; osm_sensor_match fails until stale ones are fixed.

After the data is versioned, drift_decision compares the latest weeks with the same weeks of
earlier years: drifted counts ask request_retrain for a retrain, drifted inputs alone send an
alert. Beside it, prediction_drift compares the deployed API's logged predictions of the last
week with the four weeks before, and only ever alerts.
"""

import os
from datetime import UTC, datetime, timedelta

from airflow.providers.smtp.notifications.smtp import SmtpNotifier
from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sdk import Param, dag, task

STOA = "cd /opt/stoa && python -m"

# Email the team when a task fails after its last retry. Recipients and the Gmail login come
# from .env via docker-compose.yaml; with STOA_ALERT_EMAILS unset, alerts are off.
ALERT_EMAILS = [
    e.strip() for e in os.environ.get("STOA_ALERT_EMAILS", "").split(",") if e.strip()
]
on_failure_alert = (
    [
        SmtpNotifier(
            to=ALERT_EMAILS,
            from_email=os.environ.get("STOA_SMTP_USER"),
            subject="[Stoa] {{ dag.dag_id }}: {{ ti.task_id }} failed",
            html_content=(
                "<p>Task <b>{{ ti.task_id }}</b> in <b>{{ dag.dag_id }}</b> failed after "
                "{{ ti.try_number }} tries.</p>"
                "<p>Run: {{ run_id }}</p>"
                '<p><a href="{{ ti.log_url }}">Open the log</a></p>'
            ),
        )
    ]
    if ALERT_EMAILS
    else []
)


@dag(
    dag_id="stoa_pipeline",
    start_date=datetime(2026, 10, 1, tzinfo=UTC),
    # Counts and weather arrive daily, and validation should catch a dead sensor or a stale
    # feed within a day. catchup=False: each run re-fetches from two days before the newest
    # held date, so a missed day is covered by the next run's merge.
    schedule="@daily",
    catchup=False,
    max_active_runs=1,  # two runs merging into the same parquet at once would clash
    tags=["stoa", "melbourne"],
    default_args={
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
        "on_failure_callback": on_failure_alert,
    },
    params={
        "refresh_osm": Param(
            False,
            type="boolean",
            description="Download the latest OSM extract (renumbers graph segments).",
        )
    },
)
def stoa_pipeline():
    # --- Ingest: independent downloads, so they run in parallel ---

    @task.bash
    def pull_counts():
        # Hourly counts (merged into the rows already held) and the sensor locations,
        # which sensor matching needs.
        return (
            f"{STOA} src.ingest.melbourne_portal --only "
            "pedestrian-counting-system-monthly-counts-per-hour "
            "pedestrian-counting-system-sensor-locations"
        )

    @task.bash
    def pull_weather():
        return f"{STOA} src.ingest.weather --site melbourne"

    # Exit 99 (no bucket credentials) skips it, as for dvc_push.
    @task.bash(skip_on_exit_code=99)
    def pull_minute_feed():
        # The per-minute archive (stoa_minute_feed writes it to the bucket) into data/raw,
        # where DVC versions it and validate checks it.
        return f"{STOA} src.ingest.minute_feed --sync"

    @task.bash
    def pull_calendars():
        return f"{STOA} src.ingest.calendars"

    @task.bash
    def pull_static_layers():
        # Layers that don't change day to day, so each is fetched only when it isn't held yet
        # (a fresh clone without `dvc pull`): the footpath-steepness survey and the GA 5 m DEM
        # (slope), the CLUE areas (precincts, for bias slicing) and the layers the segment
        # features and shade read: CLUE jobs, businesses, tree canopy, the City's building
        # footprints and WorldCover. Without them a fresh clone would build different features
        # from the versioned data, or fail.
        # Each step is `{ test -f FILE || { fetch; }; }`, and the steps are joined with &&.
        # The braces matter: || and && have equal precedence, so `test || cd && python` would
        # run python even when the file is held (from the wrong folder, so it fails), and a
        # failed first fetch must stop the task rather than be hidden by the second.
        raw = "/opt/stoa/data/raw"
        portal = f"{raw}/melbourne_portal"
        clue = "blocks-for-census-of-land-use-and-employment-clue"
        steps = [
            (
                f"{portal}/footpath-steepness.geojson",
                f"{STOA} src.ingest.melbourne_portal --only footpath-steepness",
            ),
            (
                f"{portal}/{clue}.geojson",
                f"{STOA} src.ingest.melbourne_portal --only {clue}",
            ),
            (
                f"{raw}/dem/melbourne_ga_lidar_5m.tif",
                f"{STOA} src.ingest.dem --site melbourne",
            ),
            *(
                (
                    f"{portal}/{name}.{ext}",
                    f"{STOA} src.ingest.melbourne_portal --only {name}",
                )
                for name, ext in [
                    ("employment-by-block-by-clue-industry", "parquet"),
                    (
                        "business-establishments-with-address-and-industry-classification",
                        "parquet",
                    ),
                    ("tree-canopies-2021-urban-forest", "geojson"),
                    ("2023-building-footprints", "geojson"),
                ]
            ),
            (
                f"{raw}/worldcover/melbourne_worldcover_2021.tif",
                f"{STOA} src.ingest.worldcover --site melbourne",
            ),
        ]
        return " && ".join(
            f"{{ test -f {path} || {{ {cmd}; }}; }}" for path, cmd in steps
        )

    @task.bash
    def pull_events():
        # AFL crowds (AFL Tables) and fixtures (Squiggle): the current season and any season
        # not held yet, one page each, so a game's crowd arrives the day after it's played.
        return f"{STOA} src.ingest.afl_attendance && {STOA} src.ingest.events"

    @task.bash
    def pull_osm(params=None):
        refresh = " --refresh" if params and params.get("refresh_osm") else ""
        return f"{STOA} src.ingest.osm --site melbourne{refresh}"

    # --- OSM features: one task per stage so each shows up on the Gantt chart ---

    @task.bash
    def osm_extract():
        return f"{STOA} src.features.osm --site melbourne --only extract --if-stale"

    @task.bash
    def osm_graph():
        return f"{STOA} src.features.osm --site melbourne --only graph --if-stale"

    @task.bash
    def osm_segment_features():
        return f"{STOA} src.features.osm --site melbourne --only features --if-stale"

    @task.bash
    def osm_shade():
        # Building shade per segment and sun position (src/features/shade.py).
        return f"{STOA} src.features.osm --site melbourne --only shade --if-stale"

    @task.bash
    def osm_sensor_match():
        return f"{STOA} src.features.osm --site melbourne --only sensors --if-stale"

    @task.bash
    def sensor_steepness():
        # Footpath slope and elevation per sensor.
        return f"{STOA} src.features.sensor_steepness"

    @task.bash
    def segment_steepness():
        # The same slope and elevation for every segment, for the prediction API (src/api).
        return f"{STOA} src.features.segment_steepness"

    @task.bash
    def osm_tables():
        # What serving reads from the extract, so the image needn't carry it
        # (src/features/osm_tables.py).
        return f"{STOA} src.features.osm_tables --site melbourne"

    @task.bash
    def gazetteer():
        # The places a planner can name, for the intake agent (src/agents/gazetteer.py).
        return f"{STOA} src.agents.gazetteer --site melbourne"

    # --- Join, validate, then version ---

    @task.bash
    def join_all():
        # Hourly training table: counts + time + weather + calendars + sensor match + slope.
        return f"{STOA} src.features.counts_hourly"

    @task.bash
    def bias_slices():
        # Bias step 1: how much data each slice (place, time, weather, era...) has against a
        # reference. Needs no model. See docs/bias/bias_slicing.md.
        return f"{STOA} src.bias.representation"

    @task.bash
    def bias_errors():
        # Bias steps 2-3: a baseline's error per slice on held-out sensors, with and without
        # reweighting. About 16 minutes, so it reruns only weekly or when its settings change.
        return f"{STOA} src.bias.slice_errors --if-older-than 7"

    @task.bash
    def training_frame():
        # The location splits, event days and feature spec every model trains from
        # (src/features/training_frame.py). About 10 s.
        return f"{STOA} src.features.training_frame"

    @task.bash
    def minute_profiles():
        # Within-hour profiles from the per-minute archive, for sensor-hours whose minutes add
        # up to the hourly table (src/features/minute_profiles.py). A few seconds.
        return f"{STOA} src.features.minute_profiles"

    @task.bash
    def minute_coverage():
        # Bias in the per-minute data: which slices the archive and its profiles under-cover
        # (src/bias/minute_coverage.py). A few seconds.
        return f"{STOA} src.bias.minute_coverage"

    # No retries: bad data fails the same way every time, so retrying would only delay the
    # failure email. Checks and thresholds: configs/validation.yaml, docs/pipeline/validation.md.
    # none_failed: pull_minute_feed is skipped on a clone without bucket credentials, and by
    # default a skipped upstream task skips everything after it, so validate, the bias steps
    # and dvc_push would quietly not run while the DAG still showed success. A failed upstream
    # task (join_all, say) still stops validate.
    @task.bash(retries=0, trigger_rule="none_failed")
    def validate():
        # Schema, Great Expectations suite, anomalies and drift on the hourly table. Fails on
        # any error-level check, so dvc_push never versions bad data.
        return f"{STOA} src.pipeline.validate"

    # Exit code 99 (src.pipeline.dvc_push.SKIP_EXIT_CODE) means there are no credentials
    # for the bucket, as on a fresh clone outside the team: skip instead of failing the run.
    @task.bash(skip_on_exit_code=99)
    def dvc_push():
        # Runs after validate, so only data that passed the checks becomes a version. It
        # uploads the data; committing the updated data/*.dvc pointers is left to a person.
        return f"{STOA} src.pipeline.dvc_push"

    # It waits for build_dashboard, so it never holds memory beside it, but runs as long as
    # validate passed (all_done_min_one_success): a failed simulation or dashboard doesn't
    # silence it, and data that failed validate is never scored.
    @task.bash(trigger_rule="all_done_min_one_success")
    def drift_decision():
        return f"{STOA} src.pipeline.drift_trigger"

    # The prediction-drift check (src/pipeline/prediction_drift.py): the API's logged
    # prediction histograms, the last 7 days against the 28 before, per variant and release.
    # It alerts and never asks for a retrain, because the queries people send move the
    # predictions too, so it doesn't feed request_retrain. It reads Cloud Logging, not the
    # day's data, so all_done: a failed data step doesn't stop it. Exit 99 (no credentials, or
    # no roles/logging.viewer) skips it, as on a clone outside the team.
    @task.bash(skip_on_exit_code=99, trigger_rule="all_done")
    def prediction_drift():
        return f"{STOA} src.pipeline.prediction_drift"

    # Merged simulation + web dashboard: runs after dvc_push with none_failed so a skipped
    # dvc_push (missing bucket credentials) still refreshes predictions, video, and dashboard.
    @task.bash(trigger_rule="none_failed")
    def run_simulation():
        return (
            f"{STOA} src.simulation.marauders_map.predict && "
            f"{STOA} src.simulation.marauders_chronicle.render"
        )

    @task.bash(trigger_rule="none_failed")
    def build_dashboard():
        return f"{STOA} src.dashboard.build --sim-root data/simulation"

    # The weekly model decay check (src/models/flow/monitor.py, docs/models/monitoring.md),
    # on Mondays only: exit 99 skips it on other days. It runs after validate, so only on data
    # that passed the checks, and last, so it never holds the hourly table beside another task.
    # all_done_min_one_success: as for drift_decision, a failed dashboard doesn't skip it.
    @task.bash(skip_on_exit_code=99, trigger_rule="all_done_min_one_success")
    def check_decay():
        return f'[ "$(date -u +%u)" = 1 ] || exit 99; {STOA} src.models.flow.monitor'

    # One trigger and one cooldown for every monitor (src/models/flow/retrain_trigger.py), so
    # two never both start stoa_train. Exit 99 unless a monitor asked for a retrain tonight
    # and no training started within the cooldown. none_failed: it still runs on days the
    # decay check is skipped, for a monitor that runs daily (data drift).
    # all_done: it runs once both monitors finish, whatever happened to them, so a failed
    # drift_decision can't drop a decay request. With no fresh request it exits 99.
    @task.bash(skip_on_exit_code=99, trigger_rule="all_done")
    def request_retrain():
        return f"{STOA} src.models.flow.retrain_trigger"

    # No retries: a retry after a trigger that went through would start a second stoa_train.
    # The reason is request_retrain's last line (its XCom): "decay" or "drift".
    retrain = TriggerDagRunOperator(
        task_id="retrain",
        trigger_dag_id="stoa_train",
        conf={"reason": "{{ ti.xcom_pull(task_ids='request_retrain') }}"},
        retries=0,
    )

    # --- Wiring ---

    counts = pull_counts()
    # Keep a handle on each stage: `a >> b >> c` returns c, so chaining onto that result
    # would attach to the last stage, not the first.
    extract = osm_extract()
    osm_features = osm_segment_features()
    built = osm_graph()
    pull_osm() >> extract >> built >> osm_features

    # Sensor matching needs both the segment features and the sensor locations.
    sensors = osm_sensor_match()
    [osm_features, counts] >> sensors

    # Slope matching needs the sensor locations and the terrain files.
    static = pull_static_layers()
    steepness = sensor_steepness()
    [static, counts] >> steepness
    # Per segment for serving: the segments, the sensor match and the sensors' values.
    seg_steepness = segment_steepness()
    [sensors, steepness] >> seg_steepness
    # Rebuilt with the graph so place IDs and streets match the extract it was built from.
    tables = osm_tables()
    extract >> tables
    # The gazetteer reads the venue outlines from the tables.
    places = gazetteer()
    [built, tables] >> places

    joined = join_all()
    [sensors, steepness, counts, pull_weather(), pull_calendars()] >> joined

    # Bias slicing runs after validation, not beside it. Both load the whole hourly table
    # (about 3 GB each at 7.4M rows), and side by side they overran Docker Desktop's default
    # 8 GB: validate was killed (exit -9). This order also keeps the bias reports to data that
    # passed the checks. Only data that went through all three is versioned.
    checked = validate()
    [joined, pull_minute_feed()] >> checked
    # Shade waits for validate too. It only needs the graph, but on a first run it would
    # otherwise build (about 3 min) while join_all and validate hold the hourly table.
    shaded = osm_shade()
    [built, checked] >> shaded
    # The training frame loads the table too (about 2 GB), so it also takes its turn.
    events = pull_events()
    frame = training_frame()
    [checked, shaded, events] >> frame
    slices = bias_slices()
    [frame, static] >> slices
    errors = bias_errors()
    slices >> errors
    profiles = minute_profiles()
    [checked, sensors, events] >> profiles
    covered = minute_coverage()
    [profiles, slices] >> covered
    pushed = dvc_push()
    [checked, errors, covered, seg_steepness, tables, places] >> pushed
    dashboard = build_dashboard()
    pushed >> run_simulation() >> dashboard
    decay = check_decay()
    [checked, dashboard] >> decay
    # Data drift reads only the columns it compares (well under 1 GB), so it can run beside
    # the decay check. Both monitors feed the one trigger.
    drift = drift_decision()
    [checked, dashboard] >> drift
    dashboard >> prediction_drift()
    [decay, drift] >> request_retrain() >> retrain


stoa_pipeline()

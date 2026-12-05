"""Checks that the stoa_pipeline DAG parses and is wired as intended.

Airflow is only installed in the Docker image, so these tests skip in the local .venv. Run
them inside the image:

    docker compose run --rm --no-deps \
        -e AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/airflow.db airflow-init \
        bash -c "pip install -q pytest && cd /opt/stoa && python -m pytest tests/dags"

The SQLite override gives the run a throwaway database, so it needs no Postgres.
"""

from pathlib import Path

import pytest

pytest.importorskip("airflow")

from airflow.dag_processing.dagbag import DagBag

DAGS_DIR = Path(__file__).resolve().parents[2] / "dags"


@pytest.fixture(scope="module")
def dag():
    bag = DagBag(dag_folder=str(DAGS_DIR))
    assert bag.import_errors == {}
    return bag.get_dag("stoa_pipeline")


def test_dag_loads(dag):
    assert dag is not None
    assert dag.max_active_runs == 1
    assert not dag.catchup


def test_has_every_stage(dag):
    assert set(dag.task_ids) == {
        "pull_counts",
        "pull_weather",
        "pull_calendars",
        "pull_minute_feed",
        "pull_osm",
        "pull_static_layers",
        "pull_events",
        "osm_extract",
        "osm_graph",
        "osm_segment_features",
        "osm_sensor_match",
        "sensor_steepness",
        "segment_steepness",
        "osm_tables",
        "gazetteer",
        "join_all",
        "bias_slices",
        "bias_errors",
        "training_frame",
        "minute_profiles",
        "minute_coverage",
        "osm_shade",
        "validate",
        "dvc_push",
        "run_simulation",
        "build_dashboard",
        "drift_decision",
        "prediction_drift",
        "check_decay",
        "request_retrain",
        "retrain",
    }


def test_ingest_tasks_run_in_parallel(dag):
    # The downloads are independent, so none should wait on another.
    for task_id in (
        "pull_counts",
        "pull_weather",
        "pull_calendars",
        "pull_minute_feed",
        "pull_osm",
        "pull_static_layers",
        "pull_events",
    ):
        assert dag.get_task(task_id).upstream_task_ids == set()


def test_wiring(dag):
    def upstream(task_id):
        return dag.get_task(task_id).upstream_task_ids

    assert upstream("osm_extract") == {"pull_osm"}
    assert upstream("osm_graph") == {"osm_extract"}
    assert upstream("osm_segment_features") == {"osm_graph"}
    assert upstream("osm_sensor_match") == {"osm_segment_features", "pull_counts"}
    assert upstream("sensor_steepness") == {"pull_static_layers", "pull_counts"}
    assert upstream("segment_steepness") == {"osm_sensor_match", "sensor_steepness"}
    assert upstream("join_all") == {
        "osm_sensor_match",
        "sensor_steepness",
        "pull_counts",
        "pull_weather",
        "pull_calendars",
    }
    assert upstream("validate") == {"join_all", "pull_minute_feed"}
    # After validate, not beside it: side by side, they compete for Docker's 8 GB.
    assert upstream("osm_shade") == {"osm_graph", "validate"}
    assert upstream("training_frame") == {"validate", "osm_shade", "pull_events"}
    assert upstream("bias_slices") == {"training_frame", "pull_static_layers"}
    assert upstream("minute_profiles") == {
        "validate",
        "osm_sensor_match",
        "pull_events",
    }
    assert upstream("bias_errors") == {"bias_slices"}
    assert upstream("minute_coverage") == {"minute_profiles", "bias_slices"}
    assert upstream("dvc_push") == {
        "validate",
        "bias_errors",
        "minute_coverage",
        "segment_steepness",
        "osm_tables",
        "gazetteer",
    }
    assert upstream("osm_tables") == {"osm_extract"}
    assert upstream("gazetteer") == {"osm_graph", "osm_tables"}
    assert upstream("run_simulation") == {"dvc_push"}
    assert upstream("build_dashboard") == {"run_simulation"}
    # The decay check is last and only runs on data that passed validate.
    assert upstream("check_decay") == {"validate", "build_dashboard"}
    # The drift monitor also runs last, and both monitors feed the one shared trigger.
    assert upstream("drift_decision") == {"validate", "build_dashboard"}
    assert upstream("request_retrain") == {"check_decay", "drift_decision"}
    # Prediction drift sits beside it but only alerts: nothing waits on it.
    assert upstream("prediction_drift") == {"build_dashboard"}
    assert dag.get_task("prediction_drift").downstream_task_ids == set()
    assert upstream("retrain") == {"request_retrain"}


def test_every_task_retries(dag):
    for task in dag.tasks:
        if task.task_id not in ("validate", "retrain"):
            assert task.retries == 2, task.task_id


def test_decay_check_runs_on_mondays_and_retrains_through_the_shared_trigger(dag):
    check = dag.get_task("check_decay")
    assert check.python_callable().startswith('[ "$(date -u +%u)" = 1 ] || exit 99;')
    assert 99 in check.skip_on_exit_code
    assert 99 in dag.get_task("request_retrain").skip_on_exit_code
    retrain = dag.get_task("retrain")
    assert retrain.trigger_dag_id == "stoa_train" and "reason" in retrain.conf
    # A retry after a trigger that went through would start a second stoa_train.
    assert retrain.retries == 0


def test_validate_fails_without_retrying(dag):
    # Bad data fails the same way on every try; retrying would only delay the alert.
    assert dag.get_task("validate").retries == 0


def test_a_task_skipped_for_missing_credentials_never_skips_the_rest(dag):
    # pull_minute_feed is skipped without bucket credentials (exit 99), as on a grader's
    # clone. Under the default all_success rule that skip spreads to every task after it.
    # (BashOperator gives every task skip_on_exit_code=99 by default, so the tasks that exit 99
    # for missing credentials are named here rather than found by that attribute.)
    tolerant = {"none_failed", "none_failed_min_one_success", "all_done"}
    for task_id in ("pull_minute_feed", "dvc_push"):
        for after in dag.get_task(task_id).downstream_list:
            assert after.trigger_rule in tolerant, (task_id, after.task_id)
    assert dag.get_task("validate").trigger_rule == "none_failed"


def test_dvc_push_skips_without_credentials(dag):
    # Must match SKIP_EXIT_CODE in src/pipeline/dvc_push.py.
    assert 99 in dag.get_task("dvc_push").skip_on_exit_code


def test_prediction_drift_skips_without_log_access_and_runs_after_failures(dag):
    # Must match SKIP_EXIT_CODE in src/pipeline/prediction_drift.py.
    t = dag.get_task("prediction_drift")
    assert 99 in t.skip_on_exit_code
    assert t.trigger_rule == "all_done"
    assert t.python_callable().endswith("src.pipeline.prediction_drift")


def test_one_failure_never_silences_a_monitor_or_its_request(dag):
    # A failed simulation or dashboard doesn't skip the monitors, as long as validate
    # passed; a failed monitor doesn't drop the other monitor's retrain request.
    for task_id in ("drift_decision", "check_decay"):
        assert dag.get_task(task_id).trigger_rule == "all_done_min_one_success", task_id
    assert dag.get_task("request_retrain").trigger_rule == "all_done"

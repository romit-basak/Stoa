"""Checks that the stoa_train DAG parses and runs its stages in order (run in the image)."""

import itertools
from pathlib import Path

import pytest

pytest.importorskip("airflow")

from airflow.dag_processing.dagbag import DagBag

DAGS_DIR = Path(__file__).resolve().parents[2] / "dags"


@pytest.fixture(scope="module")
def dag():
    bag = DagBag(dag_folder=str(DAGS_DIR))
    assert bag.import_errors == {}
    return bag.get_dag("stoa_train")


def test_runs_monthly_without_catching_up(dag):
    assert not dag.catchup and dag.max_active_runs == 1
    assert "tune" in dag.params and dag.params["reason"] == "routine"


def test_register_passes_the_reason_and_only_a_known_one(dag):
    make = dag.get_task("register_model").python_callable
    assert make(params={"reason": "decay"}).endswith("--promote --reason decay")
    assert make(params={"reason": "x; rm -rf /"}).endswith("--reason routine")


def test_stages_run_in_order(dag):
    order = [
        "train_candidates",
        "select_model",
        "mitigate_bias",
        "check_gates",
        "register_model",
    ]
    side = ["run_simulation", "build_dashboard"]
    assert set(dag.task_ids) == set(order + side + ["publish_champion", "notify_team"])
    for a, b in itertools.pairwise(order):
        assert dag.get_task(a).downstream_task_ids == {b}
    # After registration, publishing runs beside the simulation, so a failed publish
    # doesn't skip the simulation and dashboard; the team email waits for both.
    assert dag.get_task("register_model").downstream_task_ids == {
        "publish_champion",
        "run_simulation",
    }
    assert dag.get_task("run_simulation").downstream_task_ids == {"build_dashboard"}
    assert dag.get_task("notify_team").upstream_task_ids == {
        "publish_champion",
        "build_dashboard",
    }


def test_daily_pipeline_does_not_train():
    bag = DagBag(dag_folder=str(DAGS_DIR))
    assert not any("flow" in t for t in bag.get_dag("stoa_pipeline").task_ids)


def test_retrain_reuses_the_last_runs_parameters_unless_tuning(dag):
    make = dag.get_task("train_candidates").python_callable
    assert make(params={"tune": False}).endswith("--params-from data/models")
    tuned = make(params={"tune": True})
    assert tuned.endswith("--tune") and "--params-from" not in tuned

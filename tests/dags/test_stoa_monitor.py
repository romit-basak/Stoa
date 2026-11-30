"""Checks that stoa_monitor parses and retrains only after the decay check (in the image)."""

from pathlib import Path

import pytest

pytest.importorskip("airflow")

from airflow.dag_processing.dagbag import DagBag

DAGS_DIR = Path(__file__).resolve().parents[2] / "dags"


@pytest.fixture(scope="module")
def dag():
    bag = DagBag(dag_folder=str(DAGS_DIR))
    assert bag.import_errors == {}
    return bag.get_dag("stoa_monitor")


def test_runs_weekly_without_catching_up(dag):
    assert not dag.catchup and dag.max_active_runs == 1


def test_retrain_follows_the_check_and_triggers_stoa_train(dag):
    assert dag.get_task("check_decay").downstream_task_ids == {"retrain"}
    assert dag.get_task("retrain").trigger_dag_id == "stoa_train"


def test_the_check_skips_unless_a_retrain_is_due(dag):
    check = dag.get_task("check_decay")
    assert check.python_callable().endswith("src.models.flow.monitor --retrain-exit")
    assert 99 in check.skip_on_exit_code

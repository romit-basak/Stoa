"""MLflow logging for segmentation runs, in a local store kept out of git.

No torch here, so the LightGBM and evaluation processes can log too.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("stoa.segmentation")

EXPERIMENT = "stoa-segmentation"


class Tracker:
    """MLflow in a local SQLite store with artifacts beside it, else a no-op (metrics still go
    to JSON). MLflow 3 keeps the plain file store in maintenance mode, hence SQLite."""

    def __init__(self, store: Path, run_name: str, params: dict[str, Any]) -> None:
        self.mlflow = None
        try:
            import mlflow

            from src.models.tracking import git_state

            store.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(f"sqlite:///{store.resolve() / 'mlflow.db'}")
            if mlflow.get_experiment_by_name(EXPERIMENT) is None:
                mlflow.create_experiment(
                    EXPERIMENT,
                    artifact_location=(store / "artifacts").resolve().as_uri(),
                )
            mlflow.set_experiment(EXPERIMENT)
            mlflow.start_run(run_name=run_name)
            mlflow.set_tags(git_state())
            mlflow.log_params(params)
            self.mlflow = mlflow
        except Exception as e:  # noqa: BLE001 (tracking must never stop a training run)
            log.warning("MLflow unavailable (%s); writing metrics JSON only", e)

    def metrics(self, m: dict[str, float], step: int | None = None) -> None:
        if self.mlflow:
            self.mlflow.log_metrics(m, step=step)

    def artifact(self, path: Path) -> None:
        if self.mlflow:
            self.mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()

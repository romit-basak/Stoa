"""One retrain trigger and one cooldown for every monitor, so they never both start stoa_train.

A monitor that wants a retrain (src/models/flow/monitor.py for decay; a data-drift monitor can
do the same) calls `request(source, reason, out)`, which writes
<output_dir>/retrain_requests/<source>.json. stoa_pipeline's request_retrain task, after the
monitors, then runs

    python -m src.models.flow.retrain_trigger

It triggers when a request is fresh (`flow.retrain_trigger.request_max_age_hours`) and neither
a training run (MLflow, experiment stoa-flow) nor an earlier trigger
(<output_dir>/retrain_trigger.json) started within `cooldown_days`. Then it records the
trigger, emails the team why, and prints the reason as its last line: the task's XCom, which
stoa_pipeline passes to stoa_train as its `reason` ("decay" whenever the decay monitor asked;
src.models.flow.registry gives such runs a second way to replace the champion). Otherwise it
exits 99, and Airflow skips the trigger.
"""

from __future__ import annotations

import html
import json
import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd

from src.ingest.common import setup_logging
from src.models import tracking
from src.models.flow import data as flow_data
from src.pipeline import alerts

log = logging.getLogger("stoa.models")

SKIP_EXIT = 99  # Airflow's BashOperator marks the task skipped on this exit code
SOURCES = ("decay", "drift")  # also stoa_train's `reason` values, besides "routine"


def request(
    source: str, reason: str, out: Path, now: pd.Timestamp | None = None
) -> Path:
    """Ask for a retrain: `source` names the monitor, `reason` says why, for the email."""
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    folder = out / "retrain_requests"
    folder.mkdir(parents=True, exist_ok=True)
    at = (now or pd.Timestamp.now(tz="UTC")).isoformat()
    path = folder / f"{source}.json"
    path.write_text(json.dumps({"source": source, "reason": reason, "at": at}))
    return path


def fresh_requests(out: Path, now: pd.Timestamp, max_age_hours: float) -> list[dict]:
    """The requests made within `max_age_hours`: older ones are already decided."""
    fresh = []
    for f in sorted((out / "retrain_requests").glob("*.json")):
        r = json.loads(f.read_text())
        if now - pd.Timestamp(r["at"]) <= pd.Timedelta(hours=max_age_hours):
            fresh.append(r)
    return fresh


def decide(
    requests: list[dict],
    started: list[pd.Timestamp | None],
    now: pd.Timestamp,
    cooldown_days: float,
) -> tuple[str | None, str]:
    """(stoa_train's reason, or None for no retrain; why). `started`: when the last training
    run and the last trigger started, if ever."""
    if not requests:
        return None, "no monitor asked for a retrain"
    sources = [r["source"] for r in requests]
    known = [t for t in started if t is not None]
    if known:
        age = (now - max(known)) / pd.Timedelta(days=1)
        if age < cooldown_days:
            return None, (
                f"{', '.join(sources)} asked for a retrain, but the last training run or "
                f"trigger started {age:.0f} days ago (cooldown {cooldown_days} days)"
            )
    reason = "decay" if "decay" in sources else sources[0]
    return reason, "; ".join(r["reason"] for r in requests)


def last_training_start(
    client: mlflow.MlflowClient, experiment: str
) -> pd.Timestamp | None:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return None
    runs = client.search_runs(
        [exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1
    )
    return pd.Timestamp(runs[0].info.start_time, unit="ms", tz="UTC") if runs else None


def last_trigger(out: Path) -> pd.Timestamp | None:
    path = out / "retrain_trigger.json"
    return pd.Timestamp(json.loads(path.read_text())["at"]) if path.exists() else None


def main() -> None:
    setup_logging()
    cfg = tracking.load_models_config()
    fcfg = flow_data.flow_config(cfg)
    tcfg = fcfg["retrain_trigger"]
    out = flow_data.output_dir(fcfg)
    now = pd.Timestamp.now(tz="UTC")
    uri = tracking.tracking_uri(cfg)
    tracking.check_server(uri)
    mlflow.set_tracking_uri(uri)
    started = [
        last_training_start(mlflow.MlflowClient(), tracking.experiment_name(cfg)),
        last_trigger(out),
    ]
    requests = fresh_requests(out, now, tcfg["request_max_age_hours"])
    reason, why = decide(requests, started, now, tcfg["cooldown_days"])
    log.info("%s", why)
    if reason is None:
        sys.exit(SKIP_EXIT)
    record = {"at": now.isoformat(), "reason": reason, "why": why}
    (out / "retrain_trigger.json").write_text(json.dumps(record, indent=2))
    alerts.send_email(
        f"[Stoa] Retraining triggered ({reason})",
        f"<p>stoa_pipeline started stoa_train: {html.escape(why)}.</p>"
        "<p>stoa_train promotes a new model only if it beats the champion; its email "
        "reports the result. Checks: MLflow, experiment stoa-flow-monitor.</p>",
        what="the retrain trigger",
    )
    print(reason)  # the last line is the task's XCom: stoa_train's `reason`


if __name__ == "__main__":
    main()

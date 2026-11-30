"""Model decay check: is the serving champion getting worse on new counts?

For each variant, the `champion` is scored on the holdout precincts' sensors, which never
enter training, over the latest `window_days` of hours after its training run started (so none
of them can be in its training data). Its error is compared with the same model's
`log_mae_holdout` from training: the same sensors and the same metric (uncalibrated log MAE
on the rows after each sensor's calibration window, as src.models.flow.select.holdout_scores
computes it), so a rise means the city changed, not the test.

Each check is logged to the MLflow experiment `flow.monitor.experiment`, one run per variant,
so the error over time is a chart there. A window with too few days or sensors of counts is
logged as skipped and decides nothing. When a variant has decayed, the team is emailed why.

    python -m src.models.flow.monitor                 # check, log and report
    python -m src.models.flow.monitor --retrain-exit  # also exit 99 unless a retrain is due

The weekly stoa_monitor DAG runs the second form: exit 99 marks its task skipped, which skips
the stoa_train trigger after it. stoa_train promotes a new model only if it beats the champion,
so a decay-triggered retrain can't put a worse model in service.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from src.ingest.common import setup_logging
from src.models import tracking
from src.models.flow import data as flow_data
from src.models.flow.data import calibration_window
from src.models.flow.evaluate import score
from src.models.flow.registry import model_name
from src.pipeline import alerts

log = logging.getLogger("stoa.models")

SKIP_EXIT = 99  # Airflow's BashOperator marks the task skipped on this exit code


@dataclass
class Check:
    variant: str
    status: str  # ok, decayed or skipped
    reason: str
    version: str | None = None
    log_mae_window: float | None = None
    log_mae_training: float | None = None
    days: int = 0
    sensors: int = 0
    hours: int = 0
    start: str | None = None
    end: str | None = None


def window_rows(
    holdout: np.ndarray,
    sensors: np.ndarray,
    ts: pd.Series,
    after: pd.Timestamp,
    window_days: float,
    calibration_days: float,
) -> np.ndarray:
    """Rows to score: the holdout precincts' sensors, after each one's calibration window
    (as log_mae_holdout), after `after`, within `window_days` of the newest such hour."""
    keep = (holdout != "") & (holdout != "neighbour")  # the named precincts
    keep &= ~calibration_window(sensors, ts, calibration_days)
    keep &= (ts > after).to_numpy()
    if keep.any():
        newest = ts[keep].max()
        keep &= (ts > newest - pd.Timedelta(days=window_days)).to_numpy()
    return np.flatnonzero(keep)


def judge(
    variant: str,
    window: float | None,
    training: float | None,
    days: int,
    sensors: int,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """(status, reason) for one variant's window."""
    if days < cfg["min_days"] or sensors < cfg["min_sensors"]:
        return "skipped", (
            f"{variant}: only {days} days and {sensors} holdout sensors of new counts "
            f"(needs {cfg['min_days']} and {cfg['min_sensors']})"
        )
    if window is None or training is None:
        return (
            "skipped",
            f"{variant}: the champion has no log_mae_holdout to compare with",
        )
    change = window / training - 1
    what = (
        f"{variant}: holdout log MAE {window:.3f} over the last {days} days, "
        f"{change:+.1%} against {training:.3f} at training (limit +{cfg['max_increase']:.0%})"
    )
    return ("decayed" if change > cfg["max_increase"] else "ok"), what


def retrain_due(
    checks: list[Check],
    last_training: pd.Timestamp | None,
    now: pd.Timestamp,
    cfg: dict,
) -> tuple[bool, str]:
    """Whether to trigger stoa_train: a variant decayed and none trained recently."""
    if not any(c.status == "decayed" for c in checks):
        return False, "no variant has decayed"
    if last_training is not None:
        age = (now - last_training) / pd.Timedelta(days=1)
        if age < cfg["cooldown_days"]:
            return False, (
                f"decayed, but the last training run started {age:.0f} days ago "
                f"(cooldown {cfg['cooldown_days']} days)"
            )
    return True, "decayed: retraining"


def utc(ms: int, like: pd.Series) -> pd.Timestamp:
    """An MLflow time (ms since the epoch) comparable with `like`'s timestamps."""
    t = pd.Timestamp(ms, unit="ms", tz="UTC")
    return t if like.dt.tz is not None else t.tz_localize(None)


def check_variant(
    variant: str, client: mlflow.MlflowClient, fcfg: dict[str, Any]
) -> Check:
    from src.api import model as api_model

    mcfg = fcfg["monitor"]
    uri = f"models:/{model_name(variant)}@champion"
    try:
        champion = api_model.load(variant, uri)
    except MlflowException as e:
        return Check(variant, "skipped", f"{variant}: no champion to check ({e})")
    trained = client.get_run(champion.run_id).info.start_time
    data = flow_data.load(variant)
    idx = window_rows(
        data.holdout,
        data.sensors,
        data.ts,
        utc(trained, data.ts),
        mcfg["window_days"],
        fcfg["calibration_days"],
    )
    ts = data.ts.iloc[idx]
    days, sensors = ts.dt.date.nunique(), len(np.unique(data.sensors[idx]))
    window = None
    if len(idx):
        x = pd.DataFrame(data.frame.matrix(idx), columns=data.frame.columns)
        pred = champion.predict(x)["predicted"].to_numpy()
        rows = pd.DataFrame({"location_id": data.sensors[idx]})
        window = score(rows, data.y[idx], pred)["log_mae"]
    training = champion.metrics.get("log_mae_holdout")
    status, reason = judge(variant, window, training, days, sensors, mcfg)
    return Check(
        variant,
        status,
        reason,
        champion.version,
        window,
        training,
        days,
        sensors,
        len(idx),
        str(ts.min()) if len(idx) else None,
        str(ts.max()) if len(idx) else None,
    )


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


def log_check(c: Check, mcfg: dict[str, Any]) -> None:
    metrics = {
        k: v
        for k, v in {
            "log_mae_window": c.log_mae_window,
            "log_mae_training": c.log_mae_training,
            "increase": (
                c.log_mae_window / c.log_mae_training - 1
                if c.log_mae_window and c.log_mae_training
                else None
            ),
            "days": c.days,
            "sensors": c.sensors,
            "hours": c.hours,
        }.items()
        if v is not None
    }
    tags = {
        "stoa.monitor.status": c.status,
        "stoa.monitor.champion": f"{model_name(c.variant)} v{c.version or '-'}",
        "stoa.monitor.window": f"{c.start} to {c.end}",
    }
    params = {k: mcfg[k] for k in ("window_days", "max_increase", "min_days")}
    with tracking.run(
        f"monitor_{c.variant}", params=params, tags=tags, experiment=mcfg["experiment"]
    ):
        mlflow.log_metrics(metrics)


def email(checks: list[Check], due: bool, why: str) -> None:
    subject = (
        "[Stoa] Model decay: retraining triggered"
        if due
        else "[Stoa] Model decay detected, not retraining"
    )
    lines = "".join(f"<li>{c.reason}</li>" for c in checks)
    body = (
        f"<p>{why}.</p><ul>{lines}</ul>"
        "<p>stoa_train promotes a new model only if it beats the champion. "
        'Checks are in MLflow, experiment "stoa-flow-monitor".</p>'
    )
    alerts.send_email(subject, body, what="the decay alert")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=["rich", "portable", "both"], default="both")
    ap.add_argument(
        "--retrain-exit",
        action="store_true",
        help=f"exit {SKIP_EXIT} unless a retrain is due (for stoa_monitor)",
    )
    args = ap.parse_args()
    setup_logging()
    cfg = tracking.load_models_config()
    fcfg = cfg["flow"]
    mlflow.set_tracking_uri(tracking.tracking_uri(cfg))
    client = mlflow.MlflowClient()
    variants = fcfg["variants"] if args.variant == "both" else [args.variant]

    checks = [check_variant(v, client, fcfg) for v in variants]
    for c in checks:
        log.info("%s: %s", c.status, c.reason)
        log_check(c, fcfg["monitor"])
    due, why = retrain_due(
        checks,
        last_training_start(client, tracking.experiment_name(cfg)),
        pd.Timestamp.now(tz="UTC"),
        fcfg["monitor"],
    )
    log.info("%s", why)
    if any(c.status == "decayed" for c in checks):
        email(checks, due, why)
    if args.retrain_exit and not due:
        sys.exit(SKIP_EXIT)


if __name__ == "__main__":
    main()

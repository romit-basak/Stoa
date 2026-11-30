"""Model decay check: is the serving champion getting worse on new counts?

For each variant, the `champion` is scored on the holdout precincts' sensors, which never
enter training, over the latest `window_days` of hours after its training run started (so none
of them can be in its training data). Its error is compared with the same model's
`log_mae_holdout` from training: the same sensors and the same metric (uncalibrated log MAE
on the rows after each sensor's calibration window, as src.models.flow.select.holdout_scores
computes it), so a rise means the city changed, not the test.

Each check is logged to the MLflow experiment `flow.monitor.experiment`, one run per variant,
so the error over time is a chart there. A window with too few days, sensors or precincts of
counts is logged as skipped, and one touching the summer break as report-only; neither can
lead to a retrain, but a summer window above the worst summer in the backtest is emailed.
The thresholds come from a backtest of the normal spread (configs/models.yaml,
docs/models/monitoring.md).

A variant that has decayed in this check and in the previous week's asks for a retrain
through src.models.flow.retrain_trigger, the one trigger and cooldown every monitor shares, so
one bad week (a broken sensor) can't start a retrain. The team is emailed whenever a variant
has decayed.

    python -m src.models.flow.monitor [--variant rich|portable|both]

stoa_pipeline runs it on Mondays as one of its last tasks, so only after that night's data
passed validation. stoa_train promotes a new model only if it beats the champion, so a
decay-triggered retrain can't put a worse model in service.
"""

from __future__ import annotations

import argparse
import html
import logging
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
from src.models.flow.retrain_trigger import request
from src.pipeline import alerts

log = logging.getLogger("stoa.models")


@dataclass
class Check:
    variant: str
    status: str  # ok, decayed, report_only or skipped
    reason: str
    alert: bool = False  # a summer window above the worst summer in the backtest
    version: str | None = None
    log_mae_window: float | None = None
    log_mae_training: float | None = None
    days: int = 0
    sensors: int = 0
    hours: int = 0
    start: str | None = None
    end: str | None = None


def named_precincts(holdout: np.ndarray) -> np.ndarray:
    """The holdout precincts' sensors, not the buffer neighbours of the location folds."""
    return (holdout != "") & (holdout != "neighbour")


def coverage(
    sensors: np.ndarray, holdout: np.ndarray, ts: pd.Series, min_share: float
) -> tuple[int, set[str]]:
    """(sensors with at least min_share of the window's hours, their precincts)."""
    if not len(ts):
        return 0, set()
    span = (ts.max() - ts.min()) / pd.Timedelta(hours=1) + 1
    hours = pd.Series(sensors).value_counts()
    ok = hours.index[hours >= min_share * span]
    return len(ok), set(holdout[np.isin(sensors, ok)])


def in_period(start: pd.Timestamp, end: pd.Timestamp, period: list[str]) -> bool:
    """Whether a day from start to end falls in `period`, MM-DD to MM-DD across the new year."""
    days = pd.date_range(start.normalize(), end.normalize(), freq="D").strftime("%m-%d")
    first, last = period
    return bool(((days >= first) | (days <= last)).any())


def window_rows(
    holdout: np.ndarray,
    sensors: np.ndarray,
    ts: pd.Series,
    after: pd.Timestamp,
    window_days: float,
    calibration_days: float,
    has_weather: np.ndarray,
) -> np.ndarray:
    """Rows to score: the holdout precincts' sensors, after each one's calibration window
    (as log_mae_holdout), after `after`, with weather, within `window_days` of the newest
    such hour. The newest days wait for their weather (about 5 days): without it the model
    still predicts, but not as it was scored at training."""
    keep = named_precincts(holdout) & has_weather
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
    missing: list[str],
    report_only: bool,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    """(status, reason) for one variant's window: ok, decayed, report_only or skipped.

    Only `decayed` can trigger a retrain. A window touching the summer break is report_only:
    the empty campus edge lifts the error every year, and a retrain doesn't fix that.
    """
    if days < cfg["min_days"] or sensors < cfg["min_sensors"] or missing:
        gap = f", none in {', '.join(missing)}" if missing else ""
        return "skipped", (
            f"{variant}: {days} days with weather and {sensors} holdout sensors with "
            f"{cfg['min_sensor_share']:.0%} of the hours{gap} (needs {cfg['min_days']} "
            f"days, {cfg['min_sensors']} sensors and every precinct)"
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
    if report_only:
        return "report_only", f"{what}; the summer break is report-only"
    return ("decayed" if change > cfg["max_increase"] else "ok"), what


def summer_alert(
    status: str, window: float | None, training: float | None, cfg: dict[str, Any]
) -> bool:
    """A report-only (summer) window still worth an email: above the worst summer seen."""
    return (
        status == "report_only"
        and bool(window and training)
        and window / training > cfg["summer_alert_ratio"]
    )


def in_a_row(checks: list[Check], previous: dict[str, str | None]) -> list[Check]:
    """The checks that decayed this week and in the previous weekly check."""
    return [
        c
        for c in checks
        if c.status == "decayed" and previous.get(c.variant) == "decayed"
    ]


def previous_status(
    client: mlflow.MlflowClient, experiment: str, variant: str, now: pd.Timestamp
) -> str | None:
    """The status of the variant's check from the previous week: 5 to 10 days ago, so a check
    run again by hand the same week doesn't count as a second week."""
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return None
    ms = [int((now - pd.Timedelta(days=d)).timestamp() * 1000) for d in (10, 5)]
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=(
            f"tags.`stoa.monitor.variant` = '{variant}' "
            f"and attributes.start_time >= {ms[0]} and attributes.start_time <= {ms[1]}"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].data.tags.get("stoa.monitor.status") if runs else None


def has_weather(data: flow_data.Data) -> np.ndarray:
    return data.frame.hourly.filter(like="wx_").notna().any(axis=1).to_numpy()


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
        has_weather(data),
    )
    ts = data.ts.iloc[idx]
    sensors, precincts = coverage(
        data.sensors[idx], data.holdout[idx], ts, mcfg["min_sensor_share"]
    )
    missing = sorted(set(data.holdout[named_precincts(data.holdout)]) - precincts)
    window = None
    if len(idx):
        x = pd.DataFrame(data.frame.matrix(idx), columns=data.frame.columns)
        pred = champion.predict(x)["predicted"].to_numpy()
        rows = pd.DataFrame({"location_id": data.sensors[idx]})
        window = score(rows, data.y[idx], pred)["log_mae"]
    training = champion.metrics.get("log_mae_holdout")
    days = ts.dt.date.nunique()
    report_only = len(idx) > 0 and in_period(ts.min(), ts.max(), mcfg["report_only"])
    status, reason = judge(
        variant, window, training, days, sensors, missing, report_only, mcfg
    )
    alert = summer_alert(status, window, training, mcfg)
    if alert:
        reason += (
            f"; above {mcfg['summer_alert_ratio']}, the worst summer in the backtest was "
            "1.36-1.37"
        )
    return Check(
        variant,
        status,
        reason,
        alert,
        version=champion.version,
        log_mae_window=window,
        log_mae_training=training,
        days=days,
        sensors=sensors,
        hours=len(idx),
        start=str(ts.min()) if len(idx) else None,
        end=str(ts.max()) if len(idx) else None,
    )


def holdout_comparison(
    variant: str, new_uri: str, champion_uri: str, after_ms: int, fcfg: dict[str, Any]
) -> dict[str, Any]:
    """Both models' log MAE on the same holdout rows, for src.models.flow.registry's decay path:
    the recent window this check scores (hours after `after_ms`, the champion's training
    start) and every holdout hour with weather."""
    from src.api import model as api_model

    data = flow_data.load(variant)
    weather = has_weather(data)
    every = named_precincts(data.holdout) & weather
    every &= ~calibration_window(data.sensors, data.ts, fcfg["calibration_days"])
    idx = np.flatnonzero(every)
    window = window_rows(
        data.holdout,
        data.sensors,
        data.ts,
        utc(after_ms, data.ts),
        fcfg["monitor"]["window_days"],
        fcfg["calibration_days"],
        weather,
    )
    recent = np.isin(idx, window)
    x = pd.DataFrame(data.frame.matrix(idx), columns=data.frame.columns)
    rows, y = pd.DataFrame({"location_id": data.sensors[idx]}), data.y[idx]
    out: dict[str, Any] = {"recent_hours": int(recent.sum())}
    for who, uri in (("new", new_uri), ("champion", champion_uri)):
        pred = api_model.load(variant, uri).predict(x)["predicted"].to_numpy()
        out[f"{who}_all"] = score(rows, y, pred)["log_mae"]
        out[f"{who}_recent"] = (
            score(rows[recent], y[recent], pred[recent])["log_mae"]
            if recent.any()
            else None
        )
    return out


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
        "stoa.monitor.variant": c.variant,
        "stoa.monitor.status": c.status,
        "stoa.monitor.champion": f"{model_name(c.variant)} v{c.version or '-'}",
        "stoa.monitor.window": f"{c.start} to {c.end}",
    }
    params = {k: mcfg[k] for k in ("window_days", "max_increase", "min_days")}
    with tracking.run(
        f"monitor_{c.variant}", params=params, tags=tags, experiment=mcfg["experiment"]
    ):
        mlflow.log_metrics(metrics)


def email(checks: list[Check], asked: list[Check]) -> None:
    if asked:
        subject = "[Stoa] Model decay two weeks in a row: retrain requested"
        what = (
            "The decay persisted for a second week, so a retrain was requested. "
            "stoa_pipeline's request_retrain task starts stoa_train unless one ran in the "
            "cooldown, and emails when it does."
        )
    elif any(c.status == "decayed" for c in checks):
        subject = "[Stoa] Model decay seen: retrain if it persists next week"
        what = "A retrain is requested only after two weekly checks in a row."
    else:
        subject = "[Stoa] Summer window above the worst summer in the backtest"
        what = "The summer break is report-only, so nothing is retrained."
    lines = "".join(f"<li>{html.escape(c.reason)}</li>" for c in checks)
    body = (
        f"<p>{what}</p><ul>{lines}</ul>"
        '<p>Checks: MLflow, experiment "stoa-flow-monitor"; docs/models/monitoring.md.</p>'
    )
    alerts.send_email(subject, body, what="the decay alert")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=["rich", "portable", "both"], default="both")
    args = ap.parse_args()
    setup_logging()
    cfg = tracking.load_models_config()
    fcfg = flow_data.flow_config(cfg)
    mcfg = fcfg["monitor"]
    mlflow.set_tracking_uri(tracking.tracking_uri(cfg))
    client = mlflow.MlflowClient()
    variants = fcfg["variants"] if args.variant == "both" else [args.variant]
    now = pd.Timestamp.now(tz="UTC")

    previous = {
        v: previous_status(client, mcfg["experiment"], v, now) for v in variants
    }
    checks = [check_variant(v, client, fcfg) for v in variants]
    for c in checks:
        log.info("%s: %s", c.status, c.reason)
        log_check(c, mcfg)
    asked = in_a_row(checks, previous)
    if asked:
        why = "; ".join(f"{c.reason}, also decayed last week" for c in asked)
        request("decay", why, flow_data.output_dir(fcfg), now)
    if any(c.status == "decayed" or c.alert for c in checks):
        email(checks, asked)


if __name__ == "__main__":
    main()

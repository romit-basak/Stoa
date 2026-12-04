"""Prediction-drift check: alerts when the deployed API's predictions shift. It never retrains.

The prediction API logs one `prediction_summary` record per prediction, with a histogram of
log1p(predicted) in fixed bins (src/api/prediction_log.py). This check reads those records
from Cloud Logging and, for each site and model variant, sums the histograms of the latest
`window_days` (7) and of the `reference_days` (28) before them, then scores the shift with the
same population stability index (PSI) as the data-drift monitor (src/pipeline/drift_trigger.py).

- **Per release.** Only records from the release now serving count, on both sides. A new
  release resets the reference: until it has served `min_rows` predictions in the reference
  window, there is no score.
- **Enough data.** Each side needs `min_rows` predicted rows and `min_requests` records.
- **Base forecasts only.** Scenario runs with closures or entrances (`edited`) are what-ifs and
  are skipped (`skip_edited`).

On drift it emails the team, at most once every `alert_every_days`. It never asks for a
retrain, because the predictions follow the queries: a week of storefront checks
on quiet side streets, or of dashboard users looking at the CBD at night, moves the histogram
with no change in the model or in how people walk. Model decay is measured against new counts
(src/models/flow/monitor.py) and data drift against the hourly table (drift_trigger.py); those
two ask for retrains. This one says the served predictions look different and are worth a look.

Reading the logs needs Google credentials with roles/logging.viewer on the project (the
`stoa-airflow-dvc` key in the Airflow containers; ops/gcp/monitoring_setup.sh grants it).
Without credentials, or without the role, the check exits 99 and Airflow shows it as skipped.

    python -m src.pipeline.prediction_drift              # score, decide, report and alert
    python -m src.pipeline.prediction_drift --dry-run    # score and decide, print only

Settings: `prediction_drift` in configs/validation.yaml.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.pipeline.drift_trigger import last_alert, psi_shares

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_EXIT_CODE = 99
MESSAGE = "prediction_summary"
ENTRIES_URL = "https://logging.googleapis.com/v2/entries:list"

log = logging.getLogger("stoa.pipeline.prediction_drift")


class NoAccess(RuntimeError):
    """No credentials, or no permission to read the project's logs."""


@dataclass
class Result:
    """One site and variant: what was compared and how far it moved."""

    key: str
    release: str | None
    release_since: str | None
    rows_current: int
    rows_reference: int
    requests_current: int
    requests_reference: int
    psi: float | None
    drifted: bool
    reason: str
    mean_log_current: float | None = None
    mean_log_reference: float | None = None


@dataclass
class Decision:
    alert: bool
    reason: str
    window: list[str]
    reference: list[str]
    results: list[Result] = field(default_factory=list)


def config() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "validation.yaml").read_text())


def log_filter(service: str, start: datetime, end: datetime) -> str:
    """The Cloud Logging filter for the service's summaries between `start` and `end`."""
    return (
        'resource.type="cloud_run_revision" '
        f'AND resource.labels.service_name="{service}" '
        f'AND jsonPayload.message="{MESSAGE}" '
        f'AND timestamp>="{start.isoformat()}" AND timestamp<"{end.isoformat()}"'
    )


def fetch_entries(
    project: str, filter_: str, max_entries: int, session: Any = None
) -> list[dict[str, Any]]:
    """Log entries matching `filter_`, oldest first, through the Logging API's entries.list.

    Uses google-auth's default credentials (GOOGLE_APPLICATION_CREDENTIALS or a gcloud
    login). Raises NoAccess without credentials or permission.
    """
    if session is None:
        import google.auth
        from google.auth.exceptions import DefaultCredentialsError
        from google.auth.transport.requests import AuthorizedSession

        try:
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/logging.read"]
            )
        except DefaultCredentialsError as e:
            raise NoAccess(f"no Google credentials: {e}") from e
        session = AuthorizedSession(creds)
    body: dict[str, Any] = {
        "resourceNames": [f"projects/{project}"],
        "filter": filter_,
        "orderBy": "timestamp asc",
        "pageSize": 1000,
    }
    out: list[dict[str, Any]] = []
    while True:
        r = session.post(ENTRIES_URL, json=body, timeout=60)
        if r.status_code in (401, 403):
            raise NoAccess(
                f"the Logging API refused ({r.status_code}): the account needs "
                "roles/logging.viewer on the project (ops/gcp/monitoring_setup.sh)"
            )
        r.raise_for_status()
        page = r.json()
        out += page.get("entries", [])
        token = page.get("nextPageToken")
        if not token:
            return out
        if len(out) >= max_entries:
            log.warning("stopped reading after %d entries (max_entries)", len(out))
            return out
        body["pageToken"] = token


def frame(entries: Iterable[dict[str, Any]], hist: dict[str, float]) -> pd.DataFrame:
    """One row per usable summary: time, key (site/variant), release, rows, edited, mean
    log prediction and the histogram. Entries logged with other bin edges are dropped."""
    n_bins = round((hist["high"] - hist["low"]) / hist["width"])
    rows = []
    skipped = 0
    for e in entries:
        p = e.get("jsonPayload") or {}
        counts = p.get("hist")
        same_bins = (
            isinstance(counts, list)
            and len(counts) == n_bins
            and np.isclose(float(p.get("hist_low", np.nan)), hist["low"])
            and np.isclose(float(p.get("hist_width", np.nan)), hist["width"])
        )
        if not same_bins:
            skipped += 1
            continue
        rows.append(
            {
                "time": pd.Timestamp(e.get("timestamp")),
                "key": f"{p.get('site') or '?'}/{p.get('variant') or '?'}",
                "release": p.get("release") or "none",
                "rows": int(p.get("rows") or 0),
                "edited": bool(p.get("edited")),
                "mean_log_pred": p.get("mean_log_pred"),
                "hist": np.asarray(counts, float),
            }
        )
    if skipped:
        log.info("skipped %d entries logged with other histogram bins", skipped)
    cols = ["time", "key", "release", "rows", "edited", "mean_log_pred", "hist"]
    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def mean_log(df: pd.DataFrame) -> float | None:
    """The row-weighted mean of the records' mean log predictions."""
    m = pd.to_numeric(df["mean_log_pred"], errors="coerce")
    ok = m.notna() & (df["rows"] > 0)
    if not ok.any():
        return None
    return round(float(np.average(m[ok], weights=df.loc[ok, "rows"])), 4)


def compare(
    df: pd.DataFrame, key: str, start: datetime, split: datetime, cfg: dict[str, Any]
) -> Result:
    """Score one site/variant: records of its current release in [split, end) against the
    same release's records in [start, split)."""
    g = df[df["key"] == key]
    current_all = g[g["time"] >= split]
    if current_all.empty:
        return Result(
            key, None, None, 0, 0, 0, 0, None, False, "no predictions in the window"
        )
    release = str(current_all.sort_values("time")["release"].iloc[-1])
    mine = g[g["release"] == release]
    since = mine["time"].min()
    cur = mine[mine["time"] >= split]
    ref = mine[(mine["time"] >= start) & (mine["time"] < split)]
    res = Result(
        key,
        release,
        since.isoformat(),
        int(cur["rows"].sum()),
        int(ref["rows"].sum()),
        len(cur),
        len(ref),
        None,
        False,
        "",
        mean_log(cur),
        mean_log(ref),
    )
    short = [
        name
        for name, rows, n in (
            ("window", res.rows_current, res.requests_current),
            ("reference", res.rows_reference, res.requests_reference),
        )
        if rows < cfg["min_rows"] or n < cfg["min_requests"]
    ]
    if short:
        why = (
            f"too few predictions to compare ({res.rows_current} rows in "
            f"{res.requests_current} records against {res.rows_reference} in "
            f"{res.requests_reference}; each side needs {cfg['min_rows']} rows and "
            f"{cfg['min_requests']} records)"
        )
        if "reference" in short and (g["time"] < since).any():
            why += (
                f"; release {release} replaced an earlier one on {since:%Y-%m-%d}, "
                "so its reference starts then"
            )
        res.reason = why
        return res
    cur_h = np.sum(np.stack(cur["hist"].to_list()), axis=0)
    ref_h = np.sum(np.stack(ref["hist"].to_list()), axis=0)
    res.psi = round(psi_shares(ref_h / ref_h.sum(), cur_h / cur_h.sum()), 4)
    res.drifted = res.psi > cfg["psi_threshold"]
    res.reason = f"PSI {res.psi:.2f} {'above' if res.drifted else 'within'} {cfg['psi_threshold']}"
    return res


def decide(
    results: list[Result], cfg: dict[str, Any], today: date, previous: date | None
) -> tuple[bool, str]:
    """(send an alert, why). Never a retrain."""
    drifted = [r for r in results if r.drifted]
    if not drifted:
        if any(r.psi is not None for r in results):
            return False, "no prediction drift"
        return False, "not enough predictions to compare"
    names = ", ".join(f"{r.key} (PSI {r.psi:.2f})" for r in drifted)
    why = f"predictions drifted for {names}; alert only, no retrain"
    if previous is not None and (today - previous).days < cfg["alert_every_days"]:
        return False, f"{why}; alerted on {previous}"
    return True, why


def alert_html(decision: Decision, threshold: float) -> str:
    rows = "".join(
        f"<li><b>{html.escape(r.key)}</b>, release {html.escape(str(r.release))}: PSI"
        f" {r.psi:.2f}; mean log1p(prediction) {r.mean_log_reference} before,"
        f" {r.mean_log_current} now ({r.rows_current} rows in the window,"
        f" {r.rows_reference} in the reference)</li>"
        for r in decision.results
        if r.drifted
    )
    return (
        f"<p>The API's predictions from {decision.window[0]} to {decision.window[1]}"
        f" differ from those of {decision.reference[0]} to {decision.reference[1]},"
        f" with PSI above {threshold}:</p><ul>{rows}</ul>"
        "<p>No retrain was requested. The predictions follow the queries people send, so"
        " a change in what they ask about moves them with no change in the model. Check"
        " what was queried (the endpoint field of the prediction_summary logs) before"
        " reading this as model decay.</p>"
        "<p>Settings: prediction_drift in configs/validation.yaml"
        " (docs/pipeline/drift_retrain.md).</p>"
    )


def run(
    dry_run: bool = False,
    today: date | None = None,
    fetch: Callable[[str, str, int], list[dict[str, Any]]] | None = None,
) -> Decision:
    vcfg = config()
    cfg = vcfg["prediction_drift"]
    today = today or datetime.now(UTC).date()
    end = datetime.combine(today, time(0), UTC)
    split = end - timedelta(days=cfg["window_days"])
    start = split - timedelta(days=cfg["reference_days"])
    project = os.environ.get("STOA_GCP_PROJECT") or cfg["project"]
    service = os.environ.get("STOA_API_SERVICE") or cfg["service"]
    report = REPO_ROOT / vcfg["reports_dir"].format(site=vcfg["site"]) / cfg["report"]

    entries = (fetch or fetch_entries)(
        project, log_filter(service, start, end), cfg["max_entries"]
    )
    df = frame(entries, cfg["histogram"])
    if cfg.get("skip_edited", True) and not df.empty:
        df = df[~df["edited"]]
    log.info("%d prediction summaries from %s to %s", len(df), start, end)
    results = [compare(df, k, start, split, cfg) for k in sorted(df["key"].unique())]
    previous = last_alert(report)
    alert, reason = decide(results, cfg, today, previous)
    last_day = (end - timedelta(days=1)).date()
    decision = Decision(
        alert,
        reason,
        [str(split.date()), str(last_day)],
        [str(start.date()), str((split - timedelta(days=1)).date())],
        results,
    )
    log.info("alert: %s (%s)", alert, reason)
    for r in results:
        log.info("%s: %s", r.key, r.reason)
    if dry_run:
        return decision

    alerted_on = str(today) if alert else (str(previous) if previous else None)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {"decided_on": str(today), "alerted_on": alerted_on, **asdict(decision)},
            indent=2,
        )
    )
    if alert:
        from src.pipeline.alerts import send_email

        send_email(
            "[Stoa] prediction drift (no retrain)",
            alert_html(decision, cfg["psi_threshold"]),
            "the prediction-drift alert",
        )
    return decision


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Prediction-drift check (alerts only)")
    ap.add_argument(
        "--dry-run", action="store_true", help="score and decide; no report or email"
    )
    args = ap.parse_args()
    try:
        decision = run(dry_run=args.dry_run)
    except NoAccess as e:
        log.warning("skipping the prediction-drift check: %s", e)
        sys.exit(SKIP_EXIT_CODE)
    print(json.dumps(asdict(decision), indent=2))


if __name__ == "__main__":
    main()

"""Data-drift monitor: alerts on drifted inputs, asks for a retrain only when the counts drift.

validate's check against the training reference compares the whole hourly table with the
training frame built from it, so its PSI is near 0 by design: it catches a change in how
features are built, not a shift in recent data. This monitor compares the latest
`window_days` with the same weeks one or more years earlier (`years_back`), pooled. That
earlier data is training data the model learned from, and whole years back (52 weeks each)
keep the weekdays, the season, the school calendar and that time of year's events aligned,
so they cancel out. Pooling several years keeps one unusual year from setting the bar.

Each monitored input, and the hourly count itself (on a log scale), gets a population
stability index (PSI) on bins from the earlier weeks. What happens next depends on what
drifted, because a retrain can only fix some of it:

- **The counts drifted:** people now walk differently from what the model learned, which a
  retrain on recent data can fix. The monitor asks the shared trigger for one,
  `retrain_trigger.request("drift", reason, out)`; stoa_pipeline's request_retrain task then
  starts stoa_train, with one cooldown for every monitor (src/models/flow/retrain_trigger.py).
- **Only inputs drifted** (weather, which sensors report): a retrain can't change the weather,
  and the model already takes it as an input. When at least `alert_min_inputs` drift, the
  team gets an alert email, at most once every `alert_every_days`.

Calendar flags (the Metro Tunnel, COVID) aren't monitored: they drift by definition after
their date. Each run overwrites a report with every score and the decision.

    python -m src.pipeline.drift_trigger              # score, decide, request or alert
    python -m src.pipeline.drift_trigger --dry-run    # score, decide and print only

Settings: `drift_monitor` in configs/validation.yaml.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger("stoa.pipeline.drift_trigger")


@dataclass
class Decision:
    retrain: bool
    alert: bool
    reason: str
    window: list[str]
    reference: list[list[str]]
    psi: dict[str, float] = field(default_factory=dict)
    drifted: dict[str, float] = field(default_factory=dict)


def psi(
    reference: pd.Series, current: pd.Series, bins: int, min_rows: int
) -> float | None:
    """Population stability index of `current` against `reference`.

    A feature with at most `bins` distinct values (a flag, a category) is compared by the
    share of each value. Otherwise the bins are the reference's quantiles, so each holds
    about the same share of it. Empty shares get a small floor so the log stays finite.
    None when either side has fewer than `min_rows` values.
    """
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(float)
    if len(ref) < min_rows or len(cur) < min_rows:
        return None
    values = np.union1d(np.unique(ref), np.unique(cur))
    if len(values) <= bins:
        ref_share = np.array([(ref == v).mean() for v in values])
        cur_share = np.array([(cur == v).mean() for v in values])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], edges, [np.inf]])
        ref_share = np.histogram(ref, edges)[0] / len(ref)
        cur_share = np.histogram(cur, edges)[0] / len(cur)
    return psi_shares(ref_share, cur_share)


def psi_shares(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    """PSI from each bin's share on the two sides, with the same floor as `psi`. Also used
    on the API's logged histograms (src/pipeline/prediction_drift.py)."""
    ref_share = np.clip(np.asarray(ref_share, float), 1e-4, None)
    cur_share = np.clip(np.asarray(cur_share, float), 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def windows(
    df: pd.DataFrame, window_days: int, years_back: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame, list[date], list[list[date]]]:
    """The latest `window_days` of rows, and the same days `years_back` years earlier.

    Each year back is 52 weeks, so the weekdays line up. The earlier windows are pooled.
    """
    days = pd.to_datetime(df["date_local"]).dt.date
    last = days.max()
    first = last - timedelta(days=window_days - 1)
    recent = df[(days >= first) & (days <= last)]
    pooled = pd.Series(False, index=df.index)
    reference = []
    for years in years_back:
        shift = timedelta(weeks=52 * years)
        pooled |= (days >= first - shift) & (days <= last - shift)
        reference.append([first - shift, last - shift])
    return recent, df[pooled], [first, last], reference


def scores(
    recent: pd.DataFrame,
    earlier: pd.DataFrame,
    features: list[str],
    target: str,
    bins: int,
    min_rows: int,
) -> dict[str, float]:
    """PSI per feature (the target on a log scale), where both windows have data."""
    out = {}
    for col in [target, *features]:
        if col not in recent.columns or col not in earlier.columns:
            continue
        ref, cur = earlier[col], recent[col]
        if col == target:
            ref, cur = np.log1p(ref.clip(lower=0)), np.log1p(cur.clip(lower=0))
        value = psi(ref, cur, bins, min_rows)
        if value is not None:
            out[col] = round(value, 4)
    return out


def decide(
    psi_scores: dict[str, float],
    cfg: dict[str, Any],
    today: date,
    last_alert: date | None,
) -> tuple[bool, bool, str, dict[str, float]]:
    """(ask for a retrain, send an input-drift alert, why, the drifted features)."""
    threshold = cfg["psi_threshold"]
    target = cfg["target"]
    drifted = {c: s for c, s in psi_scores.items() if s > threshold}
    inputs = {c: s for c, s in drifted.items() if c != target}
    if target not in psi_scores:
        return False, False, "not enough rows to compare the counts", drifted
    if target in drifted:
        why = f"the hourly counts drifted (PSI {drifted[target]:.2f} above {threshold})"
        return True, False, why, drifted
    if len(inputs) < cfg["alert_min_inputs"]:
        why = f"no significant drift ({len(inputs)} inputs above {threshold})"
        return False, False, why, drifted
    why = f"{len(inputs)} inputs drifted but the counts didn't, so no retrain"
    if last_alert is not None and (today - last_alert).days < cfg["alert_every_days"]:
        return False, False, f"{why}; alerted on {last_alert}", drifted
    return False, True, why, drifted


def last_alert(report: Path) -> date | None:
    """The day the previous report last sent an input-drift alert, if any."""
    if not report.exists():
        return None
    alerted = json.loads(report.read_text()).get("alerted_on")
    return date.fromisoformat(alerted) if alerted else None


def alert_html(decision: Decision, threshold: float) -> str:
    rows = "".join(
        f"<li><b>{html.escape(c)}</b>: PSI {s:.2f}</li>"
        for c, s in sorted(decision.drifted.items(), key=lambda x: -x[1])
    )
    earlier = ", ".join(f"{a} to {b}" for a, b in decision.reference)
    return (
        f"<p>Input drift in the latest weeks ({decision.window[0]} to"
        f" {decision.window[1]}), against the same weeks of earlier years ({earlier}):"
        f" features with PSI above {threshold}:</p><ul>{rows}</ul>"
        "<p>The hourly counts haven't drifted, so no retrain was requested: a"
        " retrain can't change the weather or which sensors report. Worth a look if"
        " it lasts.</p>"
        "<p>Settings: drift_monitor in configs/validation.yaml"
        " (docs/pipeline/drift_retrain.md).</p>"
    )


def models_output_dir() -> Path:
    """Where the shared retrain trigger reads its requests from (flow.output_dir)."""
    from src.models import tracking
    from src.models.flow import data as flow_data

    return flow_data.output_dir(flow_data.flow_config(tracking.load_models_config()))


def run(dry_run: bool = False, today: date | None = None) -> Decision:
    vcfg = yaml.safe_load((REPO_ROOT / "configs" / "validation.yaml").read_text())
    cfg = vcfg["drift_monitor"]
    site = vcfg["site"]
    table = REPO_ROOT / vcfg["table"].format(site=site)
    report = REPO_ROOT / vcfg["reports_dir"].format(site=site) / cfg["report"]
    today = today or datetime.now(UTC).date()

    # Only the columns the check needs: the whole table is about 3 GB in memory, and
    # stoa_pipeline runs other steps that load it.
    import pyarrow.parquet as pq

    names = set(pq.read_schema(table).names)
    wanted = [
        "date_local",
        cfg["target"],
        *cfg["features"],
        "has_location",
        "location_type",
    ]
    columns = [c for c in dict.fromkeys(wanted) if c in names]
    df = pd.read_parquet(table, columns=columns)
    if {"has_location", "location_type"} <= set(df.columns):
        from src.features.training_frame import eligible

        try:
            rows = eligible(df)
        except KeyError:
            # eligible needs a column not read above: use the whole table instead.
            df = pd.read_parquet(table)
            rows = eligible(df)
        df = df.iloc[rows]

    recent, earlier, window, reference = windows(
        df, cfg["window_days"], cfg["years_back"]
    )
    psi_scores = scores(
        recent, earlier, cfg["features"], cfg["target"], cfg["bins"], cfg["min_rows"]
    )
    previous = last_alert(report)
    retrain, alert, reason, drifted = decide(psi_scores, cfg, today, previous)
    decision = Decision(
        retrain,
        alert,
        reason,
        [str(d) for d in window],
        [[str(a), str(b)] for a, b in reference],
        psi_scores,
        drifted,
    )
    log.info("retrain: %s, alert: %s (%s)", retrain, alert, reason)
    log.info("PSI: %s", psi_scores)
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
    if retrain:
        from src.models.flow import retrain_trigger

        path = retrain_trigger.request("drift", reason, models_output_dir())
        log.info("asked for a retrain: %s", path)
    if alert:
        from src.pipeline.alerts import send_email

        send_email(
            "[Stoa] input drift (no retrain)",
            alert_html(decision, cfg["psi_threshold"]),
            "the drift alert",
        )
    return decision


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Data-drift monitor")
    ap.add_argument("--dry-run", action="store_true", help="score and decide only")
    args = ap.parse_args()
    decision = run(dry_run=args.dry_run)
    print(json.dumps(asdict(decision), indent=2))


if __name__ == "__main__":
    main()

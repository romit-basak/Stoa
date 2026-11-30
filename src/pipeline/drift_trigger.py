"""Retrain the flow model when recent data drifts (deployment guideline 5.3).

validate's check against the training reference compares the whole hourly table with the
training frame built from it, so its PSI is near 0 by design: it catches a change in how
features are built, not a shift in recent data. This step compares the latest
`window_days` with the same weeks `lag_weeks` earlier, which is training data the model
learned from. 52 weeks keeps the weekdays aligned, so the season, the calendar and the
events of that time of year cancel out and what remains is a real shift.

Each monitored feature, and the hourly count itself (on a log scale), gets a population
stability index (PSI) on bins from the reference window. Retraining is triggered when the
count drifts, or when at least `min_features` inputs drift, and no drift retrain was
triggered within `cooldown_days`. Every decision is appended to a history file, so drift
can be followed over time.

When it decides to retrain it records the decision, emails the team and exits 0, so the
next task in stoa_pipeline triggers stoa_train (which keeps the current champion if the
new model isn't better). Otherwise it exits 99 and that task is skipped.

    python -m src.pipeline.drift_trigger              # decide; record and email if retraining
    python -m src.pipeline.drift_trigger --dry-run    # decide and print only

Settings: `retrain_trigger` in configs/validation.yaml.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_EXIT_CODE = 99

log = logging.getLogger("stoa.pipeline.drift_trigger")


@dataclass
class Decision:
    retrain: bool
    reason: str
    window: list[str]
    reference: list[str]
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
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def windows(
    df: pd.DataFrame, window_days: int, lag_weeks: int
) -> tuple[pd.DataFrame, pd.DataFrame, list[date], list[date]]:
    """The latest `window_days` of rows, and the same days `lag_weeks` weeks earlier."""
    days = pd.to_datetime(df["date_local"]).dt.date
    last = days.max()
    first = last - timedelta(days=window_days - 1)
    shift = timedelta(weeks=lag_weeks)
    recent = df[(days >= first) & (days <= last)]
    earlier = df[(days >= first - shift) & (days <= last - shift)]
    return recent, earlier, [first, last], [first - shift, last - shift]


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


def last_trigger(history: Path) -> date | None:
    """The day of the most recent decision that triggered retraining, if any."""
    if not history.exists():
        return None
    found = None
    for line in history.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry.get("retrain"):
            found = date.fromisoformat(entry["decided_on"])
    return found


def decide(
    psi_scores: dict[str, float],
    cfg: dict[str, Any],
    today: date,
    previous: date | None,
) -> tuple[bool, str, dict[str, float]]:
    """Whether to retrain, why, and which features drifted."""
    threshold = cfg["psi_threshold"]
    target = cfg["target"]
    drifted = {c: s for c, s in psi_scores.items() if s > threshold}
    inputs = {c: s for c, s in drifted.items() if c != target}
    if not psi_scores:
        return False, "not enough rows in one of the windows to compare", drifted
    if target in drifted:
        why = f"the hourly count drifted (PSI {drifted[target]:.2f})"
    elif len(inputs) >= cfg["min_features"]:
        why = f"{len(inputs)} inputs drifted (PSI above {threshold})"
    else:
        why = f"no significant drift ({len(inputs)} inputs above {threshold})"
        return False, why, drifted
    if previous is not None and (today - previous).days < cfg["cooldown_days"]:
        return False, f"{why}, but retraining was triggered on {previous}", drifted
    return True, why, drifted


def email_html(decision: Decision, threshold: float) -> str:
    rows = "".join(
        f"<li><b>{c}</b>: PSI {s:.2f}</li>"
        for c, s in sorted(decision.drifted.items(), key=lambda x: -x[1])
    )
    return (
        f"<p>Retraining was triggered because {decision.reason}.</p>"
        f"<p>The latest days ({decision.window[0]} to {decision.window[1]})"
        f" were compared with the same weeks a year earlier"
        f" ({decision.reference[0]} to {decision.reference[1]})."
        f" Features with PSI above {threshold}:</p>"
        f"<ul>{rows}</ul>"
        "<p>stoa_train is starting now. It keeps the current champion if the new model"
        " isn't better, and emails the result when it finishes.</p>"
        "<p>Settings: retrain_trigger in configs/validation.yaml.</p>"
    )


def run(dry_run: bool = False, today: date | None = None) -> Decision:
    vcfg = yaml.safe_load((REPO_ROOT / "configs" / "validation.yaml").read_text())
    cfg = vcfg["retrain_trigger"]
    site = vcfg["site"]
    table = REPO_ROOT / vcfg["table"].format(site=site)
    history = REPO_ROOT / vcfg["reports_dir"].format(site=site) / cfg["history"]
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
        df, cfg["window_days"], cfg["lag_weeks"]
    )
    psi_scores = scores(
        recent, earlier, cfg["features"], cfg["target"], cfg["bins"], cfg["min_rows"]
    )
    retrain, reason, drifted = decide(psi_scores, cfg, today, last_trigger(history))
    decision = Decision(
        retrain,
        reason,
        [str(d) for d in window],
        [str(d) for d in reference],
        psi_scores,
        drifted,
    )
    log.info("retrain: %s (%s)", decision.retrain, decision.reason)
    log.info("PSI: %s", decision.psi)
    if dry_run:
        return decision

    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a") as f:
        f.write(json.dumps({"decided_on": str(today), **asdict(decision)}) + "\n")
    if decision.retrain:
        from src.pipeline.alerts import send_email

        send_email(
            "[Stoa] retraining triggered by data drift",
            email_html(decision, cfg["psi_threshold"]),
            "the retraining notice",
        )
    return decision


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Trigger retraining on data drift")
    ap.add_argument("--dry-run", action="store_true", help="decide and print only")
    args = ap.parse_args()
    decision = run(dry_run=args.dry_run)
    print(json.dumps(asdict(decision), indent=2))
    if not decision.retrain and not args.dry_run:
        sys.exit(SKIP_EXIT_CODE)


if __name__ == "__main__":
    main()

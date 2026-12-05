"""Event columns for the API, with the event log read once per site.

training_frame.event_columns reads the event log, the AFL games and the venue distances and
expands them to venue hours on every call. That took most of a /predict request on Cloud
Run (docs/api/resource_use.md, "Where the time goes on Cloud Run"). The API reads them once
with event_inputs and passes them to event_columns here. The values are the same as
training's (tests/api/test_event_inputs.py checks it).

This module lives under src/api, not src/features/training_frame.py, so a change here never
starts a retrain (.github/workflows/train.yml).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.features import events as ev
from src.features import training_frame as tf
from src.ingest.common import REPO_ROOT


@dataclass(frozen=True)
class EventInputs:
    """What the event columns read that doesn't depend on the rows: the venues' event hours
    and days, the venue distance table indexed by segment, and the distance cap."""

    hours: pd.DataFrame
    days: pd.DataFrame
    dist: pd.DataFrame  # segment_id (index), venue, dist_m
    cap: float


def event_inputs(
    site: str, data_cfg: dict[str, Any], fcfg: dict[str, Any]
) -> EventInputs | None:
    """The event log and venue distances as event_columns reads them, or None at a site
    without them (the same test as training_frame.event_columns)."""
    feats = REPO_ROOT / fcfg["processed_dir"] / "features" / site
    ecfg = fcfg.get("events", {})
    cap = float(ecfg.get("max_distance_m", 3000))
    dist_path = feats / "osm_segment_venue_dist.parquet"
    if site not in ecfg.get("sites", []) or not dist_path.exists():
        return None
    from src.bias.slices import load_bias_config

    log_ = ev.load_log()
    afl_path = REPO_ROOT / data_cfg["raw_dir"] / "events" / "afl_attendance.csv"
    afl = (
        pd.read_csv(afl_path)
        if afl_path.exists()
        else pd.DataFrame(columns=["date", "local_time", "venue"])
    )
    timed = ev.timed_events(log_, afl, load_bias_config()["afl_venues"], ecfg)
    dist = pd.read_parquet(dist_path).set_index("segment_id").sort_index()
    return EventInputs(
        ev.venue_hours(timed, ecfg), ev.event_days(log_, timed), dist, cap
    )


def event_columns(
    ts_local: pd.Series,
    segment: pd.Series,
    site: str,
    data_cfg: dict[str, Any],
    fcfg: dict[str, Any],
    inputs: EventInputs | None,
) -> pd.DataFrame:
    """training_frame.event_columns from pre-read inputs; without them (a site with no event
    log or distances), training_frame's own function, which gives the no-event columns."""
    if inputs is None:
        return tf.event_columns(ts_local, segment, site, data_cfg, fcfg)
    hour_local = ts_local.dt.tz_localize(None).dt.floor("h")
    # Only the rows' segments: the same values, without scanning the whole table.
    wanted = pd.Index(segment.dropna().unique())
    dist = (
        inputs.dist.loc[inputs.dist.index.intersection(wanted)]
        .rename_axis("segment_id")
        .reset_index()
    )
    return ev.hourly_event_features(
        hour_local, segment, inputs.hours, inputs.days, dist, inputs.cap
    )

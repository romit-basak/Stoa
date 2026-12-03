"""Applying confirmed adjustments to a run's predictions (core rule 11).

The flow model always gives the base prediction. Each confirmed adjustment with a strength
multiplies the base prediction and its interval on its confirmed segments, in the hours its
conditions hold. The multiplier is looked up from the direction and strength in the effect
table (configs/agents.yaml, adjustments.effects, derived by src/analysis/adjustment_effects.py).
Two adjustments on the same segment and hour multiply together. The base columns are never
changed: the adjusted ones are added beside them.

When conditions hold, per local clock hour (thresholds in configs/agents.yaml,
adjustments.conditions):
- `hours` [from, to) and `day_type` from the local clock (Saturday and Sunday are the weekend);
- `light` from the sun's elevation at the site, the value the flow model reads;
- `weather` from the hour's precipitation (rain, dry) and 2 m temperature (hot, cold);
- `event_phase` from the scenario's confirmed event, with the event features' pre, during and
  post spans (src/features/events.py venue_hours, configs/features.yaml events). Without an
  event, or one whose date and start aren't set, an event-phase condition never holds.

Runtimes build the hour context (`HOUR_CONTEXT` columns, indexed by the naive local hour) and
call `apply`; src/agents/runtime.py does this in FlowRuntime.predict.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.agents.adjustment_spec import AdjustmentSpec, Conditions
from src.agents.event_spec import EventSpec, agents_config, resolve_times

HOUR_CONTEXT = ("sun_elevation_deg", "precipitation_mm", "temperature_c")


def effects_table(cfg: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The effect table, or None while it hasn't been derived."""
    cfg = cfg if cfg is not None else agents_config()
    return cfg.get("adjustments", {}).get("effects") or None


def condition_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg if cfg is not None else agents_config()
    return cfg["adjustments"]["conditions"]


def not_applicable(adj: AdjustmentSpec) -> str | None:
    """Why a confirmed adjustment can't be applied yet, or None when it can."""
    if adj.strength is None:
        return "its strength hasn't been picked"
    if any(p.value.confirmed is None for p in adj.places):
        return "its places aren't confirmed on the map yet"
    if not adj.segment_ids():
        return "its places were confirmed as points, not segments"
    return None


def event_phases(
    event: EventSpec | None, hours: Sequence[pd.Timestamp], today: dt.date
) -> dict[pd.Timestamp, set[str]]:
    """The event phases each hour is in (an hour can be in two, e.g. during and post)."""
    from src.features import events as ev
    from src.features.counts_hourly import load_features_config

    if event is None:
        return {}
    try:
        times = resolve_times(event, today)
    except ValueError:
        return {}
    start = pd.Timestamp(times["start"])
    end = pd.Timestamp(times["end"]) if "end" in times else None
    ecfg = load_features_config()["events"]
    timed = pd.DataFrame(
        [
            {
                "venue": "event",
                "start": start,
                "end": end if end is not None else start + pd.Timedelta(hours=1),
            }
        ]
    )
    spans = ev.venue_hours(timed, ecfg)
    if end is None:
        # Without an end, only the hours before the start are known.
        spans = spans[spans["phase"] == "pre"]
    wanted = {pd.Timestamp(h) for h in hours}
    out: dict[pd.Timestamp, set[str]] = {}
    for h, phase in zip(spans["hour"], spans["phase"]):
        h = pd.Timestamp(h)
        if h in wanted:
            out.setdefault(h, set()).add(phase)
    return out


def holds(
    cond: Conditions | None,
    ctx: pd.DataFrame,
    phases: dict[pd.Timestamp, set[str]],
    ccfg: dict[str, Any],
) -> pd.Series:
    """Whether the conditions hold in each hour of `ctx` (indexed by naive local hour)."""
    idx = pd.DatetimeIndex(ctx.index)
    ok = np.ones(len(idx), dtype=bool)
    if cond is None:
        return pd.Series(ok, index=idx)
    if cond.hours is not None:
        a, b = cond.hours
        h = idx.hour.to_numpy()
        ok &= ((h >= a) & (h < b)) if a < b else ((h >= a) | (h < b))
    if cond.day_type is not None:
        weekend = idx.dayofweek.to_numpy() >= 5
        ok &= weekend if cond.day_type == "weekend" else ~weekend
    if cond.light is not None:
        dark = ctx["sun_elevation_deg"].to_numpy(float) < ccfg["dark_below_deg"]
        ok &= dark if cond.light == "dark" else ~dark
    if cond.weather is not None:
        rain = ctx["precipitation_mm"].to_numpy(float)
        temp = ctx["temperature_c"].to_numpy(float)
        # A missing value never satisfies a condition.
        test = {
            "rain": rain >= ccfg["rain_min_mm"],
            "dry": rain < ccfg["rain_min_mm"],
            "hot": temp >= ccfg["hot_min_c"],
            "cold": temp < ccfg["cold_below_c"],
        }[cond.weather]
        ok &= test
    if cond.event_phase is not None:
        ok &= np.array([cond.event_phase in phases.get(h, set()) for h in idx])
    return pd.Series(ok, index=idx)


def apply(
    pred: pd.DataFrame,
    ctx: pd.DataFrame,
    adjustments: Sequence[AdjustmentSpec],
    event: EventSpec | None = None,
    table: dict[str, Any] | None = None,
    ccfg: dict[str, Any] | None = None,
    today: dt.date | None = None,
) -> pd.DataFrame:
    """`pred` (segment_id, hour, predicted, lower, upper) with the adjusted columns added:
    adjusted, adjusted_lower, adjusted_upper, and applies_<i> per adjustment (whether it
    multiplied that row).

    Raises EffectTableMissing without a table, and ValueError for an adjustment that
    `not_applicable` would refuse; callers check first.
    """
    table = table if table is not None else effects_table()
    ccfg = ccfg if ccfg is not None else condition_config()
    phases = event_phases(event, list(ctx.index), today or dt.date.today())
    out = pred.copy()
    factor = np.ones(len(out))
    hour = pd.to_datetime(out["hour"])
    for i, adj in enumerate(adjustments):
        reason = not_applicable(adj)
        if reason:
            raise ValueError(f"adjustment {i} can't be applied: {reason}")
        m = adj.effect(table)
        cond = adj.conditions.value if adj.conditions else None
        when = holds(cond, ctx, phases, ccfg)
        on = out["segment_id"].isin(adj.segment_ids()).to_numpy() & hour.map(
            when
        ).fillna(False).to_numpy(dtype=bool)
        out[f"applies_{i}"] = on
        factor = np.where(on, factor * m, factor)
    for base, col in (
        ("predicted", "adjusted"),
        ("lower", "adjusted_lower"),
        ("upper", "adjusted_upper"),
    ):
        out[col] = out[base].to_numpy(float) * factor
    return out

"""Extra train riders an event sends to each station, from Transport Victoria's passenger counts.

The counts (src/ingest/train_counts.py) give modelled boardings and alightings per station,
per train service, per business date. An event's extra riders at a station are:
- arriving: alightings on services arriving in a window around the start, and
- leaving: boardings on services departing in a window around the end,

each less the median of the same window on usual nights: the same weekday and day type,
within `within_days`, and with no listed event ending within `clear_hours` of this one's end.
Divided by the crowd, they give a measured train share and a split between stations.

Settings: configs/simulation.yaml, `forecast_validation.measured_shares`. The counts are
validation data only (docs/data_cards/train_service_passenger_counts.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Services after this minute of the clock day (03:00) belong to the next business date, so
# times before it are counted as the previous evening's late services.
DAY_BREAK_MIN = 180


def clock_minutes(times: pd.Series) -> np.ndarray:
    """'HH:MM:SS' -> minutes after the business date's midnight (late runs go past 1440)."""
    m = pd.to_timedelta(times).dt.total_seconds().to_numpy() / 60
    return np.where(m < DAY_BREAK_MIN, m + 1440, m)


def prepare(
    raw: pd.DataFrame, stations: list[str], include_vline: bool
) -> pd.DataFrame:
    """The counts at the listed stations, with clock minutes and one row per station stop."""
    t = raw[raw["Station_Name"].isin(stations)]
    if not include_vline:
        t = t[t["Mode"] != "V/Line"]
    return pd.DataFrame(
        {
            "day": pd.to_datetime(t["Business_Date"]).to_numpy(),
            "day_of_week": t["Day_of_Week"].to_numpy(),
            "day_type": t["Day_Type"].to_numpy(),
            "station": t["Station_Name"].to_numpy(),
            "arr_min": clock_minutes(t["Arrival_Time_Scheduled"]),
            "dep_min": clock_minutes(t["Departure_Time_Scheduled"]),
            "boardings": t["Passenger_Boardings"].to_numpy(),
            "alightings": t["Passenger_Alightings"].to_numpy(),
        }
    )


def load(directory: Path, stations: list[str], include_vline: bool) -> pd.DataFrame:
    files = sorted(Path(directory).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no train counts in {directory}: run python -m src.ingest.train_counts"
        )
    return prepare(
        pd.concat(pd.read_parquet(f) for f in files), stations, include_vline
    )


def _window(
    counts: pd.DataFrame, value: str, clock: str, lo: float, hi: float
) -> pd.DataFrame:
    """Per day and station, the sum of `value` on services with `clock` in [lo, hi)."""
    m = (counts[clock] >= lo) & (counts[clock] < hi)
    return counts[m].groupby(["day", "station"])[value].sum().unstack(fill_value=0)


def extra_riders(
    counts: pd.DataFrame,
    events: pd.DataFrame,
    busy: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Extra arrivals and departures per event and station.

    `events`: day (midnight of the business date), start_min and end_min (minutes after that
    midnight). `busy`: day and end_min of every event that should keep a night out of the
    usual nights (including the events themselves). Returns one row per event (same index)
    with n_usual and, per station, `in:<station>` and `out:<station>` extra riders; NaN
    where the counts don't cover the day or fewer than `min_usual_nights` usual nights exist.
    """
    cal = counts.groupby("day")[["day_of_week", "day_type"]].first()
    a_lo, a_hi = cfg["arrive_window_min"]
    d_lo, d_hi = cfg["depart_window_min"]
    stations = sorted(counts["station"].unique())
    rows = []
    for idx, ev in events.iterrows():
        day = pd.Timestamp(ev["day"])
        rec: dict[str, Any] = {"event": idx, "n_usual": 0}
        if day not in cal.index:
            rows.append(rec)
            continue
        info = cal.loc[day]
        usual = cal.index[
            (cal["day_of_week"] == info["day_of_week"])
            & (cal["day_type"] == info["day_type"])
            & (np.abs((cal.index - day).days) <= cfg["within_days"])
            & (cal.index != day)
        ]
        clash = busy[(busy["end_min"] - ev["end_min"]).abs() < cfg["clear_hours"] * 60]
        usual = usual[~usual.isin(pd.DatetimeIndex(clash["day"]))]
        rec["n_usual"] = len(usual)
        if len(usual) < cfg["min_usual_nights"]:
            rows.append(rec)
            continue
        days = usual.append(pd.DatetimeIndex([day]))
        sub = counts[counts["day"].isin(days)]
        for name, value, clock, lo, hi in (
            (
                "in",
                "alightings",
                "arr_min",
                ev["start_min"] + a_lo,
                ev["start_min"] + a_hi,
            ),
            ("out", "boardings", "dep_min", ev["end_min"] + d_lo, ev["end_min"] + d_hi),
        ):
            w = _window(sub, value, clock, lo, hi).reindex(
                index=days, columns=stations, fill_value=0
            )
            extra = w.loc[day] - w.loc[usual].median()
            for st in stations:
                rec[f"{name}:{st}"] = float(extra[st])
        rows.append(rec)
    return pd.DataFrame(rows).set_index("event").reindex(events.index)


def shares(extra: pd.DataFrame, crowd: pd.Series, stations: list[str]) -> pd.DataFrame:
    """Train share of the crowd and each station's part of it, arriving and leaving.

    Negative extras (a station quieter than usual) count as zero. An event whose stations
    show no extra riders at all gets NaN: unmeasured, not a zero train share.
    """
    out = pd.DataFrame(index=extra.index)
    for name in ("in", "out"):
        cols = [f"{name}:{s}" for s in stations]
        e = extra.reindex(columns=cols).clip(lower=0)
        total = e.sum(axis=1, min_count=len(cols))
        total = total.where(total > 0)
        out[f"train_{name}"] = total / crowd
        for s, c in zip(stations, cols):
            out[f"split_{name}:{s}"] = e[c] / total
    return out

"""MBTA gated station entries per 30-minute period, for a few stations (CC0).

Usage: python -m src.ingest.mbta_gated [--start 2024-11-01] [--end 2026-10-31]

The MBTA publishes "Gated Station Entries": faregate taps and ticket insertions per station,
line, service date and 30-minute period. The table on the MBTA's open data hub (a hosted
feature layer, `GSE`) holds about the last two years. This module pages through it for the
stations listed under `mbta_gated.stations` in configs/data.yaml and writes one Parquet file
to data/raw/mbta_gated/.

The entries are context and a rough check for the NEU Boston demonstration, never a model
feature or a pedestrian count: they count people entering a station, not people walking past
it. Unscaled (no children, evasion or held-open gates), and the MBTA says no stop or date is
guaranteed complete. See docs/data_cards/mbta_gated_entries.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from typing import Any

import pandas as pd
import requests

from src.ingest.common import USER_AGENT, load_config, raw_dir, record, setup_logging

SOURCE = "mbta_gated"
LICENSE = "CC0 (MBTA open data hub, item 001c177f07594e7c99f193dde32284c9)"
FIELDS = [
    "service_date",
    "time_period",
    "stop_id",
    "station_name",
    "route_or_line",
    "gated_entries",
    "ObjectId",
]
PERIOD = re.compile(r"^\(?(\d{2}):(\d{2}):(\d{2})\)?$")
# A service date runs from 03:00 to 02:59 the next morning.
SERVICE_DAY_STARTS = 3

log = logging.getLogger("stoa.ingest.mbta_gated")


def where_clause(stations: list[str], start: str, end: str) -> str:
    """Rows for `stations` with service dates from `start` to `end`, inclusive.

    Service dates are stored at local midnight in UTC (04:00 or 05:00), so the end bound is
    the day after `end`, exclusive.
    """
    names = ", ".join("'" + s.replace("'", "''") + "'" for s in stations)
    after = (pd.Timestamp(end) + pd.Timedelta(days=1)).date()
    return (
        f"station_name IN ({names}) AND service_date >= DATE '{start}' "
        f"AND service_date < DATE '{after}'"
    )


def fetch_rows(
    url: str, where: str, page_size: int, get=None, pause_s: float = 0.2
) -> list[dict[str, Any]]:
    """Every matching row, paged by ObjectId (not by offset, which can repeat or skip rows
    on a hosted layer that is being updated)."""
    get = get or _get
    rows: list[dict[str, Any]] = []
    last = -1
    while True:
        params = {
            "where": f"({where}) AND ObjectId > {last}",
            "outFields": ",".join(FIELDS),
            "orderByFields": "ObjectId",
            "resultRecordCount": page_size,
            "f": "json",
        }
        body = get(f"{url}/query", params)
        if "error" in body:
            raise RuntimeError(f"{url}: {body['error']}")
        page = [f["attributes"] for f in body.get("features", [])]
        if not page:
            return rows
        rows.extend(page)
        last = max(r["ObjectId"] for r in page)
        log.info("%d rows (to ObjectId %d)", len(rows), last)
        time.sleep(pause_s)


def _get(url: str, params: dict[str, Any]) -> dict[str, Any]:
    for attempt in range(5):
        try:
            r = requests.get(
                url, params=params, timeout=60, headers={"User-Agent": USER_AGENT}
            )
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r.json()
            problem = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            problem = str(e)
        wait = 5 * 2**attempt
        log.warning("%s; retry in %d s", problem, wait)
        time.sleep(wait)
    raise RuntimeError(f"{url}: gave up after 5 tries")


def tidy(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per station, line, service date and period, with the local clock time.

    `service_date` arrives as epoch milliseconds at local midnight (stored in UTC); half a
    day is added before taking the date, so a daylight-saving offset can't shift it. A period
    before 03:00 belongs to the next calendar morning. `period_start_local` is the naive
    local clock time the period starts (America/New_York): naive, because the hour the
    clocks go back happens twice and the table doesn't say which.
    """
    df = pd.DataFrame(rows, columns=FIELDS)
    if df.empty:
        return df.assign(period_start_local=pd.Series(dtype="datetime64[ns]"))
    stamp = pd.to_datetime(df["service_date"], unit="ms", utc=True)
    date = (stamp + pd.Timedelta(hours=12)).dt.tz_localize(None).dt.normalize()
    parts = df["time_period"].astype(str).str.strip().str.extract(PERIOD)
    if parts.isna().any().any():
        raise ValueError("unexpected time_period values")
    parts = parts.astype(int)
    offset = pd.to_timedelta(parts[0] * 3600 + parts[1] * 60 + parts[2], unit="s")
    next_day = parts[0] < SERVICE_DAY_STARTS
    out = pd.DataFrame(
        {
            "service_date": date.dt.date,
            "period_start_local": date
            + offset
            + pd.to_timedelta(next_day.astype(int), unit="D"),
            "station_name": df["station_name"].astype(str),
            "stop_id": df["stop_id"].astype(str),
            "route_or_line": df["route_or_line"].astype(str),
            # Text in the source; split stations carry one decimal (line split factors).
            "gated_entries": pd.to_numeric(df["gated_entries"], errors="coerce"),
            "object_id": df["ObjectId"].astype("int64"),
        }
    )
    # A period is sometimes loaded twice with slightly different counts (a re-issued day);
    # the later load (higher ObjectId) is kept.
    out = out.sort_values("object_id")
    dupes = out.duplicated(["stop_id", "route_or_line", "period_start_local"], "last")
    if dupes.any():
        log.warning("%d periods loaded twice; kept the later load", int(dupes.sum()))
        out = out[~dupes]
    return (
        out.drop(columns="object_id")
        .sort_values(["station_name", "route_or_line", "period_start_local"])
        .reset_index(drop=True)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", help="first service date (default: config)")
    ap.add_argument("--end", help="last service date (default: config)")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config()
    c = cfg[SOURCE]
    start, end = args.start or str(c["start"]), args.end or str(c["end"])
    where = where_clause(c["stations"], start, end)
    rows = fetch_rows(c["feature_layer"], where, int(c["page_size"]))
    df = tidy(rows)
    dest_dir = raw_dir(cfg, SOURCE)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "gated_entries.parquet"
    df.to_parquet(dest, index=False)
    record(
        dest_dir,
        dest,
        c["feature_layer"],
        license=LICENSE,
        where=where,
        rows=len(df),
        stations=sorted(df["station_name"].unique().tolist()) if len(df) else [],
        first_service_date=str(df["service_date"].min()) if len(df) else None,
        last_service_date=str(df["service_date"].max()) if len(df) else None,
    )
    log.info("wrote %s: %d rows", dest, len(df))
    print(json.dumps({"rows": len(df), "path": str(dest)}))


if __name__ == "__main__":
    main()

"""Sanity scenario for closures: closing a path should lower its flow and raise flow nearby.

    python -m src.scenarios.closure_sanity --model-uri <release>/rich --close ID [ID ...]
        [--day 2026-11-17] [--hours 8 19] [--radius-m 300]

Closes the given segments, predicts every segment within `--radius-m` of them for each hour
from `--hours` on a past weekday (archive weather), with and without the closure, and prints
the totals and the segments that change most. The closed segments are reported, not
predicted (the tool layer treats them the same way). Needs the site's graph, the feature
tables and a model, so it isn't a CI test.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

import geopandas as gpd
import pandas as pd

from src.api import model as model_mod
from src.api.features import SiteTables, build_features
from src.features import counts_hourly as ch
from src.ingest.common import REPO_ROOT
from src.scenarios import closures as cl


def predict(model, tables, segments, hours, weather, variant):
    rows, feats, _ = build_features(tables, segments, hours, weather, variant)
    pred = model.predict(feats)
    return rows.assign(predicted=pred["predicted"].to_numpy())


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--variant", default="rich")
    ap.add_argument(
        "--day", default="2026-11-17", help="a past weekday (archive weather)"
    )
    ap.add_argument("--close", nargs="+", required=True, help="segment ids to close")
    ap.add_argument(
        "--hours", nargs=2, type=int, default=[8, 19], help="first, last + 1"
    )
    ap.add_argument("--radius-m", type=float, default=300.0)
    args = ap.parse_args()
    cfg = {"hours": args.hours, "radius_m": args.radius_m, "segment_ids": args.close}

    tables = SiteTables.load()
    model = model_mod.load(args.variant, args.model_uri)
    weather = ch.read_weather(
        REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", tables.site
    )
    day = dt.date.fromisoformat(args.day)
    hours = [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in range(*cfg["hours"])]

    closed = tuple(cfg["segment_ids"])
    edited = cl.apply_edits(tables, [cl.Edit("close", closed)])
    edges = gpd.read_parquet(
        REPO_ROOT / "data/interim/osm" / tables.site / "graph" / "edges.parquet"
    ).set_index("segment_id")
    area = edges.loc[list(closed)].geometry.union_all().buffer(cfg["radius_m"])
    near = [
        s for s in edges.index[edges.intersects(area)] if s in tables.segments.index
    ]
    others = [s for s in near if s not in closed]

    before = predict(model, tables, near, hours, weather, args.variant)
    after = predict(model, edited, others, hours, weather, args.variant)
    b = before.groupby("segment_id")["predicted"].sum()
    a = after.groupby("segment_id")["predicted"].sum()
    d = (a - b.reindex(a.index)).sort_values()
    lost = b.reindex(list(closed)).sum()
    print(
        f"{args.day}, hours {cfg['hours'][0]}-{cfg['hours'][1]}: {len(closed)} closed segments"
    )
    print(f"closed segments' predicted flow before: {lost:,.0f} (removed)")
    print(
        f"{len(others)} other segments within {cfg['radius_m']} m: "
        f"{b.reindex(others).sum():,.0f} before, {a.sum():,.0f} after "
        f"({a.sum() - b.reindex(others).sum():+,.0f})"
    )
    print(f"segments whose features changed: {edited.changed['segment_id'].nunique()}")
    names = edges["name"].reindex(d.index).fillna("")
    hw = edges["highway"].reindex(d.index)
    table = pd.DataFrame(
        {
            "name": names,
            "highway": hw,
            "before": b.reindex(d.index),
            "after": a,
            "change": d,
        }
    )
    table = table.sort_values("change")
    rel = table["change"] / table["before"].clip(lower=1)
    up, down = (rel > 0.01).sum(), (rel < -0.01).sum()
    print(
        f"rose by over 1%: {up} segments ({table.loc[rel > 0.01, 'change'].sum():+,.0f}); "
        f"fell by over 1%: {down} ({table.loc[rel < -0.01, 'change'].sum():+,.0f})"
    )
    print("largest rises:\n" + table.tail(10).iloc[::-1].round(0).to_string())
    print("largest falls:\n" + table.head(10).round(0).to_string())


if __name__ == "__main__":
    main()

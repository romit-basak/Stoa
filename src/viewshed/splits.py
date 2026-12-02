"""Measured direction splits at count sensors, for exposure's direction weight.

    python -m src.viewshed.splits [--site <site>]

A sensor counts each way separately (`direction_1`, `direction_2` in counts_hourly, filled from
`exposure.split_from`), and the sensor-locations layer names each direction by compass word
(North/South or East/West). The segment a sensor sits on (sensor_segment_map) has a drawn
direction, u to v; at the sensor its compass bearing decides which count is the drawn
direction (the one within 90 degrees of it). The split is the share walking the drawn
direction, per sensor segment, weekday or weekend, and hour of the day, over every counted
hour since `split_from`; cells with fewer than `split_min_hours` hours are left out, and
exposure falls back to `default_split` (a labelled default) there and on every other segment.
Only sensors whose axis agrees with their segment's bearing (`bearing_agrees`) are used.

Writes <links.out_dir>/<site>/direction_splits.parquet: segment_id, location_id, is_weekend,
hour, split, hours.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from src.features.common import load_features_config
from src.features.sensor_match import sensor_locations_path
from src.ingest.common import REPO_ROOT, load_config
from src.viewshed.exposure import axis_split
from src.viewshed.surface import viewshed_config

log = logging.getLogger("stoa.viewshed")


def drawn_bearing(
    lines: np.ndarray, points: np.ndarray, half_m: float = 2.0
) -> np.ndarray:
    """Compass bearing (degrees) of each line's drawn direction where its point projects."""
    d = shapely.line_locate_point(lines, points)
    length = shapely.length(lines)
    a = shapely.line_interpolate_point(lines, np.maximum(d - half_m, 0))
    b = shapely.line_interpolate_point(lines, np.minimum(d + half_m, length))
    dx = shapely.get_x(b) - shapely.get_x(a)
    dy = shapely.get_y(b) - shapely.get_y(a)
    return (np.degrees(np.arctan2(dx, dy)) + 360) % 360


def build_splits(site: str, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = cfg or viewshed_config()
    ecfg = cfg["exposure"]
    data_cfg, fcfg = load_config(), load_features_config()
    crs = int(fcfg["sites"][site]["crs"])
    feats = REPO_ROOT / fcfg["processed_dir"] / "features" / site
    smap = pd.read_parquet(feats / "sensor_segment_map.parquet")
    smap = smap[smap["bearing_agrees"].fillna(False).astype(bool)]
    locs = gpd.read_file(sensor_locations_path(data_cfg))
    locs = locs[locs["direction_1"].notna()].to_crs(crs)
    edges = gpd.read_parquet(
        REPO_ROOT / "data/interim/osm" / site / "graph/edges.parquet",
        columns=["segment_id", "geometry"],
    ).to_crs(crs)
    j = smap.merge(locs[["location_id", "geometry"]], on="location_id").merge(
        edges.rename(columns={"geometry": "line"}), on="segment_id"
    )
    fwd = pd.Series(
        drawn_bearing(j["line"].to_numpy(), j["geometry"].to_numpy()),
        index=j["location_id"].to_numpy(),
    )
    counts = pd.read_parquet(
        feats / "counts_hourly.parquet",
        columns=[
            "location_id",
            "segment_id",
            "ts_local",
            "is_weekend",
            "direction_1",
            "direction_2",
        ],
    )
    counts = counts[counts["location_id"].isin(fwd.index)]
    out = axis_split(
        counts,
        locs[["location_id", "direction_1", "direction_2"]],
        fwd,
        ecfg["split_from"],
        int(ecfg["split_min_hours"]),
    )
    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", default=None, help="default the training site")
    args = ap.parse_args()
    site = args.site or load_features_config()["counts_hourly"]["site"]
    cfg = viewshed_config()
    out = build_splits(site, cfg)
    path = Path(REPO_ROOT / cfg["links"]["out_dir"] / site / "direction_splits.parquet")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info(
        "%d sensors on %d segments, %d cells; split median %.2f, 10-90%% %.2f-%.2f",
        out["location_id"].nunique(),
        out["segment_id"].nunique(),
        len(out),
        out["split"].median(),
        out["split"].quantile(0.1),
        out["split"].quantile(0.9),
    )


if __name__ == "__main__":
    main()

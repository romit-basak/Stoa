"""Extra segment features for the NYC transfer study: ones meant to carry scale across cities.

Each set is computed for the segments asked for, around each segment's midpoint:

- ghsl: GHSL R2023A grids at 100 m for epoch 2020 (European Commission JRC, CC BY 4.0;
  docs/data_cards/ghsl.md): resident population (GHS-POP), built-up volume (GHS-BUILT-V) and its
  non-residential part (GHS-BUILT-V NRES), summed over the cells whose centres lie within each
  radius. One global product built the same way in every city, unlike OSM tagging.
- osm_routes: distinct public transport routes stopping near the segment, from OSM route
  relations (surface routes within 400 m, rail within 800 m), standing in for timetable
  frequency, whose NYC source has unclear terms;
- onstreet_stop: bus_stop_dist_m reworked as the nearest bus or tram stop (fix 2);
- floor_area: OSM building footprints times their floors, summed over the buildings whose
  centroids lie within each radius. Floors come from the height tag, else building:levels, else
  the shade feature's default height (src/features/shade.py, a labelled assumption), at 3 m a
  floor. OSM height tagging differs a lot between cities (most NYC buildings carry heights from
  the city's building import; most Melbourne ones don't), so this set measures tagging as well
  as buildings.

Straight-line radii, not network ones: these describe how many people live or work around a
place, not what is reachable along the paths. No IDs, coordinates or dates (core rule 9).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from src.features.common import load_features_config
from src.ingest.common import REPO_ROOT, load_config

GHSL_RADII_M = (250, 500, 1000)
FLOOR_RADII_M = (200, 400)


def ghsl_tile(site: str) -> str:
    """The GHSL 100 m tile that covers a site (configs/nyc_fixes.yaml, ghsl_tiles)."""
    import yaml

    from src.models.flow.nyc_fixes import CONFIG

    return yaml.safe_load(CONFIG.read_text())["ghsl_tiles"][site]


GHSL_PRODUCTS = {
    "ghsl_pop": "GHS_POP_E2020_GLOBE_R2023A_54009_100_V1_0_{tile}.tif",
    "ghsl_builtv": "GHS_BUILT_V_E2020_GLOBE_R2023A_54009_100_V1_0_{tile}.tif",
    "ghsl_builtv_nres": "GHS_BUILT_V_NRES_E2020_GLOBE_R2023A_54009_100_V1_0_{tile}.tif",
}
MOLLWEIDE = "ESRI:54009"


def raw_dir() -> Path:
    return REPO_ROOT / load_config()["raw_dir"]


def midpoints(site: str, segment_ids: pd.Index) -> gpd.GeoSeries:
    """Each segment's midpoint, indexed by segment_id, in the segment table's CRS."""
    path = (
        REPO_ROOT
        / load_features_config()["processed_dir"]
        / "features"
        / site
        / "osm_segment_features.parquet"
    )
    seg = gpd.read_parquet(path, columns=["segment_id", "geometry"])
    seg = seg[seg["segment_id"].isin(segment_ids)].set_index("segment_id")
    mid = seg.geometry.interpolate(0.5, normalized=True)
    return mid.reindex(segment_ids)


def disk(radius_cells: float) -> np.ndarray:
    r = int(np.floor(radius_cells))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2 <= radius_cells**2).astype("float64")


def window_sums(
    grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius_cells: float
) -> np.ndarray:
    """Sum of grid cells within radius_cells of each (row, col), cells outside the grid
    counting as 0."""
    g = np.nan_to_num(grid.astype("float64"), nan=0.0)
    g[g < 0] = 0.0  # nodata
    summed = fftconvolve(g, disk(radius_cells), mode="same")
    out = np.full(len(rows), np.nan)
    ok = (rows >= 0) & (rows < g.shape[0]) & (cols >= 0) & (cols < g.shape[1])
    out[ok] = np.maximum(summed[rows[ok], cols[ok]], 0.0)
    return out


def ghsl(site: str, segment_ids: pd.Index) -> pd.DataFrame:
    import rasterio
    from rasterio.windows import from_bounds

    mid = midpoints(site, segment_ids)
    have = mid.notna() & ~mid.is_empty
    pts = mid[have].to_crs(MOLLWEIDE)
    x, y = pts.x.to_numpy(), pts.y.to_numpy()
    pad = max(GHSL_RADII_M) + 500.0
    out = pd.DataFrame(index=segment_ids)
    for name, pattern in GHSL_PRODUCTS.items():
        path = raw_dir() / "ghsl" / "tif" / pattern.format(tile=ghsl_tile(site))
        with rasterio.open(path) as src:
            win = (
                from_bounds(
                    x.min() - pad,
                    y.min() - pad,
                    x.max() + pad,
                    y.max() + pad,
                    src.transform,
                )
                .round_offsets()
                .round_lengths()
            )
            grid = src.read(1, window=win, boundless=True, fill_value=0)
            t = src.window_transform(win)
            res = float(t.a)
        cols = np.floor((x - t.c) / t.a).astype(int)
        rows = np.floor((y - t.f) / t.e).astype(int)
        for r in GHSL_RADII_M:
            v = np.full(len(segment_ids), np.nan)
            v[have.to_numpy()] = window_sums(grid, rows, cols, r / res)
            out[f"{name}_{r}"] = v
    return out


def floor_area(site: str, segment_ids: pd.Index) -> pd.DataFrame:
    from src.features.shade import osm_heights

    fcfg = load_features_config()
    b = gpd.read_parquet(
        REPO_ROOT / fcfg["interim_dir"] / "osm" / site / "buildings.parquet"
        if "interim_dir" in fcfg
        else REPO_ROOT / "data" / "interim" / "osm" / site / "buildings.parquet"
    )
    h = osm_heights(b, fcfg["shade"])
    floors = np.maximum(1.0, np.round(h["height_m"] / fcfg["shade"]["level_height_m"]))
    area = h.geometry.area.to_numpy() * floors.to_numpy()
    cent = h.geometry.centroid
    mid = midpoints(site, segment_ids).to_crs(h.crs)
    have = mid.notna() & ~mid.is_empty
    tree = cKDTree(np.c_[cent.x.to_numpy(), cent.y.to_numpy()])
    q = np.c_[mid[have].x.to_numpy(), mid[have].y.to_numpy()]
    out = pd.DataFrame(index=segment_ids)
    for r in FLOOR_RADII_M:
        hits = tree.query_ball_point(q, r)
        v = np.full(len(segment_ids), np.nan)
        v[have.to_numpy()] = [float(area[i].sum()) for i in hits]
        out[f"osm_floor_area_{r}"] = v
    return out


def onstreet_stop(site: str, segment_ids: pd.Index) -> pd.DataFrame:
    """bus_stop_dist_m reworked as the walk to the nearest on-street stop, bus or tram.

    NYC has no trams, so its tram distance is always the cap, which in Melbourne only the
    urban fringe has (feature-shift diagnosis, docs/models/nyc_fixes.md). Trams in Melbourne
    stop on the street like buses, so the two are merged and tram_stop_dist_m is dropped
    (the candidate lists it under drop)."""
    path = (
        REPO_ROOT
        / load_features_config()["processed_dir"]
        / "features"
        / site
        / "osm_segment_features.parquet"
    )
    seg = pd.read_parquet(
        path, columns=["segment_id", "bus_stop_dist_m", "tram_stop_dist_m"]
    ).set_index("segment_id")
    seg = seg.reindex(segment_ids)
    both = np.fmin(seg["bus_stop_dist_m"], seg["tram_stop_dist_m"])
    return pd.DataFrame({"bus_stop_dist_m": both.to_numpy()}, index=segment_ids)


SURFACE = {"bus", "trolleybus", "tram"}
RAIL = {"subway", "train", "light_rail", "monorail"}
ROUTE_RADII_M = {"surface": 400, "rail": 800}


def route_stops(site: str) -> pd.DataFrame:
    """Every stop of every OSM public transport route in the site's extract: mode group
    (surface: bus, trolleybus, tram; rail: subway, train, light rail, monorail), the route's
    key (mode and ref, else name, so a route's direction variants count once) and the stop's
    position. Cached in data/processed/features/<site>/nycfix_route_stops.parquet."""
    import osmium

    cache = (
        REPO_ROOT
        / load_features_config()["processed_dir"]
        / "features"
        / site
        / "nycfix_route_stops.parquet"
    )
    if cache.exists():
        return pd.read_parquet(cache)
    pbf = raw_dir() / "osm" / f"{site}.osm.pbf"
    members: dict[int, set[tuple[str, str]]] = {}
    fp = osmium.FileProcessor(str(pbf), osmium.osm.RELATION).with_filter(
        osmium.filter.KeyFilter("route")
    )
    for r in fp:
        mode = r.tags.get("route")
        group = "surface" if mode in SURFACE else "rail" if mode in RAIL else None
        if group is None:
            continue
        key = f"{mode}:{r.tags.get('ref') or r.tags.get('name') or r.id}"
        for m in r.members:
            if m.type == "n" and (
                m.role.startswith("stop") or m.role.startswith("platform")
            ):
                members.setdefault(m.ref, set()).add((group, key))
    ids = set(members)
    rows = []
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE).with_filter(
        osmium.filter.IdFilter(ids)
    )
    for n in fp:
        if n.location.valid():
            for group, key in members[n.id]:
                rows.append((group, key, n.location.lon, n.location.lat))
    out = pd.DataFrame(rows, columns=["group", "route", "lon", "lat"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.is_symlink():
        raise RuntimeError(f"{cache} is a symlink; refusing to write through it")
    out.to_parquet(cache, index=False)
    return out


def osm_routes(site: str, segment_ids: pd.Index) -> pd.DataFrame:
    """Distinct public transport routes stopping near each segment, from OSM route
    relations (ODbL): surface routes within 400 m, rail routes within 800 m.

    A stand-in for timetable frequency: NYC's timetable (MTA GTFS) has unclear terms
    (docs/data_licenses.md), and OSM maps routes in both cities the same way."""
    stops = route_stops(site)
    mid = midpoints(site, segment_ids)
    have = mid.notna() & ~mid.is_empty
    crs = mid.crs
    pts = gpd.GeoSeries(
        gpd.points_from_xy(stops["lon"], stops["lat"]), crs=4326
    ).to_crs(crs)
    q = np.c_[mid[have].x.to_numpy(), mid[have].y.to_numpy()]
    out = pd.DataFrame(index=segment_ids)
    for group, r in ROUTE_RADII_M.items():
        m = stops["group"].eq(group).to_numpy()
        routes = stops["route"].to_numpy()[m]
        tree = cKDTree(np.c_[pts.x.to_numpy()[m], pts.y.to_numpy()[m]])
        hits = tree.query_ball_point(q, r)
        v = np.full(len(segment_ids), np.nan)
        v[have.to_numpy()] = [len(set(routes[i])) for i in hits]
        out[f"routes_{group}_{r}"] = v
    return out


SETS = {
    "ghsl": ghsl,
    "floor_area": floor_area,
    "onstreet_stop": onstreet_stop,
    "osm_routes": osm_routes,
}


def columns(name: str) -> list[str]:
    if name == "osm_routes":
        return [f"routes_{g}_{r}" for g, r in ROUTE_RADII_M.items()]
    if name == "onstreet_stop":
        return ["bus_stop_dist_m"]
    if name == "ghsl":
        return [f"{p}_{r}" for p in GHSL_PRODUCTS for r in GHSL_RADII_M]
    if name == "floor_area":
        return [f"osm_floor_area_{r}" for r in FLOOR_RADII_M]
    raise KeyError(name)


def load(site: str, name: str, segment_ids: pd.Index, **_: Any) -> pd.DataFrame:
    if name not in SETS:
        raise KeyError(f"unknown extra feature set {name!r}: one of {sorted(SETS)}")
    return SETS[name](site, pd.Index(segment_ids))

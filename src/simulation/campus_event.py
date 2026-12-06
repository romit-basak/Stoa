"""Walkers for an open-air campus event spread over zones of tables (route-sampling).

    python -m src.simulation.campus_event --config fall_fest_2026 --model-uri <portable>
        [--out data/simulation/campus_event/<name>] [--alternative <name>] [--jobs 4]

The forecast mode (forecast.py) sends a crowd to a venue's gates. A campus fair has no gates:
people arrive from residence halls, T stations and the streets around, wander between zones of
tables for an hour or two, and go home. This module builds those walkers from the pieces the
other walkers use (walkers.build_graph and Route, noisy shortest paths as in
walkers.sample_routes, and an arrival curve as in forecast.arrival_cdf), for every
configuration in the event's grid and several seeds.

For each attendee:
1. **Origin:** a residence hall (weighted by beds), a T station (even or weighted split), or a
   node on a walk-in ring around the campus, by the configuration's shares.
2. **When:** arrival at the first zone from a beta curve over the event's first hours; time on
   site uniform over the dwell range, cut off at the end of the event.
3. **Where:** k zones drawn by table count without repeats, visited nearest-next. The time not
   spent walking between zones is split evenly between them. Inside a zone the attendee is
   spread over the zone's table paths in proportion to their length.
4. **How:** each leg follows one of several noisy shortest paths (drawn per seed), at a set
   walking speed, from the origin to the first zone, between zones, and back.

Outputs per run: people present (person-minutes over the block length) and people passing
(segment entries) per segment and block, the zone timelines, and the return trips to each
station. Across runs: segments hot in each run (top N by peak people present per 100 m of
path) and those hot in nearly every run, which is the result to read.

Planning guidance, never a crowd-safety or capacity assessment (CLAUDE.md core rule 7).
Outdoor paths only. Walkers don't slow down or reroute when a path fills. The zones and table
counts are facts; where tables stand inside a zone, the origins' weights, the arrival curve,
the dwell, the number of zones visited and the speed are assumptions, recorded in each run's
meta.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from shapely.geometry import Point

from src.analysis.site_day import osm_geometry
from src.features.common import site_settings
from src.ingest.common import REPO_ROOT
from src.simulation import walkers

log = logging.getLogger("stoa.simulation.campus_event")

# The root that finishers leave from (origins.finish), kept apart from the zones.
FINISH = "@finish"

# Walkable segments tables can stand on, before a zone's own additions.
TABLE_HIGHWAYS = {"footway", "path", "pedestrian", "cycleway"}
NOT_TABLE_FOOTWAYS = {"sidewalk", "crossing", "traffic_island", "indoor"}


def load_event_config(name: str) -> dict[str, Any]:
    """An event's config. A config with `extends: <name>` starts from that one: its own
    mappings merge into the base's, and anything else replaces the base's value."""
    with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("extends", None)
    return merge_config(load_event_config(base), cfg) if base else cfg


def merge_config(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = (
            merge_config(base[k], v)
            if isinstance(v, dict) and isinstance(base.get(k), dict)
            else v
        )
    return out


def load_zone_areas(cfg: dict[str, Any], crs: Any) -> dict[str, Any]:
    """Zone areas saved as GeoJSON (`zone_areas`, a path from the repo root, WGS84), so a
    site whose extract lacks a zone's OSM layer can still place it. Empty when unset."""
    if not cfg.get("zone_areas"):
        return {}
    g = gpd.read_file(REPO_ROOT / cfg["zone_areas"]).to_crs(crs)
    return dict(zip(g["zone"], g.geometry))


# --------------------------------------------------------------------------------------------
# Places
# --------------------------------------------------------------------------------------------


def table_paths(edges: gpd.GeoDataFrame, allow: Iterable[str] = ()) -> pd.Series:
    """Which segments can hold tables: paths, not roads, sidewalks, crossings or corridors."""
    hw = edges["highway"].isin(TABLE_HIGHWAYS | set(allow))
    fw = edges["footway"].isin(NOT_TABLE_FOOTWAYS)
    indoor = edges["is_indoor"].fillna(False).astype(bool)
    steps = edges["is_steps"].fillna(False).astype(bool)
    return hw & ~fw & ~indoor & ~steps


def sidewalk_paths(edges: gpd.GeoDataFrame) -> pd.Series:
    """Where spectators stand: footways (sidewalks included), paths and pedestrian ways, not
    roads, crossings, steps or indoor corridors."""
    hw = edges["highway"].isin(TABLE_HIGHWAYS)
    fw = edges["footway"].isin({"crossing", "traffic_island", "indoor"})
    indoor = edges["is_indoor"].fillna(False).astype(bool)
    steps = edges["is_steps"].fillna(False).astype(bool)
    return hw & ~fw & ~indoor & ~steps


def zone_area(edges: gpd.GeoDataFrame, site: str, spec: dict[str, Any]):
    """The area a zone's tables stand in (site CRS)."""
    if "geometry" in spec:  # a saved area (load_zone_areas)
        return spec["geometry"]
    if "polygon" in spec:
        return osm_geometry(site, spec["polygon"], edges.crs).buffer(spec["buffer_m"])
    if "way_name" in spec:
        named = edges[edges["name"] == spec["way_name"]]
        if named.empty:
            raise ValueError(f"no way named {spec['way_name']!r}")
        return named.geometry.union_all().buffer(spec["buffer_m"])
    ids = spec.get("buildings") or [spec["building"]]
    geom = [osm_geometry(site, b, edges.crs) for b in ids]
    return gpd.GeoSeries(geom, crs=edges.crs).union_all().buffer(spec["radius_m"])


ROADS = {"primary", "secondary", "tertiary", "trunk", "residential", "unclassified"}


def near_roads(edges: gpd.GeoDataFrame, clearance_m: float) -> pd.Series:
    """Segments whose middle lies within clearance_m of a road carriageway."""
    if clearance_m <= 0:
        return pd.Series(False, index=edges.index)
    roads = edges[edges["highway"].isin(ROADS)].geometry.union_all()
    mids = edges.geometry.interpolate(0.5, normalized=True)
    return pd.Series(mids.distance(roads).to_numpy() <= clearance_m, index=edges.index)


def zone_segments(
    edges: gpd.GeoDataFrame,
    site: str,
    zones: dict[str, dict[str, Any]],
    road_clearance_m: float = 0.0,
) -> dict[str, list[str]]:
    """Each zone's table paths; a segment belongs to the first zone (in order) that claims it."""
    taken: set[str] = set()
    out: dict[str, list[str]] = {}
    by_road = near_roads(edges, road_clearance_m)
    for name, spec in zones.items():
        if spec.get("paths") == "sidewalks":
            ok = sidewalk_paths(edges)
        else:
            ok = table_paths(edges, spec.get("allow_highway", ()))
            if "way_name" not in spec:
                ok &= ~by_road
        area = zone_area(edges, site, spec)
        hit = edges[ok & edges.intersects(area)]
        segs = [s for s in hit["segment_id"] if s not in taken]
        if not segs:
            raise ValueError(f"zone {name!r} has no table paths")
        taken.update(segs)
        out[name] = segs
    return out


@dataclass
class Network:
    graph: nx.Graph
    edges: gpd.GeoDataFrame  # routing edges in the main component, site CRS
    node_xy: dict[Any, tuple[float, float]]
    ids: np.ndarray = field(init=False)
    tree: cKDTree = field(init=False)

    def __post_init__(self) -> None:
        keys = [n for n in self.node_xy if n in self.graph]
        self.ids = np.empty(len(keys), dtype=object)
        self.ids[:] = keys
        self.tree = cKDTree(np.array([self.node_xy[n] for n in keys]))

    def snap(self, xy: tuple[float, float]) -> Any:
        return self.ids[int(self.tree.query(xy)[1])]


def load_network(site: str, clip: list[float] | None = None) -> Network:
    """The site's walking graph. With `clip` ([west, south, east, north] in WGS84), only the
    edges touching that box, keeping the box's largest connected piece."""
    crs = site_settings(site).crs
    path = (
        REPO_ROOT
        / "data"
        / "interim"
        / "osm"
        / site
        / "graph"
        / "routing_edges.parquet"
    )
    edges = gpd.read_parquet(path).to_crs(crs)
    if clip is None:
        edges = edges[edges["in_main_component"].fillna(False).astype(bool)]
    else:
        from shapely.geometry import box

        area = gpd.GeoSeries([box(*clip)], crs=4326).to_crs(crs).iloc[0]
        edges = edges[edges.intersects(area)]
        g = nx.Graph()
        g.add_edges_from(zip(edges["u"], edges["v"]))
        biggest = max(nx.connected_components(g), key=len)
        edges = edges[edges["u"].isin(biggest) & edges["v"].isin(biggest)]
    edges = edges.reset_index(drop=True)
    node_xy: dict[Any, tuple[float, float]] = {}
    for u, v, geom in edges[["u", "v", "geometry"]].itertuples(index=False):
        coords = list(geom.coords)
        node_xy.setdefault(u, coords[0])
        node_xy.setdefault(v, coords[-1])
    return Network(walkers.build_graph(edges), edges, node_xy)


def network_from_edges(edges: gpd.GeoDataFrame) -> Network:
    """A Network over these edges, keeping their largest connected piece."""
    g = nx.Graph()
    g.add_edges_from(zip(edges["u"], edges["v"]))
    biggest = max(nx.connected_components(g), key=len)
    edges = edges[edges["u"].isin(biggest) & edges["v"].isin(biggest)]
    edges = edges.reset_index(drop=True)
    node_xy: dict[Any, tuple[float, float]] = {}
    for u, v, geom in edges[["u", "v", "geometry"]].itertuples(index=False):
        coords = list(geom.coords)
        node_xy.setdefault(u, coords[0])
        node_xy.setdefault(v, coords[-1])
    return Network(walkers.build_graph(edges), edges, node_xy)


def course_line(cfg: dict[str, Any], crs: Any):
    """The closed course (`closed_course.file`, GeoJSON in WGS84, features with part
    "course") as one geometry in the site CRS, or None without a closed course."""
    cc = cfg.get("closed_course")
    if not cc:
        return None
    g = gpd.read_file(REPO_ROOT / cc["file"])
    g = g[g["part"] == "course"] if "part" in g else g
    return g.to_crs(crs).geometry.union_all()


def close_course(net: Network, cfg: dict[str, Any], crs: Any) -> Network:
    """The network with the closed course as a barrier.

    Every edge within `closed_course.buffer_m` of the course line is removed (the carriageway,
    its crossings and the ends of side streets), except edges on another level (bridges and
    tunnels, so an overpass still crosses) and edges within `crossing_radius_m` of a listed
    crossing point, where people can still cross. Sidewalks further out stay. Keeps the
    largest connected piece, so a crossing list that cuts one side off shows up as lost edges.
    """
    cc = cfg["closed_course"]
    line = course_line(cfg, crs)
    zone = line.buffer(float(cc.get("buffer_m", 6.0)))
    edges = net.edges
    hit = edges.intersects(zone)
    level = pd.Series(False, index=edges.index)
    for col in ("bridge", "tunnel"):
        if col in edges:
            level |= edges[col].notna() & ~edges[col].isin(["no", ""])
    if "layer" in edges:
        level |= edges["layer"].fillna("0").astype(str).ne("0")
    keep_cross = pd.Series(False, index=edges.index)
    pts = [Point(to_site_xy(c, crs)) for c in cc.get("crossings", [])]
    if pts:
        near = gpd.GeoSeries(pts, crs=crs).buffer(
            float(cc.get("crossing_radius_m", 25.0))
        )
        keep_cross = edges.intersects(near.union_all())
    drop = hit & ~level & ~keep_cross
    out = network_from_edges(edges[~drop])
    log.info(
        "closed course: %d edges removed, %d kept at crossings or on other levels, "
        "%d of %d edges left in the largest piece",
        int(drop.sum()),
        int((hit & ~drop).sum()),
        len(out.edges),
        int((~drop).sum()),
    )
    return out


def zone_nodes(net: Network, zsegs: dict[str, list[str]]) -> dict[str, Any]:
    """A graph node per zone: the end of one of its segments nearest the zone's middle."""
    out = {}
    by_id = net.edges.set_index("segment_id")
    for name, segs in zsegs.items():
        g = by_id.loc[[s for s in segs if s in by_id.index]]
        mid = g.geometry.union_all().centroid
        ends = [n for n in pd.unique(pd.concat([g["u"], g["v"]])) if n in net.graph]
        xy = np.array([net.node_xy[n] for n in ends])
        out[name] = ends[int(np.argmin(np.hypot(*(xy - [mid.x, mid.y]).T)))]
    return out


def to_site_xy(lonlat: list[float], crs: Any) -> tuple[float, float]:
    p = gpd.GeoSeries(gpd.points_from_xy([lonlat[0]], [lonlat[1]]), crs=4326)
    q = p.to_crs(crs).iloc[0]
    return (q.x, q.y)


def station_points(site: str, ocfg: dict[str, Any], crs: Any) -> dict[str, Any]:
    """Each station's access point: its mapped entrance nearest the campus centre, within
    exit_radius_m of the station, else the station's own point."""
    interim = REPO_ROOT / "data" / "interim" / "osm" / site
    ent = gpd.read_parquet(interim / "entrances.parquet").to_crs(crs)
    ent = ent[ent["kind"] == "station"]
    centre = np.array(to_site_xy(ocfg["campus_centre"], crs))
    out = {}
    for name, s in ocfg["stations"].items():
        pt = osm_geometry(site, s["osm"], crs).representative_point()
        near = ent[ent.distance(pt) <= ocfg["exit_radius_m"]]
        if len(near):
            d = np.hypot(near.geometry.x - centre[0], near.geometry.y - centre[1])
            pt = near.geometry.iloc[int(np.argmin(d.to_numpy()))]
        out[name] = (pt.x, pt.y)
    return out


def residence_halls(site: str, ocfg: dict[str, Any], crs: Any) -> pd.DataFrame:
    """Halls with beds: the 2012 IMP figures where listed, else footprint area at the IMP
    halls' median beds per square metre (column `beds_source` says which)."""
    import json as _json

    interim = REPO_ROOT / "data" / "interim" / "osm" / site
    b = gpd.read_parquet(interim / "buildings.parquet").to_crs(crs)
    b["key"] = b["osm_type"] + "/" + b["osm_id"].astype(str)
    tags = b["tags"].map(lambda t: _json.loads(t) if isinstance(t, str) else (t or {}))
    b["name"] = tags.map(lambda t: t.get("name"))
    b["operator"] = tags.map(lambda t: t.get("operator"))
    box = ocfg["campus_box"]
    mid = b.geometry.to_crs(4326).representative_point()
    inside = (
        (mid.x >= box[0]) & (mid.x <= box[2]) & (mid.y >= box[1]) & (mid.y <= box[3])
    )
    ours = b["operator"].isna() | b["operator"].fillna("").str.contains(
        ocfg["operator"], regex=False
    )
    halls = b[(b["building"] == "dormitory") & inside.to_numpy() & ours].copy()
    listed = {k for key in ocfg["beds_2012"] for k in str(key).split("+")}
    extra = b[b["key"].isin(listed) & ~b["key"].isin(halls["key"])]
    halls = pd.concat([halls, extra])
    halls["area_m2"] = halls.geometry.area
    halls["beds"] = np.nan
    halls["beds_source"] = "footprint"
    rows = []
    for key, beds in ocfg["beds_2012"].items():
        parts = str(key).split("+")
        hit = halls[halls["key"].isin(parts)]
        if hit.empty:
            # Not a building in the extract (International Village is only its POI).
            pt = osm_geometry(site, parts[0], crs).representative_point()
            rows.append(
                {
                    "key": key,
                    "name": parts[0],
                    "x": pt.x,
                    "y": pt.y,
                    "area_m2": np.nan,
                    "beds": float(beds),
                    "beds_source": "IMP 2012 (point)",
                }
            )
            continue
        share = hit["area_m2"] / hit["area_m2"].sum()
        halls.loc[hit.index, "beds"] = float(beds) * share
        halls.loc[hit.index, "beds_source"] = "IMP 2012"
    rate = (halls["beds"] / halls["area_m2"]).dropna().median()
    fill = halls["beds"].isna()
    halls.loc[fill, "beds"] = halls.loc[fill, "area_m2"] * rate
    pt = halls.geometry.representative_point()
    out = pd.DataFrame(
        {
            "key": halls["key"],
            "name": halls["name"].fillna(halls["key"]),
            "x": pt.x,
            "y": pt.y,
            "area_m2": halls["area_m2"],
            "beds": halls["beds"],
            "beds_source": halls["beds_source"],
        }
    )
    out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    out.attrs["beds_per_m2"] = float(rate)
    return out


def ring_nodes(net: Network, centre: Any, ring: list[float]) -> list[Any]:
    dist = nx.single_source_dijkstra_path_length(
        net.graph, centre, cutoff=ring[1], weight="length_m"
    )
    return sorted((n for n, d in dist.items() if d >= ring[0]), key=str)


# --------------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------------


@dataclass
class Leg:
    seg_idx: np.ndarray  # positions in the segment table
    lengths: np.ndarray

    @property
    def length(self) -> float:
        return float(self.lengths.sum())


def route_trees(
    net: Network,
    roots: dict[str, Any],
    targets: set[Any],
    draws: int,
    noise: float,
    seed: int,
    seg_pos: dict[str, int],
) -> dict[tuple[str, int], dict[Any, Leg]]:
    """For each zone root and draw, the noisy shortest path from every target to the root.

    The same noise is used for all roots in one draw, so a draw is one consistent "way people
    walk today". Legs run from the target towards the root.
    """
    rng = np.random.default_rng(seed)
    edges = list(net.graph.edges())
    base = np.array([net.graph[u][v]["length_m"] for u, v in edges])
    out: dict[tuple[str, int], dict[Any, Leg]] = {}
    for d in range(draws):
        factor = 1.0 + noise * rng.random(len(edges))
        for (u, v), c in zip(edges, base * factor):
            net.graph[u][v]["_cost"] = c
        for name, root in roots.items():
            _, paths = nx.single_source_dijkstra(net.graph, root, weight="_cost")
            legs = {}
            for t in targets:
                path = paths.get(t)
                if path is None:
                    continue
                path = path[::-1]  # target -> root
                segs = [
                    net.graph[a][b]["segment_id"] for a, b in itertools.pairwise(path)
                ]
                lens = [
                    net.graph[a][b]["length_m"] for a, b in itertools.pairwise(path)
                ]
                legs[t] = Leg(
                    np.array([seg_pos[s] for s in segs], dtype=np.int64),
                    np.array(lens, dtype=float),
                )
            out[(name, d)] = legs
    for u, v in edges:
        net.graph[u][v].pop("_cost", None)
    return out


# --------------------------------------------------------------------------------------------
# Attendees
# --------------------------------------------------------------------------------------------


@dataclass
class Setup:
    """Everything a run needs that doesn't depend on the configuration."""

    site: str
    cfg: dict[str, Any]
    segments: pd.DataFrame  # segment_id, length_m, zone (or None)
    zone_nodes: dict[str, Any]
    zone_share: dict[str, np.ndarray]  # zone -> (segment positions, length shares)
    zone_tables: dict[str, int]
    stations: dict[str, Any]  # name -> node
    station_weights: dict[str, dict[str, float]]  # split -> station -> weight
    halls: pd.DataFrame  # with node
    ring: list[Any]
    trees: dict[tuple[str, int], dict[Any, Leg]]
    zone_dist: dict[tuple[str, Any], float]  # (zone, node) -> shortest length
    start: pd.Timestamp
    end: pd.Timestamp
    finish_node: Any = None  # the finishers' meeting point (origins.finish), if any


def gated_weights(entries: pd.DataFrame, cfg_stations: dict[str, Any]) -> dict:
    """Station weights from gated entries, 12:00-18:00 on September-October weekdays.

    Each gated station uses its latest September-October with entries (Symphony's stop in
    June 2026, so it uses 2025). A station without gates (no `gated` key) takes the weight of
    the station its `weight_like` names, else the mean of the gated stations. Returns the
    weights (summing to 1) and where each came from.
    """
    e = entries.copy()
    t = pd.to_datetime(e["period_start_local"])
    e = e[(t.dt.month.isin([9, 10])) & (t.dt.dayofweek < 5) & t.dt.hour.between(12, 17)]
    e["year"] = pd.to_datetime(e["period_start_local"]).dt.year
    e["date"] = pd.to_datetime(e["period_start_local"]).dt.normalize()
    daily = e.groupby(["station_name", "year", "date"])["gated_entries"].sum()
    med = daily.groupby(["station_name", "year"]).median()
    out, sources = {}, {}
    for name, s in cfg_stations.items():
        g = s.get("gated")
        if g and g in med.index.get_level_values(0):
            year = int(med.loc[g].index.max())
            out[name] = float(med.loc[(g, year)])
            sources[name] = f"gated entries, Sep-Oct {year} weekdays 12:00-18:00"
    for name, s in cfg_stations.items():
        if name in out:
            continue
        like = s.get("weight_like")
        if like and like in out:
            out[name] = out[like]
            sources[name] = f"no gates: set equal to {like} (assumption)"
        else:
            out[name] = float(np.mean(list(out.values()))) if out else 1.0
            sources[name] = "no gates: mean of the gated stations (assumption)"
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}, sources


def build_setup(cfg: dict[str, Any], alternative: str | None, seed: int) -> Setup:
    site = cfg["site"]
    crs = site_settings(site).crs
    net = load_network(site, cfg.get("network_clip"))
    zones = dict(cfg["zones"])
    if alternative:
        zones.update(cfg["alternatives"][alternative])
    for name, area in load_zone_areas(cfg, crs).items():
        if name in zones:
            zones[name] = {**zones[name], "geometry": area}
    if cfg.get("closed_course"):
        net = close_course(net, cfg, crs)
    zsegs = zone_segments(net.edges, site, zones, cfg.get("road_clearance_m", 0.0))
    seg = net.edges[["segment_id", "length_m", "is_indoor", "highway"]]
    seg = seg.drop_duplicates("segment_id").reset_index(drop=True)
    seg["indoor"] = seg["is_indoor"].fillna(False).astype(bool) | seg["highway"].eq(
        "corridor"
    )
    seg = seg.drop(columns=["is_indoor", "highway"])
    seg_pos = {s: i for i, s in enumerate(seg["segment_id"])}
    seg["zone"] = None
    zone_share = {}
    for z, segs in zsegs.items():
        pos = np.array([seg_pos[s] for s in segs if s in seg_pos])
        seg.loc[pos, "zone"] = z
        lens = seg.loc[pos, "length_m"].to_numpy()
        zone_share[z] = (pos, lens / lens.sum())
    znodes = zone_nodes(net, zsegs)
    ocfg = cfg["origins"]
    closed = set(ocfg.get("stations_closed", []))
    open_cfg = {
        **ocfg,
        "stations": {k: v for k, v in ocfg["stations"].items() if k not in closed},
    }
    st_xy = station_points(site, open_cfg, crs)
    stations = {k: net.snap(v) for k, v in st_xy.items()}
    if "campus_box" in ocfg:
        halls = residence_halls(site, ocfg, crs)
        halls["node"] = [net.snap((x, y)) for x, y in zip(halls["x"], halls["y"])]
    else:  # no residence halls: everyone comes by T or on foot
        halls = pd.DataFrame(
            columns=["key", "name", "x", "y", "area_m2", "beds", "node"]
        )
    centre = net.snap(to_site_xy(ocfg["campus_centre"], crs))
    ring = ring_nodes(net, centre, ocfg["walk_ring_m"])
    entries_path = REPO_ROOT / "data" / "raw" / "mbta_gated" / "gated_entries.parquet"
    weights = {"even": {k: 1 / len(stations) for k in stations}}
    if entries_path.exists():
        w, src = gated_weights(pd.read_parquet(entries_path), ocfg["stations"])
        weights["gated"] = w
        weights["gated_sources"] = src
    elif ocfg.get("station_weights"):
        # Shares worked out once from the gated entries (the config names its source).
        fixed = {k: float(ocfg["station_weights"][k]) for k in stations}
        total = sum(fixed.values())
        weights["gated"] = {k: v / total for k, v in fixed.items()}
    targets = (
        set(halls["node"]) | set(stations.values()) | set(ring) | set(znodes.values())
    )
    roots = dict(znodes)
    fin = ocfg.get("finish")
    if fin:
        # Finishers leave from the meeting point: a root like a zone, never visited as one.
        roots[FINISH] = net.snap(to_site_xy(fin["meeting_point"], crs))
        targets.add(roots[FINISH])
    b = cfg["behaviour"]
    trees = route_trees(
        net, roots, targets, b["route_draws"], b["route_noise"], seed, seg_pos
    )
    zone_dist = {}
    for z, root in roots.items():
        d = nx.single_source_dijkstra_path_length(net.graph, root, weight="length_m")
        for t in targets:
            if t in d:
                zone_dist[(z, t)] = d[t]
    ev = cfg["event"]
    day = pd.Timestamp(ev["date"])
    return Setup(
        site=site,
        cfg=cfg,
        segments=seg,
        zone_nodes=znodes,
        zone_share=zone_share,
        zone_tables=zone_weights(cfg, zone_share, seg),
        stations=stations,
        station_weights=weights,
        halls=halls,
        ring=ring,
        trees=trees,
        zone_dist=zone_dist,
        start=day + pd.Timedelta(ev["start"] + ":00"),
        end=day + pd.Timedelta(ev["end"] + ":00"),
        finish_node=roots.get(FINISH),
    )


def zone_weights(
    cfg: dict[str, Any], zone_share: dict[str, Any], seg: pd.DataFrame
) -> dict[str, int]:
    """How attendees pick zones: tables per zone, or with `zone_weights: path_length` the
    metres of path in each zone (spectators line the course wherever there is room)."""
    if cfg.get("zone_weights") == "path_length":
        lens = seg["length_m"].to_numpy()
        return {
            z: max(1, round(float(lens[pos].sum())))
            for z, (pos, _) in zone_share.items()
        }
    return {z: int(v["tables"]) for z, v in cfg["tables"]["zones"].items()}


def station_probs(s: Setup, place: str, names: list[str]) -> np.ndarray | None:
    """Chances of each open station for someone at `place` (a zone or the finish), under
    `origins.station_choice`: 1 / (1 + d / decay_m) over stations within radius_m along the
    network, as the forecast's transit access does. None when nothing is in reach."""
    sc = s.cfg["origins"]["station_choice"]
    d = np.array([s.zone_dist.get((place, s.stations[k]), np.inf) for k in names])
    w = np.where(
        d <= float(sc["radius_m"]), 1.0 / (1.0 + d / float(sc["decay_m"])), 0.0
    )
    return w / w.sum() if w.sum() > 0 else None


@dataclass
class Attendees:
    kind: np.ndarray  # campus, t, walk
    origin: np.ndarray  # graph node
    origin_name: np.ndarray
    arrive: np.ndarray  # minutes after the start, at the first zone
    leave: np.ndarray  # minutes after the start, leaving the last zone
    zones: list[list[str]]


def draw_attendees(
    s: Setup, n: int, on_campus: float, t_split: str, rng: np.random.Generator
) -> Attendees:
    g, b = s.cfg["grid"], s.cfg["behaviour"]
    n_campus = round(n * on_campus)
    n_t = round((n - n_campus) * g["t_share_of_rest"])
    n_walk = n - n_campus - n_t
    if s.halls.empty:
        n_campus = 0
        n_t = round(n * g["t_share_of_rest"])
        n_walk = n - n_t
    beds = s.halls["beds"].to_numpy(dtype=float)
    hi = (
        rng.choice(len(s.halls), n_campus, p=beds / beds.sum())
        if n_campus
        else np.array([], dtype=int)
    )
    w = s.station_weights[t_split]
    names = list(s.stations)
    si = rng.choice(len(names), n_t, p=np.array([w[k] for k in names]))
    ri = rng.integers(len(s.ring), size=n_walk)
    kind = np.array(["campus"] * n_campus + ["t"] * n_t + ["walk"] * n_walk)
    origin = np.empty(n, dtype=object)
    origin[:] = (
        list(s.halls["node"].to_numpy()[hi])
        + [s.stations[names[i]] for i in si]
        + [s.ring[i] for i in ri]
    )
    origin_name = np.array(
        list(s.halls["name"].to_numpy()[hi])
        + [names[i] for i in si]
        + ["ring"] * n_walk,
        dtype=object,
    )
    window = float(b["arrival_window_minutes"])
    arrive = window * rng.beta(*b["arrival_shape"], size=n)
    dwell = rng.uniform(*b["dwell_minutes"], size=n)
    span = (s.end - s.start).total_seconds() / 60
    leave = np.minimum(arrive + dwell, span)
    tables = np.array([s.zone_tables[z] for z in s.zone_tables], dtype=float)
    znames = list(s.zone_tables)
    ks = rng.choice(b["zones_visited"], size=n)
    by_distance = "station_choice" in s.cfg.get("origins", {})
    zones = []
    for i in range(n):
        pick = rng.choice(len(znames), ks[i], replace=False, p=tables / tables.sum())
        chosen = [znames[j] for j in pick]
        if by_distance and kind[i] == "t":
            # Arrive at a station near the zones picked, by the distance rule.
            near = min(
                chosen,
                key=lambda z: min(
                    s.zone_dist.get((z, s.stations[k]), np.inf) for k in names
                ),
            )
            p = station_probs(s, near, names)
            k = names[int(rng.choice(len(names), p=p))] if p is not None else names[0]
            origin[i], origin_name[i] = s.stations[k], k
        zones.append(order_zones(chosen, origin[i], s))
    return Attendees(kind, origin, origin_name, arrive, leave, zones)


def order_zones(zones: list[str], origin: Any, s: Setup) -> list[str]:
    """Nearest-next tour from the origin."""
    left, here, out = list(zones), origin, []
    while left:
        nxt = min(left, key=lambda z: s.zone_dist.get((z, here), np.inf))
        out.append(nxt)
        left.remove(nxt)
        here = s.zone_nodes[nxt]
    return out


# --------------------------------------------------------------------------------------------
# Counting
# --------------------------------------------------------------------------------------------


def add_traversals(
    occ: np.ndarray,
    passes: np.ndarray,
    seg: np.ndarray,
    t_in: np.ndarray,
    t_out: np.ndarray,
    block: float,
) -> None:
    """Person-minutes per (segment, block) for stays from t_in to t_out (minutes from the
    grid's start), and one pass in the block each stay starts. Stays may span blocks."""
    nb = occ.shape[1]
    b_in = np.floor(t_in / block).astype(int)
    ok = (b_in >= 0) & (b_in < nb)
    np.add.at(passes, (seg[ok], b_in[ok]), 1.0)
    lo, hi, sg = t_in.copy(), t_out, seg
    while lo.size:
        b = np.floor(lo / block).astype(int)
        edge = (b + 1) * block
        stop = np.minimum(hi, edge)
        ok = (b >= 0) & (b < nb)
        np.add.at(occ, (sg[ok], b[ok]), (stop - lo)[ok])
        more = hi > edge
        lo, hi, sg = edge[more], hi[more], sg[more]


@dataclass
class RunResult:
    present: np.ndarray  # mean people present per segment and block
    passes: np.ndarray
    zone_present: pd.DataFrame  # block, zone, people
    station_returns: (
        pd.DataFrame
    )  # station, minute reached (from the event's start), kind
    attendees: int
    by_kind: dict[str, int]


def run_once(
    s: Setup,
    n: int,
    on_campus: float,
    t_split: str,
    seed: int,
    lead_minutes: float = 60.0,
    tail_minutes: float = 120.0,
    record: list | None = None,
) -> RunResult:
    """One configuration, one seed. The block grid runs from lead_minutes before the start
    to tail_minutes after the end.

    With `record`, every leg walked is appended to it as (attendee, from zone, to zone,
    segment positions in walking order, start minute on the grid, minutes stopped at stalls
    on each segment); a zone is None for the attendee's origin."""
    rng = np.random.default_rng(seed)
    b = s.cfg["behaviour"]
    speed, block = b["speed_mps"] * 60.0, float(b["block_minutes"])
    a = draw_attendees(s, n, on_campus, t_split, rng)
    span = (s.end - s.start).total_seconds() / 60
    nb = int(np.ceil((lead_minutes + span + tail_minutes) / block))
    nseg = len(s.segments)
    occ = np.zeros((nseg, nb))
    passes = np.zeros((nseg, nb))
    zone_occ = {z: np.zeros(nb) for z in s.zone_share}
    draws = b["route_draws"]
    station_of = {v: k for k, v in s.stations.items()}
    seg_parts, tin_parts, tout_parts = [], [], []
    returns = []

    def leg(frm: Any, zone: str) -> Leg | None:
        return s.trees[(zone, int(rng.integers(draws)))].get(frm)

    # Stops at stalls in passing (behaviour.stalls, opt-in): each zone's tables stand evenly
    # along its table paths, and at each one an attendee walks past without having picked
    # the zone, they stop with chance passer_stop_chance for stop_minutes.
    stalls = b.get("stalls")
    seg_tables = np.zeros(nseg)
    seg_zone = s.segments["zone"].to_numpy()
    if stalls:
        for z, (pos, share) in s.zone_share.items():
            seg_tables[pos] += s.zone_tables.get(z, 0) * share
        p_stop = float(stalls["passer_stop_chance"])
        lo_m, hi_m = (float(x) for x in stalls["stop_minutes"])

    def stops(seg_i: np.ndarray, picked: set) -> np.ndarray:
        """Minutes stopped on each segment of a leg (zeros without stalls)."""
        extra = np.zeros(len(seg_i))
        if not stalls or not len(seg_i):
            return extra
        tab = seg_tables[seg_i]
        hit = np.flatnonzero(tab > 0)
        if not len(hit):
            return extra
        ok = np.array([seg_zone[seg_i[k]] not in picked for k in hit], dtype=bool)
        hit = hit[ok]
        n_stops = rng.poisson(tab[hit] * p_stop)
        for k, m in zip(hit, n_stops):
            if m:
                extra[k] = rng.uniform(lo_m, hi_m, size=m).sum()
        return extra

    def walk(
        lg: Leg,
        t0: float,
        reverse: bool = False,
        tag: tuple = (),
        extra: np.ndarray | None = None,
    ) -> float:
        seg_i, lens = (
            (lg.seg_idx[::-1], lg.lengths[::-1])
            if reverse
            else (
                lg.seg_idx,
                lg.lengths,
            )
        )
        if extra is None:
            extra = np.zeros(len(seg_i))
        cum = np.concatenate([[0.0], np.cumsum(lens / speed + extra)])
        if record is not None and tag:
            record.append((*tag, seg_i, t0, extra))
        seg_parts.append(seg_i)
        tin_parts.append(t0 + cum[:-1])
        tout_parts.append(t0 + cum[1:])
        return t0 + cum[-1]

    def dwell(zone: str, t0: float, t1: float) -> None:
        if t1 <= t0:
            return
        lo = t0
        while lo < t1:
            bi = int(np.floor(lo / block))
            hi = min(t1, (bi + 1) * block)
            if 0 <= bi < nb:
                zone_occ[zone][bi] += hi - lo
            lo = hi

    def walking_order(lg: Leg, reverse: bool) -> np.ndarray:
        return lg.seg_idx[::-1] if reverse else lg.seg_idx

    by_distance = "station_choice" in s.cfg.get("origins", {})
    st_names = list(s.stations)

    def walk_finishers(fin: dict[str, Any], first_id: int, lead: float) -> None:
        """Finishers from the meeting point: those taking the T walk to a station near it by
        the distance rule, the rest out to the walk-in ring. They appear at the meeting point
        at their wave start plus their finishing time plus the recovery walk (assumptions)."""
        total = int(fin["total"])
        t0_grid = s.start - pd.Timedelta(minutes=lead)
        w0, w1 = (pd.Timestamp(f"{s.start.date()} {x}") for x in fin["wave_starts"])
        span_w = (w1 - w0).total_seconds() / 60
        start = (w0 - t0_grid).total_seconds() / 60 + rng.uniform(0, span_w, size=total)
        h = fin["finish_hours"]
        hours = np.clip(rng.normal(h["mean"], h["sd"], size=total), h["min"], h["max"])
        appear = start + hours * 60 + rng.uniform(*fin["recovery_minutes"], size=total)
        by_t = rng.random(total) < float(fin["t_share"])
        p = station_probs(s, FINISH, st_names)
        for j in range(total):
            if by_t[j] and p is not None:
                dest = s.stations[st_names[int(rng.choice(len(st_names), p=p))]]
            else:
                dest = s.ring[int(rng.integers(len(s.ring)))]
            lg = leg(dest, FINISH)
            if lg is None:
                continue
            t_end = walk(lg, appear[j], reverse=True, tag=(first_id + j, FINISH, None))
            if dest in station_of and by_t[j]:
                returns.append((station_of[dest], t_end - lead, "finisher"))

    lead = lead_minutes
    for i in range(n):
        zs, origin = a.zones[i], a.origin[i]
        picked = set(zs)
        first = leg(origin, zs[0])
        if first is None:
            continue
        t_first = lead + a.arrive[i]
        x_first = stops(walking_order(first, False), picked)
        walk(
            first,
            t_first - first.length / speed - x_first.sum(),
            tag=(i, None, zs[0]),
            extra=x_first,
        )
        # Time between zones comes out of the dwell; the rest is split evenly.
        hops = [leg(s.zone_nodes[zs[j]], zs[j + 1]) for j in range(len(zs) - 1)]
        hops = [
            h if h is not None else Leg(np.array([], int), np.array([])) for h in hops
        ]
        x_hops = [stops(walking_order(h, False), picked) for h in hops]
        walking = sum(h.length / speed + x.sum() for h, x in zip(hops, x_hops))
        stay = max(lead + a.leave[i] - t_first - walking, 0.0) / len(zs)
        t = t_first
        for j, z in enumerate(zs):
            dwell(z, t, t + stay)
            t += stay
            if j < len(hops):
                t = walk(hops[j], t, tag=(i, z, zs[j + 1]), extra=x_hops[j])
        home = origin
        if by_distance and a.kind[i] == "t":
            # Leave by a station near the last zone, by the distance rule.
            p = station_probs(s, zs[-1], st_names)
            if p is not None:
                home = s.stations[st_names[int(rng.choice(len(st_names), p=p))]]
        back = leg(home, zs[-1])
        if back is not None:
            x_back = stops(walking_order(back, True), picked)
            t_end = walk(back, t, reverse=True, tag=(i, zs[-1], None), extra=x_back)
            if home in station_of and a.kind[i] == "t":
                returns.append((station_of[home], t_end - lead, "attendee"))
    fin = s.cfg.get("origins", {}).get("finish")
    if fin and s.finish_node is not None:
        walk_finishers(fin, n, lead)
    if seg_parts:
        add_traversals(
            occ,
            passes,
            np.concatenate(seg_parts),
            np.concatenate(tin_parts),
            np.concatenate(tout_parts),
            block,
        )
    for z, (pos, share) in s.zone_share.items():
        occ[pos] += np.outer(share, zone_occ[z])
    zone_present = pd.DataFrame(
        [
            {"block": bi, "zone": z, "people": v / block}
            for z, arr in zone_occ.items()
            for bi, v in enumerate(arr)
        ]
    )
    return RunResult(
        present=occ / block,
        passes=passes,
        zone_present=zone_present,
        station_returns=pd.DataFrame(returns, columns=["station", "minute", "kind"]),
        attendees=n,
        by_kind={k: int((a.kind == k).sum()) for k in ("campus", "t", "walk")},
    )


# --------------------------------------------------------------------------------------------
# Grid and summaries
# --------------------------------------------------------------------------------------------


def hot_segments(
    present: np.ndarray, lengths: np.ndarray, eligible: np.ndarray, top_n: int
) -> tuple[np.ndarray, np.ndarray]:
    """(positions of the top_n segments by peak people per 100 m, every segment's peak)."""
    density = present.max(axis=1) / np.maximum(lengths, 1.0) * 100.0
    score = np.where(eligible, density, -np.inf)
    top = np.argsort(-score)[:top_n]
    return top[np.isfinite(score[top])], density


def block_times(s: Setup, nb: int, lead_minutes: float = 60.0) -> pd.DatetimeIndex:
    block = s.cfg["behaviour"]["block_minutes"]
    t0 = s.start - pd.Timedelta(minutes=lead_minutes)
    return pd.date_range(t0, periods=nb, freq=f"{block}min")


def configurations(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    g = cfg["grid"]
    return [
        {"attendance": n, "on_campus": oc, "t_split": ts, "seed": sd}
        for n in g["attendance"]
        for oc in g["on_campus_share"]
        for ts in g["t_split"]
        for sd in g["seeds"]
    ]


_SETUP: Setup | None = None


def _init(cfg: dict[str, Any], alternative: str | None, route_seed: int) -> None:
    global _SETUP
    _SETUP = build_setup(cfg, alternative, route_seed)


def _run(conf: dict[str, Any]) -> dict[str, Any]:
    s = _SETUP
    assert s is not None
    r = run_once(
        s, conf["attendance"], conf["on_campus"], conf["t_split"], conf["seed"]
    )
    return summarise(s, conf, r)


def summarise(s: Setup, conf: dict[str, Any], r: RunResult) -> dict[str, Any]:
    """What the grid keeps from a run: the hot set, per-segment peaks, zone peaks, the
    station returns by window, and the site totals."""
    h = s.cfg["hotspots"]
    lengths = s.segments["length_m"].to_numpy()
    eligible = (lengths >= h["min_length_m"]) & ~s.segments["indoor"].to_numpy()
    top, density = hot_segments(r.present, lengths, eligible, h["top_n"])
    # Approaches: segments outside the zones, ranked by the most people passing in a block.
    approach = eligible & s.segments["zone"].isna().to_numpy()
    peak_pass = r.passes.max(axis=1)
    score = np.where(approach, peak_pass, -np.inf)
    top_app = np.argsort(-score)[: h["top_n"]]
    top_app = top_app[np.isfinite(score[top_app]) & (score[top_app] > 0)]
    nb = r.present.shape[1]
    times = block_times(s, nb)
    zp = r.zone_present.pivot(index="block", columns="zone", values="people")
    zone_len = {z: float(lengths[pos].sum()) for z, (pos, _) in s.zone_share.items()}
    zone_peak = {
        z: {
            "peak_people": float(zp[z].max()),
            "peak_per_100m": float(zp[z].max() / zone_len[z] * 100),
            "peak_time": str(times[int(zp[z].idxmax())].time()),
            "path_m": zone_len[z],
        }
        for z in zp.columns
    }
    ret = r.station_returns.copy()
    clock = s.start + pd.to_timedelta(ret["minute"], unit="min")
    win = (clock.dt.time >= pd.Timestamp("16:00").time()) & (
        clock.dt.time < pd.Timestamp("18:30").time()
    )
    returns = {
        st: {
            "all": int((ret["station"] == st).sum()),
            "16:00-18:30": int(((ret["station"] == st) & win).sum()),
        }
        for st in s.stations
    }
    peak_pass_seg = int(np.argmax(r.passes.max(axis=1)))
    hourly_pass = pd.DataFrame(r.passes.T, index=times).resample("1h").sum().T
    return {
        **conf,
        "by_kind": r.by_kind,
        "hot": [s.segments.at[int(i), "segment_id"] for i in top],
        "hot_approach": [s.segments.at[int(i), "segment_id"] for i in top_app],
        "peak_density": density.astype("float32"),
        "peak_pass": peak_pass.astype("float32"),
        "peak_present_site": float(r.present.sum(axis=0).max()),
        "zone_peak": zone_peak,
        "returns": returns,
        "max_pass_per_block": float(r.passes.max()),
        "max_pass_segment": s.segments.at[peak_pass_seg, "segment_id"],
        "hourly_passes": hourly_pass.astype("float32"),
        "present_profile": pd.Series(r.present.sum(axis=0), index=times),
    }


def run_grid(
    cfg: dict[str, Any], alternative: str | None, jobs: int, route_seed: int
) -> tuple[Setup, list[dict[str, Any]]]:
    confs = configurations(cfg)
    setup = build_setup(cfg, alternative, route_seed)
    if jobs <= 1:
        global _SETUP
        _SETUP = setup
        return setup, [_run(c) for c in confs]
    with ProcessPoolExecutor(
        jobs, initializer=_init, initargs=(cfg, alternative, route_seed)
    ) as ex:
        return setup, list(ex.map(_run, confs))


def grid_tables(
    s: Setup, results: list[dict[str, Any]], background: pd.DataFrame | None
) -> dict[str, pd.DataFrame]:
    keys = ["attendance", "on_campus", "t_split"]
    h = s.cfg["hotspots"]
    runs = pd.DataFrame(
        [
            {
                **{k: r[k] for k in [*keys, "seed"]},
                "peak_present_site": r["peak_present_site"],
                "max_pass_per_block": r["max_pass_per_block"],
                **{
                    f"returns_{st}_{w}": v[w]
                    for st, v in r["returns"].items()
                    for w in ("all", "16:00-18:30")
                },
                **{
                    f"zone_peak_{z}": v["peak_per_100m"]
                    for z, v in r["zone_peak"].items()
                },
            }
            for r in results
        ]
    )
    num = [c for c in runs.columns if c not in [*keys, "seed"]]
    by_conf = runs.groupby(keys)[num].agg(["mean", "min", "max"])
    by_conf.columns = [f"{a}_{b}" for a, b in by_conf.columns]
    by_conf = by_conf.reset_index()

    # Hotspots across runs.
    hot = pd.Series([seg for r in results for seg in r["hot"]]).value_counts()
    share = (hot / len(results)).rename("share_of_runs")
    dens = np.vstack([r["peak_density"] for r in results])
    segs = s.segments.copy()
    segs["peak_per_100m_median"] = np.median(dens, axis=0)
    segs["peak_per_100m_min"] = dens.min(axis=0)
    segs["peak_per_100m_max"] = dens.max(axis=0)
    segs = segs.join(share, on="segment_id").fillna({"share_of_runs": 0.0})
    segs["robust"] = segs["share_of_runs"] >= h["robust_share"]
    # Rank per run, then the median rank across runs.
    eligible = segs["length_m"].to_numpy() >= h["min_length_m"]
    ranks = np.vstack(
        [
            pd.Series(np.where(eligible, d, -np.inf)).rank(ascending=False).to_numpy()
            for d in dens
        ]
    )
    segs["median_rank"] = np.median(ranks, axis=0)
    hotspots = segs[segs["share_of_runs"] > 0].sort_values(
        ["share_of_runs", "peak_per_100m_median"], ascending=False
    )
    if background is not None and len(background):
        peak_bg = background.groupby("segment_id")["predicted"].max()
        hotspots = hotspots.join(
            peak_bg.rename("background_peak_per_hour"), on="segment_id"
        )

    # Approaches: segments outside the zones, by the most people passing in a block.
    app = pd.Series([seg for r in results for seg in r["hot_approach"]]).value_counts()
    pp = np.vstack([r["peak_pass"] for r in results])
    asegs = s.segments[["segment_id", "length_m"]].copy()
    asegs["peak_pass_per_block_median"] = np.median(pp, axis=0)
    asegs["peak_pass_per_block_min"] = pp.min(axis=0)
    asegs["peak_pass_per_block_max"] = pp.max(axis=0)
    asegs = asegs.join((app / len(results)).rename("share_of_runs"), on="segment_id")
    asegs = asegs[asegs["share_of_runs"].notna()]
    asegs["robust"] = asegs["share_of_runs"] >= h["robust_share"]
    asegs = asegs.sort_values(
        ["share_of_runs", "peak_pass_per_block_median"], ascending=False
    )
    hp = [r["hourly_passes"] for r in results]
    hourly = np.median(np.stack([m.to_numpy() for m in hp]), axis=0)
    peak_hour = pd.Series(hourly.max(axis=1), index=s.segments["segment_id"])
    asegs = asegs.join(peak_hour.rename("event_peak_per_hour_median"), on="segment_id")
    if background is not None and len(background):
        peak_bg = background.groupby("segment_id")["predicted"].max()
        asegs = asegs.join(peak_bg.rename("background_peak_per_hour"), on="segment_id")

    # Zones: rank by peak density in each run.
    zrows = []
    for r in results:
        zp = pd.Series({z: v["peak_per_100m"] for z, v in r["zone_peak"].items()})
        rk = zp.rank(ascending=False)
        for z in zp.index:
            zrows.append(
                {
                    **{k: r[k] for k in [*keys, "seed"]},
                    "zone": z,
                    "peak_per_100m": zp[z],
                    "peak_people": r["zone_peak"][z]["peak_people"],
                    "path_m": r["zone_peak"][z]["path_m"],
                    "peak_time": r["zone_peak"][z]["peak_time"],
                    "rank": rk[z],
                }
            )
    zones = pd.DataFrame(zrows)
    zone_summary = (
        zones.groupby("zone")
        .agg(
            tables=("zone", lambda z: s.zone_tables[z.iloc[0]]),
            path_m=("path_m", "first"),
            median_rank=("rank", "median"),
            best_rank=("rank", "min"),
            worst_rank=("rank", "max"),
            share_top3=("rank", lambda x: float((x <= 3).mean())),
            peak_per_100m_median=("peak_per_100m", "median"),
            peak_per_100m_min=("peak_per_100m", "min"),
            peak_per_100m_max=("peak_per_100m", "max"),
        )
        .sort_values("median_rank")
        .reset_index()
    )
    zone_summary["tables_per_100m"] = (
        zone_summary["tables"] / zone_summary["path_m"] * 100
    )
    return {
        "runs": runs,
        "by_configuration": by_conf,
        "hotspots": hotspots,
        "approach_hotspots": asegs,
        "zones": zones,
        "zone_summary": zone_summary,
    }


def background_for_day(
    s: Setup, model_uri: str, hours: list[int]
) -> pd.DataFrame | None:
    """The flow model's prediction on the event day (no event features at this site)."""
    from src.analysis.site_day import predict_day
    from src.api import model as model_mod
    from src.api.features import SiteTables
    from src.features import counts_hourly as ch

    tables = SiteTables.load(s.site)
    variant = tables.variants[-1] if "portable" in tables.variants else "rich"
    model = model_mod.load(variant, model_uri)
    weather = ch.read_weather(REPO_ROOT / "data" / "raw" / "weather", s.site)
    segs = [x for x in s.segments["segment_id"] if x in tables.segments.index]
    return predict_day(
        tables, model, weather, s.cfg["event"]["date"], variant, segs, hours
    )


def write_outputs(
    dest: Path,
    s: Setup,
    results: list[dict[str, Any]],
    tables: dict[str, pd.DataFrame],
    alternative: str | None,
    background: pd.DataFrame | None,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(dest / f"{name}.csv", index=False)
    zseg = s.segments[s.segments["zone"].notna()][["segment_id", "zone", "length_m"]]
    zseg.to_csv(dest / "zone_segments.csv", index=False)
    s.halls.drop(columns=["node"]).to_csv(dest / "residence_halls.csv", index=False)
    profile = pd.DataFrame(
        {
            f"{r['attendance']}_{r['on_campus']}_{r['t_split']}_{r['seed']}": r[
                "present_profile"
            ]
            for r in results
        }
    )
    profile.to_parquet(dest / "present_profile.parquet")
    hp = []
    for r in results:
        m = r["hourly_passes"]
        m.index = s.segments["segment_id"]
        long = m.stack().rename("passes").reset_index()
        long.columns = ["segment_id", "hour", "passes"]
        long = long[long["passes"] > 0]
        for k in ("attendance", "on_campus", "t_split", "seed"):
            long[k] = r[k]
        hp.append(long)
    pd.concat(hp, ignore_index=True).to_parquet(dest / "hourly_passes.parquet")
    if background is not None:
        background.to_parquet(dest / "background.parquet", index=False)
    meta = {
        "site": s.site,
        "event": s.cfg["event"],
        "alternative": alternative,
        "runs": len(results),
        "grid": s.cfg["grid"],
        "behaviour": s.cfg["behaviour"],
        "hotspots": s.cfg["hotspots"],
        "zones": {z: len(p) for z, (p, _) in s.zone_share.items()},
        "zone_path_m": {
            z: round(float(s.segments.loc[p, "length_m"].sum()), 1)
            for z, (p, _) in s.zone_share.items()
        },
        "station_weights": {
            k: v for k, v in s.station_weights.items() if k != "gated_sources"
        },
        "station_weight_sources": s.station_weights.get("gated_sources", {}),
        "residence_halls": len(s.halls),
        "beds_total": round(float(s.halls["beds"].sum())),
        "beds_per_m2_footprint": s.halls.attrs.get("beds_per_m2"),
        "walk_ring_nodes": len(s.ring),
        "assumptions": [
            (
                "Table positions inside a zone: spread along the zone's paths (the data give "
                "zones and table numbers, not spots)."
            ),
            "West Campus and the O'Bryant Institute area are placed by hand.",
            (
                "Origins: residence-hall weights by 2012 IMP beds or footprint area; T and "
                "walk-in shares; station split even or by gated entries."
            ),
            "Arrival curve, dwell range, zones visited and walking speed.",
            "Walkers don't slow down or reroute when paths fill.",
        ],
        "caveat": (
            "Planning guidance, never a crowd-safety or capacity assessment "
            "(CLAUDE.md core rule 7). Outdoor paths only. No headcount exists."
        ),
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="a file name in configs/, no .yaml")
    ap.add_argument("--model-uri", default=None, help="add the model's background")
    ap.add_argument("--alternative", default=None, help="a zone placement to try")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--route-seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", default=None, help="folder for PNG figures")
    ap.add_argument(
        "--figures-only", action="store_true", help="redraw figures from saved outputs"
    )
    args = ap.parse_args()

    cfg = load_event_config(args.config)
    name = cfg["name"] + (f"_{args.alternative}" if args.alternative else "")
    dest = Path(args.out or REPO_ROOT / "data" / "simulation" / "campus_event" / name)
    if args.figures_only:
        draw_figures(dest, Path(args.figures), cfg["site"], name)
        return
    setup, results = run_grid(cfg, args.alternative, args.jobs, args.route_seed)
    background = None
    if args.model_uri:
        background = background_for_day(setup, args.model_uri, list(range(11, 20)))
    tables = grid_tables(setup, results, background)
    from src.analysis.site_day import street_names

    names = street_names(load_network(setup.site).edges.drop_duplicates("segment_id"))
    for key in ("hotspots", "approach_hotspots"):
        tables[key]["street"] = tables[key]["segment_id"].map(names)
    write_outputs(dest, setup, results, tables, args.alternative, background)
    if args.figures:
        draw_figures(dest, Path(args.figures), cfg["site"], name)
    log.info("%d runs -> %s", len(results), dest)
    print(tables["zone_summary"].to_string())
    print(
        tables["hotspots"][tables["hotspots"]["robust"]][
            ["segment_id", "zone", "share_of_runs", "peak_per_100m_median"]
        ].to_string()
    )
    print(tables["approach_hotspots"].head(30).to_string())


def draw_figures(run_dir: Path, fig_dir: Path, site: str, title: str) -> list[Path]:
    """A map of zones and robust approach hotspots, and people on site over time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    net = load_network(site)
    edges = net.edges.drop_duplicates("segment_id").set_index("segment_id")
    zseg = pd.read_csv(run_dir / "zone_segments.csv")
    zsum = pd.read_csv(run_dir / "zone_summary.csv").set_index("zone")
    app = pd.read_csv(run_dir / "approach_hotspots.csv")
    app = app[app["robust"]]
    zg = edges.loc[zseg["segment_id"]].assign(zone=zseg["zone"].to_numpy())
    zg["density"] = zg["zone"].map(zsum["peak_per_100m_median"])
    box = zg.total_bounds
    pad = 220
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    fig, ax = plt.subplots(figsize=(11, 10))
    edges.cx[x0:x1, y0:y1].plot(ax=ax, color="#c8c8c8", linewidth=0.5)
    zg.plot(
        ax=ax,
        column="density",
        cmap="Blues",
        linewidth=3.2,
        legend=True,
        legend_kwds={
            "label": "zone: median peak people per 100 m of path",
            "shrink": 0.6,
        },
    )
    ag = edges.loc[app["segment_id"]]
    w = app["peak_pass_per_block_median"].to_numpy()
    ag.plot(ax=ax, color="#c0392b", linewidth=1.5 + 4 * w / max(w.max(), 1))
    for z, g in zg.groupby("zone"):
        c = g.geometry.union_all().centroid
        ax.annotate(
            f"{z} ({int(zsum.at[z, 'tables'])})",
            (c.x, c.y),
            fontsize=8,
            weight="bold",
            ha="center",
        )
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    ax.set_title(
        f"{title}: zones (tables) and approach segments busy in at least 90% of runs "
        "(red,\nwidth = median peak people passing per 5 min). Planning guidance, not a "
        "crowd-safety assessment.",
        fontsize=9,
    )
    out = [fig_dir / f"{run_dir.name}_hotspots.png"]
    fig.savefig(out[0], dpi=100, bbox_inches="tight")
    plt.close(fig)

    prof = pd.read_parquet(run_dir / "present_profile.parquet")
    fig, ax = plt.subplots(figsize=(8, 4))
    for n in sorted({int(c.split("_")[0]) for c in prof.columns}):
        cols = [c for c in prof.columns if c.startswith(f"{n}_")]
        m = prof[cols]
        ax.fill_between(m.index, m.min(axis=1), m.max(axis=1), alpha=0.25)
        ax.plot(m.index, m.mean(axis=1), label=f"{n:,} attendees")
    ax.set_ylabel("people on paths and in zones")
    ax.set_title(
        f"{title}: walkers on site, all configurations (band: range)", fontsize=10
    )
    ax.legend(fontsize=8)
    import matplotlib.dates as mdates

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    out.append(fig_dir / f"{run_dir.name}_on_site.png")
    fig.savefig(out[1], dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()

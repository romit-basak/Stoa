"""The walkable area and the demand for a live microsimulation at one chokepoint, on any site.

A planner picks a point (a gate, a crossing) on a forecast's map. `build_area` makes the
walkable shape around it from the forecast's routes: each route's stretch inside `radius_m`
of the point, widened by `half_width_m` on each side (an assumption, as in microsim.py),
merged, with OSM building footprints cut out. Where a mapped path runs through a building
(an arcade or a passage) a narrow strip along it stays walkable, so no route is cut in two.
Only the piece of the shape nearest the point is kept. Each route enters the area where it
crosses the boundary, or where it starts when it starts inside (a gate, a station), and
leaves the same way.

`demand` takes the forecast's expected walker starts per route and block, works out when
they reach the area at the forecast's walking speed, finds the busiest `minutes`, and turns
the expected walkers into whole agents with spawn times, keeping the total.

Everything here is in the site's projected CRS (metres). JuPedSim runs elsewhere
(chokepoint_run.py, in its own container), so nothing here imports it. Results are
planning guidance for outdoor approach areas, never a crowd-safety assessment (core rule 7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.simulation.microsim import chain, cut, distances, point_at

MAX_AGENTS = 2000
SAMPLE_M = 0.5
# The counting line stays this far from either end of the route it crosses. At a gate,
# where routes start and finish, a line through the end itself sits inside the exits and
# spawn points, so no one would cross it.
LINE_END_MARGIN_M = 5.0


class NoRouteNearby(ValueError):
    """No forecast route passes within the radius of the point."""


@dataclass
class Area:
    polygon: Any  # shapely Polygon, possibly with holes
    point: np.ndarray  # the chosen point snapped to the nearest route
    line: np.ndarray  # the counting line through it, two points
    paths: pd.DataFrame  # route, offset_m, path (array of points), entry, exit
    entries: list[dict[str, Any]]
    exits: list[dict[str, Any]]
    buildings_cut: int = 0
    dropped_routes: list[Any] = field(default_factory=list)


@dataclass
class Demand:
    t0: pd.Timestamp  # start of the busiest window
    minutes: int
    agents: pd.DataFrame  # agent, route, entry, t_s (seconds after t0), in time order
    expected: float  # expected walkers reaching the area in the window
    left_out: int  # agents past the cap, dropped from the end of the window


def route_path(segments: list[str], geometry_of: dict[str, Any]) -> np.ndarray:
    """The route's line in walking order from its segments' geometries."""
    parts = [
        np.asarray(geometry_of[s].coords)[:, :2] for s in segments if s in geometry_of
    ]
    return chain(parts)


def nearest_stretch(
    path: np.ndarray, point: np.ndarray, radius_m: float
) -> tuple[float, float, float] | None:
    """(start, end, gap): the stretch of the path inside the circle that passes nearest
    the point, in metres along the path, and how near it gets. None if it never enters."""
    d = distances(path)
    total = d[-1]
    if total <= 0:
        return None
    along = np.append(np.arange(0.0, total, SAMPLE_M), total)
    pts = np.column_stack(
        [np.interp(along, d, path[:, 0]), np.interp(along, d, path[:, 1])]
    )
    gap = np.linalg.norm(pts - point, axis=1)
    inside = gap <= radius_m
    if not inside.any():
        return None
    # Runs of consecutive samples inside the circle.
    edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
    runs = list(zip(edges[::2], edges[1::2] - 1))
    i, j = min(runs, key=lambda r: gap[r[0] : r[1] + 1].min())
    if along[j] - along[i] < 1.0:
        return None
    return float(along[i]), float(along[j]), float(gap[i : j + 1].min())


def crossing_line(path: np.ndarray, at: float, half: float) -> np.ndarray:
    """A line `2 * half` long across the path, `at` metres along it."""
    p, d = point_at(path, at)
    normal = np.array([-d[1], d[0]])
    return np.array([p - half * normal, p + half * normal])


def group_ends(
    ends: list[tuple[Any, np.ndarray, np.ndarray, bool]], within: float
) -> tuple[list[dict[str, Any]], dict[Any, int]]:
    """Ends of routes (route, point, line, on the boundary) grouped where they lie within
    `within` metres of each other; each group has an id, a kind, a line and its routes."""
    groups: list[dict[str, Any]] = []
    of: dict[Any, int] = {}
    for route, p, line, boundary in ends:
        for g in groups:
            if g["boundary"] == boundary and np.linalg.norm(g["_p"] - p) <= within:
                g["routes"].append(route)
                of[route] = g["id"]
                break
        else:
            gid = len(groups)
            groups.append(
                {
                    "id": gid,
                    "_p": p,
                    "boundary": boundary,
                    "line": line,
                    "routes": [route],
                }
            )
            of[route] = gid
    out = [
        {
            "id": g["id"],
            "kind": "boundary" if g["boundary"] else "inside",
            "line": g["line"].round(3).tolist(),
            "routes": g["routes"],
        }
        for g in groups
    ]
    return out, of


def build_area(
    routes: pd.DataFrame,
    edges: Any,
    buildings: Any,
    point_xy: tuple[float, float],
    radius_m: float = 150.0,
    half_width_m: float = 3.0,
    passage_half_width_m: float = 0.6,
    line_half_length_m: float = 15.0,
) -> Area:
    """The walkable area around the point from the routes, with buildings cut out.

    `routes` needs `route` and `segments` (segment IDs in walking order); `edges` needs
    `segment_id` and `geometry`; `buildings` is anything with footprint geometries (a
    GeoDataFrame, a GeoSeries or a list), or None. Raises NoRouteNearby when no route
    passes within `radius_m` of the point.
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    point = np.asarray(point_xy, dtype=float)
    needed = {s for segs in routes["segments"] for s in segs}
    near = edges[edges["segment_id"].isin(list(needed))]
    geometry_of = dict(zip(near["segment_id"], near.geometry))

    rows = []
    for route, segs in zip(routes["route"], routes["segments"]):
        path = route_path(list(segs), geometry_of)
        if len(path) < 2:
            continue
        stretch = nearest_stretch(path, point, radius_m)
        if stretch is None:
            continue
        start, end, gap = stretch
        rows.append(
            {
                "route": route,
                "offset_m": start,
                "path": cut(path, start, end),
                "gap_m": gap,
            }
        )
    if not rows:
        raise NoRouteNearby(f"no forecast route passes within {radius_m:.0f} m")
    paths = pd.DataFrame(rows)

    lines = [LineString(p) for p in paths["path"]]
    walk = unary_union(
        [ln.buffer(half_width_m, cap_style="flat") for ln in lines]
    ).buffer(0)
    cut_n = 0
    if buildings is not None:
        footprints = nearby_footprints(buildings, walk.envelope)
        footprints = [g for g in footprints if g.intersects(walk)]
        cut_n = len(footprints)
        if footprints:
            passages = unary_union(
                [ln.buffer(passage_half_width_m, cap_style="flat") for ln in lines]
            )
            blocked = unary_union(footprints).difference(passages)
            walk = walk.difference(blocked).buffer(0)
    pieces = list(getattr(walk, "geoms", [walk]))
    nearest = min(range(len(paths)), key=lambda i: paths["gap_m"].iloc[i])
    anchor = lines[nearest].interpolate(lines[nearest].project(Point(point)))
    area = min(pieces, key=lambda g: g.distance(anchor))
    area = area.simplify(0.1).buffer(0)
    if area.geom_type == "MultiPolygon":
        area = min(area.geoms, key=lambda g: g.distance(anchor))

    loose = area.buffer(0.15)
    keep = [
        loose.contains(Point(p[0])) and loose.contains(Point(p[-1]))
        for p in paths["path"]
    ]
    dropped = paths.loc[~np.array(keep), "route"].tolist()
    paths = paths[keep].reset_index(drop=True)

    snapped = np.array([anchor.x, anchor.y])
    near_path = paths.loc[paths["gap_m"].idxmin(), "path"] if len(paths) else None
    if near_path is None:
        raise NoRouteNearby(f"no forecast route passes within {radius_m:.0f} m")
    at = LineString(near_path).project(Point(snapped))
    margin = min(LINE_END_MARGIN_M, distances(near_path)[-1] / 2)
    at = min(max(at, margin), distances(near_path)[-1] - margin)
    line = clip_line(
        crossing_line(near_path, at, line_half_length_m),
        area,
        point_at(near_path, at)[0],
    )

    tol = 2 * SAMPLE_M
    starts, finishes = [], []
    for route, path in zip(paths["route"], paths["path"]):
        length = distances(path)[-1]
        first, last = path[0], path[-1]
        starts.append(
            (
                route,
                first,
                clip_line(crossing_line(path, 0.0, half_width_m), area, first),
                np.linalg.norm(first - point) >= radius_m - tol,
            )
        )
        finishes.append(
            (
                route,
                last,
                clip_line(crossing_line(path, length, half_width_m), area, last),
                np.linalg.norm(last - point) >= radius_m - tol,
            )
        )
    entries, entry_of = group_ends(starts, 2 * half_width_m)
    exits, exit_of = group_ends(finishes, 2 * half_width_m)
    paths["entry"] = paths["route"].map(entry_of)
    paths["exit"] = paths["route"].map(exit_of)
    return Area(
        polygon=area,
        point=snapped,
        line=line,
        paths=paths.drop(columns="gap_m"),
        entries=entries,
        exits=exits,
        buildings_cut=cut_n,
        dropped_routes=dropped,
    )


def nearby_footprints(buildings: Any, envelope: Any) -> list[Any]:
    """Footprints whose bounds meet the envelope, through the spatial index if there is one."""
    sindex = getattr(buildings, "sindex", None)
    geoms = getattr(buildings, "geometry", buildings)
    if sindex is not None:
        return list(geoms.iloc[sindex.query(envelope)])
    return [g for g in geoms if g is not None and g.intersects(envelope)]


def clip_line(line: np.ndarray, area: Any, through: np.ndarray) -> np.ndarray:
    """The part of the line inside the area that holds (or is nearest) `through`."""
    from shapely.geometry import LineString, Point

    inside = LineString(line).intersection(area)
    parts = [
        g for g in getattr(inside, "geoms", [inside]) if g.geom_type == "LineString"
    ]
    parts = [g for g in parts if not g.is_empty]
    if not parts:
        return line
    best = min(parts, key=lambda g: g.distance(Point(through)))
    return np.asarray(best.coords)[[0, -1], :2]


def round_preserving(expected: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Whole numbers from expected counts, summing to the rounded total.

    Each cell gets its floor, and the remainder goes to cells drawn without replacement with
    chance proportional to their fractional parts.
    """
    flat = np.clip(np.asarray(expected, dtype=float).ravel(), 0, None)
    base = np.floor(flat)
    frac = flat - base
    extra = round(float(flat.sum())) - int(base.sum())
    if extra > 0:
        pick = rng.choice(
            flat.size,
            size=min(extra, int((frac > 0).sum())),
            replace=False,
            p=frac / frac.sum(),
        )
        base[pick] += 1
    return base.astype(int).reshape(np.shape(expected))


def demand(
    routes: pd.DataFrame,
    blocks: Any,
    minutes: int = 15,
    *,
    speed_mps: float = 1.3,
    block_minutes: int | None = None,
    cap: int = MAX_AGENTS,
    seed: int = 0,
) -> Demand:
    """The busiest `minutes` at the area and an agent for each walker in it.

    `routes` needs `route` and `starts` (expected walkers starting the route in each of
    `blocks`); `offset_m` (metres from the route's start to the area, default 0) and
    `entry` are used when present. A block's starts are spread evenly over the block and
    reach the area `offset_m / speed_mps` later. The window starts on the block grid. Past
    `cap` agents, the latest ones are left out, so the simulated stretch ends early rather
    than every agent standing for more than one walker.
    """
    blocks = pd.DatetimeIndex(blocks)
    if block_minutes is None:
        block_minutes = (
            int((blocks[1] - blocks[0]).total_seconds() // 60) if len(blocks) > 1 else 5
        )
    starts = np.array([np.asarray(s, dtype=float) for s in routes["starts"]])
    if starts.ndim != 2 or starts.shape[1] != len(blocks):
        raise ValueError("each route needs one start count per block")
    offsets = (
        routes["offset_m"].to_numpy(float)
        if "offset_m" in routes
        else np.zeros(len(routes))
    )
    lag = offsets / speed_mps / 60  # minutes
    block_start = (blocks - blocks[0]).total_seconds().to_numpy() / 60
    horizon = int(np.ceil(block_start[-1] + block_minutes + lag.max())) + 1
    grid = np.arange(horizon + 1, dtype=float)  # minute edges from blocks[0]

    # Expected arrivals per route and minute: each block's starts spread evenly.
    s = block_start[None, :, None] + lag[:, None, None]  # route, block, 1
    cdf = np.clip((grid[None, None, :] - s) / block_minutes, 0, 1)
    per_minute = (starts[:, :, None] * np.diff(cdf, axis=2)).sum(
        axis=1
    )  # route, minute

    totals = per_minute.sum(axis=0)
    cands = np.arange(0, max(1, horizon - minutes + 1), block_minutes)
    sums = [totals[c : c + minutes].sum() for c in cands]
    k = int(cands[int(np.argmax(sums))])
    window = per_minute[:, k : k + minutes]

    rng = np.random.default_rng(seed)
    counts = round_preserving(window, rng)
    r_idx, m_idx = np.nonzero(counts)
    reps = counts[r_idx, m_idx]
    route_i = np.repeat(r_idx, reps)
    minute = np.repeat(m_idx, reps)
    t_s = minute * 60 + rng.uniform(0, 60, size=len(minute))
    order = np.argsort(t_s, kind="stable")
    agents = pd.DataFrame(
        {
            "route": routes["route"].to_numpy()[route_i[order]],
            "t_s": np.round(t_s[order], 2),
        }
    )
    if "entry" in routes:
        agents["entry"] = routes["entry"].to_numpy()[route_i[order]]
    left_out = max(0, len(agents) - cap)
    agents = agents.iloc[:cap].reset_index(drop=True)
    agents.insert(0, "agent", np.arange(len(agents)))
    return Demand(
        t0=blocks[0] + pd.Timedelta(minutes=k),
        minutes=int(minutes),
        agents=agents,
        expected=float(window.sum()),
        left_out=left_out,
    )


def run_request(
    area: Area, dem: Demand, model: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The JSON the microsimulation service takes (chokepoint_run.run), in site CRS."""
    from shapely.geometry import mapping

    used = set(dem.agents["route"])
    paths = area.paths[area.paths["route"].isin(used)]
    return {
        "area": json_ready(mapping(area.polygon)),
        "paths": [
            {"route": json_scalar(r), "coords": np.round(p, 3).tolist()}
            for r, p in zip(paths["route"], paths["path"])
        ],
        "line": np.round(area.line, 3).tolist(),
        "agents": [
            {"id": int(a), "route": json_scalar(r), "t_s": float(t)}
            for a, r, t in zip(
                dem.agents["agent"], dem.agents["route"], dem.agents["t_s"]
            )
        ],
        "minutes": dem.minutes,
        "model": model or {},
    }


def json_scalar(x: Any) -> Any:
    return x.item() if isinstance(x, np.generic) else x


def json_ready(geom: dict[str, Any]) -> dict[str, Any]:
    """A GeoJSON mapping with lists in place of tuples."""

    def fix(v: Any) -> Any:
        if isinstance(v, (tuple, list)):
            return [fix(x) for x in v]
        return round(float(v), 3) if isinstance(v, (float, np.floating)) else v

    return {"type": geom["type"], "coordinates": fix(geom["coordinates"])}

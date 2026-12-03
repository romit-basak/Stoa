"""Route-sampling walkers for an event's egress (getting_started.md, steps 1 and 2).

For one night at one area:

1. Origins are the graph nodes on segments within a set distance of the venue, and
   destinations are the stations listed in configs/simulation.yaml.
2. Several routes per destination come from shortest paths on segment length, each
   with random noise on the costs, so walkers don't all take one path.
3. Walkers per route and hour are fitted with non-negative least squares so that the
   number passing each fitted sensor matches its observed hourly count less the usual
   count for that hour (a low percentile of the same weekday and hour in the weeks
   before, skipping listed event days), pulled towards a prior that splits the crowd by
   destination weight and favours shorter routes. A sensor with no counts at all around
   the event was down and is left out of the fit, not fitted to zero; a missing hour at
   a sensor that was reporting is a zero. With `fill_hourly_from_minutes`,
   hours the hourly table doesn't have yet are summed from the per-minute archive.
   The prior's destination split is the configured weights, or with
   `destination_shares: other_nights` shares fitted on the area's other event nights
   from the fitted sensors alone (a night never informs its own shares). These are
   relative shares only. The prior's size is the largest target (`prior_scale:
   max_target`) or the multiple of the prior that best matches the targets
   (`fitted`); either way nothing forces the whole crowd to the destinations, since
   part of it drives or takes a taxi and never passes a sensor.
4. Each walker's time at the first sensor on its route is drawn at random from the
   block shares of the hour, and it reaches later sensors at walking speed. The shares
   come from the lead sensor's pooled event-exit minute profile (`departure_profile:
   pooled`), or from its observed egress on the area's other event nights
   (`other_nights`), so the night being tested isn't used for its own timing.
5. Counts per 5-minute block and sensor are split into directions with the sensor's
   hourly direction shares, and compared with the observed series (observed.py).
6. Each walker's route and time at the lead sensor are saved for the microsimulation
   (microsim.py).

Sensors left out of the fit are the real test.

    .venv/bin/python -m src.simulation.walkers --area melbourne_park --night 2026-10-27
"""

from __future__ import annotations

import argparse
import functools
import logging
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.simulation import observed

REPO_ROOT = observed.REPO_ROOT
TZ = observed.TZ

log = logging.getLogger("stoa.simulation.walkers")


@dataclass
class Route:
    destination: str
    segments: list[str]
    offsets_m: list[float]
    length_m: float


def build_graph(edges: pd.DataFrame) -> nx.Graph:
    """Undirected graph on u and v, keeping the shortest segment between two nodes."""
    graph = nx.Graph()
    columns = ["u", "v", "segment_id", "length_m"]
    for u, v, segment, length in edges[columns].itertuples(index=False):
        if graph.has_edge(u, v) and graph[u][v]["length_m"] <= length:
            continue
        graph.add_edge(u, v, segment_id=segment, length_m=float(length))
    return graph


def sample_routes(
    graph: nx.Graph,
    origins: list[Any],
    destinations: dict[str, Any],
    draws: int,
    noise: float,
    seed: int,
    origin_choice: str = "nearest",
) -> list[Route]:
    """Up to `draws` distinct routes per destination, from noisy shortest paths.

    With `origin_choice` "nearest", each route starts at whichever origin is closest to
    the destination; with "random", each draw starts from one origin picked at random,
    so routes also leave from the venue's other sides and the fit chooses between them.
    """
    rng = np.random.default_rng(seed)
    sources = {o for o in origins if o in graph}
    pool = sorted(sources, key=str)
    routes = []
    for name, target in destinations.items():
        if target not in graph or not sources:
            log.warning("destination %s is not on the graph", name)
            continue
        seen = set()
        for _ in range(draws):
            factor = dict(zip(graph.edges(), 1.0 + noise * rng.random(graph.size())))

            def cost(u, v, data, factor=factor):
                key = (u, v) if (u, v) in factor else (v, u)
                return data["length_m"] * factor[key]

            start = sources
            if origin_choice == "random":
                start = {pool[rng.integers(len(pool))]}
            try:
                _, path = nx.multi_source_dijkstra(
                    graph, start, target=target, weight=cost
                )
            except nx.NetworkXNoPath:
                log.warning("no path to %s", name)
                break
            if tuple(path) in seen:
                continue
            seen.add(tuple(path))
            segments, offsets, distance = [], [], 0.0
            for u, v in pairwise(path):
                data = graph[u][v]
                segments.append(data["segment_id"])
                offsets.append(distance + data["length_m"] / 2)
                distance += data["length_m"]
            routes.append(Route(name, segments, offsets, distance))
    return routes


def incidence(
    routes: list[Route], sensor_segments: dict[int, str | set[str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Which routes pass each sensor, and how far along each route the sensor is.

    Each sensor has one segment, or a set of segments (its catchment); a route passes it
    at the first of them on the route. Rows follow the order of `sensor_segments`,
    columns the order of `routes`.
    """
    sensors = list(sensor_segments)
    seen = [
        {segs} if isinstance(segs, str) else set(segs)
        for segs in sensor_segments.values()
    ]
    passes = np.zeros((len(sensors), len(routes)))
    offset = np.full((len(sensors), len(routes)), np.nan)
    for j, route in enumerate(routes):
        for i in range(len(sensors)):
            hits = [o for s, o in zip(route.segments, route.offsets_m) if s in seen[i]]
            if hits:
                passes[i, j] = 1.0
                offset[i, j] = hits[0]
    return passes, offset


def catchments(
    edges: pd.DataFrame,
    sensor_segments: dict[int, str],
    within_m: float,
    max_deg: float,
) -> dict[int, set[str]]:
    """Each sensor's segment plus the segments running alongside it.

    OSM often maps a street's roadway and each footpath as separate ways, and shortest
    paths pick between them almost at random, so a route can pass a sensor on a parallel
    way. A segment is in the catchment when it comes within `within_m` of the middle of
    the sensor's segment and its bearing is within `max_deg` degrees of the segment's.
    `edges` needs segment_id, bearing_deg and geometry.
    """
    by_id = edges.set_index("segment_id")
    out = {}
    for sensor, segment in sensor_segments.items():
        found = {segment}
        if within_m > 0 and segment in by_id.index:
            middle = by_id.loc[segment, "geometry"].interpolate(0.5, normalized=True)
            bearing = by_id.loc[segment, "bearing_deg"]
            near = by_id[by_id.geometry.distance(middle) <= within_m]
            turn = ((near["bearing_deg"] - bearing + 90) % 180 - 90).abs()
            found |= set(near.index[turn <= max_deg])
        out[sensor] = found
    return out


def background(
    hourly: pd.DataFrame,
    night: str,
    hours: list[int],
    weeks: int,
    event_dates: set,
    quantile: float = 0.5,
) -> dict[tuple[int, int], float]:
    """The usual count per sensor and hour, to subtract from an event night's count.

    It is the `quantile` of the counts at the same hour on the same weekday in the
    `weeks` weeks before the night, leaving out listed event days. A low quantile keeps
    it on quiet weeks when earlier events weren't listed. Local dates are shifted before
    the hour is added, so a daylight saving change in between keeps the same clock hour.
    """
    day = pd.Timestamp(night)
    before = [day - pd.Timedelta(weeks=k) for k in range(1, weeks + 1)]
    before = [d for d in before if d.date() not in event_dates]
    usual = {}
    for hour in hours:
        starts = [(d + pd.Timedelta(hours=hour)).tz_localize(TZ) for d in before]
        rows = hourly[hourly["ts_local"].isin(starts)]
        for sensor, counts in rows.groupby("location_id")["pedestriancount"]:
            usual[(int(sensor), hour)] = float(counts.quantile(quantile))
    return usual


def route_shape(routes: list[Route], beta: float) -> np.ndarray:
    """Each route's share of its destination's walkers, favouring shorter routes.

    The shares of each destination's routes sum to one.
    """
    shape = np.zeros(len(routes))
    for name in {r.destination for r in routes}:
        idx = [j for j, r in enumerate(routes) if r.destination == name]
        lengths = np.array([routes[j].length_m for j in idx])
        pull = np.exp(-beta * (lengths - lengths.min()) / max(lengths.min(), 1.0))
        shape[idx] = pull / pull.sum()
    return shape


def route_prior(
    routes: list[Route], weights: dict[str, float], crowd: float, beta: float
) -> np.ndarray:
    """The crowd split by destination weight, then towards each one's shorter routes."""
    prior = np.zeros(len(routes))
    names = sorted({r.destination for r in routes})
    total_weight = sum(weights.get(name, 0.0) for name in names)
    if total_weight <= 0:
        return prior
    shape = route_shape(routes, beta)
    for name in names:
        idx = [j for j, r in enumerate(routes) if r.destination == name]
        prior[idx] = crowd * weights.get(name, 0.0) / total_weight * shape[idx]
    return prior


def fit_destinations(
    passes: np.ndarray, targets: np.ndarray, routes: list[Route], shape: np.ndarray
) -> dict[str, float]:
    """Walkers per destination that best explain the targets, with no total imposed.

    Each destination's walkers are spread over its routes by `shape` (route_shape), and
    non-negative least squares finds how many head to each destination. A destination
    whose routes pass no fitted sensor gets none: the counts say nothing about it.
    """
    names = sorted({r.destination for r in routes})
    columns = np.column_stack(
        [
            passes @ (shape * np.array([r.destination == n for r in routes]))
            for n in names
        ]
    )
    walkers, _ = nnls(columns, targets)
    return dict(zip(names, walkers.tolist()))


def group_weights(
    weights: dict[str, float], kinds: dict[str, str], group_shares: dict[str, float]
) -> dict[str, float]:
    """Destination weights from a share per group, split within each group by weight."""
    totals: dict[str, float] = {}
    for name, w in weights.items():
        totals[kinds[name]] = totals.get(kinds[name], 0.0) + w
    return {
        name: group_shares.get(kinds[name], 0.0) * w / totals[kinds[name]]
        for name, w in weights.items()
        if totals[kinds[name]] > 0
    }


def fit_groups(
    passes: np.ndarray,
    targets: np.ndarray,
    routes: list[Route],
    shape: np.ndarray,
    weights: dict[str, float],
    kinds: dict[str, str],
) -> dict[str, float]:
    """Walkers per group of destinations (stations, other), with no total imposed.

    Within a group the walkers are split by the destinations' weights, then over each
    destination's routes by `shape`, so only the split between groups is fitted.
    """
    groups = sorted(set(kinds.values()))
    within = group_weights(weights, kinds, {g: 1.0 for g in groups})
    columns = []
    for group in groups:
        spread = np.array(
            [
                within.get(r.destination, 0.0) if kinds[r.destination] == group else 0.0
                for r in routes
            ]
        )
        columns.append(passes @ (shape * spread))
    walkers, _ = nnls(np.column_stack(columns), targets)
    return dict(zip(groups, walkers.tolist()))


def pooled_shares(fits: list[dict[str, float]]) -> dict[str, float]:
    """Destination shares from several nights' fits, each night weighted by its crowd.

    Empty when no night sent anyone anywhere.
    """
    totals: dict[str, float] = {}
    for fit in fits:
        for name, walkers in fit.items():
            totals[name] = totals.get(name, 0.0) + walkers
    grand = sum(totals.values())
    if grand <= 0:
        return {}
    return {name: walkers / grand for name, walkers in totals.items()}


def fitted_scale(passes: np.ndarray, targets: np.ndarray, prior: np.ndarray) -> float:
    """The multiple of `prior` that best matches the targets, at least zero.

    With it the crowd size is set by the counts, not by the largest target.
    """
    predicted = passes @ prior
    norm = float(predicted @ predicted)
    if norm <= 0:
        return 0.0
    return max(0.0, float(predicted @ targets) / norm)


def hourly_from_minutes(counts: pd.DataFrame) -> pd.DataFrame:
    """Hourly counts per sensor from the per-minute counts (observed.minute_counts).

    The archive leaves out minutes with no one counted, so a missed reading also reads as
    zero; the hourly table is preferred wherever it has the hour.
    """
    hours = counts.assign(ts_local=counts["ts_local"].dt.floor("h"))
    summed = hours.groupby(["location_id", "ts_local"], as_index=False)[
        ["total", "direction_1"]
    ].sum()
    return summed.rename(columns={"total": "pedestriancount"})


def fill_hourly(hourly: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """The hourly table plus the sensor-hours of `extra` that it doesn't have."""
    keys = ["location_id", "ts_local"]
    have = pd.MultiIndex.from_frame(hourly[keys])
    new = extra[~pd.MultiIndex.from_frame(extra[keys]).isin(have)]
    return pd.concat([hourly, new[hourly.columns]], ignore_index=True)


def reporting(hourly: pd.DataFrame, day: pd.Timestamp, hours: list[int]) -> set[int]:
    """Sensors with at least one hourly count from 6 hours before to 6 after the hours.

    The hourly table and the archive leave out hours with no one counted, so a missing
    hour at a reporting sensor is a zero; a sensor with no counts at all around the
    event was down.
    """
    start = day + pd.Timedelta(hours=min(hours) - 6)
    end = day + pd.Timedelta(hours=max(hours) + 7)
    near = hourly[(hourly["ts_local"] >= start) & (hourly["ts_local"] < end)]
    return {int(s) for s in near["location_id"].unique()}


def fit_targets(
    counts: pd.Series,
    usual: dict[tuple[int, int], float],
    fitted: list[int],
    hour: int,
    up: set[int],
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The fitted sensors that were reporting, their counts and their targets.

    A reporting sensor with no count this hour counted no one. A sensor that was down
    (not in `up`) is left out rather than fitted to zero.
    """
    present = [s for s in fitted if s in up]
    observed_now = np.array([counts.get(s, 0.0) for s in present], dtype=float)
    usual_now = np.array([usual.get((s, hour), 0.0) for s in present], dtype=float)
    return present, observed_now, np.clip(observed_now - usual_now, 0.0, None)


def other_night_shares(
    series: pd.DataFrame,
    sensor: int,
    night: str,
    hour_start: pd.Timestamp,
    block_minutes: int,
) -> np.ndarray | None:
    """Block shares of one clock hour at `sensor`, pooled over the other event nights.

    `series` is observed.py's egress series. Returns None when the other nights have no
    one at the sensor in that hour.
    """
    n = 60 // block_minutes
    others = series[
        (series["location_id"] == sensor) & (series["night"].astype(str) != night)
    ]
    if others.empty:
        return None
    blocks = pd.to_datetime(others["block"]).dt.tz_convert(TZ)
    in_hour = blocks.dt.hour == hour_start.hour
    minute = blocks[in_hour].dt.minute.to_numpy()
    shares = np.zeros(n)
    np.add.at(shares, minute // block_minutes, others.loc[in_hour, "total"].to_numpy())
    if shares.sum() <= 0:
        return None
    return shares / shares.sum()


def summed_targets(
    hourly: pd.DataFrame,
    night: str,
    cfg: dict[str, Any],
    fitted: list[int],
    event_dates: set,
) -> tuple[list[int], np.ndarray]:
    """One night's fitted sensors that were reporting and their targets over the hours."""
    day = pd.Timestamp(night, tz=TZ)
    usual = background(
        hourly,
        night,
        cfg["hours"],
        cfg["baseline_weeks"],
        event_dates,
        cfg["baseline_quantile"],
    )
    up = reporting(hourly, day, cfg["hours"])
    present = [s for s in fitted if s in up]
    total = np.zeros(len(present))
    for hour in cfg["hours"]:
        now = hourly[hourly["ts_local"] == day + pd.Timedelta(hours=hour)]
        counts = now.set_index("location_id")["pedestriancount"]
        total += fit_targets(counts, usual, present, hour, up)[2]
    return present, total


def destination_table(
    routes: list[Route],
    walkers_per_route: np.ndarray,
    weights: dict[str, float],
    kinds: dict[str, str],
) -> pd.DataFrame:
    """Per destination: its kind, the weight the prior used and the walkers sent there."""
    names = sorted({r.destination for r in routes} | set(weights))
    walkers = {
        n: float(
            sum(w for r, w in zip(routes, walkers_per_route) if r.destination == n)
        )
        for n in names
    }
    total = sum(walkers.values())
    weight_total = sum(weights.values())
    return pd.DataFrame(
        {
            "destination": names,
            "kind": [kinds.get(n, "station") for n in names],
            "prior_share": [
                weights.get(n, 0.0) / weight_total if weight_total > 0 else np.nan
                for n in names
            ],
            "walkers": [walkers[n] for n in names],
            "share_of_walkers": [
                walkers[n] / total if total > 0 else np.nan for n in names
            ],
        }
    )


def fit_trips(
    passes: np.ndarray, targets: np.ndarray, prior: np.ndarray, prior_weight: float
) -> np.ndarray:
    """Non-negative walkers per route: sums near the targets, close to the prior."""
    pull = np.sqrt(prior_weight)
    a = np.vstack([passes, pull * np.eye(passes.shape[1])])
    b = np.concatenate([targets, pull * prior])
    trips, _ = nnls(a, b)
    return trips


def block_shares(profile: pd.DataFrame, block_minutes: int) -> np.ndarray:
    """Share of the hour in each block, or an even split when there is no profile."""
    n = 60 // block_minutes
    shares = np.zeros(n)
    for start, share in profile[["block_start", "share"]].itertuples(index=False):
        shares[int(start) // block_minutes] += share
    if shares.sum() <= 0:
        return np.full(n, 1.0 / n)
    return shares / shares.sum()


def crossings(
    trips: np.ndarray,
    passes: np.ndarray,
    offset: np.ndarray,
    hour_start: pd.Timestamp,
    shares: np.ndarray,
    block_minutes: int,
    speed: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """One row per walker and sensor passed, with the time it passes.

    A walker's time at the first sensor on its route is drawn from the block shares,
    and it reaches later sensors at `speed` metres per second.
    """
    rows = []
    for j, n in enumerate(np.round(trips).astype(int)):
        on_route = np.flatnonzero(passes[:, j] > 0)
        if n == 0 or len(on_route) == 0:
            continue
        first = on_route[np.argmin(offset[on_route, j])]
        blocks = rng.choice(len(shares), size=n, p=shares)
        minutes = blocks * block_minutes + rng.random(n) * block_minutes
        for i in on_route:
            lag = (offset[i, j] - offset[first, j]) / speed / 60
            times = hour_start + pd.to_timedelta(minutes + lag, unit="min")
            rows.append(pd.DataFrame({"sensor_index": i, "route": j, "time": times}))
    if not rows:
        return pd.DataFrame(columns=["sensor_index", "route", "time"])
    return pd.concat(rows, ignore_index=True)


def to_blocks(
    passed: pd.DataFrame, sensors: list[int], block_minutes: int
) -> pd.DataFrame:
    """Simulated counts per sensor and block."""
    if passed.empty:
        return pd.DataFrame(columns=["location_id", "block", "total"])
    out = passed.assign(
        location_id=np.asarray(sensors)[passed["sensor_index"].to_numpy(int)],
        block=pd.to_datetime(passed["time"]).dt.floor(f"{block_minutes}min"),
    )
    counts = out.groupby(["location_id", "block"], as_index=False).size()
    return counts.rename(columns={"size": "total"})


def fitted_share(
    walkers_per_route: np.ndarray, passes: np.ndarray, fit_rows: list[int]
) -> np.ndarray:
    """Per sensor, the share of its walkers on routes that pass another fitted sensor.

    Walkers on routes that pass no fitted sensor stay at the prior, so a held-out
    sensor's count is only tested by the fit as far as this share goes. NaN where a
    sensor has no walkers.
    """
    out = np.full(passes.shape[0], np.nan)
    for i in range(passes.shape[0]):
        others = [r for r in fit_rows if r != i]
        on = passes[i] > 0
        pinned = on & (passes[others].sum(axis=0) > 0) if others else on & False
        total = walkers_per_route[on].sum()
        if total > 0:
            out[i] = walkers_per_route[pinned].sum() / total
    return out


def route_table(routes: list[Route], walkers_per_route: np.ndarray) -> pd.DataFrame:
    """One row per route: destination, length, walkers and its segments in order."""
    return pd.DataFrame(
        {
            "route": range(len(routes)),
            "destination": [r.destination for r in routes],
            "length_m": [r.length_m for r in routes],
            "walkers": np.asarray(walkers_per_route, dtype=float),
            "segments": [list(r.segments) for r in routes],
        }
    )


def compare(
    simulated: pd.DataFrame,
    observed_series: pd.DataFrame,
    fitted: list[int],
    usual: dict[int, float] | None = None,
    pinned: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Per sensor: totals, peak blocks and counts, and the correlation of the series.

    `usual` is each sensor's usual count over the fitted hours, which the walkers don't
    simulate, so the observed total less it is what they should reach. `pinned` is each
    sensor's fitted_share. A sensor with no observed counts that night gets no observed
    total.
    """
    rows = []
    sensors = set(observed_series["location_id"]) | set(simulated["location_id"])
    for sensor in sorted(sensors):
        obs = observed_series[observed_series["location_id"] == sensor]
        sim = simulated[simulated["location_id"] == sensor]
        both = pd.concat(
            [
                obs.set_index("block")["total"].rename("obs"),
                sim.set_index("block")["total"].rename("sim"),
            ],
            axis=1,
            sort=True,
        ).fillna(0)
        row = {
            "location_id": sensor,
            "used_in_fit": sensor in fitted,
            "observed_total": int(both["obs"].sum()) if len(obs) else None,
            "simulated_total": int(both["sim"].sum()),
        }
        if usual is not None and sensor in usual:
            row["usual_total"] = round(usual[sensor])
        if pinned is not None and sensor in pinned:
            row["pinned_share"] = round(float(pinned[sensor]), 3)
        if not len(obs):
            rows.append(row)
            continue
        for name in ("obs", "sim"):
            if both[name].sum() > 0:
                row[f"{name}_peak_block"] = both[name].idxmax()
                row[f"{name}_peak_count"] = int(both[name].max())
        if both["obs"].std() > 0 and both["sim"].std() > 0:
            row["correlation"] = round(float(both["obs"].corr(both["sim"])), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def load_area_graph(settings, area, sensor_segments):
    """The routing graph around the area's sensors, and each node's coordinates."""
    import geopandas as gpd

    cfg = area["walkers"]
    edges = gpd.read_parquet(REPO_ROOT / settings["routing_edges"])
    edges = edges[edges["in_main_component"].fillna(False).astype(bool)]
    near = edges[edges["segment_id"].isin(list(sensor_segments.values()))]
    x0, y0, x1, y1 = near.total_bounds
    pad = cfg["area_margin_m"]
    edges = edges.cx[x0 - pad : x1 + pad, y0 - pad : y1 + pad]
    ends = {}
    for u, v, geom in edges[["u", "v", "geometry"]].itertuples(index=False):
        coords = list(geom.coords)
        ends.setdefault(u, coords[0])
        ends.setdefault(v, coords[-1])
    return edges, build_graph(edges), ends


def origin_nodes(settings, area, edges) -> list[Any]:
    """Nodes on the segments within origin_radius_m of the event venue."""
    venue = pd.read_parquet(REPO_ROOT / settings["venue_dist"])
    near = venue[
        (venue["venue"] == area["event_venue"])
        & (venue["dist_m"] <= area["walkers"]["origin_radius_m"])
    ]
    gates = edges[edges["segment_id"].isin(near["segment_id"])]
    origins = sorted(set(gates["u"]) | set(gates["v"]))
    if not origins:
        names = sorted(venue["venue"].unique())
        raise SystemExit(
            f"no segments within origin_radius_m of {area['event_venue']}; "
            f"venues in the file: {names}"
        )
    return origins


@functools.lru_cache(maxsize=8)
def osm_points(pbf: str, refs: tuple[str, ...]) -> dict[str, tuple[float, float]]:
    """Longitude and latitude of OSM objects ("node/1", "way/2", "relation/3").

    Nodes are read as points; ways and relations as areas, placed at their centroid.
    Objects missing from the extract are left out.
    """
    import warnings

    import geopandas as gpd
    import pyogrio

    def quoted(kind: str) -> str:
        return ",".join(f"'{r.split('/')[1]}'" for r in refs if r.startswith(kind))

    found: dict[str, tuple[float, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if quoted("node/"):
            points = pyogrio.read_dataframe(
                pbf,
                layer="points",
                where=f"osm_id IN ({quoted('node/')})",
                columns=["osm_id"],
            )
            for osm_id, geom in zip(points["osm_id"], points.geometry):
                found[f"node/{osm_id}"] = (geom.x, geom.y)
        clauses = []
        if quoted("way/"):
            clauses.append(f"osm_way_id IN ({quoted('way/')})")
        if quoted("relation/"):
            clauses.append(f"osm_id IN ({quoted('relation/')})")
        if clauses:
            areas = pyogrio.read_dataframe(
                pbf,
                layer="multipolygons",
                where=" OR ".join(clauses),
                columns=["osm_id", "osm_way_id"],
            )
            grid = gpd.GeoSeries(areas.geometry, crs=areas.crs).to_crs(3857)
            centres = grid.centroid.to_crs(4326)
            for osm_id, way_id, c in zip(areas["osm_id"], areas["osm_way_id"], centres):
                key = f"way/{way_id}" if pd.notna(way_id) else f"relation/{osm_id}"
                found[key] = (c.x, c.y)
    return found


def area_destinations(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The destinations, plus the non-station ones (kind other) when switched on."""
    specs = dict(cfg["destinations"])
    if cfg.get("use_other_destinations", False):
        for name, spec in cfg.get("other_destinations", {}).items():
            specs[name] = {**spec, "kind": "other"}
    return specs


def destination_points(settings, area) -> dict[str, tuple[float, float]]:
    """Each destination's longitude and latitude, typed in or from its OSM object."""
    from src.features.osm_tables import ref_points

    specs = area_destinations(area["walkers"])
    refs = tuple(sorted(spec["osm"] for spec in specs.values() if "osm" in spec))
    located = (
        ref_points(
            REPO_ROOT / settings["osm_refs"], refs, REPO_ROOT / settings["osm_extract"]
        )
        if refs
        else {}
    )
    points = {}
    for name, spec in specs.items():
        if "osm" in spec:
            if spec["osm"] not in located:
                log.warning(
                    "destination %s (%s) is not in the extract", name, spec["osm"]
                )
                continue
            points[name] = located[spec["osm"]]
        else:
            points[name] = (spec["lon"], spec["lat"])
    return points


def destination_nodes(points, crs, ends) -> dict[str, Any]:
    """The graph node nearest each destination's longitude and latitude."""
    from pyproj import Transformer

    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    ids = np.array(list(ends))
    xy = np.array([ends[n] for n in ids])
    found = {}
    for name, (lon, lat) in points.items():
        x, y = to_grid.transform(lon, lat)
        found[name] = ids[np.argmin(((xy - (x, y)) ** 2).sum(axis=1))]
    return found


def run(
    area_name: str, night: str, settings: dict[str, Any] | None = None
) -> pd.DataFrame:
    settings = settings or observed.load_settings()
    area = settings["areas"][area_name]
    cfg = area["walkers"]
    rng = np.random.default_rng(cfg["seed"])

    seg_map = pd.read_parquet(REPO_ROOT / settings["sensor_segment_map"])
    segment_of = dict(zip(seg_map["location_id"], seg_map["segment_id"]))
    sensors = [s for s in area["sensors"] if s in segment_of]
    sensor_segments = {s: segment_of[s] for s in sensors}

    edges, graph, ends = load_area_graph(settings, area, sensor_segments)
    origins = origin_nodes(settings, area, edges)
    destinations = destination_nodes(
        destination_points(settings, area), edges.crs, ends
    )
    specs = area_destinations(cfg)
    weights = {name: d["weight"] for name, d in specs.items()}
    kinds = {name: d.get("kind", "station") for name, d in specs.items()}
    routes = sample_routes(
        graph,
        origins,
        destinations,
        cfg["route_draws"],
        cfg["route_noise"],
        cfg["seed"],
        cfg.get("origin_choice", "nearest"),
    )
    catch = catchments(
        edges,
        sensor_segments,
        cfg.get("sensor_catch_m", 0.0),
        cfg.get("sensor_catch_deg", 30.0),
    )
    passes, offset = incidence(routes, catch)
    log.info(
        "%d origins, %d routes; routes past each sensor: %s",
        len(origins),
        len(routes),
        dict(zip(sensors, passes.sum(axis=1).astype(int).tolist())),
    )

    hourly = pd.read_parquet(
        REPO_ROOT / settings["counts_hourly"],
        columns=["location_id", "ts_local", "pedestriancount", "direction_1"],
    )
    hourly = hourly[hourly["location_id"].isin(sensors)]
    hourly["ts_local"] = pd.to_datetime(hourly["ts_local"]).dt.tz_convert(TZ)
    if cfg.get("fill_hourly_from_minutes", False):
        feed = observed.read_feed(REPO_ROOT / settings["minute_feed_dir"])
        extra = hourly_from_minutes(observed.minute_counts(feed, sensors))
        before = len(hourly)
        hourly = fill_hourly(hourly, extra)
        log.info("%d sensor-hours added from the minute archive", len(hourly) - before)
    profiles = pd.read_parquet(REPO_ROOT / settings["minute_profiles"])
    profiles = profiles[
        (profiles["location_id"] == area["lead_sensor"])
        & (profiles["hour_type"] == "event_post")
    ]

    event_days = pd.read_parquet(REPO_ROOT / settings["event_days"])
    event_dates = set(pd.to_datetime(event_days["date_local"]).dt.date)
    usual = background(
        hourly,
        night,
        cfg["hours"],
        cfg["baseline_weeks"],
        event_dates,
        cfg["baseline_quantile"],
    )

    out = REPO_ROOT / settings["output_dir"] / area_name
    egress = pd.read_parquet(out / "observed_egress.parquet")
    series = egress[egress["night"].astype(str) == night]
    if series.empty:
        raise SystemExit(f"no observed series for {night}: run observed.py first")
    departure = cfg.get("departure_profile", "pooled")

    fitted = [s for s in sensors if s in cfg["fit_sensors"]]
    mode = cfg.get("destination_shares", "weights")
    if mode in ("other_nights", "group_split"):
        shape = route_shape(routes, cfg["length_beta"])
        fits = []
        for other in sorted(set(egress["night"].astype(str)) - {night}):
            present, total = summed_targets(hourly, other, cfg, fitted, event_dates)
            rows = [sensors.index(s) for s in present]
            if mode == "group_split":
                fits.append(
                    fit_groups(passes[rows], total, routes, shape, weights, kinds)
                )
            else:
                fits.append(fit_destinations(passes[rows], total, routes, shape))
        pooled = pooled_shares(fits)
        if pooled and mode == "group_split":
            log.info("group shares from %d other nights: %s", len(fits), pooled)
            weights = group_weights(weights, kinds, pooled)
        elif pooled:
            weights = pooled
        else:
            log.warning("no other night to fit destination shares on: using weights")
        log.info(
            "destination shares from %d other nights: %s",
            len(fits),
            {k: round(v, 3) for k, v in weights.items()},
        )
    scale = cfg.get("prior_scale", "max_target")
    day = pd.Timestamp(night, tz=TZ)
    up = reporting(hourly, day, cfg["hours"])
    if set(fitted) - up:
        log.warning("left out of the fit, no counts that night: %s", set(fitted) - up)
    day_type = "weekend" if day.day_of_week >= 5 else "weekday"
    parts, direction_share = [], {}
    walkers_per_route = np.zeros(len(routes))
    for hour in cfg["hours"]:
        start = day + pd.Timedelta(hours=hour)
        now = hourly[hourly["ts_local"] == start].set_index("location_id")
        counts = now["pedestriancount"]
        present, observed_now, targets = fit_targets(counts, usual, fitted, hour, up)
        fit_rows = [sensors.index(s) for s in present]
        if scale == "fitted":
            unit = route_prior(routes, weights, 1.0, cfg["length_beta"])
            prior = fitted_scale(passes[fit_rows], targets, unit) * unit
        else:
            crowd = float(targets.max(initial=0.0))
            prior = route_prior(routes, weights, crowd, cfg["length_beta"])
        trips = fit_trips(passes[fit_rows], targets, prior, cfg["prior_weight"])
        walkers_per_route += trips
        shares = None
        if departure == "other_nights":
            shares = other_night_shares(
                egress, area["lead_sensor"], night, start, area["block_minutes"]
            )
        if shares is None:
            profile = profiles[
                (profiles["day_type"] == day_type)
                & (profiles["hour_local"] == hour % 24)
            ]
            shares = block_shares(profile, area["block_minutes"])
        parts.append(
            crossings(
                trips,
                passes,
                offset,
                start,
                shares,
                area["block_minutes"],
                cfg["speed_mps"],
                rng,
            )
        )
        for s in sensors:
            if counts.get(s, 0) > 0:
                share_1 = now.loc[s, "direction_1"] / counts[s]
                direction_share[(s, start.hour)] = share_1
        log.info(
            "hour %02d: sensors %s, observed %s, fitted %s, walkers %d",
            hour,
            present,
            observed_now.astype(int).tolist(),
            targets.astype(int).tolist(),
            round(trips.sum()),
        )

    passed = pd.concat(parts, ignore_index=True)
    lead_index = sensors.index(area["lead_sensor"])
    agents = passed[passed["sensor_index"] == lead_index][["route", "time"]]
    simulated = to_blocks(passed, sensors, area["block_minutes"])
    share = [
        direction_share.get((s, b.hour), 0.5)
        for s, b in simulated[["location_id", "block"]].itertuples(index=False)
    ]
    simulated["direction_1"] = simulated["total"] * np.asarray(share, dtype=float)
    simulated["direction_2"] = simulated["total"] - simulated["direction_1"]

    in_window = simulated["block"].between(series["block"].min(), series["block"].max())
    simulated = simulated[in_window]
    usual_total = {
        s: sum(usual.get((s, hour), 0.0) for hour in cfg["hours"]) for s in sensors
    }
    shares = fitted_share(walkers_per_route, passes, [sensors.index(s) for s in fitted])
    result = compare(simulated, series, fitted, usual_total, dict(zip(sensors, shares)))
    simulated.to_parquet(out / f"walkers_{night}.parquet", index=False)
    result.to_csv(out / f"walkers_compare_{night}.csv", index=False)
    table = route_table(routes, walkers_per_route)
    table.to_parquet(out / f"walkers_routes_{night}.parquet", index=False)
    heading = destination_table(routes, walkers_per_route, weights, kinds)
    heading.to_csv(out / f"walkers_destinations_{night}.csv", index=False)
    stations = heading.loc[heading["kind"] == "station", "walkers"].sum()
    log.info(
        "%d walkers, %.0f%% to stations; lead sensor's event crowd %d",
        round(heading["walkers"].sum()),
        100 * stations / max(heading["walkers"].sum(), 1e-9),
        round(
            sum(
                r["observed_total"] - r.get("usual_total", 0)
                for _, r in result.iterrows()
                if r["location_id"] == area["lead_sensor"]
                and pd.notna(r["observed_total"])
            )
        ),
    )
    agents.to_parquet(out / f"walkers_agents_{night}.parquet", index=False)
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Route-sampling walkers for event egress")
    ap.add_argument("--area", default="melbourne_park")
    ap.add_argument("--night", required=True, help="date of the event, YYYY-MM-DD")
    args = ap.parse_args()
    result = run(args.area, args.night)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()

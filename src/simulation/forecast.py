"""Forecast an event crowd's walk to and from a venue (docs/agents/build_plan.md, step 4).

The route-sampling walkers in walkers.py reconstruct a past night: they are fitted to what the
sensors counted. This module forecasts an event a planner describes, with no counts to fit:

1. How many: the event's expected crowd.
2. From where: the arrival shares by mode. Each mode's share goes to its access points near
   the venue: rail stations, tram and bus stops within the mode's catchment (nearer ones take
   more), the parking and drop-off points the user confirmed for car and rideshare, and a ring
   of graph nodes at walking distance for people on foot or by bike.
3. To where: each access point's walkers go to the nearest open gate, over several noisy
   shortest paths (walkers.sample_routes), shorter ones favoured (walkers.route_prior).
4. When: arrivals at the gates spread between gates opening and the start, with a share
   arriving late; departures spread after the end. Both curves are labelled assumptions in
   configs/simulation.yaml (forecast), to be checked against past games.
5. On top of what: the flow model's prediction for those hours with the event flags off, so
   the event crowd isn't counted twice.

Counts are expected values (crowd x shares x curve), not random draws, so the same inputs give
the same forecast. The result is one plausible set of movements consistent with the inputs,
not a prediction of anyone's route, and it is planning guidance, never a crowd-safety
assessment (CLAUDE.md core rule 7).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import beta as beta_dist

from src.simulation import walkers

TRANSIT_MODES = ("train", "tram", "bus")
RING_MODES = ("walk", "bike")
PLACE_MODES = {"car": "parking", "rideshare": "rideshare"}
Background = Callable[[list[str], list[pd.Timestamp]], pd.DataFrame]


@dataclass
class GateRoute(walkers.Route):
    """A sampled route with the graph nodes it runs through, gate first.

    `cost_m` is the route's length under the cost factors (a segment's length times its
    factor), set only when there are factors; route_walkers then favours routes by it."""

    nodes: list[Any] = field(default_factory=list)
    cost_m: float | None = None


@dataclass
class AccessPoint:
    name: str
    mode: str
    node: Any
    weight: float  # share of the mode's walkers


@dataclass
class EventPlan:
    """What the forecast needs, already resolved: graph nodes, local times, shares that add up."""

    crowd: float
    gate_nodes: list[Any]
    shares: dict[str, float]
    gates_open: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp
    # Confirmed points for car and rideshare: mode -> [(name, node)].
    places: dict[str, list[tuple[str, Any]]] = field(default_factory=dict)
    # The gates used on the way out, when they differ from gate_nodes (used on the way in);
    # None: every gate is used both ways.
    exit_nodes: list[Any] | None = None

    def __post_init__(self) -> None:
        if self.crowd <= 0:
            raise ValueError("the expected crowd must be positive")
        if not self.gate_nodes:
            raise ValueError("at least one gate is needed")
        if self.exit_nodes is not None and not self.exit_nodes:
            raise ValueError("at least one gate is needed for leaving")
        total = sum(self.shares.values())
        if abs(total - 1) > 0.01:
            raise ValueError(
                f"arrival shares add up to {total:.0%}: the rest must be asked for, "
                "not guessed (core rule 3)"
            )
        if not self.gates_open <= self.start < self.end:
            raise ValueError("needs gates_open <= start < end")


def name_stem(name: str) -> str:
    """'Southern Cross Coach Terminal (Bay 71)' and '(Bay 72)' are one place."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(name)).strip()


def node_index(ends: dict[Any, tuple[float, float]]) -> tuple[np.ndarray, cKDTree]:
    keys = list(ends)
    ids = np.empty(len(keys), dtype=object)
    ids[:] = keys  # node ids may be tuples; keep them as objects, not array rows
    return ids, cKDTree(np.array([ends[n] for n in keys]))


def snap(xy: np.ndarray, ids: np.ndarray, tree: cKDTree) -> list[Any]:
    """The nearest graph node to each point (site CRS)."""
    _, idx = tree.query(np.atleast_2d(xy))
    return [ids[i] for i in np.atleast_1d(idx)]


def exits_towards(
    transit: pd.DataFrame,
    entrances: pd.DataFrame,
    venue_xy: tuple[float, float],
    modes: list[str],
    radius_m: float,
) -> pd.DataFrame:
    """Move each station of `modes` to its mapped entrance nearest the venue.

    The extract keeps a station as one point, its middle. People leave by the exit facing
    where they're going, so a station's access point is the entrance within `radius_m` of
    that point that is nearest the venue; a station with no entrance in reach stays put.
    `entrances` has x, y in the site CRS.
    """
    out = transit.copy()
    if entrances.empty:
        return out
    ex, ey = entrances["x"].to_numpy(), entrances["y"].to_numpy()
    to_venue = np.hypot(ex - venue_xy[0], ey - venue_xy[1])
    for i in out.index[out["mode"].isin(modes)]:
        near = np.hypot(ex - out.at[i, "x"], ey - out.at[i, "y"]) <= radius_m
        if near.any():
            j = np.flatnonzero(near)[np.argmin(to_venue[near])]
            out.at[i, "x"], out.at[i, "y"] = ex[j], ey[j]
    return out


def line_stops(t: pd.DataFrame, merge_m: float = 100.0) -> pd.DataFrame:
    """Each line's stop nearest the venue, merged into places by name.

    `t`: one row per stop and line, with stem (the place's name), line, x, y and d (distance
    to the venue). Platforms of one name merge into a place when within `merge_m` of the
    place's nearest one; one name can cover stops on different streets, which become
    separate places ('<name> #2'). Returns one row per place (indexed by its name) with x, y
    (the mean of its platforms), d (the nearest of them) and lines (how many lines use it).
    """
    nearest = t.sort_values("d").groupby("line", sort=False).head(1)
    rows = []
    for stem, grp in nearest.groupby("stem", sort=False):
        left = grp.sort_values("d")
        k = 0
        while not left.empty:
            first = left.iloc[0]
            near = np.hypot(left["x"] - first["x"], left["y"] - first["y"]) <= merge_m
            part = left[near]
            k += 1
            rows.append(
                {
                    "name": stem if k == 1 else f"{stem} #{k}",
                    "x": part["x"].mean(),
                    "y": part["y"].mean(),
                    "d": part["d"].min(),
                    "lines": part["line"].nunique(),
                }
            )
            left = left[~near]
    return pd.DataFrame(rows).set_index("name")


def transit_points(
    transit: pd.DataFrame,
    venue_xy: tuple[float, float],
    cfg: dict[str, Any],
    ids: np.ndarray,
    tree: cKDTree,
) -> list[AccessPoint]:
    """Stations and stops near the venue, per mode, weighted by nearness.

    `transit` has name, mode (the extract's rail_station, tram_stop, bus_stop) and x, y in
    the site CRS. Platforms and bays of one place merge by name; the nearest `max_points`
    places per mode are kept, and each gets a share 1 / (1 + d / distance_decay_m).

    With `by_line` set for a mode and a `line` column (one row per stop and line, from the
    extract's route relations), each line's riders get off at that line's stop nearest the
    venue, so a stop further along a line that also serves a nearer stop isn't an access
    point. A place's share is then the sum over the lines that use it of
    1 / (1 + d / distance_decay_m): every line counts the same, as no ridership is known.
    """
    out: list[AccessPoint] = []
    decay = cfg["distance_decay_m"]
    for mode in TRANSIT_MODES:
        mcfg = cfg["access"][mode]
        t = transit[
            transit["mode"].isin(mcfg["transit_modes"]) & transit["name"].notna()
        ]
        if t.empty:
            continue
        t = t.assign(
            stem=t["name"].map(name_stem),
            d=np.hypot(t["x"] - venue_xy[0], t["y"] - venue_xy[1]),
        )
        t = t[t["d"] <= mcfg["radius_m"]]
        on_line = (
            t["line"].str.startswith(f"{mcfg.get('route')}:", na=False)
            if "line" in t
            else pd.Series(False, index=t.index)
        )
        if mcfg.get("by_line") and on_line.any():
            places = line_stops(t[on_line])
        else:
            places = (
                t.drop_duplicates(["stem", "x", "y"])
                .sort_values("d")
                .groupby("stem", sort=False)
                .agg(x=("x", "mean"), y=("y", "mean"), d=("d", "min"))
                .assign(lines=1)
            )
        places = places.sort_values("d").head(cfg["max_points"])
        if places.empty:
            continue
        w = places["lines"].to_numpy() / (1 + places["d"].to_numpy() / decay)
        nodes = snap(places[["x", "y"]].to_numpy(), ids, tree)
        out += [
            AccessPoint(name, mode, node, float(wi / w.sum()))
            for name, node, wi in zip(places.index, nodes, w)
        ]
    return out


def ring_points(
    graph: nx.Graph, gate_nodes: list[Any], ring_m: float, width_m: float, mode: str
) -> list[AccessPoint]:
    """Nodes about `ring_m` along the network from the nearest gate, equal shares."""
    dist = nx.multi_source_dijkstra_path_length(
        graph, set(gate_nodes), cutoff=ring_m + width_m, weight="length_m"
    )
    ring = sorted(n for n, d in dist.items() if d >= ring_m)
    if not ring:
        raise ValueError(f"no graph nodes {ring_m:.0f} m from the gates for {mode}")
    return [AccessPoint(f"{mode} ring {n}", mode, n, 1 / len(ring)) for n in ring]


def access_points(
    plan: EventPlan,
    graph: nx.Graph,
    transit: pd.DataFrame,
    venue_xy: tuple[float, float],
    cfg: dict[str, Any],
    ids: np.ndarray,
    tree: cKDTree,
) -> list[AccessPoint]:
    """Every origin with its share of the whole crowd (shares x within-mode weights)."""
    by_mode: dict[str, list[AccessPoint]] = {}
    for p in transit_points(transit, venue_xy, cfg, ids, tree):
        by_mode.setdefault(p.mode, []).append(p)
    for mode in RING_MODES:
        if plan.shares.get(mode, 0) > 0:
            ring = cfg["access"][mode]
            by_mode[mode] = ring_points(
                graph, plan.gate_nodes, ring["ring_m"], ring["width_m"], mode
            )
    for mode in PLACE_MODES:
        pts = plan.places.get(mode, [])
        if pts:
            by_mode[mode] = [
                AccessPoint(n, mode, node, 1 / len(pts)) for n, node in pts
            ]
    out = []
    for mode, share in plan.shares.items():
        if share <= 0:
            continue
        if mode not in by_mode:
            raise ValueError(
                f"{share:.0%} arrive by {mode}, but there's no {mode} access point: "
                + (
                    f"confirm the {PLACE_MODES[mode]} on the map"
                    if mode in PLACE_MODES
                    else f"none within {cfg['access'][mode]['radius_m']} m of the venue"
                )
            )
        out += [
            AccessPoint(p.name, mode, p.node, share * p.weight) for p in by_mode[mode]
        ]
    return out


def arrival_cdf(
    plan: EventPlan, cfg: dict[str, Any]
) -> Callable[[np.ndarray], np.ndarray]:
    """Share of the crowd through the gates by each time (minutes since gates open)."""
    window = (plan.start - plan.gates_open).total_seconds() / 60
    a, b = cfg["shape"]
    late, late_min = cfg["late_share"], cfg["late_minutes"]

    def cdf(t: np.ndarray) -> np.ndarray:
        on_time = beta_dist.cdf(np.clip(t / max(window, 1), 0, 1), a, b)
        after = np.clip((t - window) / late_min, 0, 1)
        return (1 - late) * on_time + late * after

    return cdf


def departure_cdf(cfg: dict[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    """Share of the crowd out of the gates by each time (minutes since the end)."""
    a, b = cfg["shape"]
    span = cfg["minutes"]
    return lambda t: beta_dist.cdf(np.clip(t / span, 0, 1), a, b)


def sample_routes(
    graph: nx.Graph,
    gates: list[Any],
    origins: dict[str, Any],
    draws: int,
    noise: float,
    seed: int,
    cost_factor: dict[str, float] | None = None,
) -> list[walkers.Route]:
    """Distinct routes from the nearest gate to every origin, from noisy shortest paths.

    The same idea as walkers.sample_routes, but one search per draw reaches every origin
    (walkers.sample_routes runs one per origin per draw, too slow for a walk-in ring of
    hundreds of nodes). Routes start at the gate. `cost_factor` multiplies a segment's
    length in the cost (below 1 makes it more attractive); missing segments keep 1.
    """
    rng = np.random.default_rng(seed)
    edges = list(graph.edges())
    base = np.array(
        [
            graph[u][v]["length_m"]
            * (cost_factor or {}).get(graph[u][v]["segment_id"], 1.0)
            for u, v in edges
        ]
    )
    seen: set[tuple[str, tuple]] = set()
    routes = []
    for _ in range(draws):
        factor = 1.0 + noise * rng.random(len(edges))
        for (u, v), c in zip(edges, base * factor):
            graph[u][v]["_cost"] = c
        _, paths = nx.multi_source_dijkstra(graph, set(gates), weight="_cost")
        for name, node in origins.items():
            path = paths.get(node)
            if path is None or (name, tuple(path)) in seen:
                continue
            seen.add((name, tuple(path)))
            segments, offsets, distance, cost = [], [], 0.0, 0.0
            for a, b in pairwise(path):
                data = graph[a][b]
                segments.append(data["segment_id"])
                offsets.append(distance + data["length_m"] / 2)
                distance += data["length_m"]
                cost += data["length_m"] * (cost_factor or {}).get(
                    data["segment_id"], 1.0
                )
            routes.append(
                GateRoute(
                    name,
                    segments,
                    offsets,
                    distance,
                    nodes=list(path),
                    cost_m=cost if cost_factor else None,
                )
            )
    for u, v in edges:
        graph[u][v].pop("_cost", None)
    return routes


def route_walkers(
    routes: list[walkers.Route], points: list[AccessPoint], crowd: float, beta: float
) -> np.ndarray:
    """Walkers per route: each access point's share of the crowd, shorter routes favoured
    (by their cost length when cost factors were used)."""
    share = {p.name: p.weight for p in points}
    by_cost = [
        replace(r, length_m=r.cost_m) if getattr(r, "cost_m", None) else r
        for r in routes
    ]
    return walkers.route_prior(by_cost, share, crowd, beta)


def flows(
    routes: list[walkers.Route],
    n_route: np.ndarray,
    cdf: Callable[[np.ndarray], np.ndarray],
    t0: pd.Timestamp,
    blocks: pd.DatetimeIndex,
    block_minutes: int,
    speed: float,
    sign: int,
) -> pd.DataFrame:
    """Expected walkers on each segment in each block.

    Routes run from the gate outwards, so a segment `offset` metres along is passed
    offset / speed earlier than the gate on the way in (sign -1) and later on the way out
    (sign +1). The count in a block is the walkers times the curve's share in that block,
    shifted by that lag.
    """
    edges = (blocks - t0).total_seconds().to_numpy() / 60
    edges = np.append(edges, edges[-1] + block_minutes)
    acc: dict[str, np.ndarray] = {}
    for route, n in zip(routes, n_route):
        if n <= 0:
            continue
        for seg, off in zip(route.segments, route.offsets_m):
            lag = sign * off / speed / 60
            share = np.diff(cdf(edges - lag))
            acc[seg] = acc.get(seg, 0) + n * share
    if not acc:
        return pd.DataFrame(columns=["segment_id", "block", "walkers"])
    segs = list(acc)
    mat = np.vstack([acc[s] for s in segs])
    return pd.DataFrame(
        {
            "segment_id": np.repeat(segs, len(blocks)),
            "block": np.tile(blocks, len(segs)),
            "walkers": mat.ravel(),
        }
    )


def without_events(features: pd.DataFrame, cap_m: float) -> pd.DataFrame:
    """The flow model's features with every event flag off (no event near, distance capped)."""
    out = features.copy()
    for col in ("event_pre", "event_during", "event_post"):
        if col in out:
            out[col] = 0.0
    for col in ("event_dist_m", "event_day_dist_m"):
        if col in out:
            out[col] = cap_m
    return out


@dataclass
class Forecast:
    blocks: pd.DataFrame  # segment_id, block, to_venue, from_venue
    hourly: (
        pd.DataFrame
    )  # segment_id, hour, event_walkers, background(+lower, upper), total
    # route_id, phase (arrival, departure), destination (access point), gate_node,
    # length_m, walkers, segments and nodes (gate first), starts (walkers starting the route
    # in each of `block_times`; an arrival starts at its access point, a departure at its gate)
    routes: pd.DataFrame
    access: pd.DataFrame  # name, mode, share of the crowd
    assumptions: dict[str, Any]
    block_times: pd.DatetimeIndex | None = None


def phase_routes(
    plan_gates: list[Any],
    graph: nx.Graph,
    points: list[AccessPoint],
    crowd: float,
    cfg: dict[str, Any],
    cost_factor: dict[str, float] | None,
    phase: str,
) -> tuple[list[walkers.Route], np.ndarray]:
    """One phase's routes from its gates to every access point, and walkers per route."""
    origins = {p.name: p.node for p in points}
    routes = sample_routes(
        graph,
        plan_gates,
        origins,
        cfg["route_draws"],
        cfg["route_noise"],
        cfg["seed"],
        cost_factor,
    )
    reached = {r.destination for r in routes}
    lost = sum(p.weight for p in points if p.name not in reached)
    if lost > 0.01:
        where = "" if phase == "arrival" else " for leaving"
        raise ValueError(
            f"{lost:.0%} of the crowd starts where no route reaches a gate{where}"
        )
    return routes, route_walkers(routes, points, crowd, cfg["length_beta"])


def merged_factors(
    base: dict[str, float] | None, extra: dict[str, float] | None
) -> dict[str, float] | None:
    """Two sets of cost factors multiplied together; None when neither has any."""
    if not base and not extra:
        return None
    out = dict(base or {})
    for seg, f in (extra or {}).items():
        out[seg] = out.get(seg, 1.0) * f
    return out


def route_starts(
    routes: list[walkers.Route],
    n_route: np.ndarray,
    cdf: Callable[[np.ndarray], np.ndarray],
    t0: pd.Timestamp,
    blocks: pd.DatetimeIndex,
    block_minutes: int,
    speed: float,
    arrival: bool,
) -> list[np.ndarray]:
    """Expected walkers starting each route in each block.

    An arrival reaches its gate on the curve, so it sets off length / speed earlier, from its
    access point; a departure sets off from its gate on the curve.
    """
    edges = (blocks - t0).total_seconds().to_numpy() / 60
    edges = np.append(edges, edges[-1] + block_minutes)
    out = []
    for route, n in zip(routes, n_route):
        lead = route.length_m / speed / 60 if arrival else 0.0
        out.append(n * np.diff(cdf(edges + lead)))
    return out


def route_rows(
    routes: list[walkers.Route],
    n_route: np.ndarray,
    starts: list[np.ndarray],
    phase: str,
    first_id: int,
) -> pd.DataFrame:
    table = walkers.route_table(routes, n_route)
    return table.assign(
        route_id=[f"r{first_id + i}" for i in range(len(routes))],
        phase=phase,
        gate_node=[(r.nodes[0] if getattr(r, "nodes", None) else None) for r in routes],
        nodes=[list(getattr(r, "nodes", [])) for r in routes],
        starts=starts,
    ).drop(columns="route")


def forecast(
    plan: EventPlan,
    graph: nx.Graph,
    transit: pd.DataFrame,
    venue_xy: tuple[float, float],
    cfg: dict[str, Any],
    ends: dict[Any, tuple[float, float]],
    background: Background | None = None,
    cost_factor: dict[str, float] | None = None,
    phase_costs: dict[str, dict[str, float]] | None = None,
) -> Forecast:
    """The event crowd's walk in and out, per segment and block, plus the background.

    Arrivals walk to the entry gates (`plan.gate_nodes`) and departures leave by the exit
    gates (`plan.exit_nodes`, the same gates when None). `phase_costs` ("arrival",
    "departure") multiplies a segment's cost in that phase only, on top of `cost_factor`.
    """
    phase_costs = phase_costs or {}
    ids, tree = node_index(ends)
    points = access_points(plan, graph, transit, venue_xy, cfg, ids, tree)
    arrive_cost = merged_factors(cost_factor, phase_costs.get("arrival"))
    leave_cost = merged_factors(cost_factor, phase_costs.get("departure"))
    in_routes, in_n = phase_routes(
        plan.gate_nodes, graph, points, plan.crowd, cfg, arrive_cost, "arrival"
    )
    exits = plan.exit_nodes if plan.exit_nodes is not None else plan.gate_nodes
    if list(exits) == list(plan.gate_nodes) and leave_cost == arrive_cost:
        out_routes, out_n = in_routes, in_n
    else:
        out_routes, out_n = phase_routes(
            exits, graph, points, plan.crowd, cfg, leave_cost, "departure"
        )

    bm = cfg["block_minutes"]
    speed = cfg["speed_mps"]

    # Blocks reach far enough out that the longest route's walkers are all counted.
    def lead(routes: list[walkers.Route]) -> float:
        longest = max((r.length_m for r in routes), default=0.0) / speed / 60
        return max(cfg["lead_minutes"], math.ceil(longest) + bm)

    first = plan.gates_open - pd.Timedelta(minutes=lead(in_routes))
    last = plan.end + pd.Timedelta(
        minutes=cfg["departure"]["minutes"] + lead(out_routes)
    )
    blocks = pd.date_range(
        first.floor(f"{bm}min"), last, freq=f"{bm}min", inclusive="left"
    )
    arrival_curve = arrival_cdf(plan, cfg["arrival"])
    departure_curve = departure_cdf(cfg["departure"])
    arrive = flows(
        in_routes, in_n, arrival_curve, plan.gates_open, blocks, bm, speed, -1
    )
    leave = flows(out_routes, out_n, departure_curve, plan.end, blocks, bm, speed, +1)
    by_block = (
        arrive.rename(columns={"walkers": "to_venue"})
        .merge(leave.rename(columns={"walkers": "from_venue"}), how="outer")
        .fillna(0.0)
    )
    by_block = by_block[(by_block["to_venue"] + by_block["from_venue"]) > 1e-6]

    hourly = (
        by_block.assign(
            hour=by_block["block"].dt.floor("h"),
            event_walkers=by_block["to_venue"] + by_block["from_venue"],
        )
        .groupby(["segment_id", "hour"], as_index=False)["event_walkers"]
        .sum()
    )
    if background is not None and not hourly.empty:
        bg = background(
            sorted(hourly["segment_id"].unique()), sorted(hourly["hour"].unique())
        )
        hourly = hourly.merge(bg, on=["segment_id", "hour"], how="left")
        hourly["total"] = hourly["event_walkers"] + hourly["background"]

    in_starts = route_starts(
        in_routes, in_n, arrival_curve, plan.gates_open, blocks, bm, speed, True
    )
    out_starts = route_starts(
        out_routes, out_n, departure_curve, plan.end, blocks, bm, speed, False
    )
    route_tbl = pd.concat(
        [
            route_rows(in_routes, in_n, in_starts, "arrival", 0),
            route_rows(out_routes, out_n, out_starts, "departure", len(in_routes)),
        ],
        ignore_index=True,
    )
    access = pd.DataFrame(
        [{"name": p.name, "mode": p.mode, "share": p.weight} for p in points]
    )
    assumptions = {
        "arrival": cfg["arrival"],
        "departure": cfg["departure"],
        "speed_mps": speed,
        "access": cfg["access"],
        "note": "Arrival and departure curves and access-point weights are assumptions "
        "(configs/simulation.yaml, forecast), not learned from data.",
    }
    return Forecast(
        by_block.reset_index(drop=True),
        hourly,
        route_tbl,
        access,
        assumptions,
        block_times=blocks,
    )

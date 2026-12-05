"""The `run_walkers` tool's checks, its results bundle and its real runtime.

`run_walkers` runs the forecast mode (src/simulation/forecast.py) on the scenario's confirmed
event: how many walkers, from which stations, stops and parking, to which gates, and when.
Code turns a sellout into a number (src/agents/venues.py crowd_size), resolves the times and
routes the walkers around the scenario's confirmed closures; the flow model gives the
background on the reported segments with the event flags off, so the event crowd isn't
counted twice. Every number in the bundle is written by code (core rule 1).

The tool is offered to the model only when `walkers.enabled` is on in configs/agents.yaml.
It is on for the demo, with `validated: false`: the forecast mode passed its check against past
games only with settings this tool doesn't use yet (docs/simulation/forecast.md, "Validation"),
so every walker bundle says how far that check went (UNVALIDATED_CAVEAT).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.agents.bundle import (
    CLOSURE_CAVEAT,
    PLANNING_CAVEAT,
    Figure,
    PlaceRef,
    count_text,
)
from src.agents.event_spec import EventSpec, agents_config, missing
from src.agents.fields import Sourced
from src.agents.scenario import NetworkEdit, Scenario

# Fields of the event spec the walkers don't need.
NOT_NEEDED = ("closures", "barriers", "fan_zones", "vendors")

WALKERS_CAVEAT = (
    "Simulated walkers: one plausible set of movements from the event details you "
    "confirmed, not a prediction of anyone's route. Walkers don't slow down, queue or "
    "reroute when a path fills, so these numbers are not a crowd-safety, capacity or "
    "crowding assessment. Outdoor approaches only, never inside the venue."
)
ASSUMPTIONS_CAVEAT = (
    "Assumptions, not learned from data: which stations and stops people use and how "
    "they split between them, where people on foot start from, how routes are chosen, the "
    "walking speed, and the arrival and departure curves (configs/simulation.yaml, "
    "forecast)."
)
BACKGROUND_CAVEAT = (
    "The background is the flow model's prediction for the same hours with the event "
    "flags off; the event's walkers are added on top of it."
)
UNVALIDATED_CAVEAT = (
    "How far the walkers have been checked: against past AFL games in Melbourne they passed "
    "narrowly at Marvel Stadium (log error 0.397 against 0.416 for the flow model with the "
    "event left out, games from 2025 on) and only weakly at the MCG, where they sent 11% to "
    "15% of the crowd that walks the river path towards Federation Square. Shortest-path "
    "routes miss scenic routes like that one. That check used settings this tool doesn't run "
    "yet (docs/simulation/forecast.md), and no place outside Melbourne has been checked: "
    "treat walker numbers as rough guidance."
)
CLOSED_ROUTES_CAVEAT = (
    "Walkers are routed around the closed segments; the background uses the closure "
    "engine's estimate."
)


@dataclass
class ForecastRoutes:
    """A forecast bundle's routes, as the chokepoint microsimulation reads them
    (src/api/chokepoint_routes.py on the microsim branch defines the same shape).

    `routes` has one row per route: `route`, `phase` ("arrival" or "departure"),
    `length_m`, `segments` (segment IDs in walking order: access point to gate for
    arrivals, gate to access point for departures) and `starts` (expected walkers starting
    the route in each block), plus the animation's columns. `blocks` are the blocks' local
    start times, no offset. It shares its table with the WalkerRun, so it costs no copy.
    """

    routes: pd.DataFrame
    blocks: pd.DatetimeIndex
    speed_mps: float


def forecast_routes(run: WalkerRun) -> ForecastRoutes | None:
    """The run's routes for a bundle, or None when the runtime kept none (a fake)."""
    if run.routes is None or not run.block_times:
        return None
    return ForecastRoutes(
        routes=run.routes,
        blocks=pd.DatetimeIndex(run.block_times),
        speed_mps=run.speed_mps,
    )


class NotReady(ValueError):
    """The scenario's event can't be forecast yet; the message says what's missing."""


@dataclass
class WalkerRun:
    """What the runtime returns for a forecast (src/agents/runtime.py; a fake in tests)."""

    hourly: pd.DataFrame  # segment_id, hour (naive local clock), event_walkers
    access: pd.DataFrame  # name, mode, share (of the whole crowd)
    crowd: Sourced[int]
    assumptions: dict[str, Any] = field(default_factory=dict)
    closed_routed: tuple[
        str, ...
    ] = ()  # closed segments the walkers were routed around
    # For the animation (GET .../animation), when the runtime keeps them:
    # blocks: segment_id, block (naive local), to_venue, from_venue;
    # routes: route (0, 1, ...), route_id, phase, destination, gate (index in the spec's
    # gates), length_m, walkers, segments and coordinates ([lon, lat]), both in walking
    # order, and starts (walkers setting off in each block).
    blocks: pd.DataFrame | None = None
    routes: pd.DataFrame | None = None
    block_times: list[pd.Timestamp] = field(default_factory=list)
    speed_mps: float = 1.3
    block_minutes: int = 5
    # Caveats on how confirmed adjustments changed (or didn't change) the routes.
    adjustment_notes: list[str] = field(default_factory=list)


def walkers_config() -> dict[str, Any]:
    return agents_config().get("walkers", {}) or {}


def walkers_enabled() -> bool:
    return bool(walkers_config().get("enabled", False))


def ready_spec(s: Scenario) -> EventSpec:
    """The scenario's confirmed event, if the walkers have everything they need."""
    if s.event is None:
        pending = [c for c in s.pending() if c.kind == "event_fields"]
        raise NotReady(
            "there's no confirmed event in this scenario"
            + (
                ": the user still has to confirm the pending event details"
                if pending
                else ": propose the user's event details with set_event_fields, and "
                "the user confirms them"
            )
        )
    spec = s.event
    gaps = [g for g in missing(spec) if not g.startswith(NOT_NEEDED)]
    if gaps:
        raise NotReady(
            f"the event isn't ready for walkers, missing: {', '.join(gaps)}. Ask the user "
            "for the missing details; the venue, gates, parking and drop-off points are "
            "confirmed by the user on the map, never by you"
        )
    shares = spec.arrival_modes.value if spec.arrival_modes is not None else {}
    total = sum(shares.values())
    if abs(total - 1) > 0.01:
        raise NotReady(
            f"the arrival shares add up to {total:.0%}: ask the user how the rest of the "
            "crowd arrives; never fill it in yourself"
        )
    return spec


def share_text(x: float) -> str:
    return f"{100 * x:.0f}%"


def walker_bundle_parts(
    run: WalkerRun,
    background: pd.DataFrame,
    segment_ids: list[str],
    closed: set[str],
    labels_of,
    validated: bool,
    adjustment_notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Figures, places, hours, caveats and labels for a walker forecast.

    `background`: segment_id, hour, predicted, lower, upper for the reported segments.
    `labels_of(segment_id)` names a segment. Every figure's text is the template's.
    """
    h = run.hourly[run.hourly["segment_id"].isin(segment_ids)]
    h = h.assign(hour=pd.to_datetime(h["hour"]))
    # The closure engine's frames can come back with the hour as objects.
    background = background.assign(hour=pd.to_datetime(background["hour"]))
    bg = background.rename(
        columns={
            "predicted": "background",
            "lower": "background_low",
            "upper": "background_high",
        }
    )
    h = h.merge(bg, on=["segment_id", "hour"], how="left")
    figures: list[Figure] = [
        Figure(
            key="crowd",
            value=float(run.crowd.value),
            unit="people",
            text=count_text(run.crowd.value),
        )
    ]
    by_mode = run.access.groupby("mode", sort=False)["share"].sum()
    figures += [
        Figure(
            key=f"share:{mode}",
            value=float(100 * v),
            unit="percent",
            text=share_text(v),
        )
        for mode, v in by_mode.items()
    ]
    places: list[PlaceRef] = []
    order = {s: i for i, s in enumerate(segment_ids)}
    for seg, g in sorted(h.groupby("segment_id"), key=lambda x: order[x[0]]):
        g = g.sort_values("hour")
        peak = g.loc[g["event_walkers"].idxmax()]
        hour = pd.Timestamp(peak["hour"]).isoformat()
        total = float(g["event_walkers"].sum())
        figures.append(
            Figure(
                key=f"walkers_total:{seg}",
                value=total,
                unit="people",
                text=count_text(total),
                segment_id=seg,
            )
        )
        figures.append(
            Figure(
                key=f"walkers_peak:{seg}",
                value=float(peak["event_walkers"]),
                unit="people per hour",
                text=count_text(float(peak["event_walkers"])),
                segment_id=seg,
                hour=hour,
            )
        )
        if pd.notna(peak.get("background")):
            with_event = float(peak["event_walkers"] + peak["background"])
            figures += [
                Figure(
                    key=f"{k}:{seg}",
                    value=float(v),
                    unit="people per hour",
                    text=count_text(float(v)),
                    segment_id=seg,
                    hour=hour,
                )
                for k, v in (
                    ("background", peak["background"]),
                    ("background_low", peak["background_low"]),
                    ("background_high", peak["background_high"]),
                    ("with_event", with_event),
                )
            ]
        for _, row in g.iterrows():
            at = pd.Timestamp(row["hour"]).isoformat()
            figures.append(
                Figure(
                    key=f"walkers@{at}:{seg}",
                    value=float(row["event_walkers"]),
                    unit="people per hour",
                    text=count_text(float(row["event_walkers"])),
                    segment_id=seg,
                    hour=at,
                )
            )
            if pd.notna(row.get("background")):
                figures.append(
                    Figure(
                        key=f"background@{at}:{seg}",
                        value=float(row["background"]),
                        unit="people per hour",
                        text=count_text(float(row["background"])),
                        segment_id=seg,
                        hour=at,
                    )
                )
        places.append(PlaceRef(ref=seg, label=labels_of(seg), kind="segment"))
    places += [
        PlaceRef(ref=x, label=labels_of(x), kind="closed_segment")
        for x in sorted(closed)
    ]
    named = run.access[
        run.access["mode"].isin(["train", "tram", "bus", "car", "rideshare"])
    ]
    for name, share in named.groupby("name", sort=False)["share"].sum().items():
        places.append(PlaceRef(ref=f"access:{name}", label=str(name), kind="place"))
        figures.append(
            Figure(
                key=f"access_share:{name}",
                value=float(100 * share),
                unit="percent",
                text=share_text(share),
            )
        )
    caveats = [PLANNING_CAVEAT, WALKERS_CAVEAT, ASSUMPTIONS_CAVEAT, BACKGROUND_CAVEAT]
    if not validated:
        caveats.append(UNVALIDATED_CAVEAT)
    if run.crowd.source == "public_data":
        caveats.append(f"Crowd size: {run.crowd.evidence}.")
    labels = ["forecast"]
    if closed:
        caveats += [CLOSURE_CAVEAT, CLOSED_ROUTES_CAVEAT]
        labels.append("closure")
    caveats += list(adjustment_notes)
    hours = sorted(run.hourly["hour"].unique())
    return {
        "figures": figures,
        "places": places,
        "hours": [pd.Timestamp(x).isoformat() for x in hours],
        "caveats": caveats,
        "labels": labels,
    }


def top_segments(hourly: pd.DataFrame, n: int, closed: set[str]) -> list[str]:
    """The `n` open segments with the most event walkers in their busiest hour."""
    peak = (
        hourly[~hourly["segment_id"].isin(closed)]
        .groupby("segment_id")["event_walkers"]
        .max()
        .sort_values(ascending=False, kind="stable")
    )
    return peak.head(n).index.tolist()


# --------------------------------------------------------------------------------------------
# The real runtime's side (FlowRuntime.forecast_walkers)
# --------------------------------------------------------------------------------------------


class SiteLayers:
    """The routing edges, extract points and transit layer of a site, loaded once."""

    def __init__(self, site: str) -> None:
        from src.features.common import site_settings
        from src.ingest.common import REPO_ROOT
        from src.simulation import forecast_run as fr

        self.site = site
        self.settings = fr.settings()
        self.fcfg = self.settings["forecast"]
        self.crs = site_settings(site).crs
        self.known = fr.osm_points(
            [
                REPO_ROOT / f"data/interim/osm/{site}/entrances.parquet",
                REPO_ROOT / self.fcfg["transit_layer"].format(site=site),
            ],
            self.crs,
        )
        self.locate = fr.locator(self.crs, self.known)
        self._graphs: dict[tuple[int, int], Any] = {}
        self._transit: dict[tuple[int, int], pd.DataFrame] = {}
        self._edges: dict[tuple[int, int], Any] = {}

    def radius(self) -> float:
        return (
            max(
                m.get("radius_m", m.get("ring_m", 0) + m.get("width_m", 0))
                for m in self.fcfg["access"].values()
            )
            + 500
        )

    def area(self, venue_xy: tuple[float, float]):
        """The routing graph and node positions around a venue, and its transit layer.

        The graph is this site's own (`forecast.routing_edges` for the site), never the
        walkers' Melbourne graph."""
        from src.simulation import forecast_run as fr

        key = (round(venue_xy[0]), round(venue_xy[1]))
        if key not in self._graphs:
            edges, graph, ends = fr.load_graph(
                self.settings, venue_xy, self.radius(), site=self.site
            )
            self._graphs = {key: (graph, ends)}  # one venue at a time
            self._edges = {key: edges}
            self._transit = {
                key: fr.access_transit(self.site, self.crs, self.fcfg, venue_xy)
            }
        graph, ends = self._graphs[key]
        return graph, ends, self._transit[key]

    def edges(self, venue_xy: tuple[float, float]):
        """The routing edges loaded for this venue (after `area`)."""
        return self._edges[(round(venue_xy[0]), round(venue_xy[1]))]


def without_segments(graph, closed: set[str]):
    """A copy of the routing graph with the closed segments taken out."""
    g = graph.copy()
    g.remove_edges_from(
        [(u, v) for u, v, d in graph.edges(data=True) if d["segment_id"] in closed]
    )
    return g


def route_lines(
    routes: pd.DataFrame, edges, crs: Any, tolerance_m: float = 1.0
) -> list[list[list[float]]]:
    """Each route's line in WGS84 [lon, lat], from its segments' geometry in node order,
    simplified to within `tolerance_m` (the map only draws dots along it).

    Arrivals run from the access point to the gate, departures from the gate out."""
    from pyproj import Transformer
    from shapely.geometry import LineString

    by_seg: dict[str, list[tuple[Any, Any, list]]] = {}
    for u, v, seg, geom in edges[["u", "v", "segment_id", "geometry"]].itertuples(
        index=False
    ):
        by_seg.setdefault(seg, []).append((u, v, list(geom.coords)))
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    out = []
    for nodes, segs, phase in zip(routes["nodes"], routes["segments"], routes["phase"]):
        coords: list[tuple[float, float]] = []
        for a, b, seg in zip(nodes[:-1], nodes[1:], segs):
            pick = next(
                (c for u, v, c in by_seg.get(seg, []) if {u, v} == {a, b}), None
            )
            if pick is None:
                continue
            u = next(u for u, v, c in by_seg[seg] if c is pick)
            part = pick if u == a else pick[::-1]
            coords += part[1:] if coords else part
        if phase == "arrival":
            coords = coords[::-1]
        if len(coords) < 2:
            out.append([])
            continue
        coords = list(LineString(coords).simplify(tolerance_m).coords)
        xs, ys = to_wgs.transform([c[0] for c in coords], [c[1] for c in coords])
        out.append([[round(x, 6), round(y, 6)] for x, y in zip(xs, ys)])
    return out


def phase_hours(plan) -> dict[str, pd.Timestamp]:
    """The local clock hour half of each phase's walkers have passed the gates by: the hour
    an adjustment's conditions are checked in for that phase's routes."""
    from src.simulation import forecast as fc
    from src.simulation.forecast_run import settings

    fcfg = settings()["forecast"]
    t = np.arange(0, 24 * 60, 1.0)
    arrive = fc.arrival_cdf(plan, fcfg["arrival"])(t)
    leave = fc.departure_cdf(fcfg["departure"])(t)
    at = {
        "arrival": plan.gates_open + pd.Timedelta(minutes=float(t[arrive >= 0.5][0])),
        "departure": plan.end + pd.Timedelta(minutes=float(t[leave >= 0.5][0])),
    }
    return {k: v.tz_localize(None).floor("h") for k, v in at.items()}


def adjustment_costs(
    adjustments: Sequence[Any],
    hours: dict[str, pd.Timestamp],
    context,
    event: EventSpec | None,
    today: dt.date,
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Route cost factors per phase from confirmed adjustments, and a caveat for each.

    A segment's cost is multiplied by 1 / the adjustment's effect in a phase whose hour
    (`phase_hours`) meets the adjustment's conditions: a "fewer" statement makes its segments
    costlier for walkers, a "more" statement cheaper. The size is the same fixed level the
    flow model's figures use (configs/agents.yaml adjustments.effects); turning it into a
    route cost is an assumption."""
    from src.agents.adjust import condition_config, event_phases, holds
    from src.agents.bundle import percent_text

    if not adjustments:
        return {}, []
    order = sorted(set(hours.values()))
    try:
        ctx = context(order)
    except ValueError as e:  # no weather for those hours (BadHours)
        return {}, [
            f"Your statement \"{adj.statement}\" isn't applied to the walkers' routes: "
            f"the hours' sun and weather aren't known ({e})."
            for adj in adjustments
        ]
    phases = event_phases(event, order, today)
    ccfg = condition_config()
    costs: dict[str, dict[str, float]] = {}
    notes: list[str] = []
    for adj in adjustments:
        cond = adj.conditions.value if adj.conditions else None
        when = holds(cond, ctx, phases, ccfg)
        on = [ph for ph, h in hours.items() if bool(when.get(h, False))]
        if not on:
            notes.append(
                f"Your statement \"{adj.statement}\" doesn't change the walkers' routes: "
                "its conditions don't hold at the busiest hour of arrivals or of departures."
            )
            continue
        factor = 1.0 / adj.effect()
        for ph in on:
            seg_costs = costs.setdefault(ph, {})
            for seg in adj.segment_ids():
                seg_costs[seg] = seg_costs.get(seg, 1.0) * factor
        verb = "costlier" if factor > 1 else "cheaper"
        notes.append(
            f'Walkers treat the segments of your statement "{adj.statement}" as {verb} to '
            f"walk ({percent_text(100 * (factor - 1))} on their route cost, from the "
            f"{adj.strength} level) on the {' and '.join(on)}. This is an assumption: the "
            "walkers' route choice isn't fitted to local knowledge, and the background "
            "isn't adjusted."
        )
    return costs, notes


def people_per_dot(routes: pd.DataFrame, block_minutes: int, speed: float, cap: int):
    """Expected walkers each dot stands for, so at most about `cap` dots are on screen at
    once: walkers on a route at a time are those that started it within its walking time."""
    if routes.empty:
        return 1
    total = None
    for starts, length in zip(routes["starts"], routes["length_m"]):
        s = np.asarray(starts, dtype=float)
        k = max(1, int(np.ceil(length / speed / 60 / block_minutes)))
        on = np.convolve(s, np.ones(k))[: len(s)]
        total = on if total is None else total + on
    peak = float(total.max()) if total is not None else 0.0
    need = peak / cap
    for step in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        if step >= need:
            return step
    return int(np.ceil(need))


def run_forecast(
    layers: SiteLayers,
    spec: EventSpec,
    edits: Sequence[NetworkEdit],
    today: dt.date,
    timezone: str,
    adjustments: Sequence[Any] = (),
    context=None,
) -> WalkerRun:
    """The forecast mode on a confirmed spec, routed around the closed segments.

    With confirmed `adjustments` and `context` (the runtime's hour_context), their segments'
    route costs change in the phases whose hour meets their conditions (adjustment_costs).

    Raises ValueError (CapacityMissing among them) when the spec can't be forecast: a
    sellout with no listed capacity, a car share with no confirmed parking, a gate no route
    reaches.
    """
    from src.agents.venues import crowd_size
    from src.simulation import forecast as fc
    from src.simulation import forecast_run as fr

    closed: set[str] = set()
    for e in edits:
        if e.kind == "close":
            closed |= set(e.segment_ids)
        else:
            closed -= set(e.segment_ids)
    crowd = crowd_size(spec)
    venue_xy = layers.locate(spec.venue.value.confirmed)
    graph, ends, transit = layers.area(venue_xy)
    if closed:
        graph = without_segments(graph, closed)
    ids, tree = fc.node_index({n: ends[n] for n in graph.nodes if graph.degree(n) > 0})
    plan = fr.plan_from_spec(spec, today, timezone, layers.locate, ids, tree)
    costs, notes = (
        adjustment_costs(adjustments, phase_hours(plan), context, spec, today)
        if adjustments and context is not None
        else ({}, [])
    )
    out = fc.forecast(
        plan, graph, transit, venue_xy, layers.fcfg, ends, phase_costs=costs
    )
    hourly = out.hourly.assign(
        hour=lambda d: pd.to_datetime(d["hour"]).dt.tz_localize(None)
    )[["segment_id", "hour", "event_walkers"]]
    blocks = out.blocks.assign(
        block=lambda d: pd.to_datetime(d["block"]).dt.tz_localize(None)
    )
    gate_of = {}
    for i, g in enumerate(spec.gates):
        node = fc.snap(np.array([layers.locate(g.value.confirmed)]), ids, tree)[0]
        gate_of.setdefault(node, i)
    arriving = out.routes["phase"] == "arrival"
    routes = out.routes.assign(
        route=range(len(out.routes)),
        gate=[gate_of.get(n) for n in out.routes["gate_node"]],
        coordinates=route_lines(out.routes, layers.edges(venue_xy), layers.crs),
        # Walking order: arrivals from the access point to the gate.
        segments=[
            list(reversed(segs)) if arr else list(segs)
            for segs, arr in zip(out.routes["segments"], arriving)
        ],
    )
    return WalkerRun(
        hourly=hourly,
        access=out.access,
        crowd=crowd,
        assumptions=out.assumptions,
        closed_routed=tuple(sorted(closed)),
        blocks=blocks,
        routes=routes.drop(columns=["nodes", "gate_node"]),
        block_times=[t.tz_localize(None) for t in out.block_times],
        speed_mps=float(layers.fcfg["speed_mps"]),
        block_minutes=int(layers.fcfg["block_minutes"]),
        adjustment_notes=notes,
    )

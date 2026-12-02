"""The `run_walkers` tool's checks, its results bundle and its real runtime.

`run_walkers` runs the forecast mode (src/simulation/forecast.py) on the scenario's confirmed
event: how many walkers, from which stations, stops and parking, to which gates, and when.
Code turns a sellout into a number (src/agents/venues.py crowd_size), resolves the times and
routes the walkers around the scenario's confirmed closures; the flow model gives the
background on the reported segments with the event flags off, so the event crowd isn't
counted twice. Every number in the bundle is written by code (core rule 1).

The tool is offered to the model only when `walkers.enabled` is on in configs/agents.yaml.
It is off: the forecast mode passed its check against past games only with settings this tool
doesn't use yet (docs/simulation/forecast.md, "Validation").
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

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
    "The walker forecast as run here hasn't been checked against past games "
    "(docs/simulation/forecast.md): treat walker numbers as rough guidance."
)
CLOSED_ROUTES_CAVEAT = (
    "Walkers are routed around the closed segments; the background uses the closure "
    "engine's estimate."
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
    adjustments: bool,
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
    if adjustments:
        caveats.append(
            "Local-knowledge adjustments aren't applied to these numbers yet."
        )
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

    def radius(self) -> float:
        return (
            max(
                m.get("radius_m", m.get("ring_m", 0) + m.get("width_m", 0))
                for m in self.fcfg["access"].values()
            )
            + 500
        )

    def area(self, venue_xy: tuple[float, float]):
        """The routing graph and node positions around a venue, and its transit layer."""
        from src.simulation import forecast_run as fr

        key = (round(venue_xy[0]), round(venue_xy[1]))
        if key not in self._graphs:
            _, graph, ends = fr.load_graph(self.settings, venue_xy, self.radius())
            self._graphs = {key: (graph, ends)}  # one venue at a time
            self._transit = {
                key: fr.access_transit(self.site, self.crs, self.fcfg, venue_xy)
            }
        graph, ends = self._graphs[key]
        return graph, ends, self._transit[key]


def without_segments(graph, closed: set[str]):
    """A copy of the routing graph with the closed segments taken out."""
    g = graph.copy()
    g.remove_edges_from(
        [(u, v) for u, v, d in graph.edges(data=True) if d["segment_id"] in closed]
    )
    return g


def run_forecast(
    layers: SiteLayers,
    spec: EventSpec,
    edits: Sequence[NetworkEdit],
    today: dt.date,
    timezone: str,
) -> WalkerRun:
    """The forecast mode on a confirmed spec, routed around the closed segments.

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
    out = fc.forecast(plan, graph, transit, venue_xy, layers.fcfg, ends)
    hourly = out.hourly.assign(
        hour=lambda d: pd.to_datetime(d["hour"]).dt.tz_localize(None)
    )[["segment_id", "hour", "event_walkers"]]
    return WalkerRun(
        hourly=hourly,
        access=out.access,
        crowd=crowd,
        assumptions=out.assumptions,
        closed_routed=tuple(sorted(closed)),
    )

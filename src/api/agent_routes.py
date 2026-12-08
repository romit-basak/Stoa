"""The agent and map endpoints the dashboard calls (docs/api/agent_api.md).

The routes are thin: the agent's tools (src/agents/tools.py) do the work and their checks
apply. What the user does in the dashboard (confirming a change or a place, drawing an edit)
goes through the `Session` methods only the UI may call, never through a tool.

Sessions are kept in memory, at most `AgentDeps.max_sessions` (the least recently used goes
first), so a session lives on one API instance and is lost on a restart.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agents import forecast_walkers, intake, knowledge, tools
from src.agents.adjustment_spec import AdjustmentSpec, Conditions
from src.agents.bundle import PLANNING_CAVEAT, distance_text
from src.agents.event_spec import (
    PLACE_FIELDS,
    PLACE_LIST_FIELDS,
    EventSpec,
    Kind,
    Mode,
    agents_config,
    default_arrival_modes,
    kind_hours,
    missing,
)
from src.agents.fields import Source, Sourced
from src.agents.places import ConfirmedPlace, Place, PlaceQuery
from src.api.sim_slot import simulation_slot
from src.scenarios.new_ids import is_new_id, owner

MAX_MAP_FEATURES = 5000
MAX_LINE_POINTS = 500
MAX_RUN_SEGMENTS = tools.MAX_SEGMENTS
OSM_ID = ("node/", "way/", "relation/")


class TooMany(ValueError):
    """More features than one response may carry."""


class MapData(Protocol):
    """The site's map layers in WGS84 (src/api/agent_routes.GraphMapData; a fake in tests)."""

    def segments(self, bbox: tuple[float, float, float, float]) -> list[dict[str, Any]]:
        """GeoJSON features of the segments in the box; TooMany above MAX_MAP_FEATURES."""
        ...

    def segment_ids_in(
        self, bbox: tuple[float, float, float, float], limit: int
    ) -> list[str]:
        """The segment IDs in the box; TooMany above `limit`."""
        ...

    def geometries(self, segment_ids: list[str]) -> dict[str, dict[str, Any]]:
        """GeoJSON geometry per segment ID."""
        ...

    def places(self, q: str, kind: str | None, limit: int) -> list[dict[str, Any]]: ...

    def place(self, place_id: str) -> dict[str, Any] | None:
        """name, kind, point [lon, lat] and osm ('way/123' or None) of a gazetteer place."""
        ...

    def venues(self) -> list[dict[str, Any]]: ...

    def detected_paths(self) -> list[dict[str, Any]]:
        """GeoJSON features of the site's detected path candidates; [] when it has none."""
        ...


@dataclass
class AgentSession:
    session: tools.Session
    scenario_id: str
    annotations: dict[str, dict[str, Any]] = field(default_factory=dict)


class SessionStore:
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self._items: OrderedDict[str, AgentSession] = OrderedDict()

    def add(self, s: AgentSession) -> str:
        sid = f"ses-{uuid.uuid4().hex[:12]}"
        self._items[sid] = s
        while len(self._items) > self.cap:
            self._items.popitem(last=False)
        return sid

    def get(self, sid: str) -> AgentSession:
        if sid not in self._items:
            raise HTTPException(404, f"no session {sid} (sessions end on a restart)")
        self._items.move_to_end(sid)
        return self._items[sid]


@dataclass
class AgentDeps:
    runtime: tools.Runtime
    map: MapData
    site: str
    generate: Callable[[str], str] | None = None  # None: no language model here
    # The local-knowledge parser's model (src/agents/knowledge.py); None: the form only.
    generate_knowledge: Callable[[str], str] | None = None
    max_chars: int = 2000
    max_sessions: int = 200
    sessions: SessionStore = field(init=False)

    def __post_init__(self) -> None:
        self.sessions = SessionStore(self.max_sessions)


# --------------------------------------------------------------------------------------------
# Request bodies
# --------------------------------------------------------------------------------------------


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewSession(_Body):
    site: str | None = None


class Message(_Body):
    text: str = Field(min_length=1)


class Confirm(_Body):
    strength: Literal["slight", "moderate", "strong"] | None = None


class PlaceConfirm(_Body):
    field: str
    index: int = Field(0, ge=0)
    change_id: str | None = Field(
        None,
        description="A pending adjustment whose place this is (field 'places'); without "
        "it, the place is the event's",
    )
    place_id: str | None = None
    point: tuple[float, float] | None = Field(None, description="[lon, lat]")
    segment_ids: list[str] | None = None
    label: str | None = None

    @model_validator(mode="after")
    def _one_location(self) -> PlaceConfirm:
        given = [x is not None for x in (self.place_id, self.point, self.segment_ids)]
        if sum(given) != 1:
            raise ValueError("give exactly one of place_id, point or segment_ids")
        return self


Line = list[tuple[float, float]]


def check_line(line: Line | None) -> Line | None:
    """Two to MAX_LINE_POINTS [lon, lat] points, in range, not all the same."""
    if line is None:
        return None
    if not 2 <= len(line) <= MAX_LINE_POINTS:
        raise ValueError(f"a line has 2 to {MAX_LINE_POINTS} [lon, lat] points")
    if any(not (-180 <= x <= 180 and -90 <= y <= 90) for x, y in line):
        raise ValueError("a line's points are [lon, lat] in degrees")
    if len(set(line)) < 2:
        raise ValueError("a line needs two different points")
    return line


class Annotation(_Body):
    kind: Literal[
        "close", "reopen", "entrance", "path", "gate", "parking", "rideshare", "note"
    ]
    segment_ids: list[str] | None = None
    point: tuple[float, float] | None = Field(None, description="[lon, lat]")
    line: Line | None = Field(
        None, description="path: the line drawn on the map, [lon, lat] points"
    )
    candidate_id: str | None = Field(
        None,
        description="path: a detected path the user picked (GET /map/detected_paths)",
    )
    label: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> Annotation:
        check_line(self.line)
        if self.kind == "path":
            if (self.line is None) == (self.candidate_id is None):
                raise ValueError("a path needs exactly one of line or candidate_id")
        elif self.line is not None or self.candidate_id is not None:
            raise ValueError(f"{self.kind} takes no line or candidate_id")
        if self.kind in ("close", "reopen") and not self.segment_ids:
            raise ValueError(f"{self.kind} needs segment_ids")
        if (
            self.kind in ("entrance", "gate", "parking", "rideshare")
            and self.point is None
        ):
            raise ValueError(f"{self.kind} needs a point")
        if self.kind == "note" and not (
            self.text and (self.point is not None or self.segment_ids)
        ):
            raise ValueError("a note needs text, and a point or segment_ids")
        return self


class CompareBody(_Body):
    before: str = Field(description="bundle_id of the first run")
    after: str = Field(description="bundle_id of the second run")


class PointBody(_Body):
    point: tuple[float, float] = Field(description="[lon, lat]")
    label: str | None = None


class LineBody(_Body):
    """A line the user drew, or a detected path they picked: exactly one."""

    line: Line | None = Field(None, description="[lon, lat] points")
    candidate_id: str | None = None
    label: str | None = None

    @model_validator(mode="after")
    def _one(self) -> LineBody:
        check_line(self.line)
        if (self.line is None) == (self.candidate_id is None):
            raise ValueError("give line or candidate_id")
        return self


class Endpoint(_Body):
    """One end of a route: exactly one of these."""

    segment_id: str | None = None
    place_id: str | None = None
    point_id: str | None = None
    point: tuple[float, float] | None = Field(None, description="[lon, lat]")
    label: str | None = None

    @model_validator(mode="after")
    def _one(self) -> Endpoint:
        given = [self.segment_id, self.place_id, self.point_id, self.point]
        if sum(x is not None for x in given) != 1:
            raise ValueError("give one of segment_id, place_id, point_id or point")
        return self


class RouteBody(_Body):
    origin: Endpoint
    destination: Endpoint


class ExplainBody(_Body):
    bundle_id: str
    segment_id: str
    hour: dt.datetime = Field(description="Local clock hour, e.g. 2026-12-05T18:00")


class Run(_Body):
    segment_ids: list[str] | None = Field(None, max_length=MAX_RUN_SEGMENTS)
    bbox: tuple[float, float, float, float] | None = None
    date: dt.date
    from_hour: int = Field(ge=0, le=23)
    to_hour: int = Field(
        ge=1, le=24, description="The hour after the last: 24 for a full day"
    )

    @model_validator(mode="after")
    def _where(self) -> Run:
        if (self.segment_ids is None) == (self.bbox is None):
            raise ValueError("give segment_ids or bbox")
        return self


class Walkers(_Body):
    """Segments to report: by ID, or every segment in a box; neither, the segments with the
    most walkers (configs/agents.yaml, walkers.report_segments)."""

    segment_ids: list[str] | None = Field(None, max_length=MAX_RUN_SEGMENTS)
    bbox: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def _one(self) -> Walkers:
        if self.segment_ids is not None and self.bbox is not None:
            raise ValueError("give segment_ids or bbox, not both")
        return self


LonLat = tuple[float, float]


class VenueRef(_Body):
    """The venue: a map point, or a listed or detected venue (GET /map/venues)."""

    point: LonLat | None = Field(None, description="[lon, lat]")
    place_id: str | None = None
    label: str | None = None

    @model_validator(mode="after")
    def _one(self) -> VenueRef:
        if (self.point is None) == (self.place_id is None):
            raise ValueError("give the venue's point or its place_id")
        return self


class GateIn(_Body):
    point: LonLat = Field(description="[lon, lat]")
    role: Literal["entry", "exit", "both"] = "both"
    label: str | None = None


class EventForm(_Body):
    """The Explore page's event form (docs/api/explore_api.md). Typed values are the user's
    own; points are map picks; what's left out gets a labelled default."""

    name: str | None = Field(None, max_length=200)
    kind: Kind | None = Field(
        None, description="Sets the default end when end is left out"
    )
    date: dt.date
    gates_open: dt.time | None = None
    start: dt.time
    end: dt.time | None = None
    crowd: int = Field(ge=1, le=500_000)
    venue: VenueRef | None = None
    gates: list[GateIn] = Field(min_length=1, max_length=50)
    arrival_modes: dict[Mode, float] | None = None

    @model_validator(mode="after")
    def _shares(self) -> EventForm:
        for t in (self.gates_open, self.start, self.end):
            if t is not None and t.tzinfo is not None:
                raise ValueError("times are the site's local clock, with no UTC offset")
        if self.arrival_modes is not None:
            shares = self.arrival_modes.values()
            if any(not 0 <= x <= 1 for x in shares):
                raise ValueError("each arrival share is between 0 and 1")
            if abs(sum(shares) - 1) > 0.006:
                raise ValueError(
                    f"the arrival shares add up to {sum(shares):.0%}; they must add up "
                    "to 100%"
                )
        return self


class KnowledgeForm(_Body):
    """The no-LLM form: segments picked on the map, more or fewer, and when. The strength
    picked in the form is echoed back; the change stays pending until the user confirms
    it with that strength (POST .../changes/{change_id}/confirm)."""

    statement: str | None = Field(None, max_length=2000)
    segment_ids: list[str] = Field(min_length=1, max_length=2000)
    direction: Literal["fewer", "more"]
    from_hour: int | None = Field(None, ge=0, le=23)
    to_hour: int | None = Field(
        None, ge=1, le=24, description="The hour after the last"
    )
    day_type: Literal["weekday", "weekend"] | None = None
    light: Literal["dark", "daylight"] | None = None
    weather: Literal["rain", "dry", "hot", "cold"] | None = None
    event_phase: Literal["pre", "during", "post"] | None = None
    strength: Literal["slight", "moderate", "strong"] | None = None
    label: str | None = Field(None, max_length=200)

    @model_validator(mode="after")
    def _hours(self) -> KnowledgeForm:
        if (self.from_hour is None) != (self.to_hour is None):
            raise ValueError("give both from_hour and to_hour, or neither")
        if self.from_hour is not None and self.from_hour == self.to_hour:
            raise ValueError("from_hour and to_hour must differ")
        return self

    def conditions(self) -> Conditions | None:
        c: dict[str, Any] = {
            k: getattr(self, k)
            for k in ("day_type", "light", "weather", "event_phase")
            if getattr(self, k) is not None
        }
        whole_day = (self.from_hour, self.to_hour) == (0, 24)
        if self.from_hour is not None and not whole_day:
            c["hours"] = (self.from_hour, self.to_hour)
        return Conditions(**c) if c else None


class KnowledgeBody(_Body):
    text: str | None = Field(None, min_length=1)
    form: KnowledgeForm | None = None

    @model_validator(mode="after")
    def _one(self) -> KnowledgeBody:
        if (self.text is None) == (self.form is None):
            raise ValueError("give text or form")
        return self


DETECTED_PATHS_NOTE = (
    "Detected paths are a segmentation model's candidates from aerial imagery (each "
    "feature names its imagery and date): lines that look walkable but aren't in "
    "OpenStreetMap. They are not checked on the ground. "
    "None is part of a scenario until a planner picks it and confirms it."
)

KNOWLEDGE_DOWN = (
    "The statement parser isn't available. Use the form instead: pick the segments, more "
    "or fewer, an hour range and a strength."
)
DETECTED_VENUES_NOTE = (
    "Detected venues come from OpenStreetMap outlines and their mapped entrances. They are "
    "suggestions: nothing is used until you confirm the venue and its gates in the event "
    "form, and no capacity is known, so give the crowd size."
)

# Pins drawn on the map, as event places.
PIN_FIELDS = {"gate": "gates", "parking": "parking", "rideshare": "rideshare"}
PIN_KINDS = {"gate": "gate", "parking": "car_park", "rideshare": "point"}


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def parse_bbox(bbox: str) -> tuple[float, float, float, float]:
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
    except ValueError:
        raise HTTPException(422, "bbox is minLon,minLat,maxLon,maxLat") from None
    if x0 >= x1 or y0 >= y1:
        raise HTTPException(422, "bbox's min must be below its max")
    return x0, y0, x1, y1


def scenario_view(a: AgentSession) -> dict[str, Any]:
    s = a.session.scenarios[a.scenario_id]
    view = tools.get_scenario(a.session, tools.GetScenario(scenario_id=a.scenario_id))
    view["missing"] = (
        missing(s.event) if s.event else list(agents_config()["event_spec"]["required"])
    )
    view["annotations"] = list(a.annotations.values())
    view["pending_adjustments"] = pending_adjustments(s)
    return view


def pending_adjustments(s: Any) -> list[dict[str, Any]]:
    """Each pending adjustment's places, so the UI can ask the user to confirm them."""
    out = []
    for c in s.pending():
        if c.kind != "adjustment":
            continue
        spec = AdjustmentSpec.model_validate(c.payload)
        out.append(
            {
                "change_id": c.change_id,
                "statement": spec.statement,
                "direction": spec.direction.value,
                "places": [
                    {
                        "index": i,
                        "mention": p.value.query.mention,
                        "segment_ids": list(p.value.confirmed.segment_ids)
                        if p.value.confirmed
                        else None,
                    }
                    for i, p in enumerate(spec.places)
                ],
            }
        )
    return out


def confirm_adjustment_place(
    a: AgentSession, body: PlaceConfirm, place: ConfirmedPlace
) -> None:
    """Record the user's segments for a place of a pending adjustment. An adjustment
    multiplies predictions on segments, so its places are confirmed as segments."""
    s = a.session.scenarios[a.scenario_id]
    try:
        c = s.change(body.change_id)
    except KeyError as e:
        raise HTTPException(404, f"no change {body.change_id}") from e
    if c.kind != "adjustment" or c.status != "pending":
        raise HTTPException(409, "only a pending adjustment's places can be confirmed")
    if body.field != "places":
        raise HTTPException(
            422, "an adjustment's places are confirmed as field 'places'"
        )
    if not place.segment_ids:
        raise HTTPException(
            422, "an adjustment applies to segments: confirm its place with segment_ids"
        )
    spec = AdjustmentSpec.model_validate(c.payload)
    if body.index >= len(spec.places):
        raise HTTPException(422, f"the adjustment has {len(spec.places)} place(s)")
    new = spec.confirm(body.index, place)
    a.session.scenarios[a.scenario_id] = s.update_pending(
        c.change_id, new.model_dump(mode="json")
    )


def pending_event(a: AgentSession) -> str | None:
    """The latest pending event change, if any."""
    s = a.session.scenarios[a.scenario_id]
    ids = [c.change_id for c in s.pending() if c.kind == "event_fields"]
    return ids[-1] if ids else None


def unconfirmed_places(spec: EventSpec) -> list[tuple[str, int, PlaceQuery]]:
    out = []
    for name in PLACE_FIELDS:
        v = getattr(spec, name)
        if v is not None and v.value.confirmed is None:
            out.append((name, 0, v.value.query))
    for name in PLACE_LIST_FIELDS:
        for i, v in enumerate(getattr(spec, name)):
            if v.value.confirmed is None:
                out.append((name, i, v.value.query))
    return out


def map_place(v: Sourced[Place], point: tuple[float, float]) -> bool:
    c = v.value.confirmed
    return v.source == Source.MAP and c is not None and c.point == point


def router(get_deps: Callable[[], AgentDeps]) -> APIRouter:
    r = APIRouter()

    def sessions() -> SessionStore:
        return get_deps().sessions

    # ---------------------------------------------------------------- map

    @r.get("/map/segments")
    def map_segments(
        bbox: str = Query(..., description="minLon,minLat,maxLon,maxLat"),
    ) -> dict[str, Any]:
        try:
            feats = get_deps().map.segments(parse_bbox(bbox))
        except TooMany as e:
            raise HTTPException(413, str(e)) from e
        return {"type": "FeatureCollection", "features": feats}

    @r.get("/map/places")
    def map_places(
        q: str = Query("", description="Part of a name"),
        kind: str | None = Query(None),
        limit: int = Query(20, ge=1, le=100),
    ) -> dict[str, Any]:
        return {
            "type": "FeatureCollection",
            "features": get_deps().map.places(q, kind, limit),
        }

    @r.get("/map/venues")
    def map_venues() -> dict[str, Any]:
        """The site's listed venues (configs/events.yaml, within the site's box); on a site
        with none, the venues detected from OpenStreetMap, as proposals to confirm. Both
        as a list (`venues`) and as GeoJSON features."""
        m = get_deps().map
        features = getattr(m, "venue_features", list)()
        return {
            "venues": m.venues(),
            "type": "FeatureCollection",
            "features": features,
            "caveats": [DETECTED_VENUES_NOTE]
            if any(f["properties"].get("detected") for f in features)
            else [],
        }

    @r.get("/site")
    def site() -> dict[str, Any]:
        return site_info(get_deps())

    @r.get("/map/detected_paths")
    def map_detected_paths() -> dict[str, Any]:
        """Paths detected in aerial imagery that OSM doesn't have: model candidates for a
        planner to check, never part of a scenario until one is picked and confirmed."""
        return {
            "type": "FeatureCollection",
            "features": get_deps().map.detected_paths(),
            "caveats": [DETECTED_PATHS_NOTE],
        }

    # ---------------------------------------------------------------- sessions

    @r.post("/agent/sessions")
    def new_session(body: NewSession) -> dict[str, str]:
        deps = get_deps()
        if body.site not in (None, deps.site):
            raise HTTPException(422, f"this API serves {deps.site}, not {body.site}")
        session = tools.Session(runtime=deps.runtime)
        scn = session.new_scenario(deps.site)
        sid = sessions().add(AgentSession(session, scn.scenario_id))
        return {"session_id": sid, "scenario_id": scn.scenario_id}

    @r.post("/agent/sessions/{sid}/messages")
    def message(sid: str, body: Message) -> dict[str, Any]:
        deps = get_deps()
        a = sessions().get(sid)
        if deps.generate is None:
            raise HTTPException(
                503,
                "The language model isn't available here. Fill in the event with the "
                "form and the map instead.",
            )
        a.session.start_turn(body.text)
        try:
            ex = intake.extract(body.text, deps.generate, deps.max_chars)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        if ex is not None and not any(getattr(ex, k) for k in type(ex).model_fields):
            ex = None  # read, but nothing in it: nothing to propose
        out: dict[str, Any] = {
            "reply": None,
            "pending_changes": [],
            "places_to_confirm": [],
            "questions": [],
            "bundles": [],
            "caveats": [PLANNING_CAVEAT],
        }
        result = (
            tools.call(
                a.session,
                "set_event_fields",
                {
                    "scenario_id": a.scenario_id,
                    "fields": ex.model_dump(mode="json", exclude_none=True),
                },
            )
            if ex is not None
            else None
        )
        if result is None or not result.ok:
            out["reply"] = {
                "text": "I couldn't turn that into event details. Rephrase it, or fill "
                "them in with the form.",
                "from": "template",
                "grounded": True,
            }
            return out
        s = a.session.scenarios[a.scenario_id]
        change = s.change(result.data["change_id"])
        spec = EventSpec.model_validate(change.payload)
        qs = intake.questions(spec)
        for name, i, query in unconfirmed_places(spec):
            found = tools.call(
                a.session,
                "find_places",
                {"scenario_id": a.scenario_id, "query": query.model_dump()},
            )
            cands = found.data.get("candidates", []) if found.ok else []
            out["places_to_confirm"].append(
                {
                    "field": name,
                    "index": i,
                    "mention": query.mention,
                    "candidates": cands,
                    "preselect": cands[0]["place_id"]
                    if cands and cands[0].get("clear")
                    else None,
                }
            )
        out["pending_changes"] = [
            {"change_id": c.change_id, "kind": c.kind, "summary": c.summary}
            for c in s.pending()
        ]
        out["questions"] = qs
        out["reply"] = {
            "text": f"I've noted {tools.event_fields_text(ex)}. Please check them and "
            "confirm. " + (qs[0] if qs else ""),
            "from": "template",
            "grounded": True,
        }
        return out

    @r.get("/agent/sessions/{sid}/scenario")
    def scenario(sid: str) -> dict[str, Any]:
        return scenario_view(sessions().get(sid))

    @r.post("/agent/sessions/{sid}/changes/{change_id}/confirm")
    def confirm(
        sid: str, change_id: str, body: Confirm | None = None
    ) -> dict[str, Any]:
        a = sessions().get(sid)
        try:
            a.session.confirm(a.scenario_id, change_id, body.strength if body else None)
        except KeyError as e:
            raise HTTPException(404, f"no change {change_id}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return scenario_view(a)

    @r.post("/agent/sessions/{sid}/changes/{change_id}/reject")
    def reject(sid: str, change_id: str) -> dict[str, Any]:
        a = sessions().get(sid)
        try:
            a.session.reject(a.scenario_id, change_id)
        except KeyError as e:
            raise HTTPException(404, f"no change {change_id}") from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return scenario_view(a)

    @r.post("/agent/sessions/{sid}/places/confirm")
    def confirm_place(sid: str, body: PlaceConfirm) -> dict[str, Any]:
        deps = get_deps()
        a = sessions().get(sid)
        sess = a.session
        if body.place_id is not None:
            p = deps.map.place(body.place_id)
            if p is None:
                raise HTTPException(404, f"no place {body.place_id}")
            place = ConfirmedPlace(
                label=body.label or p["name"],
                osm=p.get("osm"),
                point=tuple(p["point"]) if p.get("point") else None,
            )
            sess.confirm_place(body.place_id, place.label, place.point)
        elif body.point is not None:
            place = ConfirmedPlace(label=body.label or "map point", point=body.point)
        else:
            try:
                sess.confirm_segments(body.segment_ids or [])
            except tools.ToolError as e:
                raise HTTPException(404, str(e)) from e
            ids = tuple(body.segment_ids or [])
            place = ConfirmedPlace(
                label=body.label
                or ", ".join(sorted({deps.runtime.segment_label(x) for x in ids})),
                segment_ids=ids,
            )
        if body.change_id is not None:
            confirm_adjustment_place(a, body, place)
            return scenario_view(a)
        s = sess.scenarios[a.scenario_id]
        cid = pending_event(a)
        try:
            if cid is not None:
                spec = EventSpec.model_validate(s.change(cid).payload)
                new = spec.confirm(body.field, place, body.index)
                s = s.update_pending_event(cid, new.model_dump(mode="json"))
            elif s.event is not None:
                s = s.model_copy(
                    update={"event": s.event.confirm(body.field, place, body.index)}
                )
            else:
                raise HTTPException(409, "there's no event yet to place this in")
        except (ValueError, IndexError) as e:
            raise HTTPException(422, str(e)) from e
        sess.scenarios[a.scenario_id] = s
        return scenario_view(a)

    # ---------------------------------------------------------------- annotations

    @r.post("/agent/sessions/{sid}/annotations")
    def annotate(sid: str, body: Annotation) -> dict[str, Any]:
        a = sessions().get(sid)
        sess = a.session
        s = sess.scenarios[a.scenario_id]
        aid = sess.new_id("ann")
        record: dict[str, Any] = {"annotation_id": aid, **body.model_dump()}
        if body.kind in ("close", "reopen"):
            ids = list(body.segment_ids or [])
            try:
                sess.confirm_segments(ids)
            except tools.ToolError as e:
                raise HTTPException(404, str(e)) from e
            closed = s.closed()
            wrong = (
                [x for x in ids if x in closed]
                if body.kind == "close"
                else [x for x in ids if x not in closed]
            )
            if wrong:
                state = "already closed" if body.kind == "close" else "not closed"
                raise HTTPException(409, f"{state}: {wrong}")
            s = s.apply_edit(body.kind, tuple(ids))
        elif body.kind == "entrance":
            ref = sess.new_id("entrance")
            point = tuple(body.point or ())
            try:
                prev = sess.runtime.entrance_preview(s.edits, point, ref)
            except (ValueError, LookupError) as e:
                raise HTTPException(422, str(e)) from e
            s = s.add_entrance(point, ref, body.label)
            sess.register(ref)
            record.update(
                ref=ref,
                joins=prev["joins"],
                summary=f"Entrance joined to {prev['joins_label']} by a new path of "
                f"about {distance_text(prev['link_m'])}"
                + (", splitting that path in two" if prev["split"] else ""),
            )
        elif body.kind == "path":
            line, label = path_line(a, body.line, body.candidate_id, body.label)
            ref = sess.new_id("path")
            try:
                prev = sess.runtime.path_preview(s.edits, line, ref)
            except (ValueError, LookupError) as e:
                raise HTTPException(422, str(e)) from e
            s = s.add_path(tuple(line), ref, label, body.candidate_id)
            sess.register(ref)
            record.update(
                ref=ref,
                line=[list(p) for p in line],
                summary=tools.path_summary(
                    "the line drawn on the map"
                    if body.candidate_id is None
                    else f"{label} (found in aerial imagery, not checked on the ground)",
                    prev,
                ).replace("Add a path", "Path", 1),
            )
        elif body.kind in PIN_FIELDS:
            if s.event is None:
                raise HTTPException(
                    409, "describe the event and confirm its details before adding pins"
                )
            name = PIN_FIELDS[body.kind]
            label = body.label or body.kind
            item = Sourced[Place](
                value=Place(
                    query=PlaceQuery(mention=label, kind=PIN_KINDS[body.kind]),
                    confirmed=ConfirmedPlace(label=label, point=body.point),
                ),
                source=Source.MAP,
                evidence="placed on the map",
            )
            data = s.event.model_dump(mode="python")
            data[name] = [*getattr(s.event, name), item]
            s = s.model_copy(update={"event": EventSpec.model_validate(data)})
        else:
            # Notes are stored for the agent; turning one into an adjustment needs the
            # agent loop (build plan step 6).
            record["status"] = "stored"
        sess.scenarios[a.scenario_id] = s
        a.annotations[aid] = record
        return {"annotation_id": aid, **scenario_view(a)}

    @r.delete("/agent/sessions/{sid}/annotations/{aid}")
    def unannotate(sid: str, aid: str) -> dict[str, Any]:
        a = sessions().get(sid)
        sess = a.session
        if aid not in a.annotations:
            raise HTTPException(404, f"no annotation {aid}")
        rec = a.annotations[aid]
        s = sess.scenarios[a.scenario_id]
        if rec["kind"] in ("close", "reopen"):
            undo = "reopen" if rec["kind"] == "close" else "close"
            s = s.apply_edit(undo, tuple(rec["segment_ids"]))
        elif rec["kind"] == "entrance":
            s = s.remove_entrance(rec["ref"])
        elif rec["kind"] == "path":
            s = s.remove_path(rec["ref"])
        elif rec["kind"] in PIN_FIELDS and s.event is not None:
            name = PIN_FIELDS[rec["kind"]]
            point = tuple(rec["point"])
            data = s.event.model_dump(mode="python")
            data[name] = [v for v in getattr(s.event, name) if not map_place(v, point)]
            s = s.model_copy(update={"event": EventSpec.model_validate(data)})
        sess.scenarios[a.scenario_id] = s
        del a.annotations[aid]
        return scenario_view(a)

    # ---------------------------------------------------------------- results

    def bundle(a: AgentSession, bid: str):
        if bid not in a.session.bundles:
            raise HTTPException(404, f"no result {bid}")
        return a.session.bundles[bid]

    @r.get("/agent/sessions/{sid}/bundles/{bid}")
    def get_bundle(sid: str, bid: str) -> dict[str, Any]:
        return bundle(sessions().get(sid), bid).model_dump(mode="json")

    @r.get("/agent/sessions/{sid}/bundles/{bid}/geojson")
    def bundle_geojson(sid: str, bid: str) -> dict[str, Any]:
        a = sessions().get(sid)
        b = bundle(a, bid)
        if b.kind == "route":
            return route_geojson(a, b)
        segs = [
            p
            for p in b.places
            if p.kind in ("segment", "closed_segment", "new_segment")
        ]
        geoms = geometries(a, [p.ref for p in segs])
        figs: dict[str, dict[str, Any]] = {}
        for f in b.figures:
            if f.segment_id is None:
                continue
            if "@" in f.key:  # per hour (run_walkers): properties.hourly.<kind>
                kind = f.key.split("@", 1)[0]
                hourly = figs.setdefault(f.segment_id, {}).setdefault("hourly", {})
                hourly.setdefault(kind, []).append(
                    {"hour": f.hour, "value": f.value, "text": f.text}
                )
                continue
            key = f.key.split(":", 1)[0]
            figs.setdefault(f.segment_id, {})[key] = {
                "value": f.value,
                "text": f.text,
            }
        return {
            "type": "FeatureCollection",
            "bundle_id": b.bundle_id,
            "caveats": b.caveats,
            "features": [
                {
                    "type": "Feature",
                    "geometry": geoms.get(p.ref),
                    "properties": {
                        "segment_id": p.ref,
                        "label": p.label,
                        "kind": p.kind,
                        **figs.get(p.ref, {}),
                    },
                }
                for p in segs
            ],
        }

    def geometries(a: AgentSession, ids: list[str]) -> dict[str, Any]:
        """Stored segments from the map, new ones (entrances) from the runtime."""
        geoms = get_deps().map.geometries([x for x in ids if not is_new_id(x)])
        if any(is_new_id(x) for x in ids):
            s = a.session.scenarios[a.scenario_id]
            geoms.update(a.session.runtime.new_geometries(s.edits))
        return geoms

    def route_geojson(a: AgentSession, b: Any) -> dict[str, Any]:
        d = b.detail or {}
        here, base = d.get("segment_ids", []), d.get("segment_ids_unedited", [])
        geoms = geometries(a, list(dict.fromkeys(here + base)))
        on = {x: "scenario" for x in here}
        for x in base:
            on[x] = "both" if x in on else "unedited"
        return {
            "type": "FeatureCollection",
            "bundle_id": b.bundle_id,
            "caveats": b.caveats,
            "features": [
                {
                    "type": "Feature",
                    "geometry": geoms.get(x),
                    "properties": {
                        "segment_id": x,
                        "label": a.session.runtime.segment_label(x),
                        "route": route,
                    },
                }
                for x, route in on.items()
            ],
        }

    # ---------------------------------------------------------------- graph tools

    @r.post("/agent/sessions/{sid}/points")
    def add_point(sid: str, body: PointBody) -> dict[str, Any]:
        """A point the user placed on the map, for routes and entrances."""
        a = sessions().get(sid)
        pid = a.session.confirm_point(body.point, body.label)
        return {"point_id": pid, **a.session.places[pid]}

    def path_line(
        a: AgentSession, line: Line | None, candidate_id: str | None, label: str | None
    ) -> tuple[list[tuple[float, float]], str]:
        """The line for a path: the one drawn, or a detected candidate's (404 if unknown)."""
        if candidate_id is None:
            return [tuple(p) for p in line or []], label or "drawn path"
        got = a.session.runtime.detected_line(candidate_id)
        if got is None:
            raise HTTPException(404, f"no detected path {candidate_id} at this site")
        return [tuple(p) for p in got], label or f"detected path {candidate_id}"

    @r.post("/agent/sessions/{sid}/lines")
    def add_line(sid: str, body: LineBody) -> dict[str, Any]:
        """A line the user drew, or a detected path they picked, for the agent's add_path.
        Nothing is added to the scenario until the agent proposes it and the user confirms."""
        a = sessions().get(sid)
        line, label = path_line(a, body.line, body.candidate_id, body.label)
        lid = a.session.confirm_line(line, label, body.candidate_id)
        p = a.session.places[lid]
        return {
            "line_id": lid,
            "label": p["label"],
            "kind": p["kind"],
            "line": [list(x) for x in p["line"]],
            "candidate_id": p["candidate_id"],
        }

    def endpoint_id(a: AgentSession, e: Endpoint) -> str:
        """An id the route tool knows, from what the user picked in the UI."""
        sess = a.session
        if e.point is not None:
            return sess.confirm_point(e.point, e.label)
        if e.point_id is not None:
            if e.point_id not in sess.places:
                raise HTTPException(404, f"no point {e.point_id}")
            return e.point_id
        if e.place_id is not None:
            p = get_deps().map.place(e.place_id)
            if p is None:
                raise HTTPException(404, f"no place {e.place_id}")
            sess.confirm_place(e.place_id, e.label or p["name"], p.get("point"))
            return e.place_id
        seg = e.segment_id or ""
        if is_new_id(seg):
            if seg not in sess.known_ids:
                raise HTTPException(404, f"no segment {seg} in this session")
            return seg
        try:
            sess.confirm_segments([seg])
        except tools.ToolError as err:
            raise HTTPException(404, str(err)) from err
        return seg

    @r.post("/agent/sessions/{sid}/route")
    def route(sid: str, body: RouteBody) -> dict[str, Any]:
        """The walking route between two places under the scenario's edits (no LLM)."""
        a = sessions().get(sid)
        o, d = endpoint_id(a, body.origin), endpoint_id(a, body.destination)
        try:
            return tools.query_graph(
                a.session,
                tools.QueryGraph(scenario_id=a.scenario_id, origin=o, destination=d),
            )
        except tools.ToolError as e:
            raise HTTPException(422, str(e)) from e

    @r.post("/agent/sessions/{sid}/explain")
    def explain(sid: str, body: ExplainBody) -> dict[str, Any]:
        """Why the model predicted a run's number for one segment and hour (no LLM)."""
        a = sessions().get(sid)
        if body.bundle_id not in a.session.bundles:
            raise HTTPException(404, f"no result {body.bundle_id}")
        try:
            return tools.explain(
                a.session,
                tools.Explain(
                    bundle_id=body.bundle_id, segment_id=body.segment_id, hour=body.hour
                ),
            )
        except tools.ToolError as e:
            raise HTTPException(422, str(e)) from e

    def new_segments(a: AgentSession, kind: str) -> dict[str, Any]:
        """The new segments that the scenario's entrances or paths made, as GeoJSON."""
        s = a.session.scenarios[a.scenario_id]
        edits = s.entrances() if kind == "entrance" else s.paths()
        if not edits:
            return {"type": "FeatureCollection", "features": []}
        geoms = a.session.runtime.new_geometries(s.edits)
        by_ref = {e.ref: e for e in edits}
        features = []
        for x, g in geoms.items():
            ref = owner(x)
            if ref not in by_ref:
                continue
            props: dict[str, Any] = {
                "segment_id": x,
                "label": a.session.runtime.segment_label(x),
            }
            if kind == "entrance":
                props.update(
                    kind="link" if x == ref else "piece",
                    entrance=ref,
                    entrance_label=by_ref[ref].label,
                )
            else:
                props.update(
                    kind="path" if x == ref else "piece",
                    path=ref,
                    path_label=by_ref[ref].label,
                    candidate_id=by_ref[ref].candidate_id,
                )
            features.append({"type": "Feature", "geometry": g, "properties": props})
        return {"type": "FeatureCollection", "features": features}

    @r.get("/agent/sessions/{sid}/entrances")
    def entrances(sid: str) -> dict[str, Any]:
        """The scenario's entrance links and the pieces of the segments they split."""
        return new_segments(sessions().get(sid), "entrance")

    @r.get("/agent/sessions/{sid}/paths")
    def paths(sid: str) -> dict[str, Any]:
        """The scenario's added paths and the pieces of the segments their ends split."""
        return new_segments(sessions().get(sid), "path")

    @r.post("/agent/sessions/{sid}/run")
    def run(sid: str, body: Run) -> dict[str, Any]:
        """A prediction run. A box covers at most MAX_RUN_SEGMENTS segments, or more on a
        small site (configs/agents.yaml explore.small_site_run_segments)."""
        deps = get_deps()
        a = sessions().get(sid)
        if body.bbox is not None:
            try:
                ids = deps.map.segment_ids_in(body.bbox, run_cap(deps))
            except TooMany as e:
                raise HTTPException(413, str(e)) from e
        else:
            ids = list(body.segment_ids or [])
        if not ids:
            raise HTTPException(422, "no segments to run")
        try:
            a.session.confirm_segments(ids)
            return tools.predict_run(
                a.session, a.scenario_id, ids, body.date, body.from_hour, body.to_hour
            )
        except tools.ToolError as e:
            raise HTTPException(422, str(e)) from e
        except ValueError as e:  # hours the weather doesn't cover (BadHours)
            raise HTTPException(422, str(e)) from e

    @r.post("/agent/sessions/{sid}/walkers")
    def walkers(sid: str, body: Walkers | None = None) -> dict[str, Any]:
        """The forecast mode's walkers for the confirmed event, straight from the UI."""
        deps = get_deps()
        a = sessions().get(sid)
        if not forecast_walkers.walkers_enabled():
            raise HTTPException(
                409,
                "The walker forecast is turned off: it hasn't passed its check against "
                "past games in the configuration it runs (docs/simulation/forecast.md, "
                "Validation).",
            )
        ids: list[str] | None = None
        if body is not None and body.bbox is not None:
            try:
                ids = deps.map.segment_ids_in(body.bbox, MAX_RUN_SEGMENTS)
            except TooMany as e:
                raise HTTPException(413, str(e)) from e
        elif body is not None and body.segment_ids is not None:
            ids = list(body.segment_ids)
        try:
            if ids:
                a.session.confirm_segments(ids)
            with simulation_slot():
                return tools.run_walkers(
                    a.session,
                    tools.RunWalkers(
                        scenario_id=a.scenario_id, segment_ids=ids or None
                    ),
                )
        except tools.ToolError as e:
            raise HTTPException(422, str(e)) from e

    @r.post("/agent/sessions/{sid}/compare")
    def compare(sid: str, body: CompareBody) -> dict[str, Any]:
        """Two runs' differences as a comparison bundle, straight from the UI (no LLM)."""
        a = sessions().get(sid)
        missing = [b for b in (body.before, body.after) if b not in a.session.bundles]
        if missing:
            raise HTTPException(404, f"unknown bundle(s): {missing}")
        try:
            return tools.compare(
                a.session, tools.Compare(before=body.before, after=body.after)
            )
        except tools.ToolError as e:
            raise HTTPException(422, str(e)) from e

    # ---------------------------------------------------------------- explore

    @r.post("/agent/sessions/{sid}/event")
    def event_form(sid: str, body: EventForm) -> dict[str, Any]:
        """The session's event from the Explore form (no LLM). Typed values are the user's
        (user_text), points are map picks, and gaps get labelled defaults."""
        deps = get_deps()
        a = sessions().get(sid)
        venue = None
        if body.venue is not None and body.venue.place_id is not None:
            p = deps.map.place(body.venue.place_id)
            if p is None:
                raise HTTPException(404, f"no place {body.venue.place_id}")
            label = body.venue.label or p["name"]
            point = tuple(p["point"]) if p.get("point") else None
            venue = map_place_dict(label, "venue", point, p.get("osm"))
            a.session.confirm_place(body.venue.place_id, label, point)
        elif body.venue is not None:
            venue = map_place_dict(
                body.venue.label or "venue", "venue", body.venue.point
            )
        try:
            spec = form_spec(body, deps.site, venue)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        sess = a.session
        sess.start_turn(spec.text)
        s = sess.scenarios[a.scenario_id]
        sess.scenarios[a.scenario_id] = s.model_copy(update={"event": spec})
        view = scenario_view(a)
        view["questions"] = intake.questions(spec)
        return view

    @r.post("/agent/sessions/{sid}/knowledge")
    def add_knowledge(sid: str, body: KnowledgeBody) -> dict[str, Any]:
        """One local-knowledge statement as a pending adjustment (rule 11: the parser picks
        the places, direction and conditions; the user picks the strength). With `form`,
        no LLM: the segments, direction and hours come from the page's form."""
        deps = get_deps()
        a = sessions().get(sid)
        sess = a.session
        s = sess.scenarios[a.scenario_id]
        if body.form is not None:
            f = body.form
            try:
                sess.confirm_segments(f.segment_ids)
            except tools.ToolError as e:
                raise HTTPException(404, str(e)) from e
            label = f.label or ", ".join(
                sorted({deps.runtime.segment_label(x) for x in f.segment_ids})
            )
            try:
                spec = knowledge.form_spec(
                    deps.site,
                    f.segment_ids,
                    label,
                    f.direction,
                    f.conditions(),
                    statement=f.statement,
                )
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            sess.start_turn(spec.text)
            out = tools.propose_adjustment_spec(sess, s, spec)
            return {
                "change_id": out["change_id"],
                "status": "pending",
                "strength": f.strength,
                "statement": spec.statement,
                "direction": f.direction,
                "conditions": knowledge.conditions_dict(spec),
                "places": [
                    {
                        "index": 0,
                        "mention": label,
                        "segment_ids": list(f.segment_ids),
                        "candidates": [],
                    }
                ],
                "questions": [],
            }
        text = body.text or ""
        if deps.generate_knowledge is None:
            raise HTTPException(503, KNOWLEDGE_DOWN)
        try:
            ex = knowledge.extract(text, deps.generate_knowledge, deps.max_chars)
        except intake.ModelUnavailable as e:
            raise HTTPException(503, KNOWLEDGE_DOWN) from e
        except ValueError as e:  # NotAStatement, or too long
            raise HTTPException(422, str(e)) from e
        sess.start_turn(text)
        try:
            args = tools.ProposeAdjustment.model_validate(
                {
                    "scenario_id": a.scenario_id,
                    "adjustment": ex.model_dump(mode="json"),
                },
                context={"text": sess.text},
            )
            out = tools.propose_adjustment(sess, args)
        except (tools.ToolError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        places = []
        questions = []
        for i, q in enumerate(ex.places):
            found = tools.find_places(
                sess, tools.FindPlaces(scenario_id=a.scenario_id, query=q.value)
            )
            cands = []
            for c in found["candidates"]:
                segs = getattr(deps.map, "place_segments", lambda _: None)(
                    c["place_id"]
                )
                cands.append(
                    {
                        "place_id": c["place_id"],
                        "label": c["name"],
                        "kind": c.get("kind"),
                        "segment_ids": segs,
                    }
                )
            if not any(c["segment_ids"] for c in cands):
                questions.append(
                    f'Which segments is "{q.value.mention}"? Pick them on the map.'
                )
            places.append(
                {
                    "index": i,
                    "mention": q.value.mention,
                    "segment_ids": None,
                    "candidates": cands,
                }
            )
        return {
            "change_id": out["change_id"],
            "status": "pending",
            "statement": ex.statement,
            "direction": ex.direction.value,
            "conditions": knowledge.conditions_dict(ex),
            "places": places,
            "questions": questions,
        }

    @r.delete("/agent/sessions/{sid}/adjustments/{index}")
    def remove_adjustment(sid: str, index: int) -> dict[str, Any]:
        """Take a confirmed adjustment out of the scenario (its position in the scenario's
        `adjustments`). Later runs no longer apply it; past bundles keep what they said."""
        a = sessions().get(sid)
        s = a.session.scenarios[a.scenario_id]
        if not 0 <= index < len(s.adjustments):
            raise HTTPException(404, f"no adjustment {index}")
        kept = [x for i, x in enumerate(s.adjustments) if i != index]
        a.session.scenarios[a.scenario_id] = s.model_copy(update={"adjustments": kept})
        return scenario_view(a)

    @r.get("/agent/sessions/{sid}/bundles/{bid}/animation")
    def animation(sid: str, bid: str) -> dict[str, Any]:
        """What the map animates: a run's hourly figures, or a forecast's routes and
        5-minute walkers. Kept for the session's latest few runs."""
        a = sessions().get(sid)
        b = bundle(a, bid)
        frame = a.session.frames.get(bid)
        if b.kind not in ("prediction", "forecast"):
            raise HTTPException(422, "only runs and walker forecasts are animated")
        if frame is None:
            raise HTTPException(
                410, "this result's animation data is no longer kept: run it again"
            )
        if b.kind == "prediction":
            return run_animation(b, frame)
        return forecast_animation(b, frame)

    return r


# --------------------------------------------------------------------------------------------
# Explore (docs/api/explore_api.md): site information, the event form, local knowledge and
# the animation payloads
# --------------------------------------------------------------------------------------------


def explore_config() -> dict[str, Any]:
    return agents_config().get("explore", {}) or {}


def training_site() -> str:
    from src.features.common import load_features_config

    return load_features_config()["counts_hourly"]["site"]


def site_record(site: str) -> dict[str, Any]:
    from src.ingest.common import load_config

    return load_config()["sites"].get(site, {}) or {}


def site_info(deps: AgentDeps) -> dict[str, Any]:
    """GET /site: the site served, its box and whether its results are validated here."""
    rec = site_record(deps.site)
    rt = deps.runtime
    tables = getattr(rt, "tables", None)
    validated = deps.site == training_site()
    cfg = explore_config()
    segments = len(tables.segments) if tables is not None else None
    return {
        "site": deps.site,
        "label": rec.get("label") or deps.site.replace("_", " ").title(),
        "bbox": rec.get("bbox"),
        "center": rec.get("center"),
        "timezone": rec.get("timezone"),
        "variant": getattr(rt, "variant", None),
        "validated": validated,
        "caveats": [] if validated else [cfg["unvalidated_caveat"]],
        "counts": {"segments": segments},
    }


def run_cap(deps: AgentDeps) -> int:
    """The most segments a /run box may cover: the tool's cap, or more on a small site (a
    drawn box), where a box of a few streets can hold more than that."""
    cfg = explore_config()
    tables = getattr(deps.runtime, "tables", None)
    small = cfg.get("small_site_max_segments")
    if tables is not None and small and len(tables.segments) <= small:
        return max(MAX_RUN_SEGMENTS, int(cfg.get("small_site_run_segments", 0)))
    return MAX_RUN_SEGMENTS


FORM_EVIDENCE = "entered in the event form"


def form_text(body: EventForm) -> str:
    """The spec's text for a form: the typed values, so each value's evidence is in it."""
    parts = [f"{k}={v}" for k, v in body.model_dump(exclude_none=True).items()]
    return f"{FORM_EVIDENCE}: " + "; ".join(
        p for p in parts if not p.startswith(("venue=", "gates="))
    )


def typed(value: Any) -> dict[str, Any]:
    return {"value": value, "source": "user_text", "evidence": FORM_EVIDENCE}


def map_place_dict(
    label: str, kind: str, point: LonLat | None, osm: str | None = None, **extra: Any
) -> dict[str, Any]:
    confirmed = {"label": label, "point": point, "osm": osm, **extra}
    return {
        "value": {
            "query": {"mention": label, "kind": kind},
            "confirmed": {k: v for k, v in confirmed.items() if v is not None},
        },
        "source": "map",
        "evidence": "placed on the map",
    }


def form_spec(body: EventForm, site: str, venue: dict[str, Any] | None) -> EventSpec:
    """The event spec from the page's form. `venue` is the resolved venue place (a map
    point or a listed or detected venue), or None for the centre of the gates."""
    cfg = explore_config().get("event_form", {})
    data: dict[str, Any] = {
        "site": {"value": site, "source": "map", "evidence": "the map's site"},
        "text": form_text(body),
        "date": typed(body.date.isoformat()),
        "start": typed(body.start.strftime("%H:%M")),
        "expected_crowd": typed(body.crowd),
        "gates": [
            map_place_dict(g.label or f"Gate {i + 1}", "gate", g.point, role=g.role)
            for i, g in enumerate(body.gates)
        ],
    }
    if body.kind is not None:
        data["kind"] = typed(body.kind)
    if body.arrival_modes is not None:
        data["arrival_modes"] = typed(dict(body.arrival_modes))
    if body.gates_open is not None:
        data["gates_open"] = typed(body.gates_open.strftime("%H:%M"))
    else:
        mins = int(cfg["gates_open_minutes_before"])
        data["gates_open"] = {
            "value": {"minutes": mins, "direction": "before", "anchor": "start"},
            "source": "default",
            "evidence": f"gates open {mins} minutes before the start: "
            + cfg["gates_open_reason"],
        }
    if body.end is not None:
        data["end"] = typed(body.end.strftime("%H:%M"))
    else:
        if body.kind is not None:
            hours = float(kind_hours()[body.kind])
            why = (
                f"configs/features.yaml events.default_hours.{body.kind} ({hours:g} h)"
            )
        else:
            hours = float(cfg["default_hours"])
            why = cfg["default_hours_reason"]
        data["end"] = {
            "value": {
                "minutes": round(hours * 60),
                "direction": "after",
                "anchor": "start",
            },
            "source": "default",
            "evidence": f"ends {hours:g} hours after the start: {why}",
        }
    if venue is not None:
        data["venue"] = venue
    else:
        lon = sum(g.point[0] for g in body.gates) / len(body.gates)
        lat = sum(g.point[1] for g in body.gates) / len(body.gates)
        data["venue"] = {
            "value": {
                "query": {"mention": "centre of the gates", "kind": "venue"},
                "confirmed": {"label": "centre of the gates", "point": (lon, lat)},
            },
            "source": "default",
            "evidence": "no venue given: the centre of the gates placed on the map",
        }
    spec = EventSpec.model_validate(data)
    return default_arrival_modes(spec)


def run_animation(b: Any, frame: pd.DataFrame) -> dict[str, Any]:
    """A run's per-hour figures per segment (model and, with statements, adjusted)."""
    hours = sorted(pd.to_datetime(frame["hour"]).unique()) if len(frame) else []
    keys = [pd.Timestamp(h) for h in hours]
    f = frame.assign(hour=pd.to_datetime(frame["hour"]))
    out = []
    for seg, g in f.groupby("segment_id", sort=False):
        g = g.set_index("hour").reindex(keys)

        def col(c: str, g=g) -> list[float | None]:
            return [None if pd.isna(v) else round(float(v), 1) for v in g[c]]

        adjusted = None
        if "adjusted" in g and not (g["adjusted"] == g["predicted"]).all():
            adjusted = col("adjusted")
        out.append(
            {
                "segment_id": seg,
                "total": col("predicted"),
                "low": col("lower"),
                "high": col("upper"),
                "adjusted": adjusted,
            }
        )
    return {
        "kind": "run",
        "bundle_id": b.bundle_id,
        "hours": [k.isoformat() for k in keys],
        "segments": out,
        "unit": "people per hour",
        "caveats": b.caveats,
    }


def forecast_animation(b: Any, run: Any) -> dict[str, Any]:
    """A walker forecast's routes, 5-minute starts and per-segment walkers, for dots moving
    along the routes over a choropleth. Every number is the forecast's own."""
    if run.routes is None or run.blocks is None or not run.block_times:
        raise HTTPException(
            409, "this forecast has no animation data: run the walkers again"
        )
    cfg = explore_config()
    cap = int(cfg.get("max_dots", 3000))
    keep = int(cfg.get("routes_per_access_point", 2))
    times = [pd.Timestamp(t) for t in run.block_times]
    routes, folded = fold_routes(run.routes[run.routes["walkers"] > 1e-9], keep)
    ppd = forecast_walkers.people_per_dot(routes, run.block_minutes, run.speed_mps, cap)
    mode_of = dict(zip(run.access["name"], run.access["mode"]))
    route_out = []
    for r in routes.itertuples(index=False):
        coords = [[round(x, 5), round(y, 5)] for x, y in r.coordinates]
        route_out.append(
            {
                "route_id": r.route_id,
                "phase": r.phase,
                "access": {"name": r.destination, "mode": mode_of.get(r.destination)},
                "gate": None if pd.isna(r.gate) else int(r.gate),
                "length_m": round(float(r.length_m), 1),
                "geometry": {"type": "LineString", "coordinates": coords}
                if len(coords) >= 2
                else None,
                "starts": [compact(x) for x in r.starts],
            }
        )
    blocks = run.blocks.assign(
        walkers=run.blocks["to_venue"] + run.blocks["from_venue"],
        block=pd.to_datetime(run.blocks["block"]),
    )
    segments = []
    for seg, g in blocks.groupby("segment_id", sort=False):
        series = g.set_index("block")["walkers"].reindex(times, fill_value=0.0)
        segments.append({"segment_id": seg, "walkers": [compact(x) for x in series]})
    notes = [
        (
            f"Each dot stands for {ppd} expected walker{'s' if ppd != 1 else ''} on a "
            "sampled route. No individual is tracked."
        )
    ]
    if folded:
        notes.append(
            f"To keep the map light, each access point shows its {keep} busiest "
            "routes; walkers on its other routes are drawn on its busiest one (the "
            "segment shading still counts every route)."
        )
    return {
        "kind": "forecast",
        "bundle_id": b.bundle_id,
        "block_minutes": run.block_minutes,
        "blocks": [t.isoformat() for t in times],
        "hours": b.hours,
        "speed_mps": run.speed_mps,
        "people_per_dot": ppd,
        "routes": route_out,
        "segments": segments,
        "routes_folded": folded,
        "caveats": [*notes, *b.caveats],
    }


def compact(x: float) -> float | int:
    """A walker count for the animation, to 3 decimals, with zero as 0 (a lighter
    payload)."""
    v = round(float(x), 3)
    return 0 if v == 0 else v


def fold_routes(routes: pd.DataFrame, keep: int) -> tuple[pd.DataFrame, int]:
    """At most `keep` routes per phase and access point, the busiest; the others' walkers
    and starts are added to that access point's busiest route, so totals are unchanged.
    Returns the routes and how many were folded."""
    if routes.empty or keep < 1:
        return routes, 0
    kept, folded = [], 0
    for _, g in routes.groupby(["phase", "destination"], sort=False):
        g = g.sort_values("walkers", ascending=False, kind="stable")
        top, rest = g.iloc[:keep].copy(), g.iloc[keep:]
        if len(rest):
            folded += len(rest)
            first = top.index[0]
            top.at[first, "walkers"] = float(top.at[first, "walkers"]) + float(
                rest["walkers"].sum()
            )
            top.at[first, "starts"] = np.asarray(top.at[first, "starts"]) + np.sum(
                np.vstack([np.asarray(x) for x in rest["starts"]]), axis=0
            )
        kept.append(top)
    return pd.concat(kept), folded


# --------------------------------------------------------------------------------------------
# The real map layers
# --------------------------------------------------------------------------------------------


def events_venues() -> dict[str, dict[str, Any]]:
    """The venues listed in configs/events.yaml."""
    import yaml

    from src.ingest.common import REPO_ROOT

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())
    return cfg.get("venues", {}) or {}


class GraphMapData:
    """The site's graph segments and gazetteer, in WGS84, loaded on first use."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self._edges = None
        self._gaz = None

    def edges(self):
        import geopandas as gpd

        from src.ingest.common import REPO_ROOT

        if self._edges is None:
            e = gpd.read_parquet(
                REPO_ROOT
                / "data/interim/osm"
                / self.runtime.site
                / "graph/edges.parquet",
                columns=["segment_id", "name", "highway", "geometry"],
            )
            served = self.runtime.tables.segments.index
            e = e[e["segment_id"].isin(served)].to_crs(4326)
            self._edges = e.set_index("segment_id", drop=False)
        return self._edges

    def _in_box(self, bbox):
        x0, y0, x1, y1 = bbox
        return self.edges().cx[x0:x1, y0:y1]

    def segments(self, bbox):
        from shapely.geometry import mapping

        e = self._in_box(bbox)
        if len(e) > MAX_MAP_FEATURES:
            raise TooMany(
                f"{len(e)} segments in that box; the limit is {MAX_MAP_FEATURES}, so zoom in"
            )
        return [
            {
                "type": "Feature",
                "geometry": mapping(g),
                "properties": {
                    "segment_id": sid,
                    "label": self.runtime.segment_label(sid),
                    "highway": hw,
                },
            }
            for sid, hw, g in zip(e["segment_id"], e["highway"], e.geometry)
        ]

    def segment_ids_in(self, bbox, limit):
        e = self._in_box(bbox)
        if len(e) > limit:
            raise TooMany(f"{len(e)} segments in that box; a run takes at most {limit}")
        return e["segment_id"].tolist()

    def geometries(self, segment_ids):
        from shapely.geometry import mapping

        e = self.edges()
        return {s: mapping(e.geometry.loc[s]) for s in segment_ids if s in e.index}

    def gazetteer(self):
        if self._gaz is None:
            g = self.runtime.gazetteer().to_crs(4326)
            g = g.assign(point=g.geometry.representative_point())
            self._gaz = g.set_index("place_id", drop=False)
        return self._gaz

    @staticmethod
    def _venue_osm(place_id: str) -> str | None:
        if place_id.startswith(OSM_ID):
            return place_id
        if place_id.startswith("venue/"):
            rest = place_id.split("/", 1)[1]
            if rest.startswith(OSM_ID):  # a detected venue: venue/way/123
                return rest
            return events_venues().get(rest, {}).get("osm")
        return None

    def _feature(self, row) -> dict[str, Any]:
        return {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [row.point.x, row.point.y]},
            "properties": {
                "place_id": row.place_id,
                "name": row["name"],
                "kind": row.kind,
            },
        }

    def places(self, q, kind, limit):
        g = self.gazetteer()
        if kind:
            g = g[g["kind"] == kind]
        if q:
            g = g[g["name"].str.contains(q, case=False, regex=False, na=False)]
        return [self._feature(row) for _, row in g.head(limit).iterrows()]

    def place(self, place_id):
        g = self.gazetteer()
        if place_id not in g.index:
            return None
        row = g.loc[place_id]
        return {
            "name": row["name"],
            "kind": row["kind"],
            "point": [row.point.x, row.point.y],
            "osm": self._venue_osm(place_id),
        }

    def detected_paths(self):
        from shapely.geometry import mapping

        d = self.runtime.detected_paths()
        props = [c for c in d.columns if c != "geometry"]
        return [
            {
                "type": "Feature",
                "geometry": mapping(g),
                "properties": {
                    **{
                        c: (v.item() if hasattr(v, "item") else v)
                        for c, v in zip(props, vals)
                    },
                    "status": "candidate",
                },
            }
            for g, *vals in zip(d.geometry, *(d[c] for c in props))
        ]

    def _in_site(self, x: float, y: float) -> bool:
        bbox = site_record(self.runtime.site).get("bbox")
        if not bbox:
            return True
        return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]

    def listed_venues(self) -> list[dict[str, Any]]:
        """The venues of configs/events.yaml that this site's gazetteer has, inside the
        site's box (the list is global, so other sites' venues are left out)."""
        g = self.gazetteer()
        out = []
        for key, v in events_venues().items():
            pid = f"venue/{key}"
            if pid not in g.index:
                continue
            row = g.loc[pid]
            if not self._in_site(row.point.x, row.point.y):
                continue
            out.append(
                {
                    "venue": key,
                    "place_id": pid,
                    "name": v.get("name"),
                    "osm": v.get("osm"),
                    "capacity": v.get("capacity"),
                    "point": [row.point.x, row.point.y],
                    "detected": False,
                }
            )
        return out

    def detected(self):
        """The site's detected venues in WGS84, or None (src/features/osm_tables.py)."""
        if not hasattr(self, "_detected"):
            from src.features.common import site_settings
            from src.features.osm_tables import detected_venues

            try:
                d = detected_venues(site_settings(self.runtime.site))
            except KeyError:  # a site the features config doesn't know
                d = None
            self._detected = d.to_crs(4326) if d is not None and len(d) else None
        return self._detected

    def venues(self):
        """The listed venues; on a site with none, the detected ones (proposals)."""
        listed = self.listed_venues()
        if listed:
            return listed
        d = self.detected()
        if d is None:
            return []
        out = []
        for r in d.itertuples():
            pt = r.geometry.representative_point()
            out.append(
                {
                    "venue": r.place_id,
                    "place_id": r.place_id,
                    "name": r.name,
                    "osm": r.osm,
                    "capacity": None,
                    "point": [round(pt.x, 6), round(pt.y, 6)],
                    "detected": True,
                    "gates": json.loads(r.gates),
                }
            )
        return out

    def venue_features(self) -> list[dict[str, Any]]:
        """GET /map/venues as GeoJSON: listed venues as points; on a site with none, the
        detected outlines with their proposed gates."""
        from shapely.geometry import mapping

        listed = self.listed_venues()
        if listed:
            return [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": v["point"]},
                    "properties": {
                        "place_id": v["place_id"],
                        "label": v["name"],
                        "detected": False,
                        "gates": [],
                    },
                }
                for v in listed
            ]
        d = self.detected()
        if d is None:
            return []
        return [
            {
                "type": "Feature",
                "geometry": mapping(r.geometry.simplify(0.00001)),
                "properties": {
                    "place_id": r.place_id,
                    "label": r.name,
                    "detected": True,
                    "osm": r.osm,
                    "tag": r.tag,
                    "gates": json.loads(r.gates),
                },
            }
            for r in d.itertuples()
        ]

    def place_segments(self, place_id: str, limit: int = 500) -> list[str] | None:
        """The served segments of a gazetteer place: a street's own segments, else those
        within `explore.place_segment_m` of the place. None when it has none."""
        g = self.runtime.gazetteer()
        row = g[g["place_id"] == place_id]
        if row.empty:
            return None
        e = self.edges()
        if place_id.startswith("street/"):
            name = place_id.split("/", 1)[1]
            ids = e.loc[e["name"] == name, "segment_id"].tolist()
        else:
            reach = float(explore_config().get("place_segment_m", 30))
            shape = row.geometry.iloc[0]
            if getattr(self, "_edges_site", None) is None:
                self._edges_site = e.to_crs(g.crs)
            near = self._edges_site
            near = near.iloc[near.sindex.query(shape.buffer(reach))]
            ids = near.loc[near.distance(shape) <= reach, "segment_id"].tolist()
        return ids[:limit] or None

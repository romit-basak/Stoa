"""The agent and map endpoints the dashboard calls (docs/api/agent_api.md).

The routes are thin: the agent's tools (src/agents/tools.py) do the work and their checks
apply. What the user does in the dashboard (confirming a change or a place, drawing an edit)
goes through the `Session` methods only the UI may call, never through a tool.

Sessions are kept in memory, at most `AgentDeps.max_sessions` (the least recently used goes
first), so a session lives on one API instance and is lost on a restart.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.agents import intake, tools
from src.agents.adjustment_spec import AdjustmentSpec
from src.agents.bundle import PLANNING_CAVEAT
from src.agents.event_spec import (
    PLACE_FIELDS,
    PLACE_LIST_FIELDS,
    EventSpec,
    agents_config,
    missing,
)
from src.agents.fields import Source, Sourced
from src.agents.places import ConfirmedPlace, Place, PlaceQuery

MAX_MAP_FEATURES = 5000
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


class Annotation(_Body):
    kind: Literal["close", "reopen", "gate", "parking", "rideshare", "note"]
    segment_ids: list[str] | None = None
    point: tuple[float, float] | None = Field(None, description="[lon, lat]")
    label: str | None = None
    text: str | None = None

    @model_validator(mode="after")
    def _shape(self) -> Annotation:
        if self.kind in ("close", "reopen") and not self.segment_ids:
            raise ValueError(f"{self.kind} needs segment_ids")
        if self.kind in ("gate", "parking", "rideshare") and self.point is None:
            raise ValueError(f"{self.kind} needs a point")
        if self.kind == "note" and not (
            self.text and (self.point is not None or self.segment_ids)
        ):
            raise ValueError("a note needs text, and a point or segment_ids")
        return self


class CompareBody(_Body):
    before: str = Field(description="bundle_id of the first run")
    after: str = Field(description="bundle_id of the second run")


class Run(_Body):
    segment_ids: list[str] | None = Field(None, max_length=MAX_RUN_SEGMENTS)
    bbox: tuple[float, float, float, float] | None = None
    date: dt.date
    from_hour: int = Field(ge=0, le=23)
    to_hour: int = Field(ge=1, le=24)

    @model_validator(mode="after")
    def _where(self) -> Run:
        if (self.segment_ids is None) == (self.bbox is None):
            raise ValueError("give segment_ids or bbox")
        return self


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
        return {"venues": get_deps().map.venues()}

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
        b = bundle(sessions().get(sid), bid)
        segs = [p for p in b.places if p.kind in ("segment", "closed_segment")]
        geoms = get_deps().map.geometries([p.ref for p in segs])
        figs: dict[str, dict[str, Any]] = {}
        for f in b.figures:
            if f.segment_id is not None:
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

    @r.post("/agent/sessions/{sid}/run")
    def run(sid: str, body: Run) -> dict[str, Any]:
        deps = get_deps()
        a = sessions().get(sid)
        if body.bbox is not None:
            try:
                ids = deps.map.segment_ids_in(body.bbox, MAX_RUN_SEGMENTS)
            except TooMany as e:
                raise HTTPException(413, str(e)) from e
        else:
            ids = list(body.segment_ids or [])
        if not ids:
            raise HTTPException(422, "no segments to run")
        try:
            a.session.confirm_segments(ids)
            return tools.run_prediction(
                a.session,
                tools.RunPrediction(
                    scenario_id=a.scenario_id,
                    segment_ids=ids,
                    date=body.date,
                    from_hour=body.from_hour,
                    to_hour=body.to_hour,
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

    return r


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
            venues = events_venues()
            return venues.get(place_id.split("/", 1)[1], {}).get("osm")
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

    def venues(self):
        g = self.gazetteer()
        out = []
        for key, v in events_venues().items():
            pid = f"venue/{key}"
            row = g.loc[pid] if pid in g.index else None
            out.append(
                {
                    "venue": key,
                    "name": v.get("name"),
                    "osm": v.get("osm"),
                    "capacity": v.get("capacity"),
                    "point": [row.point.x, row.point.y] if row is not None else None,
                }
            )
        return out

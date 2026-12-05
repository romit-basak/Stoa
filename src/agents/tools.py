"""The agent's tools (build_plan.md step 5): deterministic functions the model calls by name.

The orchestrator (step 6) hands `declarations()` to the model and passes each call to
`call(session, name, args)`, which returns a `ToolResult` for the model to read. Everything a
tool does is checked here, not in the orchestrator, so every caller gets the same rules:

- **Arguments are validated** against each tool's schema, and the model's extractions must
  quote the user's text (src/agents/fields.py).
- **IDs must be known.** Any scenario, segment, change or bundle ID in the arguments must have
  come from an earlier tool result in the session, or from the UI (a place the user confirmed
  on the map). An unknown ID is refused, so the model can't invent a segment.
- **Changes wait for the user.** `edit_graph`, `set_event_fields` and `propose_adjustment` add
  a pending change with a summary written by code. Only the UI confirms it
  (`Session.confirm`), and runs use confirmed changes only.
- **Budgets.** A turn has a cap on tool calls and on model runs.
- **A log.** Every call, its arguments and its result are logged with the scenario, so any
  answer can be replayed without the LLM.

Runs return a results `Bundle` (src/agents/bundle.py), which is what the narration and the
grounding check work from. The flow model and the closure engine sit behind `Runtime`, so the
tools can be tested with a fake one; src/agents/runtime.py has the real one.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.agents import forecast_walkers as fw
from src.agents.adjust import effects_table, not_applicable
from src.agents.adjustment_spec import AdjustmentExtraction, AdjustmentSpec
from src.agents.bundle import (
    ADJUSTMENTS_NOT_DERIVED,
    AMENITY_CAVEAT,
    CLOSURE_CAVEAT,
    DETECTED_PATH_CAVEAT,
    ENTRANCE_CAVEAT,
    EXPLAIN_CAVEAT,
    PATH_CAVEAT,
    PLANNING_CAVEAT,
    Bundle,
    Figure,
    PlaceRef,
    adjustment_caveat,
    adjustment_not_applied,
    count_text,
    distance_text,
    effect_text,
    minutes_text,
    percent_text,
    route_caveat,
)
from src.agents.event_spec import EventExtraction, EventSpec, with_defaults
from src.agents.fields import text_only_schema
from src.agents.forecast_walkers import (
    NotReady,
    WalkerRun,
    ready_spec,
    top_segments,
    walker_bundle_parts,
)
from src.agents.places import PlaceQuery
from src.agents.scenario import Change, NetworkEdit, Scenario
from src.scenarios.new_ids import is_new_id

MAX_SEGMENTS = 200


class ToolError(Exception):
    """A refused call. The message goes back to the model, so it says what to do instead."""


class Runtime(Protocol):
    """The models and data the tools run on (src/agents/runtime.py; a fake in tests)."""

    model_label: str

    def has_segment(self, segment_id: str) -> bool: ...

    def segment_label(self, segment_id: str) -> str: ...

    def predict(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
        adjustments: Sequence[AdjustmentSpec] = (),
        event: EventSpec | None = None,
    ) -> pd.DataFrame:
        """segment_id, hour (naive local), predicted, lower, upper for every open segment.

        With adjustments (only passed when there are some to apply), also adjusted,
        adjusted_lower, adjusted_upper and applies_<i> per adjustment, as
        src/agents/adjust.py apply returns them; the base columns stay the model's own.
        """
        ...

    def find_places(self, query: PlaceQuery) -> list[dict[str, Any]]:
        """Ranked candidates: place_id, name, kind, reason (src.agents.resolve_place)."""
        ...

    def background(
        self,
        edits: Sequence[NetworkEdit],
        segment_ids: list[str],
        hours: list[pd.Timestamp],
    ) -> pd.DataFrame:
        """As `predict`, with the event flags off (run_walkers' background)."""
        ...

    def forecast_walkers(
        self, spec: EventSpec, edits: Sequence[NetworkEdit], today: dt.date
    ) -> WalkerRun:
        """The forecast mode's walkers for a confirmed spec (src/agents/forecast_walkers.py)."""

    # The graph tools (query_graph, explain, edit_graph's add_entrance and add_path).
    def route(
        self,
        edits: Sequence[NetworkEdit],
        origin: dict[str, Any],
        destination: dict[str, Any],
    ) -> dict[str, Any]:
        """connected, length_m, segment_ids, snap_m, speed_mps (FlowRuntime.route)."""
        ...

    def entrance_preview(
        self, edits: Sequence[NetworkEdit], point: tuple[float, float], ref: str
    ) -> dict[str, Any]:
        """joins, joins_label, link_m, split; raises EntranceTooFar."""
        ...

    def path_preview(
        self,
        edits: Sequence[NetworkEdit],
        line: Sequence[tuple[float, float]],
        ref: str,
    ) -> dict[str, Any]:
        """length_m, and ends: per end joins, joins_label, gap_m, split (joins None for a
        free dead end); raises PathNotJoined."""
        ...

    def detected_line(self, candidate_id: str) -> list[tuple[float, float]] | None:
        """A detected path candidate's line ([lon, lat] points), or None."""
        ...

    def explain(
        self, edits: Sequence[NetworkEdit], segment_id: str, hour: pd.Timestamp
    ) -> dict[str, Any]:
        """columns, values, contributions (log scale), bias, predicted."""
        ...

    def segment_name(self, segment_id: str) -> str | None:
        """The segment's street name, if it has one."""
        ...


@dataclass
class Session:
    runtime: Runtime
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    bundles: dict[str, Bundle] = field(default_factory=dict)
    known_ids: set[str] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)
    max_calls: int = 12
    max_runs: int = 3
    calls: int = 0
    runs: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)
    # Places the session knows, by id: find_places candidates (confirmed False) and places,
    # points, drawn lines and detected paths the user confirmed on the map (confirmed True).
    # label, point [lon, lat]; lines also line ([lon, lat] points) and candidate_id.
    places: dict[str, dict[str, Any]] = field(default_factory=dict)
    # The edits each run used, so explain can rebuild its features.
    run_edits: dict[str, list[NetworkEdit]] = field(default_factory=dict)
    # The latest runs' full results, for the map's animation (GET .../animation): a
    # prediction's per-hour frame, or a forecast's WalkerRun. Only the last few are kept.
    frames: dict[str, Any] = field(default_factory=dict)
    max_frames: int = 4
    _next: int = 0

    def keep_frame(self, bundle_id: str, frame: Any) -> None:
        """Keep a run's full result; drop the oldest beyond max_frames, with the routes its
        bundle carries for the chokepoint (they are the same table)."""
        self.frames[bundle_id] = frame
        while len(self.frames) > self.max_frames:
            old = next(iter(self.frames))
            self.frames.pop(old)
            b = self.bundles.get(old)
            if b is not None and b.forecast_routes is not None:
                self.bundles[old] = b.model_copy(update={"forecast_routes": None})

    def new_id(self, prefix: str) -> str:
        self._next += 1
        return f"{prefix}-{self._next}"

    def register(self, *ids: str) -> None:
        self.known_ids.update(ids)

    @property
    def text(self) -> str:
        """Everything the user has typed in this session, in order (evidence checks)."""
        return "\n".join(self.texts)

    # The UI calls these; the model can't.
    def new_scenario(self, site: str) -> Scenario:
        s = Scenario(scenario_id=self.new_id("scn"), site=site)
        self.scenarios[s.scenario_id] = s
        self.register(s.scenario_id)
        return s

    def start_turn(self, text: str) -> None:
        self.texts.append(text)
        self.calls = self.runs = 0

    def confirm_segments(self, segment_ids: Sequence[str]) -> None:
        """Segments the user picked or confirmed on the map."""
        unknown = [s for s in segment_ids if not self.runtime.has_segment(s)]
        if unknown:
            raise ToolError(f"unknown segments: {unknown}")
        self.register(*segment_ids)

    def confirm(
        self, scenario_id: str, change_id: str, strength: str | None = None
    ) -> Scenario:
        s = self.scenarios[scenario_id].confirm(change_id, strength)
        self.scenarios[scenario_id] = s
        c = s.change(change_id)
        if c.kind in ("add_entrance", "add_path"):
            self.register(c.payload["ref"])
        return s

    def confirm_point(
        self, point: tuple[float, float], label: str | None = None
    ) -> str:
        """A point the user placed or confirmed on the map; its id for the tools."""
        pid = self.new_id("pt")
        self.places[pid] = {
            "label": label or "map point",
            "point": tuple(point),
            "kind": "point",
            "confirmed": True,
        }
        self.register(pid)
        return pid

    def confirm_line(
        self,
        line: Sequence[tuple[float, float]],
        label: str | None = None,
        candidate_id: str | None = None,
    ) -> str:
        """A line the user drew on the map, or a detected path candidate they picked there;
        its id for the tools (ln-<n>, or the candidate's own id)."""
        lid = candidate_id or self.new_id("ln")
        self.places[lid] = {
            "label": label
            or (f"detected path {candidate_id}" if candidate_id else "drawn path"),
            "point": tuple(line[0]),
            "line": tuple(tuple(p) for p in line),
            "kind": "detected_path" if candidate_id else "line",
            "candidate_id": candidate_id,
            "confirmed": True,
        }
        self.register(lid)
        return lid

    def confirm_place(
        self, place_id: str, label: str, point: tuple[float, float] | None
    ) -> None:
        """A named place the user confirmed on the map (a gazetteer id)."""
        self.places[place_id] = {
            **self.places.get(place_id, {}),
            "label": label,
            "point": tuple(point) if point else None,
            "confirmed": True,
        }
        self.register(place_id)

    def reject(self, scenario_id: str, change_id: str) -> Scenario:
        s = self.scenarios[scenario_id].reject(change_id)
        self.scenarios[scenario_id] = s
        return s


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    ok: bool
    data: dict[str, Any] = {}
    error: str | None = None


# --------------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------------


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetScenario(_Args):
    scenario_id: str


class FindPlaces(_Args):
    scenario_id: str
    query: PlaceQuery


class EditGraph(_Args):
    scenario_id: str
    action: Literal["close", "reopen", "add_entrance", "add_path"]
    segment_ids: list[str] = Field(
        default=[],
        max_length=MAX_SEGMENTS,
        description="Segments to close or reopen; empty for add_entrance and add_path",
    )
    point_id: str | None = Field(
        None,
        description="add_entrance only: a point the user confirmed on the map (pt-...)",
    )
    line_id: str | None = Field(
        None,
        description="add_path only: a line the user drew on the map (ln-...)",
    )
    candidate_id: str | None = Field(
        None,
        description="add_path only: a detected path the user picked on the map (seg-...)",
    )

    @model_validator(mode="after")
    def _shape(self) -> EditGraph:
        line = self.line_id is not None or self.candidate_id is not None
        if self.action == "add_entrance":
            if self.point_id is None or self.segment_ids or line:
                raise ValueError(
                    "add_entrance takes point_id (a point the user confirmed on the map) "
                    "and no segment_ids"
                )
        elif self.action == "add_path":
            if (
                (self.line_id is None) == (self.candidate_id is None)
                or self.segment_ids
                or self.point_id is not None
            ):
                raise ValueError(
                    "add_path takes one of line_id (a line the user drew on the map) or "
                    "candidate_id (a detected path the user picked), and no segment_ids"
                )
        elif not self.segment_ids or self.point_id is not None or line:
            raise ValueError(f"{self.action} takes segment_ids and no point_id or line")
        return self


class SetEventFields(_Args):
    scenario_id: str
    fields: EventExtraction = Field(
        description="Only what the user's text says, each value quoting it as evidence"
    )


class ProposeAdjustment(_Args):
    scenario_id: str
    adjustment: AdjustmentExtraction


class RunPrediction(_Args):
    scenario_id: str
    segment_ids: list[str] = Field(min_length=1, max_length=MAX_SEGMENTS)
    date: dt.date
    from_hour: int = Field(ge=0, le=23, description="First local clock hour, 0-23")
    to_hour: int = Field(ge=1, le=24, description="Hour after the last, 1-24")


class RunWalkers(_Args):
    scenario_id: str
    segment_ids: list[str] | None = Field(
        None,
        max_length=MAX_SEGMENTS,
        description="Segments to report, from earlier results or the user's map picks; "
        "omit for the segments with the most walkers",
    )


class Compare(_Args):
    before: str = Field(description="bundle_id of the first run")
    after: str = Field(description="bundle_id of the second run")


# --------------------------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------------------------


def _scenario(session: Session, scenario_id: str) -> Scenario:
    return session.scenarios[scenario_id]


def get_scenario(session: Session, a: GetScenario) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
    return {
        "scenario_id": s.scenario_id,
        "site": s.site,
        "event": s.event.model_dump(mode="json", exclude={"text"}) if s.event else None,
        "closed_segments": sorted(s.closed()),
        "entrances": [
            {"ref": e.ref, "label": e.label, "point": list(e.point or ())}
            for e in s.entrances()
        ],
        "paths": [
            {
                "ref": e.ref,
                "label": e.label,
                "candidate_id": e.candidate_id,
                "line": [list(p) for p in e.line or ()],
            }
            for e in s.paths()
        ],
        "adjustments": [
            {
                "statement": x.statement,
                "strength": x.strength,
                "not_applied": not_applicable(x),
            }
            for x in s.adjustments
        ],
        "pending_changes": [
            {"change_id": c.change_id, "kind": c.kind, "summary": c.summary}
            for c in s.pending()
        ],
    }


def find_places(session: Session, a: FindPlaces) -> dict[str, Any]:
    cands = session.runtime.find_places(a.query)
    for c in cands:
        # Known for query_graph; still unconfirmed, so never an entrance or an event place.
        if c["place_id"] not in session.places:
            session.places[c["place_id"]] = {
                "label": c["name"],
                "point": tuple(c["point"]) if c.get("point") else None,
                "kind": c.get("kind"),
                "confirmed": False,
            }
        session.register(c["place_id"])
    return {
        "candidates": cands,
        "note": "The user confirms one on the map; nothing is applied until then.",
    }


def edit_graph(session: Session, a: EditGraph) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
    if a.action == "add_entrance":
        return add_entrance(session, s, a.point_id or "")
    if a.action == "add_path":
        return add_path(session, s, a.line_id, a.candidate_id)
    closed = s.closed()
    if a.action == "close":
        already = [x for x in a.segment_ids if x in closed]
        if already:
            raise ToolError(f"already closed: {already}")
    else:
        not_closed = [x for x in a.segment_ids if x not in closed]
        if not_closed:
            raise ToolError(f"not closed, so nothing to reopen: {not_closed}")
    names = sorted({session.runtime.segment_label(x) for x in a.segment_ids})
    verb = "Close" if a.action == "close" else "Reopen"
    change = Change(
        change_id=session.new_id("chg"),
        kind=a.action,
        summary=f"{verb} {len(a.segment_ids)} segment(s): {', '.join(names)}",
        segment_ids=tuple(a.segment_ids),
    )
    return _proposed(session, s, change)


# How the event's fields are named to a planner, in the form's order.
FIELD_WORDS = {
    "kind": "the kind of event",
    "venue": "the venue",
    "date": "the date",
    "gates_open": "when the gates open",
    "start": "the start time",
    "end": "the end time",
    "expected_crowd": "the crowd size",
    "gates": "the gates",
    "arrival_modes": "how people arrive",
    "parking": "parking",
    "rideshare": "drop-off points",
    "closures": "closures",
    "barriers": "barriers",
    "fan_zones": "fan zones",
    "vendors": "vendors",
}


def event_fields_text(ex: EventExtraction) -> str:
    """The fields an extraction fills, in plain words: 'the date, the start time and the venue'."""
    words = [
        w
        for name, w in FIELD_WORDS.items()
        if name in ex.model_fields_set and getattr(ex, name)
    ]
    if not words:
        return "nothing new"
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def set_event_fields(session: Session, a: SetEventFields) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
    try:
        if s.event is None:
            spec = EventSpec.from_extraction(a.fields, s.site, session.text)
        else:
            spec = s.event.merge(a.fields, session.texts[-1])
        spec = with_defaults(spec)
    except (ValidationError, ValueError) as e:
        raise ToolError(f"the event fields don't fit the spec: {e}") from None
    change = Change(
        change_id=session.new_id("chg"),
        kind="event_fields",
        summary=f"Event details from your message: {event_fields_text(a.fields)}",
        payload=spec.model_dump(mode="json"),
    )
    return _proposed(session, s, change)


def propose_adjustment(session: Session, a: ProposeAdjustment) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
    try:
        spec = AdjustmentSpec.from_extraction(a.adjustment, s.site, session.text)
    except (ValidationError, ValueError) as e:
        raise ToolError(f"the adjustment doesn't fit the spec: {e}") from None
    return propose_adjustment_spec(session, s, spec)


def propose_adjustment_spec(
    session: Session, s: Scenario, spec: AdjustmentSpec
) -> dict[str, Any]:
    """A built adjustment as a pending change (also the UI's form, with no LLM)."""
    change = Change(
        change_id=session.new_id("chg"),
        kind="adjustment",
        summary=f'Adjustment: "{spec.statement}" (the user picks its strength)',
        payload=spec.model_dump(mode="json"),
    )
    return _proposed(session, s, change)


def _proposed(session: Session, s: Scenario, change: Change) -> dict[str, Any]:
    session.scenarios[s.scenario_id] = s.propose(change)
    session.register(change.change_id)
    return {
        "change_id": change.change_id,
        "status": "pending",
        "summary": change.summary,
        "note": "Waiting for the user to confirm it; runs use confirmed changes only.",
    }


def run_prediction(session: Session, a: RunPrediction) -> dict[str, Any]:
    return predict_run(
        session, a.scenario_id, a.segment_ids, a.date, a.from_hour, a.to_hour
    )


def predict_run(
    session: Session,
    scenario_id: str,
    segment_ids: list[str],
    date: dt.date,
    from_hour: int,
    to_hour: int,
) -> dict[str, Any]:
    """run_prediction's work. The UI's /run calls it directly, so a box on a small site can
    cover more segments than the tool's MAX_SEGMENTS (the route sets its own cap)."""
    if to_hour <= from_hour:
        raise ToolError("to_hour must be after from_hour")
    s = _scenario(session, scenario_id)
    start = pd.Timestamp(date)
    hours = [start + pd.Timedelta(hours=h) for h in range(from_hour, to_hour)]
    closed = s.closed()
    open_ids = [x for x in segment_ids if x not in closed]
    use, adj_notes = usable_adjustments(s.adjustments)
    kw = {"adjustments": [x for _, x in use], "event": s.event} if use else {}
    pred = (
        session.runtime.predict(s.edits, open_ids, hours, **kw)
        if open_ids
        else pd.DataFrame(columns=["segment_id", "hour", "predicted", "lower", "upper"])
    )
    rt = session.runtime
    from src.api.prediction_log import log_prediction

    log_prediction(
        pred,
        endpoint="agent.run_prediction",
        variant=getattr(rt, "variant", None),
        model_version=rt.model_label,
        site=s.site,
        edited=bool(s.edits),
    )
    figures: list[Figure] = []
    places: list[PlaceRef] = []
    for seg, g in pred.groupby("segment_id", sort=False):
        peak = g.loc[g["predicted"].idxmax()]
        hour = pd.Timestamp(peak["hour"]).isoformat()
        total = float(g["predicted"].sum())
        figures += [
            Figure(
                key=f"total:{seg}",
                value=total,
                unit="people",
                text=count_text(total),
                segment_id=seg,
            ),
            *(
                Figure(
                    key=f"{k}:{seg}",
                    value=float(peak[col]),
                    unit="people per hour",
                    text=count_text(float(peak[col])),
                    segment_id=seg,
                    hour=hour,
                )
                for k, col in (
                    ("peak", "predicted"),
                    ("peak_low", "lower"),
                    ("peak_high", "upper"),
                )
            ),
            *adjusted_figures(seg, g),
        ]
        places.append(
            PlaceRef(
                ref=seg,
                label=rt.segment_label(seg),
                kind="new_segment" if is_new_id(seg) else "segment",
            )
        )
    places += [
        PlaceRef(ref=x, label=rt.segment_label(x), kind="closed_segment")
        for x in segment_ids
        if x in closed
    ]
    caveats = [PLANNING_CAVEAT]
    labels = []
    if s.closed():
        caveats.append(CLOSURE_CAVEAT)
        labels.append("closure")
    if s.entrances():
        caveats.append(ENTRANCE_CAVEAT)
        labels.append("entrance")
    caveats += path_caveats(s, labels)
    if s.adjustments:
        notes, effects = adjustment_notes(use, pred)
        caveats += adj_notes + notes
        figures += effects
        if effects:
            labels.append("adjustment")
    if s.event is not None:
        caveats.append("The event's own crowd isn't included in these numbers yet.")
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="prediction",
        scenario_id=s.scenario_id,
        model=rt.model_label,
        hours=[h.isoformat() for h in hours],
        figures=figures,
        places=places,
        caveats=caveats,
        labels=labels,
    )
    session.bundles[bundle.bundle_id] = bundle
    session.run_edits[bundle.bundle_id] = list(s.edits)
    session.keep_frame(bundle.bundle_id, pred)
    session.register(bundle.bundle_id, *(p.ref for p in places))
    return bundle.model_dump(mode="json")


def today() -> dt.date:
    """The date relative event dates resolve from (a function, so tests can fix it)."""
    return dt.date.today()


def run_walkers(session: Session, a: RunWalkers) -> dict[str, Any]:
    """The forecast mode on the scenario's confirmed event (src/agents/forecast_walkers.py):
    the event's walkers per segment and hour, plus the background, as a bundle."""
    s = _scenario(session, a.scenario_id)
    try:
        spec = ready_spec(s)
    except NotReady as e:
        raise ToolError(str(e)) from None
    rt = session.runtime
    use, adj_notes = usable_adjustments(s.adjustments)
    kw = {"adjustments": [x for _, x in use]} if use else {}
    try:
        result = rt.forecast_walkers(spec, s.edits, today(), **kw)
    except ValueError as e:  # CapacityMissing, no parking for a car share, no route
        raise ToolError(f"the walkers can't run: {e}") from None
    closed = s.closed()
    if a.segment_ids:
        ids = [x for x in a.segment_ids if x not in closed]
    else:
        # On a drawn box the walkers also route over the build's margin, which the box's
        # tables leave out (src/api/sandbox.py): report only segments inside the box.
        pool = result.hourly
        if is_drawn_box(rt):
            inside = pool[pool["segment_id"].map(rt.has_segment)]
            pool = inside if len(inside) else pool
        ids = top_segments(
            pool,
            int(fw.walkers_config().get("report_segments", 10)),
            closed,
        )
    hours = sorted(
        result.hourly.loc[result.hourly["segment_id"].isin(ids), "hour"].unique()
    )
    # Walkers can use segments the flow model has no features for (e.g. inferred
    # connectors); those are reported without a background.
    modelled = [x for x in ids if rt.has_segment(x)]
    bg = (
        rt.background(s.edits, modelled, [pd.Timestamp(h) for h in hours])
        if modelled and hours
        else pd.DataFrame(columns=["segment_id", "hour", "predicted", "lower", "upper"])
    )
    parts = walker_bundle_parts(
        result,
        bg,
        ids,
        closed,
        rt.segment_label,
        validated=bool(fw.walkers_config().get("validated", False)),
        adjustment_notes=[*adj_notes, *result.adjustment_notes],
    )
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="forecast",
        scenario_id=s.scenario_id,
        model=f"forecast mode walkers; background {rt.model_label}",
        forecast_routes=fw.forecast_routes(result),
        **parts,
    )
    session.bundles[bundle.bundle_id] = bundle
    session.keep_frame(bundle.bundle_id, result)
    # Only segments the flow model and closure engine know become usable IDs, so a later
    # edit_graph or run_prediction can't name one they would fail on.
    session.register(
        bundle.bundle_id,
        *(
            p.ref
            for p in bundle.places
            if p.kind in ("segment", "closed_segment") and rt.has_segment(p.ref)
        ),
    )
    return bundle.model_dump(mode="json")


def is_drawn_box(rt: Any) -> bool:
    """Whether the runtime serves a site drawn as a box (its generated record has `box`)."""
    tables = getattr(rt, "tables", None)
    cfg = getattr(tables, "data_cfg", None) or {}
    return bool(cfg.get("sites", {}).get(getattr(rt, "site", None), {}).get("box"))


def usable_adjustments(
    adjustments: Sequence[AdjustmentSpec],
) -> tuple[list[tuple[int, AdjustmentSpec]], list[str]]:
    """The scenario's adjustments a run can apply, with their positions, and a caveat for
    each one it can't. Without a derived effect table none applies (EffectTableMissing)."""
    if not adjustments:
        return [], []
    if effects_table() is None:
        return [], [ADJUSTMENTS_NOT_DERIVED]
    use, notes = [], []
    for i, adj in enumerate(adjustments):
        reason = not_applicable(adj)
        if reason:
            notes.append(adjustment_not_applied(adj.statement, reason))
        else:
            use.append((i, adj))
    return use, notes


def adjusted_figures(seg: str, g: pd.DataFrame) -> list[Figure]:
    """A segment's adjusted total and peak, beside its base figures, when an adjustment
    changed any of its hours."""
    if "adjusted" not in g or (g["adjusted"] == g["predicted"]).all():
        return []
    peak = g.loc[g["adjusted"].idxmax()]
    hour = pd.Timestamp(peak["hour"]).isoformat()
    total = float(g["adjusted"].sum())
    return [
        Figure(
            key=f"adjusted_total:{seg}",
            value=total,
            unit="people",
            text=count_text(total),
            segment_id=seg,
        ),
        *(
            Figure(
                key=f"{k}:{seg}",
                value=float(peak[col]),
                unit="people per hour",
                text=count_text(float(peak[col])),
                segment_id=seg,
                hour=hour,
            )
            for k, col in (
                ("adjusted_peak", "adjusted"),
                ("adjusted_peak_low", "adjusted_lower"),
                ("adjusted_peak_high", "adjusted_upper"),
            )
        ),
    ]


def adjustment_notes(
    use: list[tuple[int, AdjustmentSpec]], pred: pd.DataFrame
) -> tuple[list[str], list[Figure]]:
    """A caveat per applied adjustment, and its effect as a figure (adjustment_effect:<n>,
    n counting the scenario's adjustments from 1)."""
    notes: list[str] = []
    figures: list[Figure] = []
    for j, (i, adj) in enumerate(use):
        col = f"applies_{j}"
        if col not in pred or not pred[col].any():
            notes.append(
                adjustment_not_applied(
                    adj.statement,
                    "none of its segments are in this run, or its conditions don't hold "
                    "in these hours",
                )
            )
            continue
        pct = 100 * (adj.effect() - 1)
        figures.append(
            Figure(
                key=f"adjustment_effect:{i + 1}",
                value=pct,
                unit="percent",
                text=percent_text(pct),
            )
        )
        notes.append(
            adjustment_caveat(
                adj.statement,
                str(adj.strength),
                percent_text(pct),
                adj.conditions is not None,
            )
        )
    return notes, figures


def compare(session: Session, a: Compare) -> dict[str, Any]:
    b0, b1 = session.bundles[a.before], session.bundles[a.after]
    if b0.kind != "prediction" or b1.kind != "prediction":
        raise ToolError("compare takes two run_prediction results")
    if b0.hours != b1.hours:
        raise ToolError(
            "the two runs cover different hours; run them for the same hours"
        )
    t0 = {f.segment_id: f.value for f in b0.figures if f.key.startswith("total:")}
    t1 = {f.segment_id: f.value for f in b1.figures if f.key.startswith("total:")}
    figures: list[Figure] = []
    places: dict[str, PlaceRef] = {}
    for seg in t0.keys() & t1.keys():
        d = t1[seg] - t0[seg]
        figures.append(
            Figure(
                key=f"change:{seg}",
                value=d,
                unit="people",
                text=count_text(d),
                segment_id=seg,
            )
        )
        if t0[seg] > 0:
            pct = 100 * d / t0[seg]
            figures.append(
                Figure(
                    key=f"change_pct:{seg}",
                    value=pct,
                    unit="percent",
                    text=percent_text(pct),
                    segment_id=seg,
                )
            )
    for p in [*b0.places, *b1.places]:
        places.setdefault(p.ref, p)
    closed_after = {p.ref for p in b1.places if p.kind == "closed_segment"}
    for ref in closed_after:
        places[ref] = places[ref].model_copy(update={"kind": "closed_segment"})
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="comparison",
        scenario_id=b1.scenario_id,
        model=b1.model,
        hours=b1.hours,
        figures=figures,
        places=list(places.values()),
        caveats=list(dict.fromkeys([*b0.caveats, *b1.caveats])),
        labels=sorted({*b0.labels, *b1.labels}),
        compared=(b0.bundle_id, b1.bundle_id),
    )
    session.bundles[bundle.bundle_id] = bundle
    session.register(bundle.bundle_id)
    return bundle.model_dump(mode="json")


# --------------------------------------------------------------------------------------------
# Graph tools: routes, entrances and explanations
# --------------------------------------------------------------------------------------------


class QueryGraph(_Args):
    scenario_id: str
    origin: str = Field(
        description="A segment_id, a place_id from find_places or a confirmed place, or a "
        "point_id the user placed on the map"
    )
    destination: str = Field(description="As origin")


class Explain(_Args):
    bundle_id: str = Field(description="bundle_id of a run_prediction result")
    segment_id: str = Field(description="A segment with figures in that run")
    hour: dt.datetime = Field(
        description="One of the run's hours, local clock, e.g. 2026-12-05T18:00"
    )


def add_entrance(session: Session, s: Scenario, point_id: str) -> dict[str, Any]:
    """edit_graph's add_entrance: a pending entrance at a point the user confirmed."""
    p = session.places.get(point_id)
    if p is None or not p.get("confirmed") or p.get("point") is None:
        raise ToolError(
            f"{point_id} isn't a point the user confirmed on the map. An entrance goes only "
            "where the user places it: ask them to put it on the map, then use its point_id."
        )
    ref = session.new_id("entrance")
    try:
        prev = session.runtime.entrance_preview(s.edits, tuple(p["point"]), ref)
    except (ValueError, LookupError) as e:
        raise ToolError(
            f"{e}. Ask the user to place the entrance nearer a walkable path."
        ) from None
    summary = (
        f"Add an entrance at {p['label']} (the point placed on the map), joined to "
        f"{prev['joins_label']} by a new path of about {distance_text(prev['link_m'])}"
        + (", splitting that path in two" if prev["split"] else "")
    )
    change = Change(
        change_id=session.new_id("chg"),
        kind="add_entrance",
        summary=summary,
        payload={"point": list(p["point"]), "label": p["label"], "ref": ref},
    )
    return _proposed(session, s, change)


def add_path(
    session: Session, s: Scenario, line_id: str | None, candidate_id: str | None
) -> dict[str, Any]:
    """edit_graph's add_path: a pending path along a line the user drew on the map, or along
    a detected path the user picked there. A detected path is a model candidate: it is added
    only through this pending change, which the user confirms."""
    rt = session.runtime
    p = session.places.get(line_id if line_id is not None else candidate_id or "")
    if line_id is not None and (
        p is None or not p.get("confirmed") or p.get("line") is None
    ):
        raise ToolError(
            f"{line_id} isn't a line the user drew on the map. A path goes only where "
            "the user draws it: ask them to draw it, then use its line_id."
        )
    # A detected path the user picked can arrive as either id.
    cid = (p or {}).get("candidate_id") or candidate_id
    if cid is None:
        line, label = p["line"], p["label"]
        what = "the line drawn on the map"
        if label != "drawn path":
            what = f"{label} ({what})"
    else:
        line = p["line"] if p and p.get("line") else rt.detected_line(cid)
        if line is None:
            raise ToolError(f"{cid} isn't a detected path at this site")
        label = p["label"] if p else f"detected path {cid}"
        what = f"{label} (found in aerial imagery, not checked on the ground)"
    ref = session.new_id("path")
    try:
        prev = rt.path_preview(s.edits, [tuple(x) for x in line], ref)
    except (ValueError, LookupError) as e:
        raise ToolError(
            f"{e}. Ask the user to redraw the path so its ends meet walkable paths."
        ) from None
    change = Change(
        change_id=session.new_id("chg"),
        kind="add_path",
        summary=path_summary(what, prev),
        payload={
            "line": [list(x) for x in line],
            "label": label,
            "ref": ref,
            "candidate_id": cid,
        },
    )
    return _proposed(session, s, change)


def path_summary(what: str, prev: dict[str, Any]) -> str:
    """'Add <what>, about 45 m long, from <end> to <end>', from a path preview."""

    def end(x: dict[str, Any]) -> str:
        if x["joins"] is None:
            return "a dead end (no walkable path within reach)"
        return x["joins_label"] + (", splitting it" if x["split"] else "")

    a, b = prev["ends"]
    return (
        f"Add a path along {what}, about {distance_text(prev['length_m'])} long, "
        f"from {end(a)}{',' if a['split'] else ''} to {end(b)}"
    )


def path_caveats(s: Scenario, labels: list[str]) -> list[str]:
    """The caveats a run under added paths carries; adds its labels."""
    if not s.paths():
        return []
    labels.append("path")
    out = [PATH_CAVEAT]
    if any(e.candidate_id for e in s.paths()):
        out.append(DETECTED_PATH_CAVEAT)
        labels.append("detected_path")
    return out


def _endpoint(session: Session, ref: str) -> tuple[dict[str, Any], PlaceRef]:
    """A route endpoint for the runtime, and how a bundle names it."""
    if ref in session.places:
        p = session.places[ref]
        if p.get("point") is None:
            raise ToolError(
                f"{ref} has no point on the map; ask the user to confirm where it is"
            )
        return {"point": tuple(p["point"])}, PlaceRef(
            ref=ref, label=p["label"], kind="place"
        )
    kind = "new_segment" if is_new_id(ref) else "segment"
    if kind == "segment" and not session.runtime.has_segment(ref):
        raise ToolError(f"{ref} isn't a segment or a place this session knows")
    label = session.runtime.segment_label(ref)
    return {"segment_id": ref}, PlaceRef(ref=ref, label=label, kind=kind)


def _streets(rt: Runtime, segment_ids: list[str]) -> list[tuple[str, str]]:
    """(name, first segment id) of the named streets along a route, in order, each once."""
    out: dict[str, str] = {}
    for seg in segment_ids:
        name = rt.segment_name(seg)
        if name and name not in out:
            out[name] = seg
    return list(out.items())


def _route_figures(r: dict[str, Any], suffix: str = "") -> list[Figure]:
    m, speed = r["length_m"], r["speed_mps"]
    return [
        Figure(key=f"route_m{suffix}", value=m, unit="metres", text=distance_text(m)),
        Figure(
            key=f"walk_min{suffix}",
            value=m / speed / 60.0,
            unit="minutes",
            text=minutes_text(m / speed / 60.0),
        ),
    ]


def query_graph(session: Session, a: QueryGraph) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
    if a.origin == a.destination:
        raise ToolError("the origin and destination are the same; give two places")
    o, o_ref = _endpoint(session, a.origin)
    d, d_ref = _endpoint(session, a.destination)
    rt = session.runtime
    try:
        here = rt.route(s.edits, o, d)
        base = rt.route([], o, d) if s.edits else None
    except (ValueError, LookupError) as e:
        raise ToolError(str(e)) from None
    speed = here["speed_mps"]
    figures: list[Figure] = []
    caveats = [route_caveat(speed)]
    if here["connected"]:
        figures += _route_figures(here)
    elif here["connected"] is False:
        caveats.append(
            f"There is no walking route between {o_ref.label} and {d_ref.label} on the "
            "mapped network under this scenario."
        )
    else:
        caveats.append(
            "One of the two places isn't on this scenario's walking network (a closed "
            "segment with no open path left at its ends)."
        )
    if base is not None and base["connected"]:
        figures += _route_figures(base, ":unedited")
        if here["connected"]:
            diff = here["length_m"] - base["length_m"]
            if abs(diff) >= 1.0:
                name = "detour" if diff > 0 else "shortcut"
                figures += [
                    Figure(
                        key=f"{name}_m",
                        value=abs(diff),
                        unit="metres",
                        text=distance_text(abs(diff)),
                    ),
                    Figure(
                        key=f"{name}_min",
                        value=abs(diff) / speed / 60.0,
                        unit="minutes",
                        text=minutes_text(abs(diff) / speed / 60.0),
                    ),
                ]
    segs = here["segment_ids"]
    segs_base = base["segment_ids"] if base is not None else []
    places = {o_ref.ref: o_ref, d_ref.ref: d_ref}
    for name, seg in _streets(rt, segs) + _streets(rt, segs_base):
        places.setdefault(
            f"street:{name}", PlaceRef(ref=seg, label=name, kind="street")
        )
    closed = s.closed()
    for seg in segs_base:
        if seg in closed and seg not in places:
            places[seg] = PlaceRef(
                ref=seg, label=rt.segment_label(seg), kind="closed_segment"
            )
    for seg in segs:
        if is_new_id(seg) and seg not in places:
            places[seg] = PlaceRef(
                ref=seg, label=rt.segment_label(seg), kind="new_segment"
            )
    labels = ["route"]
    if s.closed():
        labels.append("closure")
    if s.entrances():
        labels.append("entrance")
    if s.paths():
        labels.append("path")
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="route",
        scenario_id=s.scenario_id,
        model="walking network (OpenStreetMap)",
        hours=[],
        figures=figures,
        places=list(places.values()),
        caveats=caveats,
        labels=labels,
        detail={
            "connected": here["connected"],
            "connected_unedited": base["connected"] if base is not None else None,
            "origin": {**o_ref.model_dump(), "snap_m": here["snap_m"][0]},
            "destination": {**d_ref.model_dump(), "snap_m": here["snap_m"][1]},
            "segment_ids": segs,
            "segment_ids_unedited": segs_base,
            "streets": [n for n, _ in _streets(rt, segs)],
            "streets_unedited": [n for n, _ in _streets(rt, segs_base)],
            "speed_mps": speed,
        },
    )
    session.bundles[bundle.bundle_id] = bundle
    session.register(bundle.bundle_id, *segs, *segs_base)
    return bundle.model_dump(mode="json")


def explain(session: Session, a: Explain) -> dict[str, Any]:
    from src.agents import explain as ex

    b = session.bundles[a.bundle_id]
    if b.kind != "prediction":
        raise ToolError(
            "explain takes a run_prediction result; comparisons and routes aren't model runs"
        )
    hour = pd.Timestamp(a.hour).tz_localize(None).floor("h")
    if hour not in {pd.Timestamp(h) for h in b.hours}:
        raise ToolError(
            f"{hour.isoformat()} isn't one of the run's hours ({b.hours[0]} to "
            f"{b.hours[-1]}); pick one of them"
        )
    if a.segment_id not in {f.segment_id for f in b.figures if f.segment_id}:
        raise ToolError(
            f"{a.segment_id} has no prediction in {b.bundle_id} (closed, or not in that run)"
        )
    edits = session.run_edits.get(b.bundle_id)
    if edits is None:
        raise ToolError(f"{b.bundle_id} can't be explained: its inputs weren't kept")
    rt = session.runtime
    try:
        x = rt.explain(edits, a.segment_id, hour)
    except NotImplementedError as e:
        raise ToolError(str(e)) from None
    groups = ex.group(x["columns"], x["contributions"], x["values"])
    seg, h = a.segment_id, hour.isoformat()
    average = math.exp(x["bias"])
    figures = [
        Figure(
            key=f"prediction:{seg}",
            value=x["predicted"],
            unit="people per hour",
            text=count_text(x["predicted"]),
            segment_id=seg,
            hour=h,
        ),
        Figure(
            key="model_average",
            value=average,
            unit="people per hour",
            text=count_text(average),
        ),
        *(
            Figure(
                key=f"effect:{g['key']}",
                value=g["effect_pct"],
                unit="percent",
                text=effect_text(g["log"]),
                segment_id=seg,
                hour=h,
            )
            for g in groups
        ),
    ]
    caveats = [EXPLAIN_CAVEAT]
    labels = ["explanation"]
    if any(g["amenity"] and abs(g["effect_pct"]) >= 1 for g in groups):
        caveats.append(AMENITY_CAVEAT)
        labels.append("amenity")
    if edits:
        caveats.append(
            "The run keeps the number of trips fixed around the scenario's edits by scaling "
            "the segments near them; this explains the model's own prediction for the hour, "
            "before that scaling."
        )
    kind = "new_segment" if is_new_id(seg) else "segment"
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="explanation",
        scenario_id=b.scenario_id,
        model=b.model,
        hours=[h],
        figures=figures,
        places=[PlaceRef(ref=seg, label=rt.segment_label(seg), kind=kind)],
        caveats=caveats,
        labels=labels,
        detail={
            "explains": b.bundle_id,
            "segment_id": seg,
            "hour": h,
            "families": [
                {
                    "key": g["key"],
                    "name": g["name"],
                    "amenity": g["amenity"],
                    "effect_pct": g["effect_pct"],
                    "features": g["features"],
                }
                for g in groups
            ],
        },
    )
    session.bundles[bundle.bundle_id] = bundle
    session.register(bundle.bundle_id)
    return bundle.model_dump(mode="json")


@dataclass(frozen=True)
class Tool:
    fn: Callable[[Session, Any], dict[str, Any]]
    args: type[_Args]
    description: str
    runs_model: bool = False
    # Offered to the model only while this returns True (e.g. a config flag).
    enabled: Callable[[], bool] | None = None

    def on(self) -> bool:
        return self.enabled is None or self.enabled()


TOOLS: dict[str, Tool] = {
    "get_scenario": Tool(
        get_scenario,
        GetScenario,
        "The scenario: event, closures, entrances, added paths, adjustments, pending "
        "changes.",
    ),
    "find_places": Tool(
        find_places,
        FindPlaces,
        "Candidate map objects for a place the user mentioned, for the user to confirm on "
        "the map. Never pick one yourself.",
    ),
    "edit_graph": Tool(
        edit_graph,
        EditGraph,
        "Propose closing or reopening segments, adding an entrance (a new walking link) "
        "at a point the user confirmed on the map (point_id), or adding a path along a line "
        "the user drew (line_id) or a detected path the user picked on the map "
        "(candidate_id). Use only IDs from earlier results or the user's map picks; never "
        "place an entrance or a path yourself. The user confirms before anything changes.",
    ),
    "set_event_fields": Tool(
        set_event_fields,
        SetEventFields,
        "Propose event details the user just gave, quoting their words as evidence.",
    ),
    "propose_adjustment": Tool(
        propose_adjustment,
        ProposeAdjustment,
        "Draft a local-knowledge adjustment from the user's statement. The user picks its "
        "strength; you never do.",
    ),
    "run_prediction": Tool(
        run_prediction,
        RunPrediction,
        "Predicted passersby per hour on segments, for the scenario's confirmed changes.",
        runs_model=True,
    ),
    "run_walkers": Tool(
        run_walkers,
        RunWalkers,
        "Forecast the confirmed event's own crowd walking to and from the venue: walkers "
        "per segment and hour, plus the background. Needs the venue, gates, crowd size, "
        "times and arrival shares confirmed. Planning guidance, never a crowd-safety "
        "assessment.",
        runs_model=True,
        enabled=lambda: fw.walkers_enabled(),
    ),
    "compare": Tool(
        compare,
        Compare,
        "Differences between two run_prediction results for the same hours.",
    ),
    "query_graph": Tool(
        query_graph,
        QueryGraph,
        "The walking route between two places this session knows (segment IDs, "
        "find_places results, confirmed places or map points) under the scenario's "
        "confirmed closures and entrances: length, walking time, the streets it uses, "
        "whether they're connected, and the detour the edits cause. Say route numbers and "
        "network facts only from its figures.",
    ),
    "explain": Tool(
        explain,
        Explain,
        "Why the model predicted what it did for one segment and hour of a run_prediction "
        "result: each feature family's effect, as figure text. The effects describe the "
        "model, not causes.",
    ),
}


ID_FIELDS = (
    "scenario_id",
    "before",
    "after",
    "bundle_id",
    "segment_id",
    "point_id",
    "line_id",
    "candidate_id",
    "origin",
    "destination",
)


def ids_in(name: str, a: _Args) -> list[str]:
    """Every ID in a call's arguments, for the known-ID check."""
    out = [v for k in ID_FIELDS if (v := getattr(a, k, None))]
    return out + list(getattr(a, "segment_ids", []) or [])


def call(session: Session, name: str, args: dict[str, Any]) -> ToolResult:
    """Run one tool call from the model, with every check, and log it."""
    result = _call(session, name, args)
    session.log.append(
        {"tool": name, "args": args, "ok": result.ok, "error": result.error}
    )
    return result


def _call(session: Session, name: str, args: dict[str, Any]) -> ToolResult:
    if name not in TOOLS:
        return ToolResult(tool=name, ok=False, error=f"no tool called {name!r}")
    if session.calls >= session.max_calls:
        return ToolResult(
            tool=name,
            ok=False,
            error=f"this turn's {session.max_calls} tool calls are used up",
        )
    session.calls += 1
    tool = TOOLS[name]
    if not tool.on():
        return ToolResult(
            tool=name,
            ok=False,
            error=f"{name} is turned off here; answer without it",
        )
    if tool.runs_model:
        # The model's runs are budgeted per turn; runs the user asks for in the UI aren't.
        if session.runs >= session.max_runs:
            return ToolResult(
                tool=name,
                ok=False,
                error=f"this turn's {session.max_runs} model runs are used up",
            )
        session.runs += 1
    try:
        a = tool.args.model_validate(args, context={"text": session.text})
    except ValidationError as e:
        reasons = "; ".join(
            f"{'.'.join(map(str, x['loc'])) or 'arguments'}: {x['msg']}"
            for x in e.errors()
        )
        return ToolResult(tool=name, ok=False, error=reasons)
    unknown = [i for i in ids_in(name, a) if i not in session.known_ids]
    if unknown:
        return ToolResult(
            tool=name,
            ok=False,
            error=f"unknown IDs {unknown}: use only IDs from earlier results or the "
            "user's map picks",
        )
    try:
        return ToolResult(tool=name, ok=True, data=tool.fn(session, a))
    except ToolError as e:
        return ToolResult(tool=name, ok=False, error=str(e))


def declarations() -> list[dict[str, Any]]:
    """Function declarations for the model (google-genai `parameters_json_schema`)."""
    out = []
    for name, tool in TOOLS.items():
        if not tool.on():
            continue
        schema = tool.args.model_json_schema()
        if "Source" in schema.get("$defs", {}):
            schema = text_only_schema(schema)
        out.append(
            {
                "name": name,
                "description": tool.description,
                "parameters_json_schema": schema,
            }
        )
    return out

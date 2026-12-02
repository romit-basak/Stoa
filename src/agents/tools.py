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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.agents import forecast_walkers as fw
from src.agents.adjustment_spec import AdjustmentExtraction, AdjustmentSpec
from src.agents.bundle import (
    CLOSURE_CAVEAT,
    PLANNING_CAVEAT,
    Bundle,
    Figure,
    PlaceRef,
    count_text,
    percent_text,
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
    ) -> pd.DataFrame:
        """segment_id, hour (naive local), predicted, lower, upper for every open segment."""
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
    _next: int = 0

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
        return s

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
    action: Literal["close", "reopen"]
    segment_ids: list[str] = Field(min_length=1, max_length=MAX_SEGMENTS)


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
        "adjustments": [
            {"statement": x.statement, "strength": x.strength} for x in s.adjustments
        ],
        "pending_changes": [
            {"change_id": c.change_id, "kind": c.kind, "summary": c.summary}
            for c in s.pending()
        ],
    }


def find_places(session: Session, a: FindPlaces) -> dict[str, Any]:
    cands = session.runtime.find_places(a.query)
    return {
        "candidates": cands,
        "note": "The user confirms one on the map; nothing is applied until then.",
    }


def edit_graph(session: Session, a: EditGraph) -> dict[str, Any]:
    s = _scenario(session, a.scenario_id)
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
    if a.to_hour <= a.from_hour:
        raise ToolError("to_hour must be after from_hour")
    s = _scenario(session, a.scenario_id)
    start = pd.Timestamp(a.date)
    hours = [start + pd.Timedelta(hours=h) for h in range(a.from_hour, a.to_hour)]
    closed = s.closed()
    open_ids = [x for x in a.segment_ids if x not in closed]
    pred = (
        session.runtime.predict(s.edits, open_ids, hours)
        if open_ids
        else pd.DataFrame(columns=["segment_id", "hour", "predicted", "lower", "upper"])
    )
    rt = session.runtime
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
        ]
        places.append(PlaceRef(ref=seg, label=rt.segment_label(seg), kind="segment"))
    places += [
        PlaceRef(ref=x, label=rt.segment_label(x), kind="closed_segment")
        for x in a.segment_ids
        if x in closed
    ]
    caveats = [PLANNING_CAVEAT]
    labels = []
    if s.edits:
        caveats.append(CLOSURE_CAVEAT)
        labels.append("closure")
    if s.adjustments:
        # The effect table isn't derived yet (configs/agents.yaml adjustments.effects).
        caveats.append(
            "Local-knowledge adjustments aren't applied to these numbers yet."
        )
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
    try:
        result = rt.forecast_walkers(spec, s.edits, today())
    except ValueError as e:  # CapacityMissing, no parking for a car share, no route
        raise ToolError(f"the walkers can't run: {e}") from None
    closed = s.closed()
    if a.segment_ids:
        ids = [x for x in a.segment_ids if x not in closed]
    else:
        ids = top_segments(
            result.hourly, int(fw.walkers_config().get("report_segments", 10)), closed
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
        adjustments=bool(s.adjustments),
    )
    bundle = Bundle(
        bundle_id=session.new_id("res"),
        kind="forecast",
        scenario_id=s.scenario_id,
        model=f"forecast mode walkers; background {rt.model_label}",
        **parts,
    )
    session.bundles[bundle.bundle_id] = bundle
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
        "The scenario: event, closures, adjustments, pending changes.",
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
        "Propose closing or reopening segments. Use only segment IDs from earlier results "
        "or the user's map picks. The user confirms before anything changes.",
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
}


def ids_in(name: str, a: _Args) -> list[str]:
    """Every ID in a call's arguments, for the known-ID check."""
    out = [v for k in ("scenario_id", "before", "after") if (v := getattr(a, k, None))]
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

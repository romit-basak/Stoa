"""The event spec: what the intake agent extracts from a planner's description of an event.

There are two shapes (docs/agents/llm_agents.md, "Event spec"):
- `EventExtraction` is what the model returns. Every field is optional, places are queries
  (never coordinates or IDs), times may be relative ("90 minutes before"), and it has no `site`,
  because the site comes from the map the user is working on.
- `EventSpec` is the stored spec: the site, the user's text, and places the user confirms on the
  map. Code fills labelled defaults and resolves relative times; the model does no arithmetic
  (core rule 1).

Both check that every `user_text` value has its evidence in the user's text (core rule 3).
"""

from __future__ import annotations

import datetime as dt
from functools import cache
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from src.agents.fields import (
    Source,
    Sourced,
    check_evidence,
    check_user_text_only,
    evidence_errors,
)
from src.agents.places import ConfirmedPlace, Place, PlaceQuery
from src.ingest.common import REPO_ROOT

Mode = Literal["walk", "train", "tram", "bus", "car", "rideshare", "bike"]
Weekday = Literal[
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
]
WEEKDAYS: tuple[str, ...] = Weekday.__args__  # type: ignore[attr-defined]

PLACE_FIELDS = ("venue",)
PLACE_LIST_FIELDS = (
    "gates",
    "parking",
    "rideshare",
    "closures",
    "barriers",
    "fan_zones",
    "vendors",
)


@cache
def agents_config() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "agents.yaml") as f:
        return yaml.safe_load(f)


@cache
def kind_hours() -> dict[str, float]:
    """Event kinds and their default length in hours (configs/features.yaml, events)."""
    with open(REPO_ROOT / "configs" / "features.yaml") as f:
        return dict(yaml.safe_load(f)["events"]["default_hours"])


class RelativeTime(BaseModel):
    """A time given relative to the event ("gates open 90 minutes before"). Code resolves it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    minutes: int = Field(gt=0, le=24 * 60)
    direction: Literal["before", "after"]
    anchor: Literal["start", "end"]


class RelativeDate(BaseModel):
    """A date given relative to today. Code resolves it from the session's date.

    `weekday` means the next one from today (today counts). Wording like "next Saturday" is
    ambiguous between this week and the next, so the agent asks instead of filling it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    day: Literal["today", "tomorrow", "weekday"]
    weekday: Weekday | None = None

    @model_validator(mode="after")
    def _weekday_only_for_weekday(self) -> RelativeDate:
        if (self.day == "weekday") != (self.weekday is not None):
            raise ValueError("give `weekday` exactly when day is 'weekday'")
        return self


def _local_clock(t: dt.time) -> dt.time:
    if t.tzinfo is not None:
        raise ValueError(
            "give the local clock time (e.g. 19:25), without a UTC offset or Z"
        )
    return t


# Times are the site's local clock, as the user says them; a UTC offset is refused, not
# converted, because the model has no business converting times.
# The schema says HH:MM with no offset. Pydantic's default for a time is JSON Schema's
# `format: time`, which requires an offset, and Gemini then invents one (it sent 19:25-08:00
# for a Melbourne game).
LocalTime = Annotated[
    dt.time,
    AfterValidator(_local_clock),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$",
            "description": "Local clock time at the venue, 24-hour HH:MM, no offset",
        }
    ),
]
TimeRef = LocalTime | RelativeTime
DateRef = dt.date | RelativeDate
Crowd = int | Literal["sellout"]
# The kinds with a default length (configs/features.yaml, events.default_hours), as an enum so
# the schema handed to the model lists them.
Kind = Literal[tuple(kind_hours())]  # type: ignore[valid-type]


def _check_shares(
    v: Sourced[dict[Mode, float]] | None,
) -> Sourced[dict[Mode, float]] | None:
    if v is None:
        return v
    if any(not 0 <= s <= 1 for s in v.value.values()):
        raise ValueError("each arrival share must be between 0 and 1")
    if sum(v.value.values()) > 1 + 1e-6:
        raise ValueError("arrival shares add up to more than 1")
    return v


class EventExtraction(BaseModel):
    """What the model returns for an event description. Validate with context={'text': ...}."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Sourced[Kind] | None = None
    venue: Sourced[PlaceQuery] | None = None
    date: Sourced[DateRef] | None = None
    gates_open: Sourced[TimeRef] | None = None
    start: Sourced[TimeRef] | None = None
    end: Sourced[TimeRef] | None = None
    expected_crowd: Sourced[Crowd] | None = None
    gates: list[Sourced[PlaceQuery]] = []
    arrival_modes: Sourced[dict[Mode, float]] | None = None
    parking: list[Sourced[PlaceQuery]] = []
    rideshare: list[Sourced[PlaceQuery]] = []
    closures: list[Sourced[PlaceQuery]] = []
    barriers: list[Sourced[PlaceQuery]] = []
    fan_zones: list[Sourced[PlaceQuery]] = []
    vendors: list[Sourced[PlaceQuery]] = []

    @field_validator("arrival_modes")
    @classmethod
    def _shares(
        cls, v: Sourced[dict[Mode, float]] | None
    ) -> Sourced[dict[Mode, float]] | None:
        return _check_shares(v)

    @model_validator(mode="after")
    def _evidence(self, info: ValidationInfo) -> EventExtraction:
        check_user_text_only(self)
        check_evidence(self, info.context)
        if self.start is not None and isinstance(self.start.value, RelativeTime):
            raise ValueError("start can't be relative to the event itself")
        return self


def _to_place(v: Sourced[PlaceQuery]) -> Sourced[Place]:
    return Sourced[Place](
        value=Place(query=v.value), source=v.source, evidence=v.evidence
    )


class EventSpec(BaseModel):
    """The stored event spec. The site comes from the map; places are confirmed there."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    site: Sourced[str]
    text: str = Field(description="Everything the user typed in this intake, in order")
    kind: Sourced[Kind] | None = None
    venue: Sourced[Place] | None = None
    date: Sourced[DateRef] | None = None
    gates_open: Sourced[TimeRef] | None = None
    start: Sourced[TimeRef] | None = None
    end: Sourced[TimeRef] | None = None
    expected_crowd: Sourced[Crowd] | None = None
    gates: list[Sourced[Place]] = []
    arrival_modes: Sourced[dict[Mode, float]] | None = None
    parking: list[Sourced[Place]] = []
    rideshare: list[Sourced[Place]] = []
    closures: list[Sourced[Place]] = []
    barriers: list[Sourced[Place]] = []
    fan_zones: list[Sourced[Place]] = []
    vendors: list[Sourced[Place]] = []

    @field_validator("arrival_modes")
    @classmethod
    def _shares(
        cls, v: Sourced[dict[Mode, float]] | None
    ) -> Sourced[dict[Mode, float]] | None:
        return _check_shares(v)

    @model_validator(mode="after")
    def _evidence(self) -> EventSpec:
        if self.site.source != Source.MAP:
            raise ValueError("the site comes from the map the user is working on")
        errors = evidence_errors(self, self.text)
        if errors:
            raise ValueError("; ".join(errors))
        return self

    @classmethod
    def from_extraction(cls, ex: EventExtraction, site: str, text: str) -> EventSpec:
        """Start a spec from the model's output; places still need confirming on the map."""
        data: dict[str, Any] = {
            name: getattr(ex, name)
            for name in EventExtraction.model_fields
            if name not in PLACE_FIELDS + PLACE_LIST_FIELDS
        }
        for name in PLACE_FIELDS:
            v = getattr(ex, name)
            data[name] = _to_place(v) if v is not None else None
        for name in PLACE_LIST_FIELDS:
            data[name] = [_to_place(v) for v in getattr(ex, name)]
        site_v = Sourced[str](value=site, source=Source.MAP, evidence="the map's site")
        return cls(site=site_v, text=text, **data)

    def merge(self, ex: EventExtraction, text: str) -> EventSpec:
        """Add a later turn: its fields replace earlier ones; list fields are extended."""
        newer = EventSpec.from_extraction(ex, self.site.value, f"{self.text}\n{text}")
        data = self.model_dump(exclude={"text"}) | {"text": newer.text}
        for name in EventExtraction.model_fields:
            v = getattr(newer, name)
            if name in PLACE_LIST_FIELDS:
                data[name] = [*getattr(self, name), *v]
            elif v is not None:
                data[name] = v
        return EventSpec.model_validate(data)

    def confirm(self, field: str, place: ConfirmedPlace, index: int = 0) -> EventSpec:
        """Record the user's confirmation of a place on the map."""
        if field in PLACE_FIELDS:
            old = getattr(self, field)
            if old is None:
                raise ValueError(f"{field} has no place to confirm")
            return self.model_copy(update={field: _confirmed(old, place)})
        if field in PLACE_LIST_FIELDS:
            items = list(getattr(self, field))
            items[index] = _confirmed(items[index], place)
            return self.model_copy(update={field: items})
        raise ValueError(f"{field} isn't a place field")


def _confirmed(v: Sourced[Place], place: ConfirmedPlace) -> Sourced[Place]:
    new = Place(query=v.value.query, confirmed=place)
    return Sourced[Place](value=new, source=v.source, evidence=v.evidence)


def missing(spec: EventSpec, required: list[str] | None = None) -> list[str]:
    """Required fields that are absent, and places not yet confirmed on the map."""
    required = required or agents_config()["event_spec"]["required"]
    out = []
    for name in required:
        v = getattr(spec, name)
        if v is None or v == []:
            out.append(name)
    for name in PLACE_FIELDS:
        v = getattr(spec, name)
        if v is not None and v.value.confirmed is None:
            out.append(f"{name}: confirm on the map")
    for name in PLACE_LIST_FIELDS:
        for i, v in enumerate(getattr(spec, name)):
            if v.value.confirmed is None:
                out.append(f"{name}[{i}]: confirm on the map")
    return out


def with_defaults(spec: EventSpec) -> EventSpec:
    """Fill the optional gaps that have labelled defaults (configs/agents.yaml, event_spec).

    Today that's the end time: start plus the kind's default length, the same assumption the
    event features use for logged events without an end.
    """
    update: dict[str, Any] = {}
    if spec.end is None and spec.start is not None and spec.kind is not None:
        hours = kind_hours()[spec.kind.value]
        rel = RelativeTime(minutes=round(hours * 60), direction="after", anchor="start")
        update["end"] = Sourced[TimeRef](
            value=rel,
            source=Source.DEFAULT,
            evidence=f"configs/features.yaml events.default_hours.{spec.kind.value} ({hours} h)",
        )
    return spec.model_copy(update=update) if update else spec


def default_arrival_modes(
    spec: EventSpec, defaults: dict[str, Any] | None = None
) -> EventSpec:
    """Fill the arrival shares with the site's labelled default, when the user doesn't know.

    Defaults live in configs/agents.yaml (event_spec.arrival_defaults), each with its public
    source. With no default for the site, the spec is returned unchanged and the agent asks.
    """
    if spec.arrival_modes is not None:
        return spec
    if defaults is None:
        defaults = agents_config()["event_spec"].get("arrival_defaults") or {}
    entry = defaults.get(spec.site.value)
    if not entry:
        return spec
    shares = Sourced[dict[Mode, float]](
        value=entry["shares"],
        source=Source.DEFAULT,
        evidence=f"site default for {spec.site.value}: {entry['source']}",
    )
    return spec.model_copy(update={"arrival_modes": _check_shares(shares)})


def resolve_date(ref: DateRef, today: dt.date) -> dt.date:
    if isinstance(ref, dt.date):
        return ref
    if ref.day == "today":
        return today
    if ref.day == "tomorrow":
        return today + dt.timedelta(days=1)
    ahead = (WEEKDAYS.index(ref.weekday) - today.weekday()) % 7
    return today + dt.timedelta(days=ahead)


def resolve_times(spec: EventSpec, today: dt.date) -> dict[str, dt.datetime]:
    """Local datetimes for the event's date and times. Code does all the arithmetic.

    An absolute end or gates time earlier than the start is read as crossing midnight (end) or
    as the same day (gates open before the start).
    """
    if spec.date is None or spec.start is None:
        raise ValueError("resolving times needs the date and the start")
    day = resolve_date(spec.date.value, today)
    start = dt.datetime.combine(day, spec.start.value)  # start is never relative
    out = {"start": start}
    if spec.end is not None:
        out["end"] = _resolve(spec.end.value, day, out, after=start)
    if spec.gates_open is not None:
        out["gates_open"] = _resolve(spec.gates_open.value, day, out, after=None)
    return out


def _resolve(
    ref: TimeRef, day: dt.date, known: dict[str, dt.datetime], after: dt.datetime | None
) -> dt.datetime:
    if isinstance(ref, dt.time):
        t = dt.datetime.combine(day, ref)
        if after is not None and t <= after:
            t += dt.timedelta(days=1)
        return t
    if ref.anchor not in known:
        raise ValueError(f"a time relative to the {ref.anchor} needs the {ref.anchor}")
    sign = -1 if ref.direction == "before" else 1
    return known[ref.anchor] + sign * dt.timedelta(minutes=ref.minutes)

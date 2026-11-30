"""The event spec: what the intake agent extracts from a planner's description of an event.

Every field records where its value came from (core rule 3). `source` is `user_text`,
`default` or `public_data`, and `evidence` is the exact words of the user's text the value came
from, or the name of the default or dataset. Validated with the user's text as context
(`EventSpec.model_validate(data, context={"text": text})`), a `user_text` value whose evidence
isn't in the text is rejected, which catches the model inventing a value.

Places are structured queries, never coordinates (core rules 1 and 4): src.agents.places ranks
the site's places for each one, and the user confirms one on the map.

Relative values are left to code, not the model: `resolve_date` turns a weekday into a date,
and `gates_open_time` turns `gates_open_minutes_before` into a time from `start`.

`site` isn't here: it comes from the map the user is working on, not from the text.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

Source = Literal["user_text", "default", "public_data"]
# The kinds in configs/events.yaml, plus AFL (src.ingest.events) and a catch-all.
EventKind = Literal[
    "afl",
    "cricket",
    "football",
    "basketball",
    "netball",
    "concert",
    "graduation",
    "halloween",
    "other",
]
PlaceKind = Literal["venue", "gate", "station", "stop", "plaza", "street", "any"]
Relation = Literal["north_of", "south_of", "east_of", "west_of", "near"]
WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


class Sourced(BaseModel):
    source: Source
    evidence: str = Field(
        description="The exact words of the user's text this value came from, or the name of "
        "the default or dataset"
    )


class Kind(Sourced):
    value: EventKind


class Day(Sourced):
    value: str = Field(
        pattern=r"^(\d{4}-\d{2}-\d{2}|today|tomorrow|" + "|".join(WEEKDAYS) + ")$",
        description="YYYY-MM-DD, or the weekday, 'today' or 'tomorrow' as the user said it",
    )

    @field_validator("value", mode="before")
    @classmethod
    def _lower(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v


class Clock(Sourced):
    value: str = Field(
        pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="24-hour local time, HH:MM"
    )


class Minutes(Sourced):
    value: int = Field(ge=0, le=24 * 60)


class Crowd(Sourced):
    value: str = Field(
        pattern=r"^(\d+|sellout)$", description="A head count, or 'sellout'"
    )


class PlaceQuery(BaseModel):
    mention: str = Field(description="The user's words for the place")
    kind: PlaceKind = "any"
    relation: Relation | None = None
    anchor: str | None = Field(
        None, description="The place the relation is measured from, usually the venue"
    )


class Place(Sourced):
    value: PlaceQuery


class EventSpec(BaseModel):
    kind: Kind | None = None
    venue: Place | None = None
    date: Day | None = None
    start: Clock | None = None
    end: Clock | None = None
    gates_open: Clock | None = None
    gates_open_minutes_before: Minutes | None = Field(
        None, description="When the user gives gates opening relative to the start"
    )
    expected_crowd: Crowd | None = None
    gates: list[Place] = []
    closures: list[Place] = []

    @model_validator(mode="after")
    def _evidence_in_text(self, info: ValidationInfo) -> EventSpec:
        text = (info.context or {}).get("text")
        if text is None:
            return self
        hay = _norm(text)
        for name, field in self.sourced():
            if field.source != "user_text":
                continue
            if not field.evidence.strip() or _norm(field.evidence) not in hay:
                raise ValueError(
                    f"{name}: evidence {field.evidence!r} is not in the user's text"
                )
        return self

    def sourced(self) -> list[tuple[str, Sourced]]:
        """Every filled field, lists expanded as `gates[0]`."""
        out = []
        for name in type(self).model_fields:
            v = getattr(self, name)
            if isinstance(v, Sourced):
                out.append((name, v))
            elif isinstance(v, list):
                out += [(f"{name}[{i}]", x) for i, x in enumerate(v)]
        return out


REQUIRED = ("kind", "venue", "date", "start", "end", "expected_crowd", "gates")


def missing(spec: EventSpec) -> list[str]:
    """Required fields still to ask for (llm_agents.md, "Event spec")."""
    out = [f for f in REQUIRED if getattr(spec, f) in (None, [])]
    if spec.gates_open is None and spec.gates_open_minutes_before is None:
        out.append("gates_open")
    return out


def resolve_date(value: str, today: date) -> date:
    """A Day value as a date: a weekday is its next occurrence, today included."""
    if value == "today":
        return today
    if value == "tomorrow":
        return today + timedelta(days=1)
    if value in WEEKDAYS:
        return today + timedelta(days=(WEEKDAYS.index(value) - today.weekday()) % 7)
    return date.fromisoformat(value)


def gates_open_time(spec: EventSpec) -> str | None:
    """Gates-open as HH:MM, computed from `start` when it was given relative to it."""
    if spec.gates_open is not None:
        return spec.gates_open.value
    if spec.gates_open_minutes_before is None or spec.start is None:
        return None
    start = datetime.strptime(spec.start.value, "%H:%M")
    return (start - timedelta(minutes=spec.gates_open_minutes_before.value)).strftime(
        "%H:%M"
    )


def _norm(s: str) -> str:
    s = (
        s.casefold()
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )
    return re.sub(r"\s+", " ", s).strip()

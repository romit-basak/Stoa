"""The adjustment spec: a planner's local knowledge as a labelled scenario edit (core rule 11).

"Fans avoid the underpass after dark" becomes: the statement, the places it applies to
(confirmed on the map), when it applies (a fixed vocabulary), and a direction. The strength is
chosen by the user from slight, moderate or strong, so `AdjustmentExtraction`, the shape the model
returns, has no strength field and rejects one. The effect is looked up by code from the level
in a table derived from Melbourne data (configs/agents.yaml, adjustments.effects); neither the
model nor the user sets the number.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from src.agents.event_spec import agents_config
from src.agents.fields import (
    Source,
    Sourced,
    check_evidence,
    check_user_text_only,
    evidence_errors,
    normalise,
)
from src.agents.places import ConfirmedPlace, Place, PlaceQuery

Direction = Literal["fewer", "more"]
Strength = Literal["slight", "moderate", "strong"]


class EffectTableMissing(RuntimeError):
    """No effect sizes are configured yet, so adjustments can't be applied."""


class Conditions(BaseModel):
    """When an adjustment applies. Every condition left out means 'any'."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hours: tuple[int, int] | None = Field(
        None, description="Local hours [from, to), 0-24; from > to wraps past midnight"
    )
    day_type: Literal["weekday", "weekend"] | None = None
    event_phase: Literal["pre", "during", "post"] | None = None
    weather: Literal["rain", "dry", "hot", "cold"] | None = None
    light: Literal["dark", "daylight"] | None = Field(
        None, description="From sun elevation at the site, not from clock time"
    )

    @model_validator(mode="after")
    def _hours(self) -> Conditions:
        if self.hours is not None:
            a, b = self.hours
            if not (0 <= a <= 23 and 1 <= b <= 24) or a == b:
                raise ValueError(
                    "hours must be [from, to) with 0 <= from <= 23, 1 <= to <= 24"
                )
        return self


class AdjustmentExtraction(BaseModel):
    """What the model returns for one local-knowledge statement. Validate with the user's text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    statement: str = Field(min_length=1, description="The user's statement, verbatim")
    places: list[Sourced[PlaceQuery]] = Field(min_length=1)
    conditions: Sourced[Conditions] | None = None
    direction: Sourced[Direction]

    @model_validator(mode="after")
    def _evidence(self, info: ValidationInfo) -> AdjustmentExtraction:
        check_user_text_only(self)
        check_evidence(self, info.context)
        if normalise(self.statement) not in normalise(info.context["text"]):
            raise ValueError("statement must be the user's words, verbatim")
        return self


class AdjustmentSpec(BaseModel):
    """The stored adjustment: places confirmed on the map, strength picked in the UI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    site: Sourced[str]
    text: str
    statement: str
    places: list[Sourced[Place]] = Field(min_length=1)
    conditions: Sourced[Conditions] | None = None
    direction: Sourced[Direction]
    strength: Strength | None = Field(None, description="Picked by the user in the UI")

    @model_validator(mode="after")
    def _evidence(self) -> AdjustmentSpec:
        if self.site.source != Source.MAP:
            raise ValueError("the site comes from the map the user is working on")
        errors = evidence_errors(self, self.text)
        if normalise(self.statement) not in normalise(self.text):
            errors.append("statement must be the user's words, verbatim")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    @classmethod
    def from_extraction(
        cls, ex: AdjustmentExtraction, site: str, text: str
    ) -> AdjustmentSpec:
        places = [
            Sourced[Place](
                value=Place(query=p.value), source=p.source, evidence=p.evidence
            )
            for p in ex.places
        ]
        return cls(
            site=Sourced[str](value=site, source=Source.MAP, evidence="the map's site"),
            text=text,
            statement=ex.statement,
            places=places,
            conditions=ex.conditions,
            direction=ex.direction,
        )

    def confirm(self, index: int, place: ConfirmedPlace) -> AdjustmentSpec:
        items = list(self.places)
        old = items[index]
        new = Place(query=old.value.query, confirmed=place)
        items[index] = Sourced[Place](
            value=new, source=old.source, evidence=old.evidence
        )
        return self.model_copy(update={"places": items})

    def with_strength(self, strength: Strength) -> AdjustmentSpec:
        """The user's choice of level, from the UI."""
        return self.model_copy(update={"strength": strength})

    def segment_ids(self) -> list[str]:
        """Segments the adjustment applies to, once every place is confirmed."""
        if any(p.value.confirmed is None for p in self.places):
            raise ValueError("every place must be confirmed on the map first")
        out: list[str] = []
        for p in self.places:
            out += [s for s in p.value.confirmed.segment_ids if s not in out]
        return out

    def effect(self, table: dict[str, Any] | None = None) -> float:
        """The multiplier on the base prediction, looked up from the level and direction."""
        if self.strength is None:
            raise ValueError("the user hasn't picked a strength yet")
        if table is None:
            table = agents_config()["adjustments"]["effects"]
        if not table:
            raise EffectTableMissing(
                "configs/agents.yaml adjustments.effects is empty: derive it from Melbourne data"
            )
        return float(table[self.direction.value][self.strength])

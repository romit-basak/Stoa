"""The results bundle: everything a narration may say about a run, written by code.

Tools that run a model return a `Bundle`. The LLM narrates from the bundle only, and the
grounding checker (src/agents/grounding.py) matches the narration against it:
- every number must be one of the bundle's figures, as its `text` (the template's rounding)
  or its exact `value`;
- every place must be one of the bundle's places, by its `label`;
- every caveat in `caveats` must appear, and the bundle's `labels` say which kinds of claim
  need which wording (core rules 7, 8 and 11).

The template narration (src/agents/narrate.py) is built from the same bundle, so a blocked
narration falls back to the same numbers.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Unit = Literal["people per hour", "people", "percent"]
BundleKind = Literal["prediction", "comparison"]

PLANNING_CAVEAT = (
    "Planning guidance: predicted passersby, not a crowd-safety assessment."
)
CLOSURE_CAVEAT = (
    "Closed segments are cut from the walking network. The number of trips in the area the "
    "closure affects is kept fixed (an assumption), so the total doesn't change; the model "
    "decides how they spread over the remaining streets. Treat the changes as estimates."
)

ADJUSTMENTS_NOT_DERIVED = (
    "Local-knowledge adjustments aren't applied to these numbers: their sizes haven't been "
    "derived from data yet."
)


def adjustment_caveat(
    statement: str, strength: str, effect_text: str, conditional: bool
) -> str:
    """What the narration must say about an adjustment applied to a run (core rule 11)."""
    when = " in the hours its conditions hold" if conditional else ""
    return (
        f'The adjusted figures include your statement "{statement}" at {strength} '
        f"strength: {effect_text} on the segments confirmed for it{when}. This is an assumption "
        "from local knowledge, sized from how far Melbourne places differ from the model's "
        "predictions; the base figures are the model's own prediction."
    )


def adjustment_not_applied(statement: str, reason: str) -> str:
    return f'Your statement "{statement}" isn\'t applied to these numbers: {reason}.'


def round_count(x: float) -> int:
    """The template's rounding for counts: whole numbers under 20, then tens, then hundreds."""
    if abs(x) < 20:
        return round(x)
    if abs(x) < 1000:
        return int(round(x, -1))
    return int(round(x, -2))


def count_text(x: float) -> str:
    return f"{round_count(x):,}"


def percent_text(x: float) -> str:
    return f"{x:+.0f}%"


class Figure(BaseModel):
    """One number the narration may use."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(
        description="What it is, e.g. 'peak:12345-0', 'total:12345-0' or "
        "'adjusted_total:12345-0'"
    )
    value: float
    unit: Unit
    text: str = Field(description="How the template writes it, e.g. '1,200' or '+15%'")
    segment_id: str | None = None
    hour: str | None = Field(None, description="Local clock hour, ISO, when per hour")


class PlaceRef(BaseModel):
    """A place the narration may name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ref: str = Field(description="segment_id, or the confirmed place's id")
    label: str
    kind: Literal["segment", "closed_segment", "place"]


class Bundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    bundle_id: str
    kind: BundleKind
    scenario_id: str
    model: str = Field(
        description="The model that made the numbers, e.g. 'stoa-flow-rich v4'"
    )
    hours: list[str] = Field(description="Local clock hours covered, ISO")
    figures: list[Figure]
    places: list[PlaceRef]
    caveats: list[str] = Field(description="Text the narration must include")
    labels: list[str] = Field(
        default=[],
        description="What the bundle contains that needs labelled wording: 'closure', "
        "'adjustment', 'event_forecast'",
    )
    compared: tuple[str, str] | None = Field(
        None, description="For a comparison, the two bundles compared (a, b)"
    )

    def figure(self, key: str) -> Figure:
        for f in self.figures:
            if f.key == key:
                return f
        raise KeyError(key)

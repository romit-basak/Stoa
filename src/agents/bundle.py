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

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Unit = Literal["people per hour", "people", "percent", "metres", "minutes"]
BundleKind = Literal["prediction", "comparison", "route", "explanation", "forecast"]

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


ENTRANCE_CAVEAT = (
    "An added entrance is a new walking link from the point confirmed on the map to the "
    "nearest path. Its features and the network features around it are recomputed; it adds "
    "no destination of its own (the model doesn't know what's behind it). The number of trips "
    "in the area it affects is kept fixed (an assumption): it changes how people spread, not "
    "how many come. Treat the changes as estimates."
)
PATH_CAVEAT = (
    "An added path is a new walking segment along the line confirmed on the map, joined to "
    "the network at its ends. Its features and the network features around it are "
    "recomputed; its surroundings, surface and lighting are copied from the path its nearer "
    "end joins, and its width is unknown. It adds no destination of its own. The number of "
    "trips in the area it affects is kept fixed (an assumption): it changes how people "
    "spread, not how many come. Treat the changes as estimates."
)
DETECTED_PATH_CAVEAT = (
    "A detected path is a model candidate from aerial imagery that a planner confirmed. The "
    "detection is not validated on the ground, and the flow model never saw detected paths "
    "in training."
)
EXPLAIN_CAVEAT = (
    "These effects describe how the model arrived at its number, not what makes people walk "
    "there. Each is relative to the model's average prediction, and they multiply: the "
    "average times every effect gives the model's prediction for this hour."
)
AMENITY_CAVEAT = (
    "Shops, cafés and businesses locate where foot traffic already is, so their effect partly "
    "reflects the traffic rather than causing it."
)


def route_caveat(speed_mps: float) -> str:
    return (
        "Walking routes follow the mapped walking network, shortest by distance, under the "
        f"scenario's confirmed edits. Times assume {speed_mps:g} m/s and no waiting at "
        "crossings."
    )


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


def round_distance(m: float) -> float:
    """Metres as the template says them: whole under 10, fives under 100, tens under 1,000,
    then hundreds (said in km)."""
    a = abs(m)
    if a < 10:
        return float(round(m))
    if a < 100:
        return 5.0 * round(m / 5)
    if a < 1000:
        return 10.0 * round(m / 10)
    return 100.0 * round(m / 100)


def distance_text(m: float) -> str:
    """'8 m', '45 m', '120 m', '1.4 km'."""
    r = round_distance(m)
    if abs(r) < 1000:
        return f"{r:.0f} m"
    return f"{r / 1000:.1f} km"


def minutes_text(minutes: float) -> str:
    """'under a minute', '1 min', '9 min', '1 h 20 min'."""
    if abs(minutes) < 0.5:
        return "under a minute"
    m = round(abs(minutes))
    sign = "-" if minutes < 0 else ""
    if m < 60:
        return f"{sign}{m} min"
    return f"{sign}{m // 60} h {m % 60} min" if m % 60 else f"{sign}{m // 60} h"


def effect_text(log_contribution: float) -> str:
    """A contribution on the model's log scale as words: 'raised the prediction about 30%'.

    The flow model's mean is Poisson (log link): the prediction is exp(average + the sum of
    the contributions), so a contribution c multiplies the prediction by exp(c).
    """
    factor = math.exp(log_contribution)
    pct = 100.0 * (factor - 1.0)
    if abs(pct) < 1:
        return "barely changed the prediction (under 1%)"
    if factor >= 2:
        x = f"{factor:.1f}" if factor < 10 else f"{factor:.0f}"
        return f"multiplied the prediction by about {x}"
    a = abs(pct)
    r = round(a) if a < 10 else 5 * round(a / 5)
    verb = "raised" if pct > 0 else "lowered"
    return f"{verb} the prediction about {r:.0f}%"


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
    kind: Literal["segment", "closed_segment", "new_segment", "place", "street"]


class Bundle(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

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
        "'adjustment', 'event_forecast', 'forecast' (run_walkers)",
    )
    compared: tuple[str, str] | None = Field(
        None, description="For a comparison, the two bundles compared (a, b)"
    )
    detail: dict[str, Any] | None = Field(
        None,
        description="Structured content with no numbers to narrate: a route's segments, an "
        "explanation's features",
    )
    # A walker forecast's routes in walking order with their 5-minute starts
    # (src/agents/forecast_walkers.py ForecastRoutes), for the chokepoint microsimulation.
    # Code only: never serialised, so neither the narration nor the UI sees it.
    forecast_routes: Any = Field(None, exclude=True, repr=False)

    def figure(self, key: str) -> Figure:
        for f in self.figures:
            if f.key == key:
                return f
        raise KeyError(key)

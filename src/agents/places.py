"""Place references: what the model may say about a place, and what the user confirms on the map.

The model never writes coordinates or IDs (core rules 1 and 4). It writes a `PlaceQuery`: the
user's words, the kind of place, and optionally a relation to an anchor ("the gate to the north"
is kind `gate`, relation `north_of`, anchor `venue`). Code turns the query into ranked candidates
from the site's gazetteer, and the user confirms one on the map, which fills `confirmed`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PlaceKind = Literal[
    "venue",
    "gate",
    "entrance",
    "street",
    "segment",
    "station",
    "stop",
    "plaza",
    "bridge",
    "car_park",
    "landmark",
    "point",
]
Relation = Literal[
    "north_of", "south_of", "east_of", "west_of", "near", "between", "along"
]


class PlaceQuery(BaseModel):
    """A place as the user named it. The only place shape the model can produce."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mention: str = Field(
        min_length=1, description="The user's words for the place, verbatim"
    )
    kind: PlaceKind | None = None
    relation: Relation | None = None
    anchor: str | None = Field(
        None,
        description="What the relation is measured from: 'venue' or another mention",
    )
    anchor2: str | None = Field(
        None, description="The second anchor, for 'between' only"
    )

    @model_validator(mode="after")
    def _relation_needs_anchor(self) -> PlaceQuery:
        if self.relation and not self.anchor:
            raise ValueError(f"relation {self.relation!r} needs an anchor")
        if (self.relation == "between") != (self.anchor2 is not None):
            raise ValueError(
                "'between' takes two anchors, and only 'between' takes anchor2"
            )
        return self


class ConfirmedPlace(BaseModel):
    """What the user confirmed on the map. Set by the UI, never by the model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    osm: str | None = Field(None, pattern=r"^(node|way|relation)/\d+$")
    segment_ids: tuple[str, ...] = ()
    point: tuple[float, float] | None = Field(
        None, description="lon, lat of a map click"
    )
    role: Literal["entry", "exit", "both"] | None = Field(
        None,
        description="Gates only: used on arrival (entry), departure (exit) or both; "
        "left out means both",
    )

    @model_validator(mode="after")
    def _has_location(self) -> ConfirmedPlace:
        if not (self.osm or self.segment_ids or self.point):
            raise ValueError(
                "a confirmed place needs an OSM object, segments or a map point"
            )
        return self


class Place(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: PlaceQuery
    confirmed: ConfirmedPlace | None = None

"""Venue capacities from public data, so "it's a sellout" becomes a crowd size (core rules 1 and 3).

The capacities live in the `venues` table of configs/events.yaml. Each one gives what its
source says and the configuration where the source names one, and cites a source with a URL.
A sellout is read as the listed capacity. Real attendance at a sellout can differ (standing
room, stage set-up), so the evidence names the source and configuration for the user to check.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import yaml

from src.agents.fields import Source, Sourced
from src.ingest.common import REPO_ROOT


class CapacityMissing(ValueError):
    """The venue has no capacity from public data, so 'sellout' can't become a number."""


@cache
def events_log() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())


def venue_by_osm(osm: str, log: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The listed venue with this OSM object ("way/123"), or None if it isn't listed."""
    log = log if log is not None else events_log()
    for venue in log.get("venues", {}).values():
        if venue.get("osm") == osm:
            return venue
    return None


def crowd_size(spec, log: dict[str, Any] | None = None) -> Sourced[int]:
    """The spec's crowd as a number. A sellout becomes the confirmed venue's listed capacity.

    Raises CapacityMissing when the crowd is a sellout and the venue has no listed capacity:
    a place that isn't a listed venue (a street, a map point) or a venue whose capacity is null.
    """
    crowd = spec.expected_crowd
    if crowd is None:
        raise ValueError("the spec has no expected crowd")
    if crowd.value != "sellout":
        return Sourced[int](
            value=int(crowd.value), source=crowd.source, evidence=crowd.evidence
        )
    log = log if log is not None else events_log()
    place = spec.venue.value.confirmed if spec.venue is not None else None
    if place is None:
        raise CapacityMissing("'sellout' needs the venue confirmed on the map first")
    venue = venue_by_osm(place.osm, log) if place.osm else None
    if venue is None:
        raise CapacityMissing(
            f"'sellout' needs a listed venue's capacity, and {place.label!r} isn't a "
            "listed venue (streets and open spaces have none): ask for a number"
        )
    cap = venue.get("capacity")
    if cap is None:
        why = " ".join(venue.get("capacity_note", "").split())
        raise CapacityMissing(
            f"'sellout' needs {venue['name']}'s capacity from public data, and none is "
            f"listed{f' ({why})' if why else ''}: ask for a number"
        )
    src = log["sources"][cap["source"]]
    config = f", {cap['configuration']}" if cap.get("configuration") else ""
    return Sourced[int](
        value=int(cap["value"]),
        source=Source.PUBLIC_DATA,
        evidence=(
            f"'sellout' read as {venue['name']}'s listed capacity{config}; "
            f"configs/events.yaml source {cap['source']}: {src['url']}"
        ),
    )

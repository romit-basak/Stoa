"""Venue capacities from public data, so "it's a sellout" becomes a crowd size (core rules 1 and 3).

The capacities are in configs/venues.yaml, keyed by the venue keys of configs/events.yaml. Each
one is what its source says, for the configuration the source names, and some apply only to
certain event kinds: a stadium's football capacity isn't its concert capacity. A sellout is
read as the capacity for the event's kind. When none matches, nothing is guessed: the agent
asks for a number. Real attendance at a sellout can still differ (standing room, stage set-up),
so the evidence names the source and configuration for the user to check.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import yaml

from src.agents.fields import Source, Sourced
from src.ingest.common import REPO_ROOT


class CapacityMissing(ValueError):
    """No public capacity fits, so 'sellout' can't become a number: ask the user for one."""


@cache
def venues_config() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "venues.yaml").read_text())


@cache
def events_venues() -> dict[str, Any]:
    log = yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())
    return log.get("venues", {})


def venue_key_by_osm(osm: str, venues: dict[str, Any] | None = None) -> str | None:
    """The configs/events.yaml key of the listed venue with this OSM object, or None."""
    venues = venues if venues is not None else events_venues()
    for key, v in venues.items():
        if v.get("osm") == osm:
            return key
    return None


def capacity_for(
    entry: dict[str, Any], kind: str | None
) -> tuple[dict[str, Any] | None, str]:
    """The capacity for an event of this kind, or None with the reason."""
    caps = entry.get("capacities") or []
    if not caps:
        return None, "none is listed"
    if kind is not None:
        for c in caps:
            if kind in c.get("kinds", []):
                return c, ""
    for c in caps:
        if not c.get("kinds"):
            return c, ""
    listed = "; ".join(f"{c['value']:,} for {', '.join(c['kinds'])}" for c in caps)
    what = f"a {kind} event" if kind else "an event of unknown kind"
    return None, f"none is listed for {what} (listed: {listed})"


def crowd_size(
    spec,
    config: dict[str, Any] | None = None,
    venues: dict[str, Any] | None = None,
) -> Sourced[int]:
    """The spec's crowd as a number. A sellout becomes the confirmed venue's capacity for the
    event's kind. Raises CapacityMissing when there's none to use: ask for a number."""
    crowd = spec.expected_crowd
    if crowd is None:
        raise ValueError("the spec has no expected crowd")
    if crowd.value != "sellout":
        return Sourced[int](
            value=int(crowd.value), source=crowd.source, evidence=crowd.evidence
        )
    config = config if config is not None else venues_config()
    place = spec.venue.value.confirmed if spec.venue is not None else None
    if place is None:
        raise CapacityMissing("'sellout' needs the venue confirmed on the map first")
    key = venue_key_by_osm(place.osm, venues) if place.osm else None
    entry = config["venues"].get(key) if key else None
    if entry is None:
        raise CapacityMissing(
            f"'sellout' needs a listed venue's capacity, and {place.label!r} isn't a "
            "listed venue (streets and open spaces have none): ask for a number"
        )
    kind = spec.kind.value if spec.kind is not None else None
    cap, why = capacity_for(entry, kind)
    if cap is None:
        note = " ".join(entry.get("note", "").split())
        raise CapacityMissing(
            f"'sellout' needs {place.label}'s capacity from public data, and {why}"
            f"{f'. {note}' if note else ''}: ask for a number"
        )
    src = config["sources"][cap["source"]]
    config_text = f", {cap['configuration']}" if cap.get("configuration") else ""
    return Sourced[int](
        value=int(cap["value"]),
        source=Source.PUBLIC_DATA,
        evidence=(
            f"'sellout' read as {place.label}'s listed capacity{config_text}; "
            f"configs/venues.yaml source {cap['source']}: {src['url']}"
        ),
    )

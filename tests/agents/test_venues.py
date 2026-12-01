"""Turning 'sellout' into a crowd size from a venue's listed capacity."""

import datetime as dt

import pytest

from src.agents.event_spec import EventSpec
from src.agents.fields import Source
from src.agents.venues import CapacityMissing, crowd_size, venue_by_osm
from src.simulation.forecast_run import plan_from_spec

TEXT = "A sold-out game at the ground on 12 December, 7:30pm to 10pm, gates at 6pm."

LOG = {
    "venues": {
        "ground": {
            "name": "The Ground",
            "osm": "way/1",
            "capacity": {
                "value": 50000,
                "configuration": "football, seated",
                "source": "ground_page",
            },
        },
        "hall": {
            "name": "The Hall",
            "osm": "way/2",
            "capacity": None,
            "capacity_note": "No public figure found.",
        },
        "esplanade": {"name": "The Esplanade", "osm_name": "The Esplanade"},
    },
    "sources": {
        "ground_page": {
            "url": "https://example.org/ground",
            "archived": None,
            "retrieved": "2026-12-01",
        }
    },
}


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def place(mention, confirmed):
    return u({"query": {"mention": mention}, "confirmed": confirmed}, mention)


def spec(venue: dict, crowd=None) -> EventSpec:
    return EventSpec.model_validate(
        {
            "site": {"value": "test", "source": "map", "evidence": "the map's site"},
            "text": TEXT,
            "venue": place("the ground", venue),
            "date": u("2026-12-12", "12 December"),
            "start": u("19:30", "7:30pm"),
            "end": u("22:00", "10pm"),
            "gates_open": u("18:00", "gates at 6pm"),
            "expected_crowd": crowd or u("sellout", "sold-out"),
            "gates": [place("gates", {"label": "Gate 1", "point": (145.0, -37.8)})],
            "arrival_modes": u({"walk": 1.0}, "the ground"),
        }
    )


GROUND = {"label": "The Ground", "osm": "way/1"}


def test_sellout_becomes_the_listed_capacity_from_public_data():
    size = crowd_size(spec(GROUND), LOG)
    assert size.value == 50000
    assert size.source == Source.PUBLIC_DATA
    assert "The Ground" in size.evidence
    assert "football, seated" in size.evidence
    assert "https://example.org/ground" in size.evidence


def test_a_number_from_the_user_passes_through():
    s = spec(GROUND, crowd=u(30000, "the ground"))
    size = crowd_size(s, LOG)
    assert size.value == 30000 and size.source == Source.USER_TEXT


def test_a_venue_with_no_capacity_raises_with_the_reason():
    with pytest.raises(CapacityMissing, match="The Hall.*No public figure found"):
        crowd_size(spec({"label": "The Hall", "osm": "way/2"}), LOG)


def test_a_street_or_unlisted_place_has_no_capacity():
    street = {"label": "The Esplanade", "segment_ids": ("7-0", "7-1")}
    with pytest.raises(CapacityMissing, match="isn't a listed venue"):
        crowd_size(spec(street), LOG)
    with pytest.raises(CapacityMissing, match="isn't a listed venue"):
        crowd_size(spec({"label": "A car park", "osm": "way/99"}), LOG)


def test_the_listed_venues_capacities_are_found_by_osm_object():
    mcg = venue_by_osm("way/210337258")
    assert mcg["capacity"]["value"] > 0
    assert venue_by_osm("way/22971441")["capacity"] is None  # Marvel: no public figure
    assert venue_by_osm("way/0") is None


def test_the_forecast_plan_refuses_a_sellout_with_no_capacity():
    s = spec({"label": "Marvel Stadium", "osm": "way/22971441"})
    with pytest.raises(CapacityMissing, match="Marvel Stadium"):
        plan_from_spec(s, dt.date(2026, 12, 1), "Australia/Melbourne", None, None, None)

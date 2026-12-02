"""Turning 'sellout' into a crowd size from a venue's listed capacity for the event's kind."""

import pytest

from src.agents.event_spec import EventSpec
from src.agents.fields import Source
from src.agents.venues import CapacityMissing, crowd_size, venue_key_by_osm

TEXT = "A sold-out game at the ground on 12 December, 7:30pm to 10pm, gates at 6pm."

VENUES = {
    "ground": {"name": "The Ground", "osm": "way/1"},
    "hall": {"name": "The Hall", "osm": "way/2"},
    "esplanade": {"name": "The Esplanade", "osm_name": "The Esplanade"},
}
CONFIG = {
    "venues": {
        "ground": {
            "capacities": [
                {
                    "value": 50000,
                    "configuration": "seated",
                    "kinds": ["afl"],
                    "source": "ground_page",
                },
                {
                    "value": 40000,
                    "configuration": "rectangular",
                    "kinds": ["football"],
                    "source": "ground_page",
                },
            ],
            "note": "Concerts vary with the stage.",
        },
        "hall": {"capacities": [], "note": "No public figure found."},
    },
    "sources": {"ground_page": {"url": "https://example.org/ground", "archived": None}},
}
ONE = {
    "venues": {"ground": {"capacities": [{"value": 12000, "source": "ground_page"}]}},
    "sources": CONFIG["sources"],
}


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def spec(venue: dict, crowd=None, kind="afl") -> EventSpec:
    return EventSpec.model_validate(
        {
            "site": {"value": "test", "source": "map", "evidence": "the map's site"},
            "text": TEXT,
            "kind": u(kind, "game") if kind else None,
            "venue": u(
                {"query": {"mention": "the ground"}, "confirmed": venue}, "the ground"
            ),
            "expected_crowd": crowd or u("sellout", "sold-out"),
        }
    )


GROUND = {"label": "The Ground", "osm": "way/1"}


def test_sellout_becomes_the_capacity_for_the_events_kind():
    size = crowd_size(spec(GROUND), CONFIG, VENUES)
    assert size.value == 50000 and size.source == Source.PUBLIC_DATA
    assert "The Ground" in size.evidence and "seated" in size.evidence
    assert "https://example.org/ground" in size.evidence
    assert crowd_size(spec(GROUND, kind="football"), CONFIG, VENUES).value == 40000


def test_no_capacity_for_the_kind_means_asking_not_guessing():
    with pytest.raises(CapacityMissing, match="concert event.*Concerts vary"):
        crowd_size(spec(GROUND, kind="concert"), CONFIG, VENUES)
    with pytest.raises(CapacityMissing, match="unknown kind"):
        crowd_size(spec(GROUND, kind=None), CONFIG, VENUES)


def test_a_capacity_without_kinds_applies_to_any_kind():
    assert crowd_size(spec(GROUND, kind="concert"), ONE, VENUES).value == 12000
    assert crowd_size(spec(GROUND, kind=None), ONE, VENUES).value == 12000


def test_a_number_from_the_user_passes_through():
    size = crowd_size(spec(GROUND, crowd=u(30000, "the ground")), CONFIG, VENUES)
    assert size.value == 30000 and size.source == Source.USER_TEXT


def test_a_venue_with_no_capacity_raises_with_the_reason():
    with pytest.raises(
        CapacityMissing, match="The Hall.*none is listed.*No public figure"
    ):
        crowd_size(spec({"label": "The Hall", "osm": "way/2"}), CONFIG, VENUES)


def test_a_street_or_unlisted_place_has_no_capacity():
    street = {"label": "The Esplanade", "segment_ids": ("7-0", "7-1")}
    with pytest.raises(CapacityMissing, match="isn't a listed venue"):
        crowd_size(spec(street), CONFIG, VENUES)
    with pytest.raises(CapacityMissing, match="isn't a listed venue"):
        crowd_size(spec({"label": "A car park", "osm": "way/99"}), CONFIG, VENUES)


def test_the_real_config_marvel_by_kind():
    marvel = {"label": "Marvel Stadium", "osm": "way/22971441"}
    assert venue_key_by_osm("way/22971441") == "marvel"
    assert crowd_size(spec(marvel, kind="afl")).value == 53343
    assert crowd_size(spec(marvel, kind="football")).value == 47000
    with pytest.raises(CapacityMissing, match="76,150"):
        crowd_size(spec(marvel, kind="concert"))
    mcg = {"label": "MCG", "osm": "way/210337258"}
    assert crowd_size(spec(mcg, kind="cricket")).value == 100024


def test_the_forecast_plan_uses_the_capacity_and_refuses_a_concert_sellout_at_marvel():
    import datetime as dt

    from src.simulation.forecast_run import plan_from_spec

    marvel = {"label": "Marvel Stadium", "osm": "way/22971441"}
    gate = {"label": "Gate 1", "point": (144.947, -37.816)}
    full = EventSpec.model_validate(
        spec(marvel, kind="concert").model_dump()
        | {
            "date": u("2026-12-12", "12 December"),
            "start": u("19:30", "7:30pm"),
            "end": u("22:00", "10pm"),
            "gates_open": u("18:00", "gates at 6pm"),
            "gates": [u({"query": {"mention": "gates"}, "confirmed": gate}, "gates")],
            "arrival_modes": u({"walk": 1.0}, "the ground"),
        }
    )
    with pytest.raises(CapacityMissing, match="76,150"):
        plan_from_spec(
            full,
            dt.date(2026, 12, 1),
            "Australia/Melbourne",
            None,
            None,
            None,
        )

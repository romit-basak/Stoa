import math

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box

from src.agents.places import PlaceQuery
from src.agents.resolve_place import clear_winner, resolve

X, Y = 320_000.0, 5_812_000.0  # a stadium 100 m square centred here (site CRS, metres)
VENUE = box(X - 50, Y - 50, X + 50, Y + 50)
CFG = {
    "places": {
        "max_candidates": 5,
        "direction_tolerance_deg": 60,
        "radius_m": {"entrance": 300, "default": 1500},
        "distance_decay_m": 150,
        "clear_margin": 1.5,
    }
}


def at(bearing_deg: float, r: float = 50) -> Point:
    a = math.radians(bearing_deg)
    return Point(X + r * math.sin(a), Y + r * math.cos(a))


def gazetteer(rows: list[tuple]) -> gpd.GeoDataFrame:
    """rows: (place_id, kind, name, aliases, geometry)."""
    g = gpd.GeoDataFrame(
        [r[:4] for r in rows],
        columns=["place_id", "kind", "name", "aliases"],
        geometry=[r[4] for r in rows],
        crs=28355,
    )
    pins = g.geometry.representative_point().to_crs(4326)
    g["lon"], g["lat"], g["street"] = pins.x, pins.y, None
    return g


def gates(*bearings, names=None) -> list[tuple]:
    names = names or [f"Gate {i + 1}" for i in range(len(bearings))]
    return [(f"node/{n}", "entrance", n, [], at(b)) for n, b in zip(names, bearings)]


def top(query, gaz, grid_north=0.0):
    return resolve(query, gaz, CFG, grid_north, VENUE, "the stadium")


NORTH_GATE = PlaceQuery(
    mention="the north gate", kind="gate", relation="north_of", anchor="venue"
)


def test_the_north_gate_is_the_one_north_of_the_venue():
    c = top(NORTH_GATE, gazetteer(gates(2, 90, 180, 270)))
    assert c[0].name == "Gate 1" and clear_winner(c, 1.5)
    assert "north on the compass" in c[0].reason


def test_grid_north_counts_as_north():
    c = top(NORTH_GATE, gazetteer(gates(340, 90)), grid_north=340)
    assert [x.name for x in c] == ["Gate 1"]
    assert "street grid" in c[0].reason


def test_two_gates_to_the_north_make_the_agent_ask():
    c = top(NORTH_GATE, gazetteer(gates(350, 10, 180)))
    assert {x.name for x in c[:2]} == {"Gate 1", "Gate 2"}
    assert not clear_winner(c, 1.5)


def test_a_gate_number_must_match_and_far_gates_are_out_of_range():
    rows = gates(0, 90, names=["Gate 3", "Gate 5"])
    rows.append(("node/far", "entrance", "Gate 3", [], Point(X + 2000, Y)))
    c = top(PlaceQuery(mention="Gate 3", kind="gate"), gazetteer(rows))
    assert [x.place_id for x in c] == ["node/Gate 3"]


def test_aliases_and_abbreviations_match_and_exact_names_win():
    gaz = gazetteer(
        [
            (
                "venue/marvel",
                "venue",
                "Marvel Stadium",
                ["marvel", "Docklands Stadium"],
                VENUE,
            ),
            (
                "street/a",
                "street",
                "Little Bourke Street",
                [],
                LineString([(X, Y + 80), (X + 500, Y + 80)]),
            ),
            (
                "street/b",
                "street",
                "Bourke Street",
                [],
                LineString([(X, Y + 90), (X + 500, Y + 90)]),
            ),
        ]
    )
    venue = resolve(PlaceQuery(mention="Docklands Stadium", kind="venue"), gaz, CFG)
    assert venue[0].place_id == "venue/marvel"
    street = top(PlaceQuery(mention="Bourke St", kind="street"), gaz)
    assert street[0].name == "Bourke Street"


def test_nothing_matching_returns_no_candidates():
    gaz = gazetteer(gates(0, 90))
    assert top(PlaceQuery(mention="Flinders Street", kind="street"), gaz) == []


def test_the_anchors_words_and_tram_dont_need_to_match():
    rows = [
        ("node/p1", "stop", "Stop D3: Docklands Stadium", [], at(230, 90)),
        ("node/p2", "stop", "Stop D3: Docklands Stadium", [], at(220, 100)),
    ]
    q = PlaceQuery(
        mention="the tram stop near the stadium",
        kind="stop",
        relation="near",
        anchor="the stadium",
    )
    c = top(q, gazetteer(rows))
    assert len(c) == 1  # two platforms of one stop show as one pin


@pytest.mark.parametrize("relation", ["north_of", "east_of", "south_of", "west_of"])
def test_each_direction_finds_its_gate(relation):
    side = {"north_of": 0, "east_of": 90, "south_of": 180, "west_of": 270}[relation]
    gaz = gazetteer(gates(0, 90, 180, 270))
    q = PlaceQuery(mention="gate", kind="gate", relation=relation, anchor="venue")
    c = top(q, gaz)
    assert c[0].bearing_deg == side


def test_kinds_the_gazetteer_lacks_go_to_the_map_and_no_kind_searches_all():
    gaz = gazetteer(gates(0, names=["Gate 3"]))
    assert top(PlaceQuery(mention="the car park", kind="car_park"), gaz) == []
    c = top(PlaceQuery(mention="Gate 3"), gaz)
    assert [x.name for x in c] == ["Gate 3"]
    assert top(PlaceQuery(mention="Gate 3", kind="entrance"), gaz)[0].name == "Gate 3"


def test_a_station_lookup_that_finds_nothing_tries_stops_and_the_other_way_round():
    gaz = gazetteer(
        [
            ("node/1", "stop", "Northeastern", [], at(0, 200)),
            ("node/2", "station", "Ruggles", [], at(90, 400)),
            ("node/3", "stop", "Ruggles - Berth A1", [], at(90, 420)),
            ("node/4", "station", "Symphony", [], at(180, 300)),
        ]
    )
    station = top(PlaceQuery(mention="Northeastern station", kind="station"), gaz)
    assert [x.place_id for x in station] == ["node/1"]
    stop = top(PlaceQuery(mention="Symphony stop", kind="stop"), gaz)
    assert [x.place_id for x in stop] == ["node/4"]
    # What's found under the asked kind is never mixed with the other.
    found = top(PlaceQuery(mention="Ruggles station", kind="station"), gaz)
    assert [x.place_id for x in found] == ["node/2"]
    assert top(PlaceQuery(mention="Ruggles stop", kind="stop"), gaz)[0].kind == "stop"

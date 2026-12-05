"""Venue detection from OSM tags (src/features/osm_tables.py detect_venues), and where the
detected venues show up: the gazetteer and the map's venues."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from src.agents import gazetteer
from src.api import agent_routes
from src.features import osm_tables as ot
from src.features.common import Site

FIXTURE = Path(__file__).parent / "fixtures" / "venues.osm"


@pytest.fixture
def site(tmp_path) -> Site:
    return Site(
        name="testsite",
        bbox=(144.95, -37.82, 144.97, -37.80),
        crs=28355,
        timezone="Australia/Melbourne",
        interim=tmp_path / "osm" / "testsite",
        processed=tmp_path / "features" / "testsite",
        pbf=FIXTURE,
    )


def test_outlines_by_tag_with_entrances_near_them_as_gates(site):
    d = ot.detect_venues(site).set_index("name")
    # The unnamed sports centre and the stadium building inside the stadium are left out,
    # and so is the stadium outside the box.
    assert sorted(d.index) == ["Little Theatre", "Test Field"]
    field = d.loc["Test Field"]
    assert field["place_id"] == "venue/way/100" and field["osm"] == "way/100"
    assert field["tag"] == "leisure=stadium"
    gates = json.loads(field["gates"])
    # On the outline and 10 m out; not 40 m out, and not the garage entrance.
    assert {g["osm"] for g in gates} == {"node/11", "node/12"}
    assert {g["label"] for g in gates} == {"Gate A", "entrance"}
    assert gates[0]["point"][0] == pytest.approx(144.9605)
    assert json.loads(d.loc["Little Theatre", "gates"]) == []
    assert "capacity" not in d.columns
    # Written for the readers, in the site's CRS.
    back = ot.detected_venues(site)
    assert len(back) == 2 and back.crs.to_epsg() == 28355


def test_no_table_reads_as_none(site):
    assert ot.detected_venues(site) is None


def test_the_gazetteer_adds_detected_venues_only_where_none_is_listed(
    site, monkeypatch
):
    ot.detect_venues(site)
    monkeypatch.setattr(gazetteer, "site_settings", lambda name: site)
    streets = gpd.GeoDataFrame(
        {
            "place_id": ["street/Test Street"],
            "kind": ["street"],
            "name": ["Test Street"],
            "aliases": [[]],
            "street": ["Test Street"],
            "lon": [144.96],
            "lat": [-37.81],
        },
        geometry=[LineString([(320000, 5813000), (320100, 5813000)])],
        crs=28355,
    )
    got = gazetteer.with_detected(streets, "testsite")
    venues = got[got["kind"] == "venue"]
    assert set(venues["place_id"]) == {"venue/way/100", "venue/way/200"}
    assert venues["lon"].between(144.95, 144.97).all()
    listed = pd.concat(
        [streets, streets.assign(place_id="venue/marvel", kind="venue")],
        ignore_index=True,
    )
    assert len(gazetteer.with_detected(gpd.GeoDataFrame(listed), "testsite")) == 2


def test_listed_venues_outside_the_site_box_are_left_out(site):
    inside = gpd.GeoDataFrame(
        {"venue": ["here", "there"]},
        geometry=[Point(144.96, -37.81), Point(145.5, -37.81)],
        crs=4326,
    ).to_crs(28355)
    assert gazetteer.in_bbox(inside, site.bbox).tolist() == [True, False]


class StubRuntime:
    site = "neu_boston"  # a site whose box holds none of configs/events.yaml's venues

    def __init__(self, gaz):
        self._gaz = gaz

    def gazetteer(self):
        return self._gaz


def test_map_venues_offer_detected_venues_when_none_is_listed(site, monkeypatch):
    det = ot.detect_venues(site)
    monkeypatch.setattr(ot, "detected_venues", lambda s: det)
    monkeypatch.setattr("src.features.common.site_settings", lambda name, *a, **k: site)
    gaz = gpd.GeoDataFrame(
        {
            "place_id": ["venue/marvel", "street/Test Street"],
            "kind": ["venue", "street"],
            "name": ["Marvel Stadium", "Test Street"],
        },
        geometry=[Point(144.9475, -37.8165), Point(144.96, -37.81)],
        crs=4326,
    )
    m = agent_routes.GraphMapData(StubRuntime(gaz))
    venues = m.venues()
    assert {v["name"] for v in venues} == {"Test Field", "Little Theatre"}
    assert all(v["detected"] and v["capacity"] is None for v in venues)
    feats = {f["properties"]["label"]: f for f in m.venue_features()}
    assert feats["Test Field"]["geometry"]["type"] == "Polygon"
    assert len(feats["Test Field"]["properties"]["gates"]) == 2
    assert m.place("venue/way/100") is None  # not in this stub gazetteer
    assert m._venue_osm("venue/way/100") == "way/100"
    # A street's segments, for a local-knowledge candidate.
    m._edges = gpd.GeoDataFrame(
        {"segment_id": ["1-0", "2-0"], "name": ["Test Street", "Other"]},
        geometry=[
            LineString([(144.96, -37.81), (144.961, -37.81)]),
            LineString([(144.96, -37.82), (144.961, -37.82)]),
        ],
        crs=4326,
    ).set_index("segment_id", drop=False)
    assert m.place_segments("street/Test Street") == ["1-0"]
    assert m.place_segments("street/Nowhere") is None


def test_a_place_that_isnt_a_street_takes_the_segments_near_it(monkeypatch):
    gaz = gpd.GeoDataFrame(
        {"place_id": ["node/9"], "kind": ["entrance"], "name": ["Gate 9"]},
        geometry=[Point(144.9600, -37.8100)],
        crs=4326,
    ).to_crs(28355)
    m = agent_routes.GraphMapData(StubRuntime(gaz))
    m._edges = gpd.GeoDataFrame(
        {"segment_id": ["near-0", "far-0"], "name": [None, None]},
        geometry=[
            LineString([(144.9600, -37.81015), (144.9605, -37.81015)]),  # ~17 m
            LineString([(144.9600, -37.8110), (144.9605, -37.8110)]),  # ~110 m
        ],
        crs=4326,
    ).set_index("segment_id", drop=False)
    assert m.place_segments("node/9") == ["near-0"]

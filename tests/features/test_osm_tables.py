"""The site build's small OSM tables (src/features/osm_tables.py), and the readers that use
them when the extract isn't there."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import pandas as pd
import pytest

from src.features import osm_tables as ot
from src.features.common import Site
from src.features.events import venue_geometries
from src.simulation import forecast_run as fr
from src.simulation import walkers

FIXTURE = Path(__file__).parent / "fixtures" / "serving_tables.osm"
VENUES = {
    "arena": {"name": "Test Arena", "osm": "way/500"},
    "street": {"name": "Test Street", "osm_name": "Test Street"},
    "gone": {"name": "Not In The Extract", "osm": "way/123456"},
}
SETTINGS = {
    "forecast": {
        "access": {
            "tram": {"route": "tram", "by_line": True},
            "bus": {"route": "bus"},
            "walk": {"ring_m": 200},
        }
    },
    "areas": {
        "a": {
            "walkers": {
                "destinations": {
                    "station": {"lat": -37.81, "lon": 144.96, "weight": 1},
                    "car_park": {"osm": "way/700", "weight": 1},
                },
                "other_destinations": {
                    "entry": {"osm": "node/30", "weight": 1},
                    "gone": {"osm": "node/999", "weight": 1},
                },
            }
        }
    },
}


@pytest.fixture
def site(tmp_path, monkeypatch) -> Site:
    monkeypatch.setattr(
        "src.features.events.load_log", lambda path=None: {"venues": VENUES}
    )
    return Site(
        name="testsite",
        bbox=(144.95, -37.82, 144.97, -37.80),
        crs=28355,
        timezone="Australia/Melbourne",
        interim=tmp_path / "osm" / "testsite",
        processed=tmp_path / "features" / "testsite",
        pbf=FIXTURE,
    )


@pytest.fixture
def built(site) -> Site:
    """The tables built from the fixture, then the extract taken away."""
    ot.build(site, SETTINGS)
    return dataclasses.replace(site, pbf=site.interim / "absent.osm.pbf")


def test_config_keys_take_every_route_and_ref_whatever_the_switches():
    assert ot.config_routes(SETTINGS) == ["bus", "tram"]
    assert ot.config_refs(SETTINGS) == ["node/30", "node/999", "way/700"]


def test_tables_give_what_the_extract_gives_with_no_extract_present(site, built):
    assert not built.pbf.exists()
    asked = {k: VENUES[k] for k in ("arena", "street")}
    from_table = ot.venue_outlines(built, asked)
    direct = venue_geometries(site.pbf, asked, site.crs)
    assert from_table["venue"].tolist() == direct["venue"].tolist() == list(asked)
    assert from_table.crs == direct.crs
    assert from_table.geometry.geom_equals_exact(direct.geometry, 1e-6).all()

    lines = ot.stop_lines(built, ["tram"])
    expect = fr.transit_lines(site.pbf, ["tram"])
    assert lines.sort_values("osm").to_numpy().tolist() == (
        expect.sort_values("osm").to_numpy().tolist()
    )
    assert set(lines["osm"]) == {"node/21", "node/22"}
    assert set(ot.stop_lines(built, ["bus", "tram"])["line"]) == {"bus:200", "tram:96"}

    refs = ("node/30", "node/999", "way/700")
    got = ot.ref_points(built.interim / ot.REFS, refs, built.pbf)
    expect = walkers.osm_points(str(site.pbf), refs)
    assert set(got) == set(expect) == {"node/30", "way/700"}
    for k in got:
        assert got[k] == pytest.approx(expect[k])


def test_tables_record_what_they_were_built_for(built):
    meta = ot.table_meta(built.interim / ot.VENUES)
    assert meta["keys"] == sorted(VENUES)
    assert ot.table_meta(built.interim / ot.LINES)["keys"] == ["bus", "tram"]


def test_a_venue_or_ref_the_table_wasnt_built_for_is_a_clear_error(built):
    with pytest.raises(ot.TableMissing, match="osm_tables --site testsite"):
        ot.ref_points(built.interim / ot.REFS, ("node/12345",), built.pbf)
    with pytest.raises(ot.TableMissing, match=r"\['new_venue'\]"):
        ot.venue_outlines(built, {"new_venue": {"name": "New", "osm": "way/1"}})
    with pytest.raises(ot.TableMissing, match=r"\['ferry'\]"):
        ot.stop_lines(built, ["ferry"])


def test_no_table_and_no_extract_names_the_build_command(site):
    gone = dataclasses.replace(site, pbf=site.interim / "absent.osm.pbf")
    with pytest.raises(ot.TableMissing, match="python -m src.features.osm_tables"):
        ot.venue_outlines(gone, VENUES)
    with pytest.raises(ot.TableMissing, match="transit_lines.parquet is missing"):
        ot.stop_lines(gone, ["tram"])


def test_no_table_falls_back_to_the_extract_and_says_so_once(site, caplog):
    ot._warned.clear()
    with caplog.at_level(logging.WARNING, logger="stoa.features.osm_tables"):
        a = ot.venue_outlines(site, VENUES)
        b = ot.venue_outlines(site, VENUES)
    assert a["venue"].tolist() == b["venue"].tolist() == ["arena", "street"]
    assert sum("venues.parquet" in r.message for r in caplog.records) == 1


def test_forecast_lines_and_walker_destinations_need_no_extract(built, monkeypatch):
    monkeypatch.setattr("src.features.common.site_settings", lambda name: built)
    transit = pd.DataFrame(
        {"name": ["Stop A", "Bus Stop"], "osm": ["node/21", "node/23"]}
    )
    out = fr.with_lines(transit, SETTINGS["forecast"], "testsite")
    # Only tram is by_line: the bus stop keeps one row with no line.
    line = out.set_index("osm")["line"]
    assert line["node/21"] == "tram:96" and pd.isna(line["node/23"])

    settings = {"osm_refs": built.interim / ot.REFS, "osm_extract": built.pbf}
    area = {
        "walkers": {**SETTINGS["areas"]["a"]["walkers"], "use_other_destinations": True}
    }
    points = walkers.destination_points(settings, area)
    # node/999 isn't in the extract.
    assert set(points) == {"station", "car_park", "entry"}
    assert points["station"] == (144.96, -37.81)

import osmium
import pyogrio
import pytest

from src.features.common import load_features_config
from src.features.osm_extract import read_walkable_ways
from src.ingest import osm
from src.ingest.common import DownloadError, load_config

SPEC = load_config()["osm"]["overpass"]
BBOX = (2.0, 48.0, 2.01, 48.01)

# What an Overpass answer looks like: nodes, ways, then relations, ascending ids, no metadata.
XML = """<?xml version="1.0" encoding="UTF-8"?>
<osm version="0.6" generator="Overpass API">
<note>The data included in this document is from www.openstreetmap.org.</note>
  <node id="1" lat="48.0010" lon="2.0010"/>
  <node id="2" lat="48.0010" lon="2.0020"/>
  <node id="3" lat="48.0020" lon="2.0020"/>
  <node id="4" lat="48.0050" lon="2.0050"/>
  <node id="5" lat="48.0050" lon="2.0055"/>
  <node id="6" lat="48.0055" lon="2.0055"/>
  <node id="7" lat="48.0011" lon="2.0011">
    <tag k="highway" v="bus_stop"/>
    <tag k="name" v="Stop A"/>
  </node>
  <way id="10">
    <nd ref="1"/><nd ref="2"/><nd ref="3"/>
    <tag k="highway" v="footway"/>
    <tag k="name" v="Test Path"/>
  </way>
  <way id="11">
    <nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="4"/>
    <tag k="building" v="yes"/>
    <tag k="height" v="12"/>
  </way>
  <relation id="20">
    <member type="node" ref="7" role="stop"/>
    <member type="node" ref="999" role="platform"/>
    <tag k="type" v="route"/>
    <tag k="route" v="bus"/>
    <tag k="ref" v="42"/>
  </relation>
</osm>
"""


def test_query_asks_for_the_box_and_the_routes():
    q = osm.overpass_query(BBOX, SPEC, ["tram", "bus"])
    assert q.startswith("[out:xml]")
    assert "[bbox:48.0,2.0,48.01,2.01]" in q  # south, west, north, east
    assert "way[highway];" in q and "nwr[building];" in q
    assert 'rel[route~"^(bus|tram)$"]' in q
    assert q.endswith("out body;")
    assert 'rel[route~"^(' not in osm.overpass_query(BBOX, SPEC, [])


def test_xml_becomes_a_pbf_every_reader_can_read(tmp_path):
    xml = tmp_path / "box.osm"
    xml.write_text(XML)
    pbf = tmp_path / "box.osm.pbf"
    assert osm.xml_to_pbf(xml, pbf) == 10
    kinds = [o.type_str() for o in osmium.FileProcessor(str(pbf))]
    assert kinds == ["n"] * 7 + ["w", "w", "r"]

    ways = read_walkable_ways(pbf, BBOX, load_features_config())
    assert list(ways["way_id"]) == [10]
    assert list(ways["node_ids"].iloc[0]) == [1, 2, 3]
    polys = pyogrio.read_dataframe(pbf, layer="multipolygons")
    assert list(polys["osm_way_id"]) == ["11"]
    points = pyogrio.read_dataframe(pbf, layer="points")
    assert list(points["name"]) == ["Stop A"]

    from src.simulation.forecast_run import transit_lines

    lines = transit_lines(pbf, ["bus"])
    assert set(lines["osm"]) == {"node/7", "node/999"}
    assert set(lines["line"]) == {"bus:42"}


def fake_fetch(answers):
    """A download stand-in: each call takes the next answer (text to write, or an error)."""
    calls = []

    def fetch(url, dest, **kw):
        calls.append((url, kw))
        answer = answers[len(calls) - 1]
        if isinstance(answer, Exception):
            raise answer
        dest.write_text(answer)
        return dest

    return fetch, calls


def test_falls_back_to_the_next_endpoint(tmp_path):
    fetch, calls = fake_fetch([DownloadError("HTTP 504"), XML])
    dest = tmp_path / "box.osm.pbf"
    endpoint, query = osm.fetch_overpass(BBOX, dest, SPEC, ["bus"], fetch=fetch)
    assert endpoint == SPEC["endpoints"][1]
    assert [c[0] for c in calls] == SPEC["endpoints"][:2]
    assert calls[0][1]["method"] == "POST" and calls[0][1]["data"]["data"] == query
    assert dest.exists() and not (tmp_path / "box.osm").exists()


def test_a_runtime_error_in_the_answer_counts_as_a_failure(tmp_path):
    timed_out = XML.replace(
        "</osm>",
        '<remark> runtime error: Query timed out in "query" at line 1 </remark>\n</osm>',
    )
    fetch, _ = fake_fetch([timed_out, XML])
    endpoint, _ = osm.fetch_overpass(
        BBOX, tmp_path / "b.osm.pbf", SPEC, [], fetch=fetch
    )
    assert endpoint == SPEC["endpoints"][1]


def test_every_endpoint_failing_is_a_clear_error(tmp_path):
    fetch, _ = fake_fetch([DownloadError("HTTP 429")] * len(SPEC["endpoints"]))
    with pytest.raises(osm.OverpassFailed, match="any Overpass server.*HTTP 429"):
        osm.fetch_overpass(BBOX, tmp_path / "b.osm.pbf", SPEC, [], fetch=fetch)
    assert not (tmp_path / "b.osm.pbf").exists()


# --------------------------------------------------------------------------------------------
# Cutting a box from a held extract
# --------------------------------------------------------------------------------------------

MULTI = XML.replace(
    '  <relation id="20">',
    """  <way id="12">
    <nd ref="4"/><nd ref="5"/><nd ref="6"/><nd ref="4"/>
  </way>
  <relation id="19">
    <member type="way" ref="12" role="outer"/>
    <tag k="type" v="multipolygon"/>
    <tag k="building" v="yes"/>
  </relation>
  <relation id="20">""",
)


def test_cut_keeps_whole_ways_and_their_relations(tmp_path):
    xml = tmp_path / "region.osm"
    xml.write_text(MULTI)
    region = tmp_path / "region.osm.pbf"
    osm.xml_to_pbf(xml, region)
    box = tmp_path / "box.osm.pbf"
    # Only node 1 and the stop are inside: the path is kept whole, the building isn't.
    osm.cut_extract(region, (2.0005, 48.0005, 2.0015, 48.0015), box)
    got = {(o.type_str(), o.id) for o in osmium.FileProcessor(str(box))}
    assert ("w", 10) in got and {("n", 1), ("n", 2), ("n", 3)} <= got
    assert ("n", 7) in got and ("r", 20) in got
    assert ("w", 11) not in got and ("r", 19) not in got

    # Around the building: the untagged outer way brings its relation along.
    osm.cut_extract(region, (2.0045, 48.0045, 2.006, 48.006), box)
    got = {(o.type_str(), o.id) for o in osmium.FileProcessor(str(box))}
    assert {("w", 11), ("w", 12), ("r", 19)} <= got
    assert ("w", 10) not in got


def test_held_extract_must_cover_the_box(tmp_path, monkeypatch):
    out = tmp_path / "osm"
    (out / "fallback").mkdir(parents=True)
    for name in ("a.osm.pbf", "fallback/city.osm.pbf"):
        (out / name).write_bytes(b"")
    boxes = {"a.osm.pbf": (0, 0, 1, 1), "city.osm.pbf": (2, 48, 3, 49)}
    monkeypatch.setattr(osm, "raw_dir", lambda cfg, source: out)
    monkeypatch.setattr(osm, "extract_box", lambda p: boxes[p.name])
    cfg = {"osm": {"extracts": {"a": "https://x/a.osm.pbf", "box-1": "overpass"}}}
    assert osm.held_extract(cfg, (0.2, 0.2, 0.3, 0.3)) == out / "a.osm.pbf"
    assert (
        osm.held_extract(cfg, (2.3, 48.8, 2.4, 48.9)) == out / "fallback/city.osm.pbf"
    )
    assert osm.held_extract(cfg, (0.9, 0.9, 1.1, 1.1)) is None
    assert osm.covers((0, 0, 1, 1), (0, 0, 1, 1))


def test_extract_without_a_header_box(tmp_path):
    xml = tmp_path / "region.osm"
    xml.write_text(XML)
    pbf = tmp_path / "region.osm.pbf"
    osm.xml_to_pbf(xml, pbf)
    assert osm.extract_box(pbf) is None


def test_cut_keeps_buildings_and_pois_only_near_the_box(tmp_path):
    xml = tmp_path / "region.osm"
    xml.write_text(MULTI)
    region = tmp_path / "region.osm.pbf"
    osm.xml_to_pbf(xml, region)
    box = tmp_path / "box.osm.pbf"
    detail = osm.selector_keys(SPEC["detail_selectors"])
    network = osm.selector_keys(SPEC["selectors"])
    assert "building" in detail and "highway" in network
    # The whole region is in bbox, but only the path's corner is in the detail box.
    osm.cut_extract(
        region, BBOX, box, (2.0005, 48.0005, 2.0025, 48.0025), detail, network
    )
    got = {(o.type_str(), o.id) for o in osmium.FileProcessor(str(box))}
    assert {("w", 10), ("n", 7), ("r", 20)} <= got
    assert not {("w", 11), ("w", 12), ("r", 19)} & got


# --------------------------------------------------------------------------------------------
# Choosing a source for a drawn box
# --------------------------------------------------------------------------------------------

INDEX = {
    "url_template": "https://bbbike.invalid/{name}/{name}.osm.pbf",
    "cities": [
        {
            "name": "Big",
            "bbox": [0, 40, 10, 50],
            "poly": [[[0, 40], [10, 40], [10, 50], [0, 50]]],
        },
        {
            "name": "Small",
            "bbox": [1, 41, 3, 43],
            "poly": [[[1, 41], [3, 41], [3, 43], [1, 43]]],
        },
        # A triangle: its bbox covers (8, 48), its boundary doesn't.
        {"name": "Tri", "bbox": [7, 47, 9, 49], "poly": [[[7, 47], [9, 47], [7, 49]]]},
    ],
}


def test_the_smallest_containing_city_is_chosen():
    assert osm.bbbike_city((2.0, 42.0, 2.1, 42.1), INDEX)["name"] == "Small"
    assert osm.bbbike_city((5.0, 45.0, 5.1, 45.1), INDEX)["name"] == "Big"
    assert osm.bbbike_city((8.5, 48.5, 8.6, 48.6), INDEX)["name"] == "Big"
    assert osm.bbbike_city((20.0, 0.0, 20.1, 0.1), INDEX) is None


@pytest.fixture
def box_site(tmp_path, monkeypatch):
    """A config for one drawn box and stand-ins for every source."""
    monkeypatch.setattr(osm, "raw_dir", lambda cfg, source: tmp_path)
    monkeypatch.setattr(osm, "record", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(
        osm, "cut_extract", lambda src, *a, **k: calls.append(("cut", src.name)) or 1
    )
    cfg = {
        "osm": {"extracts": {"b": "overpass"}, "overpass": SPEC},
        "sites": {"b": {"bbox": [2.0, 42.0, 2.1, 42.1]}},
    }
    return cfg, calls, tmp_path


def test_held_extract_comes_first(box_site, monkeypatch):
    cfg, calls, tmp = box_site
    monkeypatch.setattr(osm, "held_extract", lambda cfg, bbox: tmp / "Region.osm.pbf")
    assert osm.fetch_box("b", cfg, tmp / "b.osm.pbf", INDEX) == "held:Region.osm.pbf"
    assert calls == [("cut", "Region.osm.pbf")]


def test_bbbike_city_is_downloaded_once_then_cut(box_site, monkeypatch):
    cfg, calls, tmp = box_site
    monkeypatch.setattr(osm, "held_extract", lambda cfg, bbox: None)
    fetched = []

    def fake_download(url, dest, **kw):
        fetched.append(url)
        dest.write_bytes(b"pbf")

    monkeypatch.setattr(osm, "download", fake_download)
    monkeypatch.setattr(osm, "fetch_overpass", lambda *a, **k: pytest.fail("Overpass"))
    for _ in range(2):
        assert osm.fetch_box("b", cfg, tmp / "b.osm.pbf", INDEX) == "bbbike:Small"
    assert fetched == ["https://bbbike.invalid/Small/Small.osm.pbf"]
    assert (tmp / "bbbike_cache" / "Small.osm.pbf").exists()
    assert calls == [("cut", "Small.osm.pbf")] * 2


def test_overpass_when_no_extract_covers_the_box(box_site, monkeypatch):
    cfg, _, tmp = box_site
    cfg["sites"]["b"]["bbox"] = [20.0, 0.0, 20.1, 0.1]
    monkeypatch.setattr(osm, "held_extract", lambda cfg, bbox: None)
    monkeypatch.setattr(osm, "config_routes", lambda s: [], raising=False)
    monkeypatch.setattr(
        osm, "fetch_overpass", lambda *a, **k: (SPEC["endpoints"][1], "query")
    )
    assert osm.fetch_box("b", cfg, tmp / "b.osm.pbf", INDEX) == (
        "overpass:overpass.kumi.systems"
    )


def test_a_clear_error_when_nothing_answers(box_site, monkeypatch):
    cfg, _, tmp = box_site
    monkeypatch.setattr(osm, "held_extract", lambda cfg, bbox: None)

    def broken(url, dest, **kw):
        raise DownloadError("HTTP 503")

    monkeypatch.setattr(osm, "download", broken)

    def no_overpass(*a, **k):
        raise osm.OverpassFailed("all down")

    monkeypatch.setattr(osm, "fetch_overpass", no_overpass)
    with pytest.raises(osm.NoMapSource, match="No map source answered for this area"):
        osm.fetch_box("b", cfg, tmp / "b.osm.pbf", INDEX)


def test_overpass_stops_starting_endpoints_after_its_budget(tmp_path):
    fetch, calls = fake_fetch([DownloadError("HTTP 504")] * 3)
    spec = {**SPEC, "budget_s": -1}
    with pytest.raises(osm.OverpassFailed, match="out of time"):
        osm.fetch_overpass(BBOX, tmp_path / "b.osm.pbf", spec, [], fetch=fetch)
    assert calls == []

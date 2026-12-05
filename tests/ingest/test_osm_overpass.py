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

import warnings
from datetime import datetime

import pytest
import yaml

from src.ingest.common import REPO_ROOT

LOG = yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())
PBF = REPO_ROOT / "data" / "raw" / "osm" / "melbourne.osm.pbf"
KINDS = {
    "cricket",
    "football",
    "basketball",
    "netball",
    "concert",
    "graduation",
    "halloween",
}


def test_every_source_has_a_page_and_an_archived_copy():
    event_sources = {e["source"] for e in LOG["events"]}
    for key, s in LOG["sources"].items():
        assert s["url"].startswith("https://"), key
        if s["archived"] is None:
            # Only a capacity source may wait for a copy to be saved; event listings vanish.
            assert key not in event_sources, key
            continue
        assert s["archived"].startswith("https://web.archive.org/web/"), key
        assert s["url"] in s["archived"], key


def test_every_capacity_cites_a_source_with_a_url():
    for key, v in LOG["venues"].items():
        if "osm_name" in v:
            assert "capacity" not in v, key  # a street has no capacity
            continue
        assert "capacity" in v, key  # a number, or null with a note saying why
        cap = v["capacity"]
        if cap is None:
            assert v.get("capacity_note", "").strip(), key
            continue
        assert set(cap) == {"value", "configuration", "source"}, key
        assert isinstance(cap["value"], int) and cap["value"] > 0, key
        assert cap["source"] in LOG["sources"], key
        assert LOG["sources"][cap["source"]]["url"].startswith("https://"), key


def test_every_event_is_sourced_placed_and_timed():
    for e in LOG["events"]:
        assert e["source"] in LOG["sources"], e["name"]
        assert e["kind"] in KINDS, e["name"]
        if e.get("scope") == "citywide":
            assert e["venue"] is None, e["name"]
        else:
            assert e["venue"] in LOG["venues"], e["name"]
        start = datetime.fromisoformat(e["start"])
        assert start.tzinfo is None  # Melbourne local clock time
        if e["end"] is not None:
            assert datetime.fromisoformat(e["end"]) > start, e["name"]
        if start.hour == 0 and start.minute == 0 and e["end"] is None:
            # A midnight start with no end means the source gave only a date: say so.
            assert "date only" in e.get("time_note", ""), e["name"]
        assert e["expected_crowd"] is None or e["expected_crowd"] > 0, e["name"]


def test_no_event_is_listed_twice():
    keys = [(e["name"], e["venue"], e["start"]) for e in LOG["events"]]
    assert len(keys) == len(set(keys))


def test_venues_name_an_osm_object():
    for key, v in LOG["venues"].items():
        assert ("osm" in v) != ("osm_name" in v), key
        if "osm" in v:
            kind, _, num = v["osm"].partition("/")
            assert kind in {"way", "node", "relation"} and num.isdigit(), key


def test_venue_ways_exist_in_the_pinned_extract():
    if not PBF.exists():
        pytest.skip("run python -m src.ingest.osm (or dvc pull) first")
    import pyogrio

    ways = [
        int(v["osm"].split("/")[1])
        for v in LOG["venues"].values()
        if v.get("osm", "").startswith("way/")
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = pyogrio.read_dataframe(
            PBF,
            layer="multipolygons",
            where="osm_way_id IN ({})".format(",".join(f"'{w}'" for w in ways)),
            columns=["osm_way_id"],
        )
    assert sorted(found["osm_way_id"].astype(int)) == sorted(ways)


def test_osm_capacities_match_the_pinned_extract():
    if not PBF.exists():
        pytest.skip("run python -m src.ingest.osm (or dvc pull) first")
    import pyogrio

    want = {
        int(v["osm"].split("/")[1]): v["capacity"]["value"]
        for v in LOG["venues"].values()
        if v.get("capacity")
        and LOG["sources"][v["capacity"]["source"]]["url"].startswith(
            "https://www.openstreetmap.org/way/"
        )
    }
    assert want
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = pyogrio.read_dataframe(
            PBF,
            layer="multipolygons",
            where="osm_way_id IN ({})".format(",".join(f"'{w}'" for w in want)),
            columns=["osm_way_id", "other_tags"],
            read_geometry=False,
        )
    tags = {int(w): t or "" for w, t in zip(found["osm_way_id"], found["other_tags"])}
    for way, value in want.items():
        assert f'"capacity"=>"{value}"' in tags[way], way

"""configs/venues.yaml: every capacity cites a source, matches a listed venue and a known kind,
and OSM-sourced figures match the pinned extract."""

import warnings

import pytest
import yaml

from src.ingest.common import REPO_ROOT

CONFIG = yaml.safe_load((REPO_ROOT / "configs" / "venues.yaml").read_text())
EVENTS = yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())
FEATURES = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
PBF = REPO_ROOT / "data" / "raw" / "osm" / "melbourne.osm.pbf"


def caps():
    for key, v in CONFIG["venues"].items():
        for c in v["capacities"]:
            yield key, c


def test_every_venue_is_listed_in_events_and_none_is_a_street():
    for key in CONFIG["venues"]:
        assert key in EVENTS["venues"], key
        assert "osm" in EVENTS["venues"][key], f"{key}: a street has no capacity"


def test_every_capacity_is_a_positive_number_with_a_source():
    kinds = set(FEATURES["events"]["default_hours"])
    for key, c in caps():
        assert isinstance(c["value"], int) and c["value"] > 0, key
        src = CONFIG["sources"][c["source"]]
        assert src["url"].startswith("https://"), key
        assert set(c.get("kinds", [])) <= kinds, key


def test_a_venue_without_a_capacity_for_some_kind_says_why():
    for key, v in CONFIG["venues"].items():
        if not v["capacities"] or all(c.get("kinds") for c in v["capacities"]):
            assert v.get("note", "").strip(), key


def test_every_source_is_used_and_archived_copies_are_wayback_links():
    used = {c["source"] for _, c in caps()}
    assert used == set(CONFIG["sources"])
    for name, src in CONFIG["sources"].items():
        if src["archived"] is not None:
            assert src["archived"].startswith("https://web.archive.org/web/"), name


def test_osm_capacities_match_the_pinned_extract():
    if not PBF.exists():
        pytest.skip("run python -m src.ingest.osm (or dvc pull) first")
    import pyogrio

    want = {
        int(EVENTS["venues"][key]["osm"].split("/")[1]): c["value"]
        for key, c in caps()
        if CONFIG["sources"][c["source"]]["url"].startswith(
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

import argparse
import json

import pytest
import yaml

from src.sites import build as b
from src.sites.derive import BoxRejected

NEU = [-71.0952, 42.3354, -71.0832, 42.3442]
CONTRACT_STAGES = [
    "osm",
    "dem",
    "landcover",
    "weather",
    "calendars",
    "extract",
    "graph",
    "features",
    "shade",
    "tables",
    "venues",
    "gazetteer",
    "checks",
]


def in_order(ran):
    """The stages that run one after another (the pulls in b.PARALLEL run in threads)."""
    return [n for n in ran if n not in b.PARALLEL]


def stubs(ran, fail=None, error=None):
    """A stand-in for every stage that records the order; `fail` names one that raises."""

    def make(name):
        def step(record):
            ran.append(name)
            # Each stage sees the site in the configs.
            from src.ingest.common import load_config

            assert record.site_id in load_config()["sites"]
            if name == fail:
                raise error or RuntimeError("boom")
            if name == "features":
                return {"segments": 120, "segments_in_box": 40}
            return {}

        return step

    return {name: make(name) for name in b.STAGES}


def test_stages_are_the_contracts():
    assert b.STAGES == CONTRACT_STAGES


def test_build_runs_every_stage_in_order_and_records_it(site_dir, lookup):
    ran, seen = [], []
    record = b.build_site(NEU, progress=seen.append, lookup=lookup, steps=stubs(ran))
    assert sorted(ran) == sorted(CONTRACT_STAGES)
    assert in_order(ran) == in_order(CONTRACT_STAGES)
    assert record.status == "ready"
    assert (record.segments, record.segments_total) == (40, 120)
    assert record.build_s is not None

    # Progress: one call as each stage starts, then the end.
    assert [s["stage"] for s in seen[:-1]] == CONTRACT_STAGES
    assert seen[3]["status"] == "building"
    assert [s["name"] for s in seen[3]["stages"]] == ["osm", "dem", "landcover"]
    assert seen[-1]["status"] == "ready" and seen[-1]["error"] is None
    assert seen[-1]["metering"] == {
        "area_km2": record.area_km2,
        "segments": 40,
        "build_s": record.build_s,
    }

    done = json.loads((site_dir / record.site_id / "build.json").read_text())
    assert [s["name"] for s in done["stages"]] == CONTRACT_STAGES
    assert all(isinstance(s["seconds"], float) for s in done["stages"])
    assert done["segments"] == 40 and done["area_km2"] == record.area_km2
    on_disk = yaml.safe_load((site_dir / record.site_id / "site.yaml").read_text())
    assert on_disk["record"]["status"] == "ready"
    assert on_disk["record"]["segments"] == 40


def test_a_built_site_is_returned_at_once(site_dir, lookup):
    b.build_site(NEU, lookup=lookup, steps=stubs([]))
    ran = []
    record = b.build_site(NEU, lookup=lookup, steps=stubs(ran))
    assert ran == [] and record.status == "ready"
    b.build_site(NEU, lookup=lookup, steps=stubs(ran), force=True)
    assert sorted(ran) == sorted(CONTRACT_STAGES)


@pytest.mark.parametrize("stage", sorted(b.OPTIONAL))
def test_optional_layers_can_fail(site_dir, lookup, stage):
    ran = []
    record = b.build_site(NEU, lookup=lookup, steps=stubs(ran, fail=stage))
    assert sorted(ran) == sorted(CONTRACT_STAGES) and record.status == "ready"
    done = json.loads((site_dir / record.site_id / "build.json").read_text())
    skipped = [s for s in done["stages"] if "skipped" in s]
    assert [s["name"] for s in skipped] == [stage]


def test_a_failed_stage_stops_the_build_with_a_message(site_dir, lookup):
    ran, seen = [], []
    with pytest.raises(b.BuildFailed) as e:
        b.build_site(
            NEU,
            progress=seen.append,
            lookup=lookup,
            steps=stubs(
                ran,
                fail="extract",
                error=b.BuildFailed("OpenStreetMap has no walkable ways in this box."),
            ),
        )
    assert e.value.stage == "extract"
    assert in_order(ran) == ["osm", "extract"]
    assert set(b.PARALLEL) <= set(ran)
    assert seen[-1]["status"] == "failed"
    assert seen[-1]["error"] == "OpenStreetMap has no walkable ways in this box."
    site_id = seen[-1]["site_id"]
    done = json.loads((site_dir / site_id / "build.json").read_text())
    assert done["status"] == "failed" and done["stages"][-1]["failed"]


def test_overpass_failure_reads_as_a_sentence(site_dir, lookup):
    from src.ingest.osm import OverpassFailed

    with pytest.raises(b.BuildFailed, match="No map source answered"):
        b.build_site(
            NEU,
            lookup=lookup,
            steps=stubs([], fail="osm", error=OverpassFailed("all down")),
        )


def test_a_box_too_big_is_rejected_before_anything_runs(site_dir, lookup):
    ran = []
    with pytest.raises(BoxRejected):
        b.build_site([-71.2, 42.3, -71.1, 42.4], lookup=lookup, steps=stubs(ran))
    assert ran == [] and not site_dir.exists()


def test_cli_parses_a_bbox():
    assert b.parse_bbox("-71.1,42.3,-71.0,42.4") == [-71.1, 42.3, -71.0, 42.4]
    with pytest.raises(argparse.ArgumentTypeError):
        b.parse_bbox("1,2,3")


def test_list_sites_shows_built_boxes(site_dir, lookup):
    assert b.list_sites() == []
    record = b.build_site(NEU, lookup=lookup, steps=stubs([]))
    assert b.list_sites() == [
        {
            "site_id": record.site_id,
            "status": "ready",
            "bbox": record.bbox,
            "label": record.label,
        }
    ]

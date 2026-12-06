"""The area Melbourne's store siting serves covers the CBD and the held-out Lygon St sensors."""

from __future__ import annotations

from src.viewshed.surface import viewshed_config

# Sensor positions from the City of Melbourne's sensor locations table.
LYGON_HELD_OUT = {
    31: (144.96658911, -37.80169681),
    37: (144.96704554, -37.80107122),
    50: (144.96721013, -37.79808192),
}


def inside(box, lon, lat) -> bool:
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


def test_the_served_area_covers_the_cbd_and_lygon_st():
    cfg = viewshed_config()
    area = cfg["areas"][cfg["serving"]["melbourne"]]
    cbd = cfg["areas"]["melbourne_cbd"]["bbox"]
    assert area["site"] == "melbourne"
    box = area["bbox"]
    assert inside(box, cbd[0], cbd[1]) and inside(box, cbd[2], cbd[3])
    assert all(inside(box, lon, lat) for lon, lat in LYGON_HELD_OUT.values())


def test_the_lygon_st_sensors_are_held_out():
    import yaml

    from src.ingest.common import REPO_ROOT

    bias = yaml.safe_load((REPO_ROOT / "configs" / "bias.yaml").read_text())
    held = {int(s) for v in bias["holdout_precincts"].values() for s in v}
    assert set(LYGON_HELD_OUT) <= held

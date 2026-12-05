"""A site is configured in five places; a site missing from any of them breaks its build.

Sites drawn as a box (src/sites) are configured by a generated site.yaml that the config
loaders merge in; they must pass the same checks.
"""

import pytest
import yaml

from src.features.common import load_features_config
from src.ingest.common import REPO_ROOT, load_config

DATA = load_config()
FEATURES = load_features_config()
SITES = list(DATA["sites"])


def check_site(data, features, site):
    s = data["sites"][site]
    assert {"bbox", "center", "timezone", "dem"} <= set(s), site
    lon_min, lat_min, lon_max, lat_max = s["bbox"]
    assert lon_min < s["center"][0] < lon_max and lat_min < s["center"][1] < lat_max
    assert site in data["osm"]["extracts"]
    assert site in data["worldcover"]["tiles"]
    assert site in data["calendars"]["holidays"]
    assert "crs" in features["sites"][site]
    if s["dem"]["source"] == "usgs_3dep":
        assert "utm_epsg" in s and "res_m" in s["dem"]


def check_no_partial_sites(data, features):
    sites = set(data["sites"])
    for place in (
        data["osm"]["extracts"],
        data["worldcover"]["tiles"],
        data["calendars"]["holidays"],
        features["sites"],
    ):
        assert set(place) <= sites


@pytest.mark.parametrize("site", SITES)
def test_every_site_is_configured_everywhere(site):
    check_site(DATA, FEATURES, site)


def test_no_site_is_configured_only_in_some_places():
    check_no_partial_sites(DATA, FEATURES)


def test_only_the_training_site_counts_sensors():
    counting = [s for s in SITES if DATA["sites"][s].get("count_sensors")]
    assert counting == [FEATURES["counts_hourly"]["site"]]


# --------------------------------------------------------------------------------------------
# Generated sites
# --------------------------------------------------------------------------------------------


def raw(name):
    return yaml.safe_load((REPO_ROOT / "configs" / name).read_text())


@pytest.fixture
def generated(tmp_path, monkeypatch):
    """Two generated sites (one in the US, one elsewhere) in a fresh overlay folder."""
    from src.sites.derive import derive

    monkeypatch.setenv("STOA_SITE_DIR", str(tmp_path / "sites"))

    def lookup(country, iso):
        return lambda lon, lat, spec: {
            "address": {"country_code": country, "ISO3166-2-lvl4": iso, "city": "X"}
        }

    us = derive([-71.0952, 42.3354, -71.0832, 42.3442], lookup=lookup("us", "US-MA"))
    jp = derive([139.6955, 35.6545, 139.7065, 35.6635], lookup=lookup("jp", "JP-13"))
    us.write(), jp.write()
    return [us.site_id, jp.site_id]


def test_without_records_the_configs_are_the_files(tmp_path, monkeypatch):
    monkeypatch.setenv("STOA_SITE_DIR", str(tmp_path / "none"))
    assert load_config() == raw("data.yaml")
    assert load_features_config() == raw("features.yaml")
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("STOA_SITE_DIR", str(tmp_path / "empty"))
    assert load_config() == raw("data.yaml")


def test_generated_sites_pass_the_same_checks(generated):
    data, features = load_config(), load_features_config()
    for site in generated:
        check_site(data, features, site)
        assert data["sites"][site]["serve_variants"] == ["portable"]
        assert not data["sites"][site].get("count_sensors")
        assert features["sites"][site]["feature_mask"]["bbox"]
        assert "worldcover" in features["surroundings"]["sites"][site]
    check_no_partial_sites(data, features)
    # Configured sites keep their settings.
    for site in SITES:
        assert data["sites"][site] == DATA["sites"][site]
        assert features["sites"][site] == FEATURES["sites"][site]
    assert data["osm"]["overpass"] == DATA["osm"]["overpass"]


def test_a_record_cannot_change_a_configured_site(generated, tmp_path):
    folder = tmp_path / "sites" / "melbourne"
    folder.mkdir()
    (folder / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "site_id": "melbourne",
                "data": {"sites": {"melbourne": {"timezone": "UTC", "extra": 1}}},
                "features": {"network_metrics": {"radii_m": [1]}},
            }
        )
    )
    data, features = load_config(), load_features_config()
    assert data["sites"]["melbourne"] == DATA["sites"]["melbourne"]
    assert features["network_metrics"] == FEATURES["network_metrics"]


def test_a_record_in_the_wrong_folder_is_ignored(generated, tmp_path):
    other = tmp_path / "sites" / "box-00000000"
    other.mkdir()
    (other / "site.yaml").write_text(yaml.safe_dump({"site_id": "box-11111111"}))
    assert "box-11111111" not in load_config()["sites"]

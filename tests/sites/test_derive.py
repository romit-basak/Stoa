import json

import pytest

from src.sites import derive as d
from tests.sites.conftest import place

NEU = [-71.0952, 42.3354, -71.0832, 42.3442]
PARIS = [2.3410, 48.8525, 2.3530, 48.8615]
TOKYO = [139.6955, 35.6545, 139.7065, 35.6635]


def fixed(answer):
    def fake(lon, lat, spec):
        return answer

    return fake


def failing(lon, lat, spec):
    raise ConnectionError("no network")


@pytest.mark.parametrize(
    "bbox, epsg, tz, tiles",
    [
        (NEU, 32619, "America/New_York", ["N42W072"]),
        (PARIS, 32631, "Europe/Paris", ["N48E000"]),
        (TOKYO, 32654, "Asia/Tokyo", ["N33E138"]),
        ([151.20, -33.87, 151.21, -33.862], 32756, "Australia/Sydney", ["S36E150"]),
    ],
)
def test_crs_timezone_and_tiles(site_dir, bbox, epsg, tz, tiles):
    r = d.derive(bbox, lookup=fixed(place("fr", "FR-IDF")))
    assert r.crs == epsg
    assert r.timezone == tz
    assert r.worldcover_tiles == tiles
    assert r.serve_variants == ["portable"]


def test_melbourne_and_neu_tiles_match_the_configured_ones():
    assert d.worldcover_tiles([144.892, -37.856, 144.997, -37.770]) == ["S39E144"]
    assert d.worldcover_tiles([-71.100, 42.329, -71.077, 42.349]) == ["N42W072"]
    # A box over a tile edge needs both tiles.
    assert d.worldcover_tiles([2.0, 44.99, 2.1, 45.01]) == ["N42E000", "N45E000"]


def test_build_extent_covers_the_metric_buffer(site_dir, lookup):
    r = d.derive(NEU, lookup=lookup)
    lon_min, lat_min, lon_max, lat_max = r.build_bbox
    # 1,700 m is about 0.0153 degrees of latitude; the UTM grid's tilt adds a little.
    assert NEU[1] - 0.0165 < lat_min <= NEU[1] - 0.0153
    assert NEU[3] + 0.0153 <= lat_max < NEU[3] + 0.0165
    assert lon_min < NEU[0] - 0.02 and lon_max > NEU[2] + 0.02
    assert lon_min < r.center[0] < lon_max and lat_min < r.center[1] < lat_max


@pytest.mark.parametrize(
    "country, iso, dem, res",
    [
        ("us", "US-MA", "usgs_3dep", 10.0),
        ("au", "AU-VIC", "ga_5m", None),
        ("fr", "FR-IDF", "srtm", None),
        ("jp", "JP-13", "srtm", None),
    ],
)
def test_dem_source_follows_the_country(site_dir, country, iso, dem, res):
    r = d.derive(PARIS, lookup=fixed(place(country, iso)))
    assert (r.dem_source, r.dem_res_m) == (dem, res)
    assert r.country == country.upper()


def test_holidays_use_supported_subdivisions_only(site_dir):
    us = d.derive(NEU, lookup=fixed(place("us", "US-MA")))
    assert us.holidays == {"country": "US", "subdiv": "MA", "language": "en_US"}
    fr = d.derive(PARIS, lookup=fixed(place("fr", "FR-IDF")))
    assert fr.holidays["country"] == "FR" and fr.holidays["subdiv"] is None


def test_a_failed_lookup_means_no_holidays_and_says_so(site_dir):
    r = d.derive(PARIS, lookup=failing)
    assert r.country is None
    assert r.holidays["country"] is None and "lookup failed" in r.holidays["note"]
    assert r.place_source.startswith("none")
    assert r.dem_source == "srtm"
    assert r.label.startswith("Box at 48.")


def test_no_dem_beyond_srtm_coverage(site_dir):
    r = d.derive([20.0, 70.0, 20.02, 70.005], lookup=fixed(place("no", "NO-55")))
    assert r.dem_source == "none"
    assert "dem" not in r.config()["features"]["surroundings"]["sites"][r.site_id]


def test_label_is_short(site_dir):
    r = d.derive(PARIS, lookup=fixed(place("fr", "FR-IDF", "Paris", "Saint-Merri")))
    assert r.label == "Saint-Merri, Paris"


@pytest.mark.parametrize(
    "bbox, words",
    [
        ([2.30, 48.85, 2.33, 48.87], "km²"),  # about 4.9 km²
        ([179.999, 0.0, -179.999, 0.005], "antimeridian"),
        ([10.0, 85.0, 10.01, 85.005], "poles"),
        ([10.0, -85.0, 10.01, -84.995], "poles"),
        ([2.0, 48.0, 2.0, 48.0], "no area"),
        (["a", 1, 2, 3], "four numbers"),
        ([1, 2, 3], "four numbers"),
        ([200, 0, 201, 0.001], "Longitudes"),
    ],
)
def test_boxes_that_cannot_be_built_are_rejected(site_dir, lookup, bbox, words):
    with pytest.raises(d.BoxRejected, match=words):
        d.derive(bbox, lookup=lookup)


def test_box_rejected_is_a_value_error():
    assert issubclass(d.BoxRejected, ValueError)


def test_area_is_geodesic():
    # 0.01 degrees of longitude are shorter at 60 degrees than at the equator.
    equator = d.geodesic_area_km2([0, 0, 0.01, 0.01])
    north = d.geodesic_area_km2([0, 60, 0.01, 60.01])
    assert equator == pytest.approx(1.2308, rel=1e-3)
    assert north == pytest.approx(equator / 2, rel=0.01)


def test_id_is_stable_under_rounding():
    a = d.box_id(NEU)
    assert a.startswith("box-") and len(a) == 12
    assert d.box_id([v + 0.00001 for v in NEU]) == a
    assert d.box_id([v + 0.001 for v in NEU]) != a
    assert d.box_id(PARIS) != a


def test_record_round_trips_through_site_yaml(site_dir, lookup):
    r = d.derive(NEU, lookup=lookup)
    path = r.write()
    assert path == site_dir / r.site_id / "site.yaml"
    assert "&id" not in path.read_text()  # no YAML anchors
    back = d.SiteRecord.read(r.site_id)
    assert back == r


def test_reverse_geocode_is_cached(site_dir, monkeypatch):
    calls = []

    class Answer:
        def raise_for_status(self):
            pass

        def json(self):
            return place()

    def get(url, params, headers, timeout):
        calls.append(params)
        assert "Stoa" in headers["User-Agent"]
        return Answer()

    monkeypatch.setattr(d.requests, "get", get)
    spec = {"reverse_url": "https://example.invalid/reverse", "min_interval_s": 0}
    assert d.reverse_geocode(2.347, 48.857, spec)["address"]["city"] == "Boston"
    assert d.reverse_geocode(2.347, 48.857, spec)["address"]["city"] == "Boston"
    assert len(calls) == 1
    cached = list((site_dir / "_cache" / "nominatim").glob("*.json"))
    assert len(cached) == 1 and json.loads(cached[0].read_text())["address"]


def test_validate_box_needs_no_network(site_dir):
    site_id, area = d.validate_box(NEU)
    assert site_id == d.box_id(NEU) and 0.9 < area < 1.0
    with pytest.raises(d.BoxRejected, match="km²"):
        d.validate_box([2.30, 48.85, 2.33, 48.87])

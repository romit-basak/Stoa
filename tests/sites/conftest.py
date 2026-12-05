import pytest


def place(country="us", iso="US-MA", city="Boston", suburb="Fenway"):
    """A Nominatim reverse answer, as far as derive reads it."""
    return {
        "display_name": f"{suburb}, {city}, somewhere",
        "address": {
            "suburb": suburb,
            "city": city,
            "country_code": country,
            "ISO3166-2-lvl4": iso,
        },
    }


@pytest.fixture
def site_dir(tmp_path, monkeypatch):
    """An empty overlay folder for generated site records."""
    d = tmp_path / "sites"
    monkeypatch.setenv("STOA_SITE_DIR", str(d))
    return d


@pytest.fixture
def lookup():
    def fake(lon, lat, spec):
        return place()

    return fake

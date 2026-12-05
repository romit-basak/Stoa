"""src/api/weather.py: which weather covers an agent run's hours."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.api.features import BadHours
from src.api.weather import ForecastWeather, covering, read_archive

CFG = {
    "sites": {"x": {"center": [0.0, 0.0]}},
    "weather": {"hourly": ["temperature_2m"]},
}


def payload(start: str, hours: int, value: float) -> dict:
    times = pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M")
    return {
        "utc_offset_seconds": 0,
        "hourly": {"time": list(times), "temperature_2m": [value] * hours},
    }


def forecast(start: str = "2026-12-01", hours: int = 48) -> ForecastWeather:
    return ForecastWeather(CFG, "x", fetch=lambda params: payload(start, hours, 20.0))


def utc(*stamps: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(stamps)).tz_localize("UTC"))


def archive_dir(tmp_path, start: str = "2026-01-01", hours: int = 24 * 300):
    (tmp_path / "x_openmeteo_2026.json").write_text(
        json.dumps(payload(start, hours, 10.0))
    )
    return tmp_path


def test_hours_the_forecast_covers_use_the_forecast(tmp_path):
    def no_archive():
        raise AssertionError("the archive shouldn't be read")

    got = covering(utc("2026-12-01 05:00"), forecast(), no_archive, [])
    assert got.loc[pd.Timestamp("2026-12-01 05:00", tz="UTC"), "temperature_2m"] == 20.0


def test_older_hours_fall_back_to_the_archive(tmp_path):
    folder = archive_dir(tmp_path)
    got = covering(
        utc("2026-03-01 05:00"), forecast(), lambda: read_archive(folder, "x"), []
    )
    assert got.loc[pd.Timestamp("2026-03-01 05:00", tz="UTC"), "temperature_2m"] == 10.0
    assert "archive" in got.attrs["source"]


def test_hours_between_the_archive_and_the_forecast_are_refused(tmp_path):
    # The archive ends late October; the forecast starts 1 December. November has neither.
    folder = archive_dir(tmp_path)
    with pytest.raises(BadHours, match="archive ends 2026-10-27"):
        covering(
            utc("2026-11-15 05:00"), forecast(), lambda: read_archive(folder, "x"), []
        )


def test_no_archive_is_a_clear_refusal_not_a_crash(tmp_path):
    with pytest.raises(BadHours, match="no weather archive"):
        covering(
            utc("2026-03-01 05:00"), forecast(), lambda: read_archive(tmp_path, "x"), []
        )

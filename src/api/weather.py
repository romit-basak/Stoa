"""Hourly weather for serving: Open-Meteo's forecast, in the shape training's archive has.

Training joins Open-Meteo's ERA5 archive (src/ingest/weather.py, read by
counts_hourly.read_weather). The archive lags real time by days, so predictions use the
forecast endpoint: same provider, same nine variables, but a forecast rather than a
reanalysis. That difference is the one known gap between served and trained inputs
(docs/api/serving.md). The forecast covers the past `past_days` and the next
`forecast_days` (Open-Meteo allows 92 and 16). An hour is served only if every variable
has a value for it: the forecast's last few hours come back empty (null), and a request
for them is refused rather than predicted with the weather missing.

Asked in GMT, so its timestamps are UTC with no daylight-saving offset to undo. A fetched
table is kept for `ttl_s` seconds, since a forecast changes only every hour or so.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.api.features import BadHours
from src.api.timing import stage
from src.features import counts_hourly as ch

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


class WeatherUnavailable(RuntimeError):
    """The forecast couldn't be fetched or lacks a variable: the API answers 503."""


def to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """An Open-Meteo response as a table indexed by UTC hour (as read_weather builds it)."""
    df = pd.DataFrame(payload["hourly"])
    df["ts_utc"] = (
        pd.to_datetime(df.pop("time"))
        - pd.Timedelta(seconds=payload.get("utc_offset_seconds", 0))
    ).dt.tz_localize("UTC")
    return df.drop_duplicates("ts_utc", keep="last").set_index("ts_utc").sort_index()


class ForecastWeather:
    def __init__(
        self,
        data_cfg: dict[str, Any],
        site: str,
        past_days: int = 92,
        forecast_days: int = 16,
        ttl_s: float = 3600,
        fetch: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        interval_vars: list[str] | None = None,
    ) -> None:
        s = data_cfg["sites"][site]
        self.variables = list(data_cfg["weather"]["hourly"])
        self.interval_vars = list(interval_vars or [])
        self.params = {
            "latitude": s["center"][1],
            "longitude": s["center"][0],
            "hourly": ",".join(data_cfg["weather"]["hourly"]),
            "timezone": "GMT",
            "past_days": past_days,
            "forecast_days": forecast_days,
        }
        self.ttl_s = ttl_s
        self.fetch = fetch or self._fetch
        self._table: pd.DataFrame | None = None
        self._at = 0.0

    @staticmethod
    def _fetch(params: dict[str, Any]) -> dict[str, Any]:
        r = requests.get(FORECAST_URL, params=params, timeout=20)
        r.raise_for_status()
        return r.json()

    def table(self) -> pd.DataFrame:
        if self._table is None or time.monotonic() - self._at > self.ttl_s:
            try:
                with stage("weather.fetch"):
                    table = to_frame(self.fetch(self.params))
            except Exception as e:  # any fetch or parse failure is a 503
                raise WeatherUnavailable(f"weather forecast unavailable: {e}") from e
            missing = [v for v in self.variables if v not in table.columns]
            if missing:
                raise WeatherUnavailable(f"weather forecast lacks {missing}")
            table.attrs["source"] = "Open-Meteo forecast (CC BY 4.0)"
            self._table, self._at = table, time.monotonic()
        return self._table

    def for_hours(self, ts_utc: pd.Series) -> pd.DataFrame:
        """The table, after checking every hour asked for gets a value for every variable,
        joined as training joins it (interval variables from the next hour's row)."""
        with stage("weather"):
            return self._for_hours(ts_utc)

    def _for_hours(self, ts_utc: pd.Series) -> pd.DataFrame:
        table = self.table()
        joined = ch.weather_for_counts(
            ts_utc, table[self.variables], self.interval_vars
        )
        empty = joined.isna().any(axis=1).to_numpy()
        if empty.any():
            complete = (
                ch.weather_for_counts(
                    pd.Series(table.index), table[self.variables], self.interval_vars
                )
                .notna()
                .all(axis=1)
            )
            hours = table.index[complete.to_numpy()]
            span = (
                f"{hours.min():%Y-%m-%d %H:%M} to {hours.max():%Y-%m-%d %H:%M} UTC"
                if len(hours)
                else "no hours"
            )
            raise BadHours(
                f"{int(empty.sum())} hour(s) have no weather forecast; it covers {span}"
            )
        return table


ARCHIVE_SOURCE = "Open-Meteo archive, ERA5 (CC BY 4.0)"


def read_archive(folder: Path, site: str) -> pd.DataFrame:
    """The past weather a release holds (src/serving/publish.py), as training reads it.

    Raises BadHours when there is none, rather than failing inside read_weather."""
    if not any(folder.glob(f"{site}_openmeteo_*.json")):
        raise BadHours(f"no weather archive is held for {site}")
    archive = ch.read_weather(folder, site)
    archive.attrs["source"] = ARCHIVE_SOURCE
    return archive


def covering(
    ts_utc: pd.Series,
    forecast: ForecastWeather | None,
    archive: Callable[[], pd.DataFrame],
    interval_vars: list[str],
) -> pd.DataFrame:
    """Weather that covers every hour asked for, or BadHours saying why there is none.

    The forecast comes first: it covers the past 92 days and the next 16, so recent days are
    there however old the release is. Older days fall back to the release's archive. The
    archive stops about a week before the release was published and never grows in the
    image, so without this order the days between its end and the forecast's reach would
    get no weather rows, and the model would predict with its weather features empty. Hours
    neither covers are refused, never predicted without weather. The API's own past-day path
    (src/api/app.py, `weather_for`) follows the same order.
    """
    reason = "no weather forecast is set up"
    if forecast is not None:
        try:
            return forecast.for_hours(ts_utc)
        except (BadHours, WeatherUnavailable) as e:
            reason = str(e)
    with stage("weather"):
        table = archive()
        got = ch.weather_for_counts(ts_utc, table, interval_vars)
    if got.isna().any(axis=1).any():
        raise BadHours(
            f"{reason}; and the weather archive ends {table.index.max():%Y-%m-%d %H:%M} "
            "UTC, so some hours have no weather"
        )
    return table

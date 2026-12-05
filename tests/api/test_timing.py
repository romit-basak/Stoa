"""Server-Timing on every response, and the profile mode that only STOA_PROFILE=1 turns on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import timing
from src.api.app import create_app
from tests.api.test_app import fake_weather, loaded, tables  # noqa: F401 (fixture)


def parse(value: str) -> dict[str, float]:
    out = {}
    for part in value.split(","):
        name, dur = part.strip().split(";dur=")
        out[name] = float(dur)
    return out


def test_header_counts_dotted_stages_inside_their_parent():
    value = timing.header({"features": 0.4, "features.events": 0.3, "model": 0.1}, 0.6)
    got = parse(value)
    assert got["features.events"] == 300.0
    # other = total - (features + model); the dotted stage isn't counted twice.
    assert got["other"] == pytest.approx(100.0)
    assert got["total"] == 600.0


def test_stage_outside_a_request_is_a_no_op():
    with timing.stage("anything"):
        pass  # no collector, nothing recorded, no error


def _tiny_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(timing.ServerTiming)

    @app.get("/work")
    def work() -> dict[str, int]:
        with timing.stage("a"), timing.stage("a.inner"):
            sum(range(10_000))
        with timing.stage("a"):  # a stage entered twice adds up
            pass
        return {"ok": 1}

    return app


def test_middleware_adds_server_timing(monkeypatch):
    monkeypatch.delenv("STOA_PROFILE", raising=False)
    with TestClient(_tiny_app()) as c:
        r = c.get("/work", params={"profile": 1})
    # Profile mode is off: ?profile=1 is ignored and the normal body comes back.
    assert r.json() == {"ok": 1}
    got = parse(r.headers["server-timing"])
    assert {"a", "a.inner", "other", "total"} <= set(got)
    assert got["a"] >= got["a.inner"]


def test_profile_mode_needs_the_environment_variable(monkeypatch):
    monkeypatch.setenv("STOA_PROFILE", "1")
    with TestClient(_tiny_app()) as c:
        normal = c.get("/work")
        prof = c.get("/work", params={"profile": 1})
    assert normal.json() == {"ok": 1}
    assert prof.headers["content-type"].startswith("text/plain")
    text = prof.text
    assert text.startswith("status 200")
    assert "cumulative" in text and "environment:" in text
    assert "os.cpu_count" in text


def test_predict_reports_its_stages(tables):  # noqa: F811 (fixture)
    app = create_app(tables, {"rich": loaded()}, fake_weather(tables.data_cfg))
    hours = [f"2026-11-24T{h:02d}:00" for h in (8, 9)]
    with TestClient(app) as c:
        r = c.post("/predict", json={"segment_ids": ["100-0"], "hours": hours})
    assert r.status_code == 200
    got = parse(r.headers["server-timing"])
    for name in ("weather", "features", "features.events", "model", "assemble"):
        assert name in got, name
    assert got["total"] >= got["features"]
    assert pd.notna(got["other"])


def test_predict_body_matches_the_pydantic_response():
    """The hand-written JSON has the fields and values PredictResponse would give."""
    import json

    import numpy as np

    from src.api.app import Prediction, PredictResponse, predict_body

    ts = pd.Series(
        pd.to_datetime(["2026-11-24 08:00", "2026-11-24 09:00"] * 2).tz_localize(
            "Australia/Melbourne"
        )
    )
    rows = pd.DataFrame({"segment_id": ["a", "a", "b", "b"], "ts_local": ts})
    out = pd.DataFrame(
        {
            "predicted": np.array([12.34, 0.05, 7.25, np.nan], dtype="float32"),
            "lower": np.array([6.0, 0.0, 3.15, 1.0], dtype="float32"),
            "upper": np.array([30.0, 1.0, 15.5, 2.0], dtype="float32"),
        }
    )
    sources = {"weather": "test", "calendar_years_not_covered": [np.int32(2031)]}
    got = json.loads(predict_body("melbourne", "rich", "m v1", rows, out, sources))
    want = PredictResponse(
        site="melbourne",
        variant="rich",
        model_version="m v1",
        predictions=[
            Prediction(
                segment_id=s,
                hour=t.strftime("%Y-%m-%dT%H:%M"),
                predicted_count=round(float(p), 1),
                lower=round(float(lo), 1),
                upper=round(float(hi), 1),
                model_version="m v1",
            )
            for s, t, p, lo, hi in zip(
                rows["segment_id"], ts, out["predicted"], out["lower"], out["upper"]
            )
        ],
        sources={"weather": "test", "calendar_years_not_covered": [2031]},
    )
    assert got == json.loads(want.model_dump_json())
    assert (
        got["predictions"][3]["predicted_count"] is None
    )  # NaN, as pydantic writes it


def test_site_tables_read_event_inputs_once_and_copies_read_their_own(tables):  # noqa: F811
    import dataclasses

    assert tables.events is tables.events  # cached on the instance
    copy_ = dataclasses.replace(tables)
    assert "events" not in copy_.__dict__  # an edited copy doesn't inherit them
    rich_rows, rich_segs = tables.columns("rich")
    assert rich_rows and rich_segs
    with pytest.raises(ValueError):
        tables.columns("nope")


def test_hour_features_built_once_per_hour_match_building_them_per_row(tables):  # noqa: F811
    """features_for_rows builds time and weather per distinct hour and repeats them; the
    result must equal building them on every row, in any row order."""
    from src.api.features import features_for_rows, grid, localize
    from src.features import counts_hourly as ch

    hours = [
        pd.Timestamp("2026-11-24 06:00") + pd.Timedelta(hours=i) for i in range(30)
    ]
    rows = grid(["100-0", "100-1", "200-0"], localize(hours, tables.timezone))
    rows = rows.sample(frac=1.0, random_state=3)  # shuffled, index kept
    weather = fake_weather(tables.data_cfg).table()
    got = features_for_rows(tables, rows, weather, "rich")
    cfg = tables.fcfg["counts_hourly"]
    time = ch.time_features(
        rows, tables.holidays, tables.school, tables.uni, tables.center, cfg
    )
    wx = ch.weather_for_counts(rows["ts_utc"], weather, cfg["weather_interval_vars"])
    assert got.index.equals(rows.index)
    for col in ("hour_local", "weekday", "sun_elevation_deg", "is_public_holiday"):
        if col in got.columns:
            assert np.array_equal(got[col].to_numpy(), time[col].to_numpy("float32")), (
                col
            )
    for col in wx.columns:
        if col in got.columns:
            pd.testing.assert_series_equal(got[col], wx[col], check_names=False)


def test_large_responses_are_gzipped_for_clients_that_ask(tables):  # noqa: F811
    app = create_app(tables, {"rich": loaded()}, fake_weather(tables.data_cfg))
    hours = [f"2026-11-2{d}T{h:02d}:00" for d in (4, 5) for h in range(24)]
    body = {"segment_ids": ["100-0", "100-1", "200-0"], "hours": hours}
    with TestClient(app) as c:
        zipped = c.post("/predict", json=body, headers={"Accept-Encoding": "gzip"})
        plain = c.post("/predict", json=body, headers={"Accept-Encoding": "identity"})
    assert zipped.headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in plain.headers
    assert zipped.json() == plain.json()
    assert "server-timing" in zipped.headers


def test_shade_rows_are_the_rows_a_filter_would_keep(tables):  # noqa: F811
    import dataclasses

    shade = pd.DataFrame(
        {
            "segment_id": ["b", "a", "b", "c", "a", "b"],
            "sun_bin": [0, 0, 1, 0, 1, 2],
            "shade_portable": np.arange(6, dtype="float32"),
            "shade_rich": np.arange(6, dtype="float32") / 10,
        }
    )
    t = dataclasses.replace(tables, shade=shade)
    got = t.shade_rows(pd.Series(["b", "z", "a", "b"]))
    want = shade[shade["segment_id"].isin(["a", "b"])]
    key = ["segment_id", "sun_bin"]
    pd.testing.assert_frame_equal(
        got.sort_values(key).reset_index(drop=True),
        want.sort_values(key).reset_index(drop=True),
    )
    assert t.shade_rows(pd.Series(["z"])).empty
    assert tables.shade_rows(pd.Series(["a"])) is None  # no shade table

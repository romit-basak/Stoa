"""Server-Timing on every response, and the profile mode that only STOA_PROFILE=1 turns on."""

from __future__ import annotations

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

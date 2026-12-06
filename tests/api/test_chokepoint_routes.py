"""POST /agent/sessions/{sid}/bundles/{bid}/chokepoint with a stubbed microsim service."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pyproj import Transformer
from shapely.geometry import box

from src.api import chokepoint_routes as cr
from src.simulation import chokepoint_run
from tests.simulation.test_chokepoint import ROUTES, cross_edges
from tests.simulation.test_microsim import FakeJuPedSim

CRS = "EPSG:26919"
ORIGIN = (327_000.0, 4_689_000.0)  # near Boston, in UTM 19N
TO_WGS84 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def forecast_routes(per_block=10.0):
    starts = np.zeros((4, 12))
    starts[:, 3:6] = per_block
    return cr.ForecastRoutes(
        routes=ROUTES.assign(phase="departure", length_m=800.0, starts=list(starts)),
        blocks=pd.date_range("2026-12-12 21:00", periods=12, freq="5min"),
        speed_mps=1.3,
    )


class Sessions:
    def __init__(self, bundles):
        self.bundles = bundles

    def get(self, sid):
        if sid != "ses-1":
            raise HTTPException(404, "no session")
        return SimpleNamespace(session=SimpleNamespace(bundles=self.bundles))


def client(call=None, buildings=True):
    bundles = {
        "b-forecast": SimpleNamespace(kind="forecast", routes=forecast_routes()),
        "b-run": SimpleNamespace(kind="prediction"),
    }
    deps = SimpleNamespace(sessions=Sessions(bundles), site="neu_boston")
    x, y = ORIGIN
    geo = cr.SiteGeometry(
        crs=CRS,
        edges=cross_edges(ORIGIN),
        buildings=[box(x + 10, y + 10, x + 60, y + 60)] if buildings else None,
    )
    calls = []

    def fake_call(payload, timeout_s):
        calls.append((payload, timeout_s))
        return chokepoint_run.run(payload, jps=FakeJuPedSim)

    app = FastAPI()
    app.include_router(
        cr.router(
            lambda: deps,
            routes_for=lambda b: getattr(b, "routes", None),
            geometry_for=lambda site: geo,
            call=call or fake_call,
        )
    )
    return TestClient(app), calls


def lonlat(dx=0.5, dy=0.5):
    return list(TO_WGS84.transform(ORIGIN[0] + dx, ORIGIN[1] + dy))


URL = "/agent/sessions/ses-1/bundles/b-forecast/chokepoint"


def test_the_response_has_the_contract_shape():
    c, calls = client()
    r = c.post(URL, json={"point": lonlat(), "radius_m": 150, "minutes": 15})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["kind"] == "microsim" and b["dt_s"] == 0.5
    assert b["t0"] == "2026-12-12T21:20:00"
    assert b["area"]["type"] == "Polygon"
    lon, lat = b["area"]["coordinates"][0][0]
    assert -71.2 < lon < -71.0 and 42.2 < lat < 42.5
    a = b["agents"][0]
    assert set(a) == {"id", "t_start", "track"}
    assert len(a["track"][0]) == 2 and -71.2 < a["track"][0][0] < -71.0
    assert [c["block"] for c in b["counts_5min"]] == [
        "2026-12-12T21:20:00",
        "2026-12-12T21:25:00",
        "2026-12-12T21:30:00",
    ]
    keys = {f["key"]: f for f in b["figures"]}
    assert keys["agents"]["value"] == len(b["agents"]) == len(calls[0][0]["agents"])
    assert keys["agents"]["unit"] == "people"
    assert b["caveats"][0].startswith("Planning guidance only")
    assert "Jülich" in b["caveats"][1]
    assert "3 m either side" in b["caveats"][2]
    assert len(b["caveats"]) == 3
    assert calls[0][1] == cr.chokepoint_settings()["timeout_s"]
    assert calls[0][0]["model"] == {"speed_mps": 1.3}


def test_no_buildings_adds_a_caveat():
    c, _ = client(buildings=False)
    r = c.post(URL, json={"point": lonlat()})
    assert r.status_code == 200
    assert any("footprints" in x for x in r.json()["caveats"])


def test_a_point_far_from_every_route_is_422():
    c, calls = client()
    r = c.post(URL, json={"point": lonlat(2000, 2000)})
    assert r.status_code == 422 and "within 150 m" in r.json()["detail"]
    assert calls == []


def test_only_a_forecast_bundle_with_routes_will_do():
    c, _ = client()
    r = c.post(
        "/agent/sessions/ses-1/bundles/b-run/chokepoint", json={"point": lonlat()}
    )
    assert r.status_code == 422
    r = c.post(
        "/agent/sessions/ses-1/bundles/nope/chokepoint", json={"point": lonlat()}
    )
    assert r.status_code == 404


def test_service_down_is_503():
    def down(payload, timeout_s):
        raise cr.ServiceDown("connection refused")

    c, _ = client(call=down)
    r = c.post(URL, json={"point": lonlat()})
    assert r.status_code == 503


def test_limits_are_checked_before_anything_runs():
    c, calls = client()
    assert c.post(URL, json={"point": lonlat(), "minutes": 30}).status_code == 422
    assert c.post(URL, json={"point": lonlat(), "radius_m": 5000}).status_code == 422
    assert calls == []


def test_unset_service_url_is_service_down(monkeypatch):
    monkeypatch.delenv(cr.ENV_URL, raising=False)
    with pytest.raises(cr.ServiceDown):
        cr.call_service({}, 1.0)


def test_today_bundles_have_no_routes_yet():
    assert cr.forecast_routes_for(SimpleNamespace(kind="forecast")) is None
    assert cr.forecast_routes_for(SimpleNamespace(kind="prediction")) is None


class Answer:
    def __init__(self, status, body=None):
        self.status_code, self._body = status, body or {}

    def json(self):
        return self._body


@pytest.mark.parametrize("status", [500, 502, 503])
def test_service_errors_are_service_down(monkeypatch, status):
    import requests

    monkeypatch.setenv(cr.ENV_URL, "http://microsim.test")
    monkeypatch.setattr(requests, "post", lambda *a, **k: Answer(status))
    with pytest.raises(cr.ServiceDown):
        cr.call_service({}, 1.0)


def test_a_refused_run_is_passed_on_as_422(monkeypatch):
    import requests

    seen = {}

    def post(url, json, timeout, headers=None):
        seen.update(url=url, timeout=timeout)
        return Answer(422, {"detail": "at most 2000 agents"})

    monkeypatch.setenv(cr.ENV_URL, "http://microsim.test/")
    monkeypatch.setattr(requests, "post", post)
    with pytest.raises(HTTPException) as e:
        cr.call_service({}, 150)
    assert e.value.status_code == 422
    assert seen == {"url": "http://microsim.test/run", "timeout": 150}

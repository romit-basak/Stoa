"""POST /storefronts/compare with fake links, the fake model and fake weather of test_app."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer

from src.api import storefronts as sf
from src.api.app import create_app
from src.viewshed.surface import viewshed_config
from tests.api.test_app import fake_weather, loaded, tables  # noqa: F401 (fixture)

CRS = 28355
A = (144.9647, -37.8140)  # candidate A's click
B = (144.9600, -37.8100)


def fake_links() -> sf.StorefrontTables:
    to = Transformer.from_crs(4326, CRS, always_xy=True)
    ax, ay = to.transform(*A)
    bx, by = to.transform(*B)
    faces = pd.DataFrame(
        {
            "face_point_id": [0, 1, 2],
            "wall_id": [0, 0, 1],
            # A's storefront is two face points 4 m apart facing south; B's is one.
            "x": [ax, ax + 4, bx],
            "y": [ay, ay, by],
            "z": 3.0,
            "nx": 0.0,
            "ny": -1.0,
            "normal_deg": 180.0,
            "segment_id": ["100-0", "100-0", "200-0"],
            "segment_dist_m": 5.0,
            "building_height_m": 20.0,
            "lon": [A[0], A[0], B[0]],
            "lat": [A[1], A[1], B[1]],
        }
    )
    links = pd.DataFrame(
        {
            "segment_id": ["100-0", "100-0", "100-1", "200-0"],
            "face_point_id": [0, 1, 0, 2],
            "vis_frac": 1.0,
            "dist_m": 10.0,
            "ahead_deg": 45.0,
            "w_fwd": [0.6, 0.6, 0.2, 0.1],
            "w_bwd": [0.4, 0.4, 0.2, 0.1],
            "w_any": [1.0, 1.0, 0.4, 0.2],
        }
    ).set_index("face_point_id")
    cfg = viewshed_config()
    return sf.StorefrontTables(
        site="melbourne",
        area="test_area",
        crs=CRS,
        faces=faces,
        links=links,
        splits=pd.DataFrame(
            {
                "segment_id": ["100-0"],
                "is_weekend": [False],
                "hour": [8],
                "split": [1.0],
            }
        ),
        settings=cfg["exposure"],
        meta={"crs": CRS, "links_settings": cfg["links"], "built_at": "2026-12-02"},
    )


@pytest.fixture
def client(tables):  # noqa: F811
    app = create_app(
        tables,
        {"rich": loaded()},
        fake_weather(tables.data_cfg),
        storefront_tables=fake_links(),
    )
    with TestClient(app) as c:
        yield c


def body(**kw):
    req = {
        "candidates": [
            {"lon": A[0], "lat": A[1], "label": "A"},
            {"lon": B[0], "lat": B[1], "label": "B"},
        ],
        "date": "2026-11-24",
    }
    req.update(kw)
    return req


def test_compare_gives_passby_and_exposure_per_candidate(client):
    r = client.post("/storefronts/compare", json=body())
    assert r.status_code == 200, r.text
    out = r.json()
    a, b = out["candidates"]
    assert a["fronting_segment"]["segment_id"] == "100-0"
    assert a["fronting_segment"]["has_sensor"] is True
    assert a["snapped"]["frontage_face_points"] == 2
    assert a["snapped"]["faces"] == "south"
    # The fake model predicts 10 x the hour on every segment.
    pb = {h["hour"][11:13]: h["predicted"] for h in a["passby"]["hourly"]}
    assert len(pb) == 24 and pb["09"] == 90.0
    ex = {h["hour"][11:13]: h for h in a["exposure"]["hourly"]}
    # The storefront is the mean of its two face points. At 09:00, with an even split,
    # face 0 gets 90 * (0.5 * 0.6 + 0.5 * 0.4) from 100-0 and 90 * 0.2 from 100-1; face 1
    # only the first.
    assert ex["09"]["exposure"] == pytest.approx((90 * 0.7 + 90 * 0.5) / 2, abs=0.1)
    # 08:00 has a measured split: everyone walks the drawn direction on 100-0.
    assert ex["08"]["exposure"] == pytest.approx((80 * 0.8 + 80 * 0.6) / 2, abs=0.1)
    assert ex["09"]["lower"] < ex["09"]["exposure"] < ex["09"]["upper"]
    assert a["exposure"]["seen_from_segments"] == 2
    assert a["exposure"]["segments_with_measured_split"] == 1
    assert out["ranking_by_exposure"] == [0, 1]
    assert a["rank_exposure"] == 1 and b["rank_exposure"] == 2
    assert out["model_version"] == "stoa-flow-rich v3"


def test_every_answer_says_impressions_not_customers(client):
    out = client.post("/storefronts/compare", json=body()).json()
    text = " ".join(out["caveats"])
    assert "visible impressions, not predicted customers" in text
    assert "Pass-by is not walk-in" in text
    assert "scenario edits" in text
    assert "not predicted customers" in out["note"]


def test_without_direction_both_ways_count(client):
    out = client.post("/storefronts/compare", json=body(directional=False)).json()
    ex = {h["hour"][11:13]: h for h in out["candidates"][0]["exposure"]["hourly"]}
    assert ex["09"]["exposure"] == pytest.approx((90 * 1.4 + 90 * 1.0) / 2, abs=0.1)
    assert out["settings"]["cone_deg"] is None


def test_a_week_is_168_hours_and_a_far_point_is_refused(client):
    req = body(date=None, week_start="2026-11-21")
    req["candidates"].append({"lon": 145.2, "lat": -37.9, "label": "far"})
    out = client.post("/storefronts/compare", json=req).json()
    assert out["period"]["hours"] == 168
    assert len(out["candidates"][0]["passby"]["hourly"]) == 168
    far = out["candidates"][2]
    assert "no building face" in far["error"] and "rank_exposure" not in far


@pytest.mark.parametrize(
    "change",
    [
        {"week_start": "2026-11-21"},  # both a date and a week
        {"date": None},  # neither
        {"candidates": [{"lon": A[0], "lat": A[1]}] * 11},
    ],
)
def test_bad_requests_are_422(client, change):
    assert client.post("/storefronts/compare", json=body(**change)).status_code == 422


def test_no_links_is_503(tables, monkeypatch):  # noqa: F811
    def missing(*a, **k):
        raise FileNotFoundError("not built")

    monkeypatch.setattr(sf.StorefrontTables, "load", classmethod(missing))
    app = create_app(tables, {"rich": loaded()}, fake_weather(tables.data_cfg))
    with TestClient(app) as c:
        r = c.post("/storefronts/compare", json=body())
        info = c.get("/storefronts")
    assert r.status_code == 503
    # The page's check: a site without links says so before any comparison is asked for.
    assert info.status_code == 503


def test_info_names_the_area(client):
    out = client.get("/storefronts").json()
    assert out["area"] and out["max_candidates"] == sf.MAX_CANDIDATES


def test_hours_without_weather_are_422(client):
    # Beyond the fake forecast and beyond any archive: refused, not predicted without weather.
    r = client.post("/storefronts/compare", json=body(date="2031-03-01"))
    assert r.status_code == 422 and "weather" in r.json()["detail"]


def test_compare_logs_one_prediction_summary(client, caplog):
    caplog.set_level("INFO", logger="stoa.api.predictions")
    r = client.post("/storefronts/compare", json=body())
    assert r.status_code == 200, r.text
    [s] = [
        r.json_fields for r in caplog.records if r.getMessage() == "prediction_summary"
    ]
    assert s["endpoint"] == "/storefronts/compare" and s["variant"] == "rich"
    assert s["model_version"] == "stoa-flow-rich v3"
    assert s["hours"] == 24 and s["rows"] == 24 * s["segments"]
    assert sum(s["hist"]) == s["rows"] and s["edited"] is False

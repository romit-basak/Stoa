"""POST /agent/sessions/{sid}/fair on the synthetic campus of tests/simulation/test_campus_event."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.api import fair_routes as fr
from src.simulation import campus_event as ce
from tests.simulation.test_campus_event import grid_network, setup


class Store:
    def get(self, sid):
        if sid != "s1":
            raise HTTPException(404, f"no session {sid}")


def lines_for(s) -> list:
    """Segment lines in made-up lon/lat (the grid's metres scaled down), in the setup's order."""
    g = grid_network().edges.set_index("segment_id").geometry
    return [
        [[-71.09 + x / 1e5, 42.34 + y / 1e5] for x, y in g[sid].coords]
        for sid in s.segments["segment_id"]
    ]


CFG = {
    "site": "testsite",
    "zones": {"A": {}, "B": {}},
    "event": {"date": "2026-09-08", "start": "12:30", "end": "16:30"},
    "live": {
        "crowd": 400,
        "max_crowd": 1000,
        "on_campus_share": 1.0,
        "t_split": "even",
        "seed": 1,
        "max_routes": 50,
    },
    "categories": {
        "A": {"tables": {"Greek life": 20, "Faith": 10}},
        "B": {"tables": {"Faith": 10}},
    },
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        ce,
        "load_event_config",
        lambda name: dict(CFG) if name == "fair_test" else {"site": "x"},
    )
    s = setup()
    lines = lines_for(s)
    app = FastAPI()
    app.include_router(
        fr.router(
            lambda: SimpleNamespace(sessions=Store(), site="testsite"),
            setup_for=lambda ev: (s, lines),
        )
    )
    return TestClient(app)


def test_runs_and_returns_zones_animation_and_caveats(client):
    r = client.post("/agent/sessions/s1/fair", json={"event": "fair_test"})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["kind"] == "fair" and b["inputs"]["crowd"] == {
        "value": 400,
        "source": "default",
        "evidence": "configs/fair_test.yaml live.crowd (no attendance is published)",
    }
    zones = {z["zone"]: z for z in b["zones"]}
    assert set(zones) == {"A", "B"}
    assert (
        zones["A"]["mostly"] == "Greek life" and zones["A"]["categories"]["Faith"] == 10
    )
    assert zones["A"]["chose_it"] + zones["B"]["chose_it"] >= 400
    a = b["animation"]
    assert a["kind"] == "forecast" and len(a["blocks"]) == len(
        a["segments"][0]["walkers"]
    )
    assert a["people_per_dot"] == 1
    for rt in a["routes"]:
        assert rt["segs"] and all(0 <= i < len(a["lines"]) for i in rt["segs"])
        assert all(
            0 <= blk < len(a["blocks"]) and n > 0 for blk, n in rt["start_blocks"]
        )
    assert b["caveats"][0].startswith("Planning guidance only")
    assert any("visible impressions" in c for c in b["caveats"])


def test_without_a_cap_every_walk_gets_a_dot(monkeypatch):
    live = {k: v for k, v in CFG["live"].items() if k != "max_routes"}
    monkeypatch.setattr(ce, "load_event_config", lambda name: {**CFG, "live": live})
    s = setup()
    app = FastAPI()
    app.include_router(
        fr.router(
            lambda: SimpleNamespace(sessions=Store(), site="testsite"),
            setup_for=lambda ev: (s, lines_for(s)),
        )
    )
    a = TestClient(app).post("/agent/sessions/s1/fair", json={"event": "fair_test"})
    a = a.json()["animation"]
    assert a["routes_folded"] == 0 and a["walks_shown_share"] == 1.0
    # Every attendee arrives and leaves, so there are at least two walks each.
    assert sum(n for r in a["routes"] for _, n in r["start_blocks"]) >= 2 * 400


def test_user_numbers_are_labelled_as_theirs(client):
    b = client.post(
        "/agent/sessions/s1/fair",
        json={"event": "fair_test", "crowd": 250, "on_campus_share": 1.0},
    ).json()
    assert (
        b["inputs"]["crowd"]["source"] == "user_text"
        and b["figures"][0]["value"] == 250
    )
    assert "the figure you entered" in b["caveats"][1]


@pytest.mark.parametrize(
    ("sid", "body", "status"),
    [
        ("gone", {"event": "fair_test"}, 404),
        ("s1", {"event": "../etc"}, 422),
        ("s1", {"event": "not_live"}, 404),
        ("s1", {"event": "fair_test", "crowd": 5000}, 422),
    ],
)
def test_refusals(client, sid, body, status):
    assert client.post(f"/agent/sessions/{sid}/fair", json=body).status_code == status


def test_another_sites_fair_is_refused(monkeypatch):
    monkeypatch.setattr(
        ce, "load_event_config", lambda name: {**CFG, "site": "elsewhere"}
    )
    app = FastAPI()
    app.include_router(
        fr.router(
            lambda: SimpleNamespace(sessions=Store(), site="testsite"),
            setup_for=lambda ev: None,
        )
    )
    r = TestClient(app).post("/agent/sessions/s1/fair", json={"event": "fair_test"})
    assert r.status_code == 422 and "elsewhere" in r.json()["detail"]


def test_walked_through_counts_only_those_who_did_not_pick_the_zone():
    s = setup()
    lines = lines_for(s)
    pos = {sid: i for i, sid in enumerate(s.segments["segment_id"])}
    a_seg, b_seg = pos["s5-6"], pos["s9-10"]
    record = [
        (0, None, "B", np.array([a_seg, b_seg]), 0.0),  # picked B, crossed A on the way
        (0, "B", None, np.array([b_seg]), 30.0),
        (1, None, "A", np.array([a_seg]), 0.0),  # picked A: not "through" A
        (1, "A", None, np.array([a_seg]), 40.0),
    ]
    times = ce.block_times(s, 60)
    result = SimpleNamespace(
        present=np.zeros((len(s.segments), 60)),
        zone_present=pd.DataFrame(
            {"block": [0, 0], "zone": ["A", "B"], "people": [1.0, 1.0]}
        ),
    )
    out = fr.summarise(s, lines, result, record, {"A": 1, "B": 1}, times, 10)
    z = {x["zone"]: x for x in out["zones"]}
    assert z["A"]["walked_through"] == 1 and z["B"]["walked_through"] == 0


def test_stalls_stops_and_pauses(monkeypatch):
    import dataclasses

    monkeypatch.setattr(ce, "load_event_config", lambda name: dict(CFG))
    s = setup()
    b = {
        **s.cfg["behaviour"],
        "stalls": {"passer_stop_chance": 0.05, "stop_minutes": [0.5, 1.5]},
    }
    s = dataclasses.replace(s, cfg={**s.cfg, "behaviour": b})
    lines = lines_for(s)
    app = FastAPI()
    app.include_router(
        fr.router(
            lambda: SimpleNamespace(sessions=Store(), site="testsite"),
            setup_for=lambda ev: (s, lines),
        )
    )
    c = TestClient(app)
    body = c.post(
        "/agent/sessions/s1/fair",
        json={"event": "fair_test", "passer_stop_chance": 0.5},
    ).json()
    assert body["inputs"]["passer_stop_chance"] == {
        "value": 0.5,
        "source": "user_text",
        "evidence": "entered on the page",
    }
    assert any(x.startswith("Stall positions") and "50%" in x for x in body["caveats"])
    zones = {z["zone"]: z for z in body["zones"]}
    for z in zones.values():
        assert len(z["stalls"]) == z["tables"]
        assert 0 <= z["stopped_in_passing"] <= z["walked_through"]
    assert sum(z["stopped_in_passing"] for z in zones.values()) > 0
    stopping = [r for r in body["animation"]["routes"] if "stops" in r]
    assert stopping
    for r in stopping:
        for j, share, secs in r["stops"]:
            assert 0 <= j < len(r["segs"]) and 0 < share <= 1
            # Each stop is 0.5 to 1.5 minutes, and a walker may stop at several stalls.
            assert secs >= 30
    assert set(body["animation"]["at_stalls"]) == {"A", "B"}


def test_stall_points_spread_evenly():
    pts = fr.stall_points([[[0.0, 0.0], [0.0, 0.001]]], 4)
    ys = [p[1] for p in pts]
    assert ys == pytest.approx([0.000125, 0.000375, 0.000625, 0.000875])


def test_a_race_reports_stations_and_skips_finishers_in_zone_counts(monkeypatch):
    from tests.simulation.test_campus_event import race_setup

    cfg = {
        **CFG,
        "caveats": ["Planning guidance only: a race.", "Validated in Melbourne."],
    }
    cfg.pop("categories")
    monkeypatch.setattr(ce, "load_event_config", lambda name: dict(cfg))
    s = race_setup(finish_total=120)
    lines = lines_for(s)
    app = FastAPI()
    app.include_router(
        fr.router(
            lambda: SimpleNamespace(sessions=Store(), site="testsite"),
            setup_for=lambda ev: (s, lines),
        )
    )
    b = (
        TestClient(app)
        .post("/agent/sessions/s1/fair", json={"event": "fair_test", "crowd": 200})
        .json()
    )
    st = b["stations"]
    total = sum(x["total"] for x in st["stations"])
    assert total == 100 + 120  # half the 200 by T, and every finisher (t_share 1)
    assert all(sum(x["per_slot"]) == x["total"] for x in st["stations"])
    assert sum(x["by_kind"].get("finisher", 0) for x in st["stations"]) == 120
    assert b["caveats"][0] == "Planning guidance only: a race."
    assert "on_campus_share" not in b["inputs"]
    assert all(z["stalls"] == [] and z["spots"] for z in b["zones"])
    assert sum(z["chose_it"] for z in b["zones"]) >= 200


def test_a_fair_waits_for_no_other_simulation(client):
    from src.api import sim_slot

    with sim_slot.simulation_slot():
        r = client.post("/agent/sessions/s1/fair", json={"event": "fair_test"})
    assert r.status_code == 429 and "Another crowd simulation" in r.json()["detail"]
    r = client.post("/agent/sessions/s1/fair", json={"event": "fair_test"})
    assert r.status_code == 200

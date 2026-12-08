"""POST /agent/sessions/{sid}/walkers: the flag, confirmed inputs, and the bundle's map view."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.agents import forecast_walkers as fw
from src.api import agent_routes
from src.api.app import create_app
from tests.agents.test_run_walkers import TEXT, WalkerRuntime, spec
from tests.api.test_agent_routes import FakeMap, new


class Runtime(WalkerRuntime):
    site = "melbourne"


def make(enabled: bool, monkeypatch):
    monkeypatch.setattr(
        fw, "walkers_config", lambda: {"enabled": enabled, "report_segments": 2}
    )
    agent = agent_routes.AgentDeps(
        runtime=Runtime(), map=FakeMap(), site="melbourne", generate=None
    )
    return agent, TestClient(create_app(agent=agent))


def with_event(agent, sid, event):
    a = agent.sessions.get(sid)
    a.session.start_turn(TEXT)
    s = a.session.scenarios[a.scenario_id]
    a.session.scenarios[a.scenario_id] = s.model_copy(update={"event": event})


def test_off_means_409_and_nothing_runs(monkeypatch):
    agent, c = make(False, monkeypatch)
    sid = new(c)
    with_event(agent, sid, spec())
    r = c.post(f"/agent/sessions/{sid}/walkers", json={})
    assert r.status_code == 409 and "turned off" in r.json()["detail"]
    assert agent.runtime.calls == []


def test_unconfirmed_event_is_422_with_the_reason(monkeypatch):
    agent, c = make(True, monkeypatch)
    sid = new(c)
    r = c.post(f"/agent/sessions/{sid}/walkers", json={})
    assert r.status_code == 422 and "no confirmed event" in r.json()["detail"]
    with_event(agent, sid, spec(gates=[]))
    r = c.post(f"/agent/sessions/{sid}/walkers", json={})
    assert r.status_code == 422 and "gates" in r.json()["detail"]


def test_walkers_bundle_and_its_geojson(monkeypatch):
    agent, c = make(True, monkeypatch)
    sid = new(c)
    with_event(agent, sid, spec())
    r = c.post(f"/agent/sessions/{sid}/walkers", json={})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["kind"] == "forecast" and "forecast" in b["labels"]
    assert fw.WALKERS_CAVEAT in b["caveats"]
    g = c.get(f"/agent/sessions/{sid}/bundles/{b['bundle_id']}/geojson").json()
    props = {f["properties"]["segment_id"]: f["properties"] for f in g["features"]}
    assert set(props) == {"a", "b"}
    assert props["a"]["walkers_peak"]["text"] == "2,000"
    hourly = props["a"]["hourly"]["walkers"]
    assert len(hourly) == 6 and hourly[1]["value"] == 2000.0
    assert hourly[1]["hour"] == "2026-12-12T18:00:00"


def test_segments_by_id_or_box(monkeypatch):
    agent, c = make(True, monkeypatch)
    sid = new(c)
    with_event(agent, sid, spec())
    r = c.post(f"/agent/sessions/{sid}/walkers", json={"segment_ids": ["c"]})
    assert r.status_code == 200, r.text
    assert {f["segment_id"] for f in r.json()["figures"] if f["segment_id"]} == {"c"}
    box = [144.95, -37.82, 144.97, -37.81]  # a and b
    r = c.post(f"/agent/sessions/{sid}/walkers", json={"bbox": box})
    assert {f["segment_id"] for f in r.json()["figures"] if f["segment_id"]} == {
        "a",
        "b",
    }
    r = c.post(f"/agent/sessions/{sid}/walkers", json={"segment_ids": ["zz"]})
    assert r.status_code == 422
    r = c.post(
        f"/agent/sessions/{sid}/walkers", json={"segment_ids": ["a"], "bbox": box}
    )
    assert r.status_code == 422


def test_the_ui_route_does_not_spend_the_models_budget(monkeypatch):
    agent, c = make(True, monkeypatch)
    sid = new(c)
    with_event(agent, sid, spec())
    for _ in range(4):  # more than a turn's 3 model runs
        assert c.post(f"/agent/sessions/{sid}/walkers", json={}).status_code == 200
    assert agent.sessions.get(sid).session.runs == 0


def test_a_second_run_while_one_is_running_gets_429_and_runs_nothing(monkeypatch):
    from src.api import sim_slot

    agent, c = make(True, monkeypatch)
    sid = new(c)
    with_event(agent, sid, spec())
    with sim_slot.simulation_slot():
        r = c.post(f"/agent/sessions/{sid}/walkers", json={})
    assert r.status_code == 429 and "Another crowd simulation" in r.json()["detail"]
    assert r.headers["retry-after"] == "60"
    assert agent.runtime.calls == []
    assert c.post(f"/agent/sessions/{sid}/walkers", json={}).status_code == 200

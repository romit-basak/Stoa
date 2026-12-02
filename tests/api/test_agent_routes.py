"""The agent and map endpoints with a fake runtime, map and model (no data or network)."""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agents import tools
from src.api import agent_routes
from src.api.app import create_app

TEXT = "Saturday's game at Marvel, 7:25pm start, about 40,000 people"


class FakeRuntime:
    model_label = "stoa-flow-rich v4"
    site = "melbourne"
    segments: ClassVar[set[str]] = {"a", "b", "c"}

    def has_segment(self, s):
        return s in self.segments

    def segment_label(self, s):
        return {"a": "Bourke Street (footway)"}.get(s, f"unnamed footway {s}")

    def predict(self, edits, segment_ids, hours):
        closed = sum(e.kind == "close" for e in edits)
        rows = [
            {
                "segment_id": s,
                "hour": h,
                "predicted": 100.0 + (50.0 * closed if s == "b" else 0.0),
                "lower": 70.0,
                "upper": 140.0 + 50.0 * closed,
            }
            for s in segment_ids
            for h in hours
        ]
        return pd.DataFrame(rows)

    def find_places(self, query):
        return [
            {
                "place_id": "venue/marvel",
                "name": "Marvel Stadium",
                "kind": "venue",
                "reason": "name match",
                "point": [144.9475, -37.8165],
                "clear": True,
            }
        ]


LINES = {
    "a": [[144.960, -37.815], [144.961, -37.815]],
    "b": [[144.960, -37.816], [144.961, -37.816]],
    "c": [[144.990, -37.830], [144.991, -37.830]],
}


class FakeMap:
    def _ids(self, bbox):
        x0, y0, x1, y1 = bbox
        return [
            s
            for s, line in LINES.items()
            if all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in line)
        ]

    def segments(self, bbox):
        ids = self._ids(bbox)
        if len(ids) > 2:
            raise agent_routes.TooMany(f"{len(ids)} segments; zoom in")
        return [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": LINES[s]},
                "properties": {"segment_id": s, "label": s, "highway": "footway"},
            }
            for s in ids
        ]

    def segment_ids_in(self, bbox, limit):
        ids = self._ids(bbox)
        if len(ids) > limit:
            raise agent_routes.TooMany("too many")
        return ids

    def geometries(self, segment_ids):
        return {s: {"type": "LineString", "coordinates": LINES[s]} for s in segment_ids}

    def places(self, q, kind, limit):
        return []

    def place(self, place_id):
        if place_id == "venue/marvel":
            return {
                "name": "Marvel Stadium",
                "kind": "venue",
                "point": [144.9475, -37.8165],
                "osm": "way/22971441",
            }
        return None

    def venues(self):
        return [{"venue": "marvel", "name": "Marvel Stadium", "capacity": None}]


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


GOOD = {
    "venue": u({"mention": "Marvel", "kind": "venue"}, "Marvel"),
    "start": u("19:25", "7:25pm start"),
    "expected_crowd": u(40000, "about 40,000 people"),
}


def deps(generate=lambda prompt: json.dumps(GOOD), cap=200):
    return agent_routes.AgentDeps(
        runtime=FakeRuntime(),
        map=FakeMap(),
        site="melbourne",
        generate=generate,
        max_sessions=cap,
    )


@pytest.fixture
def agent():
    return deps()


@pytest.fixture
def client(agent):
    return TestClient(create_app(agent=agent))


def new(client) -> str:
    r = client.post("/agent/sessions", json={"site": "melbourne"})
    assert r.status_code == 200
    return r.json()["session_id"]


def run(client, sid, ids=("a", "b")) -> dict[str, Any]:
    r = client.post(
        f"/agent/sessions/{sid}/run",
        json={
            "segment_ids": list(ids),
            "date": "2026-12-05",
            "from_hour": 18,
            "to_hour": 20,
        },
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_a_message_proposes_and_only_the_user_confirms(client):
    sid = new(client)
    r = client.post(f"/agent/sessions/{sid}/messages", json={"text": TEXT})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["reply"]["from"] == "template"
    # Plain words for the planner: no field names, and it asks to confirm, not "set".
    reply = body["reply"]["text"]
    assert reply.startswith("I've noted ") and "confirm" in reply
    assert "_" not in reply and "expected_crowd" not in reply
    [change] = body["pending_changes"]
    assert change["kind"] == "event_fields"
    [place] = body["places_to_confirm"]
    assert place["field"] == "venue" and place["preselect"] == "venue/marvel"
    assert body["questions"]  # gates and arrival modes are still missing
    assert client.get(f"/agent/sessions/{sid}/scenario").json()["event"] is None
    # The place can be confirmed before the change; it lands in the pending spec.
    r = client.post(
        f"/agent/sessions/{sid}/places/confirm",
        json={"field": "venue", "place_id": "venue/marvel"},
    )
    assert r.status_code == 200, r.text
    r = client.post(f"/agent/sessions/{sid}/changes/{change['change_id']}/confirm")
    event = r.json()["event"]
    assert event["expected_crowd"]["value"] == 40000
    assert event["venue"]["value"]["confirmed"]["osm"] == "way/22971441"
    assert "gates" in r.json()["missing"]


def test_no_language_model_means_503_and_the_form_still_works():
    c = TestClient(create_app(agent=deps(generate=None)))
    sid = new(c)
    r = c.post(f"/agent/sessions/{sid}/messages", json={"text": TEXT})
    assert r.status_code == 503 and "form" in r.json()["detail"]
    assert run(c, sid)["kind"] == "prediction"


def test_a_refused_reading_gets_a_template_reply(client):
    c = TestClient(create_app(agent=deps(generate=lambda p: "{}")))
    sid = new(c)
    r = c.post(f"/agent/sessions/{sid}/messages", json={"text": "hello"})
    assert r.status_code == 200
    assert r.json()["pending_changes"] == [] and "form" in r.json()["reply"]["text"]


def test_unknown_ids_are_4xx(client):
    assert client.get("/agent/sessions/ses-nope/scenario").status_code == 404
    sid = new(client)
    assert (
        client.post(f"/agent/sessions/{sid}/changes/chg-9/confirm").status_code == 404
    )
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "close", "segment_ids": ["zz"]},
    )
    assert r.status_code == 404
    assert client.get(f"/agent/sessions/{sid}/bundles/res-9").status_code == 404


def test_a_drawn_closure_applies_at_once_and_runs_report_it_closed(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "close", "segment_ids": ["a"]},
    )
    assert r.status_code == 200, r.text
    assert r.json()["closed_segments"] == ["a"]
    b = run(client, sid)
    kinds = {p["ref"]: p["kind"] for p in b["places"]}
    assert kinds == {"b": "segment", "a": "closed_segment"}
    # Undo restores it.
    aid = r.json()["annotation_id"]
    r = client.delete(f"/agent/sessions/{sid}/annotations/{aid}")
    assert r.json()["closed_segments"] == []


def test_the_ui_can_compare_two_runs(client):
    sid = new(client)
    before = run(client, sid)["bundle_id"]
    client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "close", "segment_ids": ["a"]},
    )
    after = run(client, sid)["bundle_id"]
    r = client.post(
        f"/agent/sessions/{sid}/compare", json={"before": before, "after": after}
    )
    assert r.status_code == 200, r.text
    c = r.json()
    assert c["kind"] == "comparison" and c["compared"] == [before, after]
    kinds = {p["ref"]: p["kind"] for p in c["places"]}
    assert kinds["a"] == "closed_segment"
    r = client.post(
        f"/agent/sessions/{sid}/compare", json={"before": before, "after": "res-99"}
    )
    assert r.status_code == 404


def test_bundle_geojson_has_geometry_and_figures(client):
    sid = new(client)
    b = run(client, sid, ids=["b"])
    g = client.get(f"/agent/sessions/{sid}/bundles/{b['bundle_id']}/geojson").json()
    assert g["type"] == "FeatureCollection" and g["caveats"]
    [f] = g["features"]
    assert f["geometry"]["type"] == "LineString"
    assert f["properties"]["segment_id"] == "b"
    assert f["properties"]["total"]["text"] == "200"  # 2 hours x 100
    assert set(f["properties"]["peak"]) == {"value", "text"}


def test_map_segments_and_the_feature_cap(client):
    r = client.get("/map/segments", params={"bbox": "144.95,-37.82,144.97,-37.81"})
    assert r.status_code == 200
    assert {f["properties"]["segment_id"] for f in r.json()["features"]} == {"a", "b"}
    r = client.get("/map/segments", params={"bbox": "144.9,-37.9,145.0,-37.8"})
    assert r.status_code == 413
    assert client.get("/map/segments", params={"bbox": "1,2,3"}).status_code == 422


def test_an_adjustment_needs_the_users_strength(client, agent):
    sid = new(client)
    # Stage what the agent loop (not built yet) would do: propose an adjustment.
    store_session = agent.sessions.get(sid)
    store_session.session.start_turn("Flinders Lane is always packed after games")
    r = tools.call(
        store_session.session,
        "propose_adjustment",
        {
            "scenario_id": store_session.scenario_id,
            "adjustment": {
                "statement": "Flinders Lane is always packed after games",
                "places": [
                    u({"mention": "Flinders Lane", "kind": "street"}, "Flinders Lane")
                ],
                "direction": u("more", "always packed"),
            },
        },
    )
    assert r.ok, r.error
    cid = r.data["change_id"]
    r = client.post(f"/agent/sessions/{sid}/changes/{cid}/confirm")
    assert r.status_code == 422 and "strength" in r.json()["detail"]
    r = client.post(
        f"/agent/sessions/{sid}/changes/{cid}/confirm", json={"strength": "moderate"}
    )
    assert r.status_code == 200
    assert r.json()["adjustments"][0]["strength"] == "moderate"


def test_sessions_are_capped_least_recently_used_first():
    c = TestClient(create_app(agent=deps(cap=2)))
    s1, s2 = new(c), new(c)
    c.get(f"/agent/sessions/{s1}/scenario")  # s1 used last
    new(c)
    assert c.get(f"/agent/sessions/{s1}/scenario").status_code == 200
    assert c.get(f"/agent/sessions/{s2}/scenario").status_code == 404


def test_pins_need_an_event_first(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "gate", "point": [144.95, -37.81], "label": "Gate 3"},
    )
    assert r.status_code == 409

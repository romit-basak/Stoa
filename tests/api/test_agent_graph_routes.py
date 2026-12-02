"""The route, explain, point and entrance endpoints with a fake runtime and map."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import agent_routes
from src.api.app import create_app
from tests.api.test_agent_routes import FakeMap, FakeRuntime, new, run


class GraphRuntime(FakeRuntime):
    def segment_name(self, s):
        return {"a": "Bourke Street"}.get(s)

    def segment_label(self, s):
        if s.startswith("entrance-"):
            return "new entrance link (Gate 9)"
        return super().segment_label(s)

    def route(self, edits, origin, destination):
        closed = {x for e in edits if e.kind == "close" for x in e.segment_ids}
        if "point" in origin and origin["point"][0] > 150:
            raise ValueError("the origin is 900 m from the nearest walkable path")
        segs, m = (["a", "c"], 260.0) if "b" in closed else (["a", "b"], 130.0)
        return {
            "connected": True,
            "length_m": m,
            "segment_ids": segs,
            "snap_m": [3.0, 0.0],
            "speed_mps": 1.3,
        }

    def entrance_preview(self, edits, point, ref):
        if point[0] > 150:
            raise ValueError("that point is 80 m from the nearest open walkable path")
        return {
            "joins": "b",
            "joins_label": "unnamed footway b",
            "link_m": 7.0,
            "split": False,
        }

    def new_geometries(self, edits):
        return {
            e.ref: {
                "type": "LineString",
                "coordinates": [list(e.point), [144.96, -37.816]],
            }
            for e in edits
            if e.kind == "add_entrance"
        }

    def explain(self, edits, segment_id, hour):
        return {
            "columns": ["hour_local", "poi_retail_100"],
            "values": np.array([18.0, 3.0]),
            "contributions": np.array([0.5, 0.1]),
            "bias": math.log(40.0),
            "predicted": 40.0 * math.exp(0.6),
        }


@pytest.fixture
def client():
    agent = agent_routes.AgentDeps(
        runtime=GraphRuntime(), map=FakeMap(), site="melbourne", generate=None
    )
    return TestClient(create_app(agent=agent))


def test_a_route_from_the_ui_and_its_geojson(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/route",
        json={
            "origin": {"point": [144.96, -37.815], "label": "Cafe"},
            "destination": {"segment_id": "b"},
        },
    )
    assert r.status_code == 200, r.text
    b = r.json()
    figs = {f["key"]: f["text"] for f in b["figures"]}
    assert figs == {"route_m": "130 m", "walk_min": "2 min"}
    assert b["detail"]["origin"]["label"] == "Cafe"
    client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "close", "segment_ids": ["b"]},
    )
    r = client.post(
        f"/agent/sessions/{sid}/route",
        json={"origin": {"segment_id": "a"}, "destination": {"segment_id": "c"}},
    )
    figs = {f["key"]: f["text"] for f in r.json()["figures"]}
    assert figs["detour_m"] == "130 m" and figs["route_m:unedited"] == "130 m"
    g = client.get(
        f"/agent/sessions/{sid}/bundles/{r.json()['bundle_id']}/geojson"
    ).json()
    on = {
        f["properties"]["segment_id"]: f["properties"]["route"] for f in g["features"]
    }
    assert on == {"a": "both", "c": "scenario", "b": "unedited"}
    assert all(f["geometry"]["type"] == "LineString" for f in g["features"])


def test_route_errors_are_4xx(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/route",
        json={"origin": {"point": [500, 0]}, "destination": {"segment_id": "b"}},
    )
    assert r.status_code == 422 and "900 m" in r.json()["detail"]
    r = client.post(
        f"/agent/sessions/{sid}/route",
        json={"origin": {"segment_id": "zz"}, "destination": {"segment_id": "b"}},
    )
    assert r.status_code == 404
    r = client.post(
        f"/agent/sessions/{sid}/route",
        json={
            "origin": {"segment_id": "a", "point_id": "pt-1"},
            "destination": {"segment_id": "b"},
        },
    )
    assert r.status_code == 422


def test_a_drawn_entrance_applies_at_once_and_undo_removes_it(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "entrance", "point": [144.9605, -37.8152], "label": "Gate 9"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    [ent] = body["entrances"]
    assert ent["label"] == "Gate 9" and ent["point"] == [144.9605, -37.8152]
    [ann] = body["annotations"]
    assert (
        ann["summary"]
        == "Entrance joined to unnamed footway b by a new path of about 7 m"
    )
    g = client.get(f"/agent/sessions/{sid}/entrances").json()
    [f] = g["features"]
    assert (
        f["properties"]["kind"] == "link"
        and f["properties"]["entrance_label"] == "Gate 9"
    )
    b = run(client, sid)
    assert "entrance" in b["labels"]
    r = client.delete(f"/agent/sessions/{sid}/annotations/{body['annotation_id']}")
    assert r.json()["entrances"] == []
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "entrance", "point": [300, 0]},
    )
    assert r.status_code == 422 and "80 m" in r.json()["detail"]


def test_points_get_ids_for_the_agent(
    client,
):
    sid = new(client)
    r = client.post(f"/agent/sessions/{sid}/points", json={"point": [144.96, -37.81]})
    assert r.status_code == 200
    assert r.json()["point_id"].startswith("pt-") and r.json()["confirmed"] is True


def test_explain_from_the_ui(client):
    sid = new(client)
    bid = run(client, sid)["bundle_id"]
    r = client.post(
        f"/agent/sessions/{sid}/explain",
        json={"bundle_id": bid, "segment_id": "a", "hour": "2026-12-05T18:00"},
    )
    assert r.status_code == 200, r.text
    figs = {f["key"]: f["text"] for f in r.json()["figures"]}
    assert figs["effect:time"] == "raised the prediction about 65%"
    assert figs["model_average"] == "40"
    r = client.post(
        f"/agent/sessions/{sid}/explain",
        json={"bundle_id": bid, "segment_id": "a", "hour": "2026-12-05T03:00"},
    )
    assert r.status_code == 422
    r = client.post(
        f"/agent/sessions/{sid}/explain",
        json={"bundle_id": "res-99", "segment_id": "a", "hour": "2026-12-05T18:00"},
    )
    assert r.status_code == 404

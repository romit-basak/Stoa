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
        out = {
            e.ref: {
                "type": "LineString",
                "coordinates": [list(e.point), [144.96, -37.816]],
            }
            for e in edits
            if e.kind == "add_entrance"
        }
        for e in edits:
            if e.kind == "add_path":
                n = e.ref.split("-")[1]
                out[e.ref] = {
                    "type": "LineString",
                    "coordinates": [list(p) for p in e.line],
                }
                for part in "ab":
                    out[f"b.p{n}{part}"] = {
                        "type": "LineString",
                        "coordinates": [[144.96, -37.815], [144.961, -37.815]],
                    }
        return out

    def path_preview(self, edits, line, ref):
        if line[0][0] > 150:
            raise ValueError(
                "neither end of that path is within 30 m of an open walkable path"
            )
        return {
            "length_m": 42.0,
            "ends": [
                {
                    "joins": "b.p1a",
                    "joins_label": "unnamed footway b",
                    "gap_m": 3.0,
                    "split": True,
                },
                {
                    "joins": "c",
                    "joins_label": "unnamed footway c",
                    "gap_m": 2.0,
                    "split": False,
                },
            ],
        }

    def detected_line(self, candidate_id):
        if candidate_id == "seg-abc":
            return [(144.9601, -37.8151), (144.9605, -37.8155)]
        return None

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


DRAWN = [[144.9601, -37.8151], [144.9603, -37.8153], [144.9605, -37.8155]]


def test_a_drawn_path_applies_at_once_and_undo_removes_it(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "path", "line": DRAWN, "label": "Lawn cut"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    [p] = body["paths"]
    assert p["label"] == "Lawn cut" and p["line"] == DRAWN
    assert p["candidate_id"] is None and p["ref"].startswith("path-")
    n = p["ref"].split("-")[1]
    [ann] = body["annotations"]
    assert ann["summary"] == (
        "Path along the line drawn on the map, about 40 m long, from unnamed footway b, "
        "splitting it, to unnamed footway c"
    )
    g = client.get(f"/agent/sessions/{sid}/paths").json()
    kinds = {
        f["properties"]["segment_id"]: f["properties"]["kind"] for f in g["features"]
    }
    assert kinds == {p["ref"]: "path", f"b.p{n}a": "piece", f"b.p{n}b": "piece"}
    assert all(f["properties"]["path_label"] == "Lawn cut" for f in g["features"])
    assert client.get(f"/agent/sessions/{sid}/entrances").json()["features"] == []
    b = run(client, sid)
    assert "path" in b["labels"]
    r = client.delete(f"/agent/sessions/{sid}/annotations/{body['annotation_id']}")
    assert r.json()["paths"] == []
    assert client.get(f"/agent/sessions/{sid}/paths").json()["features"] == []


def test_a_picked_detected_path_is_labelled_and_errors_are_4xx(client):
    sid = new(client)
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "path", "candidate_id": "seg-abc"},
    )
    assert r.status_code == 200, r.text
    [p] = r.json()["paths"]
    assert p["candidate_id"] == "seg-abc" and p["label"] == "detected path seg-abc"
    assert "not checked on the ground" in r.json()["annotations"][0]["summary"]
    b = run(client, sid)
    assert "detected_path" in b["labels"]
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "path", "candidate_id": "seg-nope"},
    )
    assert r.status_code == 404
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "path", "line": [[300, 0], [301, 0]]},
    )
    assert r.status_code == 422  # not lon/lat
    r = client.post(
        f"/agent/sessions/{sid}/annotations",
        json={"kind": "path", "line": [[160, 0], [161, 0]]},
    )
    assert r.status_code == 422 and "neither end" in r.json()["detail"]
    for bad in (
        {"kind": "path"},
        {"kind": "path", "line": DRAWN, "candidate_id": "seg-abc"},
        {"kind": "path", "line": DRAWN[:1]},
        {"kind": "close", "segment_ids": ["a"], "line": DRAWN},
    ):
        r = client.post(f"/agent/sessions/{sid}/annotations", json=bad)
        assert r.status_code == 422, bad


def test_lines_get_ids_for_the_agent_and_nothing_is_added(client):
    sid = new(client)
    r = client.post(f"/agent/sessions/{sid}/lines", json={"line": DRAWN})
    assert r.status_code == 200, r.text
    assert r.json()["line_id"].startswith("ln-") and r.json()["kind"] == "line"
    r = client.post(f"/agent/sessions/{sid}/lines", json={"candidate_id": "seg-abc"})
    assert r.json()["line_id"] == "seg-abc" and r.json()["kind"] == "detected_path"
    assert client.get(f"/agent/sessions/{sid}/scenario").json()["paths"] == []
    r = client.post(f"/agent/sessions/{sid}/lines", json={"candidate_id": "seg-x"})
    assert r.status_code == 404


def test_detected_paths_map_layer(client):
    r = client.get("/map/detected_paths")
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "FeatureCollection" and body["features"] == []
    assert "not checked on the ground" in body["caveats"][0]

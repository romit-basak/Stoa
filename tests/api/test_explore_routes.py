"""The Explore routes (docs/api/explore_api.md): GET /site, the event form, local knowledge,
the animation payloads and detected venues, with fake runtimes and maps."""

from __future__ import annotations

import json
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agents import adjust, intake, tools
from src.agents import forecast_walkers as fw
from src.api import agent_routes
from src.api.app import create_app
from tests.agents import second_site as ss
from tests.api.test_agent_routes import FakeMap, FakeRuntime


class Tables:
    def __init__(self, n: int) -> None:
        self.segments = pd.DataFrame(index=[f"s{i}" for i in range(n)])


class Runtime(FakeRuntime):
    variant = "portable"

    def __init__(self, n_segments: int = 3) -> None:
        self.tables = Tables(n_segments)


class Map(FakeMap):
    def place_segments(self, place_id):
        return ["a", "b"] if place_id == "street/Bourke Street" else None


def client_for(site="melbourne", runtime=None, generate_knowledge=None, map_=None):
    agent = agent_routes.AgentDeps(
        runtime=runtime or Runtime(),
        map=map_ or Map(),
        site=site,
        generate=None,
        generate_knowledge=generate_knowledge,
    )
    return agent, TestClient(create_app(agent=agent))


def new(c, site="melbourne") -> str:
    r = c.post("/agent/sessions", json={"site": site})
    assert r.status_code == 200, r.text
    return r.json()["session_id"]


# ------------------------------------------------------------------- GET /site


def test_site_is_validated_only_for_the_training_site():
    _, c = client_for("melbourne")
    s = c.get("/site").json()
    assert s["site"] == "melbourne" and s["validated"] is True and s["caveats"] == []
    assert s["timezone"] == "Australia/Melbourne" and len(s["bbox"]) == 4
    assert s["counts"] == {"segments": 3} and s["variant"] == "portable"
    _, c = client_for("neu_boston")
    s = c.get("/site").json()
    assert s["validated"] is False and s["label"] == "Neu Boston"
    assert s["caveats"][0].startswith("Validated in Melbourne.")


# ------------------------------------------------------------------- the event form

FORM = {
    "name": "Product launch",
    "date": "2026-12-12",
    "start": "19:00",
    "crowd": 1000,
    "gates": [
        {"point": [144.961, -37.815], "role": "entry"},
        {"point": [144.963, -37.817], "role": "exit"},
    ],
    "arrival_modes": {"walk": 0.5, "train": 0.3, "bus": 0.2},
}


def test_event_form_sets_the_event_with_sources_and_labelled_defaults():
    agent, c = client_for()
    sid = new(c)
    r = c.post(f"/agent/sessions/{sid}/event", json=FORM)
    assert r.status_code == 200, r.text
    ev = r.json()["event"]
    assert ev["start"] == {
        "value": "19:00:00",
        "source": "user_text",
        "evidence": "entered in the event form",
    }
    assert ev["expected_crowd"]["value"] == 1000
    assert ev["arrival_modes"]["source"] == "user_text"
    # Left out: gates open and the end get labelled defaults, the venue is the gates' centre.
    assert ev["gates_open"]["source"] == "default"
    assert "120 minutes before the start" in ev["gates_open"]["evidence"]
    assert ev["end"]["source"] == "default" and "3 hours" in ev["end"]["evidence"]
    assert ev["venue"]["source"] == "default"
    assert ev["venue"]["value"]["confirmed"]["point"] == pytest.approx(
        [144.962, -37.816]
    )
    roles = [g["value"]["confirmed"]["role"] for g in ev["gates"]]
    assert roles == ["entry", "exit"]
    assert all(g["source"] == "map" for g in ev["gates"])
    assert r.json()["missing"] == []
    # It is the scenario's confirmed event, so the walkers can run on it.
    s = agent.sessions.get(sid).session.scenarios[agent.sessions.get(sid).scenario_id]
    assert s.event is not None and fw.ready_spec(s) is s.event


def test_event_form_kind_sets_the_end_and_a_venue_can_be_a_listed_place():
    _, c = client_for()
    sid = new(c)
    body = {**FORM, "kind": "afl", "venue": {"place_id": "venue/marvel"}}
    ev = c.post(f"/agent/sessions/{sid}/event", json=body).json()["event"]
    assert "events.default_hours.afl" in ev["end"]["evidence"]
    venue = ev["venue"]
    assert venue["source"] == "map"
    assert venue["value"]["confirmed"]["osm"] == "way/22971441"
    r = c.post(
        f"/agent/sessions/{sid}/event", json={**FORM, "venue": {"place_id": "venue/zz"}}
    )
    assert r.status_code == 404


def test_event_form_refuses_bad_shares_and_asks_for_missing_ones():
    _, c = client_for()
    sid = new(c)
    bad = {**FORM, "arrival_modes": {"walk": 0.5, "train": 0.3}}
    r = c.post(f"/agent/sessions/{sid}/event", json=bad)
    assert r.status_code == 422 and "add up to 80%" in r.text
    r = c.post(f"/agent/sessions/{sid}/event", json={**FORM, "gates": []})
    assert r.status_code == 422
    # No shares and no sourced default for the site: the page asks for them.
    body = {k: v for k, v in FORM.items() if k != "arrival_modes"}
    out = c.post(f"/agent/sessions/{sid}/event", json=body).json()
    assert out["missing"] == ["arrival_modes"]
    assert any("arrive" in q for q in out["questions"])


# ------------------------------------------------------------------- walkers + animation


class SecondSiteRuntime(FakeRuntime):
    """The fake flow model with the real walker forecast on the second site's grid."""

    site = ss.SITE
    segments: ClassVar[set[str]] = set()

    def __init__(self, layers):
        self.layers = layers

    def background(self, edits, segment_ids, hours):
        return self.predict(edits, segment_ids, hours)

    def forecast_walkers(self, spec, edits, today, adjustments=()):
        return fw.run_forecast(self.layers, spec, edits, today, ss.TZ)


@pytest.fixture
def walker_client(tmp_path, monkeypatch):
    layers = ss.install(tmp_path, monkeypatch)
    monkeypatch.setattr(
        fw, "walkers_config", lambda: {"enabled": True, "report_segments": 5}
    )
    return client_for(ss.SITE, runtime=SecondSiteRuntime(layers))


def test_forecast_animation_conserves_the_crowd_and_the_bundle_totals(walker_client):
    agent, c = walker_client
    sid = new(c, ss.SITE)
    body = {**FORM, "gates": [g.model_dump() for g in ss.form().gates]}
    body["arrival_modes"] = {"walk": 1.0}
    assert c.post(f"/agent/sessions/{sid}/event", json=body).status_code == 200
    b = c.post(f"/agent/sessions/{sid}/walkers", json={}).json()
    assert b["kind"] == "forecast", b
    assert fw.UNVALIDATED_CAVEAT in b["caveats"]
    # The chokepoint reads the bundle's routes; they never reach the JSON.
    stored = agent.sessions.get(sid).session.bundles[b["bundle_id"]]
    assert isinstance(stored.forecast_routes, fw.ForecastRoutes)
    assert "forecast_routes" not in b and "forecast_routes" not in stored.model_dump()
    an = c.get(f"/agent/sessions/{sid}/bundles/{b['bundle_id']}/animation").json()
    assert an["kind"] == "forecast" and an["block_minutes"] == 5
    assert an["people_per_dot"] == 1 and an["speed_mps"] == pytest.approx(1.3)
    assert an["caveats"][0].startswith("Each dot stands for 1 expected walker")
    n = len(an["blocks"])
    for phase in ("arrival", "departure"):
        starts = [s for r in an["routes"] if r["phase"] == phase for s in r["starts"]]
        assert sum(starts) == pytest.approx(1000, rel=1e-3)
    for r in an["routes"]:
        assert len(r["starts"]) == n and r["geometry"]["type"] == "LineString"
        assert r["access"]["mode"] == "walk"
        assert r["gate"] == (0 if r["phase"] == "arrival" else 1)
    totals = {
        f["segment_id"]: f["value"]
        for f in b["figures"]
        if f["key"].startswith("walkers_total:")
    }
    walkers = {s["segment_id"]: s["walkers"] for s in an["segments"]}
    assert totals
    for seg, total in totals.items():
        assert len(walkers[seg]) == n
        assert sum(walkers[seg]) == pytest.approx(total, rel=1e-3)


def test_run_animation_has_hourly_series_and_adjusted_values():
    _agent, c = client_for()
    sid = new(c)
    body = {
        "segment_ids": ["a", "b"],
        "date": "2026-12-05",
        "from_hour": 0,
        "to_hour": 24,
    }
    b = c.post(f"/agent/sessions/{sid}/run", json=body).json()
    an = c.get(f"/agent/sessions/{sid}/bundles/{b['bundle_id']}/animation").json()
    assert an["kind"] == "run" and len(an["hours"]) == 24
    assert an["hours"][0] == "2026-12-05T00:00:00"
    seg = {s["segment_id"]: s for s in an["segments"]}
    assert seg["a"]["total"][0] == 100.0 and seg["a"]["low"][0] == 70.0
    assert seg["a"]["adjusted"] is None and an["unit"] == "people per hour"
    # A confirmed "more" statement on a: adjusted values beside the model's.
    form = {"segment_ids": ["a"], "direction": "more", "strength": "slight"}
    r = c.post(f"/agent/sessions/{sid}/knowledge", json={"form": form}).json()
    # The form's strength is echoed; the change waits for the user's Confirm.
    assert r["status"] == "pending" and r["strength"] == "slight"
    cid = r["change_id"]
    c.post(f"/agent/sessions/{sid}/changes/{cid}/confirm", json={"strength": "slight"})
    b = c.post(f"/agent/sessions/{sid}/run", json=body).json()
    an = c.get(f"/agent/sessions/{sid}/bundles/{b['bundle_id']}/animation").json()
    seg = {s["segment_id"]: s for s in an["segments"]}
    effect = adjust.effects_table()["more"]["slight"]
    assert seg["a"]["adjusted"][5] == pytest.approx(100.0 * effect, abs=0.1)
    assert seg["b"]["adjusted"] is None


def test_only_the_latest_results_keep_animation_data():
    _agent, c = client_for()
    sid = new(c)
    body = {"segment_ids": ["a"], "date": "2026-12-05", "from_hour": 8, "to_hour": 9}
    ids = [
        c.post(f"/agent/sessions/{sid}/run", json=body).json()["bundle_id"]
        for _ in range(5)
    ]
    first = c.get(f"/agent/sessions/{sid}/bundles/{ids[0]}/animation")
    assert first.status_code == 410
    assert (
        c.get(f"/agent/sessions/{sid}/bundles/{ids[-1]}/animation").status_code == 200
    )


class BoxMap(Map):
    def segment_ids_in(self, bbox, limit):
        ids = [f"s{i}" for i in range(450)]
        if len(ids) > limit:
            raise agent_routes.TooMany(
                f"{len(ids)} segments; a run takes at most {limit}"
            )
        return ids


class BoxRuntime(Runtime):
    def has_segment(self, s):
        return s in self.tables.segments.index


def test_a_box_on_a_small_site_may_cover_more_than_200_segments():
    box = [0.0, 0.0, 1.0, 1.0]
    body = {"bbox": box, "date": "2026-12-05", "from_hour": 8, "to_hour": 9}
    _, c = client_for(runtime=BoxRuntime(1000), map_=BoxMap())
    r = c.post(f"/agent/sessions/{new(c)}/run", json=body)
    assert r.status_code == 200, r.text
    assert len([p for p in r.json()["places"] if p["kind"] == "segment"]) == 450
    _, c = client_for(runtime=BoxRuntime(50_000), map_=BoxMap())
    r = c.post(f"/agent/sessions/{new(c)}/run", json=body)
    assert r.status_code == 413 and "at most 200" in r.text


# ------------------------------------------------------------------- local knowledge

STATEMENT = "Bourke Street has no lights, so no one walks it at night"


def answer(**over):
    a = {
        "statement": STATEMENT,
        "places": [
            {
                "value": {"mention": "Bourke Street", "kind": "street"},
                "source": "user_text",
                "evidence": "Bourke Street",
            }
        ],
        "conditions": {
            "value": {"light": "dark"},
            "source": "user_text",
            "evidence": "at night",
        },
        "direction": {
            "value": "fewer",
            "source": "user_text",
            "evidence": "no one walks",
        },
    }
    a.update(over)
    return json.dumps(a)


class StreetRuntime(Runtime):
    def find_places(self, query):
        return [
            {
                "place_id": "street/Bourke Street",
                "name": "Bourke Street",
                "kind": "street",
                "reason": "name match",
                "point": [144.96, -37.815],
                "clear": True,
            }
        ]


def test_a_statement_becomes_a_pending_adjustment_the_user_sizes():
    prompts = []

    def gen(p):
        prompts.append(p)
        return answer()

    _agent, c = client_for(runtime=StreetRuntime(), generate_knowledge=gen)
    sid = new(c)
    r = c.post(f"/agent/sessions/{sid}/knowledge", json={"text": STATEMENT})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["status"] == "pending" and out["direction"] == "fewer"
    assert out["conditions"] == {"light": "dark"}
    (place,) = out["places"]
    assert place["segment_ids"] is None
    assert place["candidates"][0]["segment_ids"] == ["a", "b"]
    assert "<planner_text>" in prompts[0] and len(prompts) == 1
    # The existing flow: confirm the segments, then the strength.
    cid = out["change_id"]
    r = c.post(
        f"/agent/sessions/{sid}/places/confirm",
        json={
            "field": "places",
            "change_id": cid,
            "index": 0,
            "segment_ids": ["a", "b"],
        },
    )
    assert r.status_code == 200, r.text
    r = c.post(
        f"/agent/sessions/{sid}/changes/{cid}/confirm", json={"strength": "moderate"}
    )
    adj = r.json()["adjustments"]
    assert adj == [
        {"statement": STATEMENT, "strength": "moderate", "not_applied": None}
    ]


def test_a_statement_never_carries_a_size():
    # The model can't set a strength: the schema has none and an answer with one is refused.
    bad = json.loads(answer())
    bad["strength"] = "strong"
    _, c = client_for(
        runtime=StreetRuntime(), generate_knowledge=lambda p: json.dumps(bad)
    )
    r = c.post(f"/agent/sessions/{new(c)}/knowledge", json={"text": STATEMENT})
    assert r.status_code == 422 and "which streets" in r.json()["detail"]


def test_the_parser_down_or_missing_is_503_and_the_form_still_works():
    def down(p):
        raise intake.ModelUnavailable("quota")

    for gen in (None, down):
        _, c = client_for(generate_knowledge=gen)
        sid = new(c)
        r = c.post(f"/agent/sessions/{sid}/knowledge", json={"text": STATEMENT})
        assert r.status_code == 503 and "form" in r.json()["detail"]
    form = {
        "statement": "No lights here, so it's empty at night",
        "segment_ids": ["a"],
        "direction": "fewer",
        "from_hour": 22,
        "to_hour": 6,
        "strength": "strong",
    }
    r = c.post(f"/agent/sessions/{sid}/knowledge", json={"form": form})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["status"] == "pending" and out["conditions"] == {"hours": [22, 6]}
    assert out["places"][0]["segment_ids"] == ["a"] and out["strength"] == "strong"
    assert out["statement"] == "No lights here, so it's empty at night"
    # Without the user's words, the statement says what the form holds; a whole day is
    # no hour condition.
    plain = {"segment_ids": ["a"], "direction": "more", "from_hour": 0, "to_hour": 24}
    out = c.post(f"/agent/sessions/{sid}/knowledge", json={"form": plain}).json()
    assert out["statement"].startswith(
        "entered in the knowledge form: more people walk"
    )
    assert out["conditions"] == {}
    half = {"segment_ids": ["a"], "direction": "more", "from_hour": 3}
    r = c.post(f"/agent/sessions/{sid}/knowledge", json={"form": half})
    assert r.status_code == 422
    bad = c.post(
        f"/agent/sessions/{sid}/knowledge",
        json={"form": {"segment_ids": ["zz"], "direction": "fewer"}},
    )
    assert bad.status_code == 404
    both = c.post(
        f"/agent/sessions/{sid}/knowledge", json={"text": STATEMENT, "form": form}
    )
    assert both.status_code == 422


# ------------------------------------------------------------------- venues


class VenueMap(Map):
    def venue_features(self):
        return [
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": []},
                "properties": {
                    "place_id": "venue/way/123",
                    "label": "Matthews Arena",
                    "detected": True,
                    "gates": [
                        {
                            "point": [-71.088, 42.341],
                            "osm": "node/456",
                            "label": "entrance",
                        }
                    ],
                },
            }
        ]


def test_map_venues_carries_detected_venues_as_proposals():
    _, c = client_for(map_=VenueMap())
    v = c.get("/map/venues").json()
    assert v["type"] == "FeatureCollection" and v["venues"]
    (f,) = v["features"]
    assert f["properties"]["detected"] is True and "capacity" not in f["properties"]
    assert "suggestions" in v["caveats"][0]
    _, c = client_for()
    v = c.get("/map/venues").json()
    assert v["features"] == [] and v["caveats"] == []


def test_people_per_dot_rounds_up_to_a_plain_step():
    routes = pd.DataFrame(
        {"starts": [np.full(10, 500.0)], "length_m": [780.0]}
    )  # 10 minutes' walk, 500 starting every 5 minutes: 1,000 on the route at once
    assert fw.people_per_dot(routes, 5, 1.3, 3000) == 1
    assert fw.people_per_dot(routes, 5, 1.3, 300) == 5
    assert fw.people_per_dot(routes.iloc[:0], 5, 1.3, 300) == 1


def test_tools_keep_a_run_frame_per_bundle():
    from src.agents.bundle import Bundle

    s = tools.Session(runtime=FakeRuntime())
    s.bundles["res-0"] = Bundle(
        bundle_id="res-0",
        kind="forecast",
        scenario_id="scn-1",
        model="m",
        hours=[],
        figures=[],
        places=[],
        caveats=[],
        forecast_routes=object(),
    )
    for i in range(6):
        s.keep_frame(f"res-{i}", i)
    assert list(s.frames) == ["res-2", "res-3", "res-4", "res-5"]
    # A dropped frame's bundle lets go of its routes too.
    assert s.bundles["res-0"].forecast_routes is None


def test_a_confirmed_adjustment_can_be_removed():
    _, c = client_for()
    sid = new(c)
    for direction in ("more", "fewer"):
        form = {"segment_ids": ["a"], "direction": direction}
        cid = c.post(f"/agent/sessions/{sid}/knowledge", json={"form": form}).json()[
            "change_id"
        ]
        c.post(
            f"/agent/sessions/{sid}/changes/{cid}/confirm", json={"strength": "slight"}
        )
    assert len(c.get(f"/agent/sessions/{sid}/scenario").json()["adjustments"]) == 2
    r = c.delete(f"/agent/sessions/{sid}/adjustments/0")
    assert r.status_code == 200
    (left,) = r.json()["adjustments"]
    assert "fewer" in left["statement"]
    assert c.delete(f"/agent/sessions/{sid}/adjustments/5").status_code == 404

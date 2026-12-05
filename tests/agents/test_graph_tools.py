"""The graph tools with a fake runtime: query_graph, explain and edit_graph's add_entrance."""

import math

import numpy as np
import pandas as pd
import pytest

from src.agents import tools
from src.agents.bundle import (
    AMENITY_CAVEAT,
    ENTRANCE_CAVEAT,
    EXPLAIN_CAVEAT,
    distance_text,
    effect_text,
    minutes_text,
)
from tests.agents.test_tools import TEXT, FakeRuntime

SPEED = 1.3


class GraphRuntime(FakeRuntime):
    """a-b-c in a line, 100 m each; closing b makes a 250 m detour via d. An entrance's link
    joins b and is 12 m long."""

    segments = {"a", "b", "c", "d"}  # noqa: RUF012

    def segment_name(self, s):
        return {
            "a": "Bourke Street",
            "b": "Little Bourke Street",
            "d": "Hardware Lane",
        }.get(s)

    def segment_label(self, s):
        if s == "entrance-9" or s.startswith("entrance-"):
            return f"new entrance link ({s})"
        return super().segment_label(s)

    def route(self, edits, origin, destination):
        closed = {x for e in edits if e.kind == "close" for x in e.segment_ids}
        if "c" in closed:
            return {
                "connected": False,
                "length_m": None,
                "segment_ids": [],
                "snap_m": [0.0, 4.0],
                "speed_mps": SPEED,
            }
        if "b" in closed:
            segs, m = ["a", "d", "c"], 450.0
        else:
            segs, m = ["a", "b", "c"], 300.0
        return {
            "connected": True,
            "length_m": m,
            "segment_ids": segs,
            "snap_m": [0.0, 4.0],
            "speed_mps": SPEED,
        }

    def entrance_preview(self, edits, point, ref):
        if point[0] > 200:
            raise ValueError("that point is 80 m from the nearest open walkable path")
        return {
            "joins": "b",
            "joins_label": "Little Bourke Street (footway)",
            "link_m": 12.3,
            "split": True,
        }

    def explain(self, edits, segment_id, hour):
        cols = [
            "hour_local",
            "weekday",
            "met_betweenness_400",
            "poi_retail_100",
            "wx_rain",
        ]
        contrib = np.array([0.4, -0.1, math.log(2.5), 0.2, -0.004])
        bias = math.log(50.0)
        return {
            "columns": cols,
            "values": np.array([18.0, 5.0, 1e5, 12.0, 0.0]),
            "contributions": contrib,
            "bias": bias,
            "predicted": math.exp(bias + contrib.sum()),
        }


@pytest.fixture
def session():
    s = tools.Session(runtime=GraphRuntime())
    s.start_turn(TEXT)
    scn = s.new_scenario("melbourne")
    s.confirm_segments(["a", "b", "c"])
    return s, scn.scenario_id


def figs(r):
    return {f["key"]: f for f in r.data["figures"]}


def close(s, sid, ids):
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ids}
    )
    s.confirm(sid, r.data["change_id"])


def test_a_route_gives_length_time_and_streets(session):
    s, sid = session
    r = tools.call(
        s, "query_graph", {"scenario_id": sid, "origin": "a", "destination": "c"}
    )
    assert r.ok, r.error
    f = figs(r)
    assert f["route_m"]["text"] == "300 m" and f["route_m"]["unit"] == "metres"
    assert f["walk_min"]["text"] == "4 min"  # 300 / 1.3 / 60 = 3.8
    assert "detour_m" not in f and "route_m:unedited" not in f
    labels = {p["label"]: p["kind"] for p in r.data["places"]}
    assert (
        labels["Bourke Street"] == "street"
        and labels["Little Bourke Street"] == "street"
    )
    assert r.data["kind"] == "route" and r.data["detail"]["connected"] is True
    assert "1.3 m/s" in r.data["caveats"][0]


def test_a_closure_gives_the_unedited_route_and_the_detour(session):
    s, sid = session
    close(s, sid, ["b"])
    r = tools.call(
        s, "query_graph", {"scenario_id": sid, "origin": "a", "destination": "c"}
    )
    f = figs(r)
    assert f["route_m"]["value"] == 450 and f["route_m:unedited"]["value"] == 300
    assert f["detour_m"]["text"] == "150 m" and f["detour_min"]["text"] == "2 min"
    kinds = {p["ref"]: p["kind"] for p in r.data["places"]}
    assert kinds["b"] == "closed_segment"  # the closed path the walk used to take
    assert "Hardware Lane" in r.data["detail"]["streets"]
    assert "closure" in r.data["labels"]
    # Route segments are known IDs now (the model may close or run them).
    assert "d" in s.known_ids


def test_disconnected_places_are_said_so_with_no_route_figures(session):
    s, sid = session
    close(s, sid, ["c"])
    r = tools.call(
        s, "query_graph", {"scenario_id": sid, "origin": "a", "destination": "b"}
    )
    f = figs(r)
    assert "route_m" not in f and "route_m:unedited" in f
    assert r.data["detail"]["connected"] is False
    assert any("no walking route" in c for c in r.data["caveats"])


def test_route_ends_must_be_known(session):
    s, sid = session
    r = tools.call(
        s, "query_graph", {"scenario_id": sid, "origin": "a", "destination": "way/77"}
    )
    assert not r.ok and "unknown IDs" in r.error
    # A find_places result becomes known (unconfirmed, but fine for a route).
    tools.call(
        s, "find_places", {"scenario_id": sid, "query": {"mention": "Bourke Street"}}
    )
    assert "way/1" in s.known_ids and s.places["way/1"]["confirmed"] is False


def test_an_entrance_needs_a_point_the_user_confirmed(session):
    s, sid = session
    tools.call(
        s, "find_places", {"scenario_id": sid, "query": {"mention": "Bourke Street"}}
    )
    r = tools.call(
        s,
        "edit_graph",
        {"scenario_id": sid, "action": "add_entrance", "point_id": "way/1"},
    )
    assert not r.ok and "confirmed on the map" in r.error
    r = tools.call(
        s,
        "edit_graph",
        {"scenario_id": sid, "action": "add_entrance", "point_id": "pt-99"},
    )
    assert not r.ok and "unknown IDs" in r.error
    r = tools.call(
        s,
        "edit_graph",
        {"scenario_id": sid, "action": "add_entrance", "segment_ids": ["a"]},
    )
    assert not r.ok and "point_id" in r.error


def test_an_entrance_waits_for_the_user_then_runs_label_it(session):
    s, sid = session
    pid = s.confirm_point((144.96, -37.81), "Station gate")
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_entrance", "point_id": pid}
    )
    assert r.ok, r.error
    assert r.data["status"] == "pending"
    assert r.data["summary"] == (
        "Add an entrance at Station gate (the point placed on the map), joined to "
        "Little Bourke Street (footway) by a new path of about 10 m, splitting that path "
        "in two"
    )
    assert s.scenarios[sid].edits == []
    s.confirm(sid, r.data["change_id"])
    [edit] = s.scenarios[sid].edits
    assert edit.kind == "add_entrance" and edit.point == (144.96, -37.81)
    assert edit.ref in s.known_ids
    run = tools.call(
        s,
        "run_prediction",
        {
            "scenario_id": sid,
            "segment_ids": ["a"],
            "date": "2026-12-05",
            "from_hour": 8,
            "to_hour": 9,
        },
    )
    assert ENTRANCE_CAVEAT in run.data["caveats"] and "entrance" in run.data["labels"]
    assert "closure" not in run.data["labels"]
    view = tools.call(s, "get_scenario", {"scenario_id": sid}).data
    assert view["entrances"] == [
        {"ref": edit.ref, "label": "Station gate", "point": [144.96, -37.81]}
    ]


def test_an_entrance_too_far_from_a_path_is_refused_for_the_model(session):
    s, sid = session
    pid = s.confirm_point((300.0, 0.0))
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_entrance", "point_id": pid}
    )
    assert not r.ok and "80 m" in r.error and "nearer a walkable path" in r.error


def run(s, sid):
    r = tools.call(
        s,
        "run_prediction",
        {
            "scenario_id": sid,
            "segment_ids": ["a", "b"],
            "date": "2026-12-05",
            "from_hour": 17,
            "to_hour": 19,
        },
    )
    return r.data["bundle_id"]


def test_explain_groups_contributions_into_families(session):
    s, sid = session
    bid = run(s, sid)
    r = tools.call(
        s, "explain", {"bundle_id": bid, "segment_id": "a", "hour": "2026-12-05T18:00"}
    )
    assert r.ok, r.error
    f = figs(r)
    assert f["model_average"]["text"] == "50"
    pred = 50 * math.exp(0.4 - 0.1 + math.log(2.5) + 0.2 - 0.004)
    assert f["prediction:a"]["value"] == pytest.approx(pred)
    # Families multiply the average: hour_local and weekday are one family.
    assert f["effect:time"]["value"] == pytest.approx(100 * (math.exp(0.3) - 1))
    assert f["effect:time"]["text"] == "raised the prediction about 35%"
    assert f["effect:network"]["text"] == "multiplied the prediction by about 2.5"
    assert f["effect:weather"]["text"] == "barely changed the prediction (under 1%)"
    order = [g["key"] for g in r.data["detail"]["families"]]
    assert order[0] == "network"
    assert EXPLAIN_CAVEAT in r.data["caveats"] and AMENITY_CAVEAT in r.data["caveats"]
    assert r.data["kind"] == "explanation" and r.data["places"][0]["ref"] == "a"


def test_explain_refuses_hours_segments_and_bundles_outside_a_run(session):
    s, sid = session
    bid = run(s, sid)
    r = tools.call(
        s, "explain", {"bundle_id": bid, "segment_id": "a", "hour": "2026-12-05T20:00"}
    )
    assert not r.ok and "isn't one of the run's hours" in r.error
    s.confirm_segments(["c"])
    r = tools.call(
        s, "explain", {"bundle_id": bid, "segment_id": "c", "hour": "2026-12-05T18:00"}
    )
    assert not r.ok and "no prediction" in r.error
    rt = tools.call(
        s, "query_graph", {"scenario_id": sid, "origin": "a", "destination": "c"}
    )
    r = tools.call(
        s,
        "explain",
        {
            "bundle_id": rt.data["bundle_id"],
            "segment_id": "a",
            "hour": "2026-12-05T18:00",
        },
    )
    assert not r.ok and "run_prediction result" in r.error


def test_explain_says_when_the_run_was_scaled(session):
    s, sid = session
    close(s, sid, ["b"])
    bid = run(s, sid)
    r = tools.call(
        s, "explain", {"bundle_id": bid, "segment_id": "a", "hour": "2026-12-05T17:00"}
    )
    assert any("before that scaling" in c for c in r.data["caveats"])


def test_template_text_for_distances_minutes_and_effects():
    assert distance_text(7.6) == "8 m" and distance_text(43) == "45 m"
    assert distance_text(124) == "120 m" and distance_text(1449) == "1.4 km"
    assert minutes_text(0.3) == "under a minute" and minutes_text(9.4) == "9 min"
    assert minutes_text(81) == "1 h 21 min"
    assert effect_text(math.log(0.3)) == "lowered the prediction about 70%"
    assert effect_text(math.log(1.07)) == "raised the prediction about 7%"
    assert effect_text(math.log(12.4)) == "multiplied the prediction by about 12"


def test_the_new_tools_are_declared():
    names = {d["name"] for d in tools.declarations()}
    assert {"query_graph", "explain"} <= names
    decl = {d["name"]: d for d in tools.declarations()}
    actions = decl["edit_graph"]["parameters_json_schema"]["properties"]["action"][
        "enum"
    ]
    assert "add_entrance" in actions
    assert pd.Timestamp  # pandas imported for the run fixtures


def test_a_closure_undone_leaves_no_closure_caveat(session):
    from src.agents.bundle import CLOSURE_CAVEAT

    s, sid = session
    s.scenarios[sid] = (
        s.scenarios[sid].apply_edit("close", ("b",)).apply_edit("reopen", ("b",))
    )
    bid = run(s, sid)
    assert CLOSURE_CAVEAT not in s.bundles[bid].caveats


# --------------------------------------------------------------------------------------------
# Adding a path
# --------------------------------------------------------------------------------------------

LINE = ((144.960, -37.810), (144.961, -37.8105), (144.962, -37.811))


class PathRuntime(GraphRuntime):
    """A path's first end joins b (splitting it), its last end is a dead end; a line that
    starts east of lon 200 joins nothing. Candidate seg-abc is a detected path."""

    def path_preview(self, edits, line, ref):
        if line[0][0] > 200:
            raise ValueError(
                "neither end of that path is within 30 m of an open walkable path"
            )
        return {
            "length_m": 47.0,
            "ends": [
                {
                    "joins": "b",
                    "joins_label": "Little Bourke Street (footway)",
                    "gap_m": 4.0,
                    "split": True,
                },
                {"joins": None, "joins_label": None, "gap_m": 0.0, "split": False},
            ],
        }

    def detected_line(self, candidate_id):
        return list(LINE) if candidate_id == "seg-abc" else None


@pytest.fixture
def path_session():
    s = tools.Session(runtime=PathRuntime())
    s.start_turn(TEXT)
    scn = s.new_scenario("neu_boston")
    s.confirm_segments(["a", "b", "c"])
    return s, scn.scenario_id


def test_a_drawn_path_waits_for_the_user_then_runs_label_it(path_session):
    from src.agents.bundle import DETECTED_PATH_CAVEAT, PATH_CAVEAT

    s, sid = path_session
    lid = s.confirm_line(LINE, "Courtyard cut")
    assert lid.startswith("ln-")
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_path", "line_id": lid}
    )
    assert r.ok, r.error
    assert r.data["summary"] == (
        "Add a path along Courtyard cut (the line drawn on the map), about 45 m long, "
        "from Little Bourke Street (footway), splitting it, to a dead end (no walkable "
        "path within reach)"
    )
    assert s.scenarios[sid].edits == []
    s.confirm(sid, r.data["change_id"])
    [edit] = s.scenarios[sid].edits
    assert edit.kind == "add_path" and edit.line == LINE and edit.candidate_id is None
    assert edit.ref in s.known_ids and edit.ref.startswith("path-")
    run = tools.call(
        s,
        "run_prediction",
        {
            "scenario_id": sid,
            "segment_ids": ["a"],
            "date": "2026-09-15",
            "from_hour": 8,
            "to_hour": 9,
        },
    )
    assert PATH_CAVEAT in run.data["caveats"] and "path" in run.data["labels"]
    assert DETECTED_PATH_CAVEAT not in run.data["caveats"]
    view = tools.call(s, "get_scenario", {"scenario_id": sid}).data
    assert view["paths"] == [
        {
            "ref": edit.ref,
            "label": "Courtyard cut",
            "candidate_id": None,
            "line": [list(p) for p in LINE],
        }
    ]


def test_a_detected_path_needs_the_users_pick_and_carries_its_caveat(path_session):
    from src.agents.bundle import DETECTED_PATH_CAVEAT

    s, sid = path_session
    r = tools.call(
        s,
        "edit_graph",
        {"scenario_id": sid, "action": "add_path", "candidate_id": "seg-abc"},
    )
    assert not r.ok and "unknown IDs" in r.error  # the model can't name one itself
    cid = s.confirm_line(PathRuntime().detected_line("seg-abc"), candidate_id="seg-abc")
    assert cid == "seg-abc" and s.places[cid]["kind"] == "detected_path"
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_path", "candidate_id": cid}
    )
    assert r.ok, r.error
    assert r.data["summary"].startswith(
        "Add a path along detected path seg-abc (found in aerial imagery, not checked on "
        "the ground)"
    )
    # The same pick sent as a line_id is still a detected path.
    r2 = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_path", "line_id": cid}
    )
    assert "found in aerial imagery" in r2.data["summary"]
    s.reject(sid, r2.data["change_id"])
    s.confirm(sid, r.data["change_id"])
    [edit] = s.scenarios[sid].edits
    assert edit.candidate_id == "seg-abc"
    run = tools.call(
        s,
        "run_prediction",
        {
            "scenario_id": sid,
            "segment_ids": ["a"],
            "date": "2026-09-15",
            "from_hour": 8,
            "to_hour": 9,
        },
    )
    assert DETECTED_PATH_CAVEAT in run.data["caveats"]
    assert "detected_path" in run.data["labels"]


def test_a_path_is_refused_without_a_drawn_line_or_when_it_joins_nothing(path_session):
    s, sid = path_session
    pid = s.confirm_point((144.96, -37.81))
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_path", "line_id": pid}
    )
    assert not r.ok and "isn't a line the user drew" in r.error
    r = tools.call(
        s,
        "edit_graph",
        {
            "scenario_id": sid,
            "action": "add_path",
            "line_id": pid,
            "segment_ids": ["a"],
        },
    )
    assert not r.ok and "line_id" in r.error
    far = s.confirm_line(((300.0, 0.0), (301.0, 0.0)))
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "add_path", "line_id": far}
    )
    assert not r.ok and "neither end" in r.error and "redraw" in r.error
    r = tools.call(
        s,
        "edit_graph",
        {"scenario_id": sid, "action": "close", "segment_ids": ["a"], "line_id": far},
    )
    assert not r.ok


def test_add_path_is_declared():
    decl = {d["name"]: d for d in tools.declarations()}
    props = decl["edit_graph"]["parameters_json_schema"]["properties"]
    assert "add_path" in props["action"]["enum"]
    assert {"line_id", "candidate_id"} <= set(props)

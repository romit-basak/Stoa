"""The chokepoint's area, demand and trajectory export (src/simulation/chokepoint*.py)."""

import json
import time

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from src.simulation import chokepoint as ck
from src.simulation import chokepoint_run as cr
from tests.simulation.test_microsim import FakeJuPedSim


def cross_edges(origin=(0.0, 0.0)):
    """An east-west and a north-south street, 800 m each, meeting at `origin`."""
    x, y = origin
    return pd.DataFrame(
        {
            "segment_id": ["w", "e", "s", "n"],
            "geometry": [
                LineString([(x - 400, y), (x, y)]),
                LineString([(x, y), (x + 400, y)]),
                LineString([(x, y - 400), (x, y)]),
                LineString([(x, y), (x, y + 400)]),
            ],
        }
    )


ROUTES = pd.DataFrame(
    {
        "route": [0, 1, 2, 3],
        "segments": [["w", "e"], ["e", "w"], ["s", "n"], ["s", "e"]],
    }
)


def test_area_is_the_buffered_cross_around_the_point_with_buildings_cut():
    buildings = [box(1, 1, 60, 60), box(-60, -60, -10, -10)]
    area = ck.build_area(ROUTES, cross_edges(), buildings, (0.5, 0.5), radius_m=150)
    poly = area.polygon
    assert poly.contains(Point(0.5, 0.5))
    assert not poly.contains(Point(2.0, 2.0))  # inside the first building
    assert poly.contains(Point(-2.0, -2.0))  # the second building is too far to cut
    assert area.buildings_cut == 1
    # A 6 m wide cross, 300 m each way, less the 2 m strips the building takes off the
    # north and east arms.
    assert poly.area == pytest.approx(2 * 300 * 6 - 36 - 2 * 59 - 2 * 57, abs=15)
    assert poly.bounds == pytest.approx((-150, -150, 150, 150), abs=1.1)


def test_routes_enter_and_leave_where_they_cross_the_boundary():
    area = ck.build_area(ROUTES, cross_edges(), None, (0.0, 0.0), radius_m=150)
    paths = area.paths.set_index("route")
    assert paths.loc[0, "offset_m"] == pytest.approx(250.0, abs=0.6)
    assert paths.loc[0, "path"][0] == pytest.approx([-150.0, 0.0], abs=0.6)
    assert paths.loc[3, "path"][-1] == pytest.approx([150.0, 0.0], abs=0.6)
    # Entries at the west, east and south ends; routes 2 and 3 share the south one.
    assert len(area.entries) == 3
    assert all(e["kind"] == "boundary" for e in area.entries)
    assert paths.loc[2, "entry"] == paths.loc[3, "entry"]
    assert len(area.exits) == 3  # east (routes 0 and 3), west, north
    west = next(e for e in area.entries if 0 in e["routes"])
    xs = [p[0] for p in west["line"]]
    ys = sorted(p[1] for p in west["line"])
    assert xs == pytest.approx([-150.0, -150.0], abs=0.6)
    assert ys == pytest.approx([-3.0, 3.0], abs=0.1)
    # The counting line goes across the route nearest the point.
    assert abs(area.line[0][0] - area.line[1][0]) < 1e-6


def test_a_route_starting_inside_has_an_inside_entry():
    edges = pd.concat(
        [
            cross_edges(),
            pd.DataFrame(
                {"segment_id": ["g"], "geometry": [LineString([(0, 50), (0, 0)])]}
            ),
        ]
    )
    routes = pd.DataFrame({"route": [7], "segments": [["g", "e"]]})
    area = ck.build_area(routes, edges, None, (0.0, 0.0))
    assert area.entries[0]["kind"] == "inside"
    assert area.exits[0]["kind"] == "boundary"
    assert area.paths["offset_m"].iloc[0] == 0.0


def test_the_counting_line_at_a_gate_sits_a_few_metres_in():
    # Both routes end at the point, as at a gate: a line through the end itself would sit
    # inside the exits, so nobody would cross it.
    routes = pd.DataFrame({"route": [0, 1], "segments": [["w"], ["s"]]})
    area = ck.build_area(routes, cross_edges(), None, (0.0, 0.0))
    mid = area.line.mean(axis=0)
    assert np.linalg.norm(mid) == pytest.approx(ck.LINE_END_MARGIN_M, abs=0.1)
    assert LineString(area.line).intersects(LineString(area.paths["path"].iloc[0]))


def test_a_mapped_path_through_a_building_keeps_a_passage():
    arcade = box(-20, -10, 20, 10)  # over the east-west street at the point
    area = ck.build_area(ROUTES, cross_edges(), [arcade], (30.0, 0.0))
    assert area.polygon.contains(Point(5.0, 0.0))
    assert not area.polygon.contains(Point(5.0, 2.0))
    assert set(area.paths["route"]) == {0, 1, 2, 3}


def test_no_route_near_the_point_is_an_error():
    with pytest.raises(ck.NoRouteNearby):
        ck.build_area(ROUTES, cross_edges(), None, (1000.0, 1000.0), radius_m=150)


def test_rounding_keeps_the_total():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 2, size=(5, 15))
    n = ck.round_preserving(x, rng)
    assert n.sum() == round(x.sum())
    assert (np.abs(n - x) < 1).all()


def blocks(n=12):
    return pd.date_range("2026-12-12 21:00", periods=n, freq="5min")


def test_demand_takes_the_busiest_window_and_keeps_the_total():
    starts = np.zeros((2, 12))
    starts[0, 6:9] = [30.3, 40.2, 20.6]
    starts[1, 0] = 5.0
    routes = pd.DataFrame(
        {"route": [0, 1], "starts": list(starts), "offset_m": [0.0, 0.0]}
    )
    d = ck.demand(routes, blocks(), 15, seed=1)
    assert d.t0 == pd.Timestamp("2026-12-12 21:30")
    assert d.expected == pytest.approx(91.1)
    assert len(d.agents) == 91
    assert set(d.agents["route"]) == {0}
    assert d.agents["t_s"].between(0, 900).all()
    assert d.agents["t_s"].is_monotonic_increasing
    assert d.agents["agent"].tolist() == list(range(91))
    assert d.left_out == 0


def test_walkers_reach_the_area_after_walking_its_offset():
    starts = np.zeros((1, 12))
    starts[0, 0] = 60.0
    routes = pd.DataFrame({"route": [0], "starts": list(starts), "offset_m": [780.0]})
    d = ck.demand(routes, blocks(), 5, speed_mps=1.3)  # 780 m is 10 minutes
    assert d.t0 == pd.Timestamp("2026-12-12 21:10")
    assert len(d.agents) == 60


def test_demand_is_capped_at_2000_from_the_end_of_the_window():
    starts = np.zeros((3, 12))
    starts[:, 3:6] = 300.0
    routes = pd.DataFrame(
        {"route": [0, 1, 2], "starts": list(starts), "entry": [0, 0, 1]}
    )
    d = ck.demand(routes, blocks(), 15)
    assert len(d.agents) == 2000
    assert d.left_out == 700
    assert d.agents["t_s"].max() < 900
    assert set(d.agents.columns) == {"agent", "route", "t_s", "entry"}


def request(n_per_block=10.0, seed=0):
    area = ck.build_area(ROUTES, cross_edges(), [box(10, 10, 60, 60)], (0.5, 0.5))
    starts = np.zeros((4, 12))
    starts[:, 3:6] = n_per_block
    routes = ROUTES.assign(starts=list(starts)).merge(
        area.paths[["route", "offset_m", "entry"]], on="route"
    )
    dem = ck.demand(routes, blocks(), 15, seed=seed)
    return area, dem, ck.run_request(area, dem)


def test_the_request_is_plain_json():
    _, dem, req = request()
    again = json.loads(json.dumps(req))
    assert again["area"]["type"] == "Polygon"
    assert len(again["agents"]) == len(dem.agents)
    assert {p["route"] for p in again["paths"]} == {0, 1, 2, 3}


def test_tracks_every_half_second_and_crossings_at_the_line():
    _, dem, req = request()
    out = cr.run(req, jps=FakeJuPedSim)
    assert out["dt_s"] == 0.5
    assert len(out["agents"]) == len(dem.agents)
    a = out["agents"][0]
    assert a["t_start"] == pytest.approx(np.ceil(dem.agents["t_s"].iloc[0] / 0.5) * 0.5)
    # Free walking: 0.65 m per half second.
    steps = np.linalg.norm(np.diff(np.asarray(a["track"]), axis=0), axis=1)
    assert np.median(steps) == pytest.approx(0.65, abs=0.02)
    # Routes 0 and 3 run west to east across the north-south counting line at the point;
    # 1 runs east to west. Route 2 runs along it.
    crossers = dem.agents["route"].isin([0, 1, 3]).sum()
    total = sum(c["crossing"] for c in out["counts_5min"])
    assert total <= crossers
    assert total >= crossers - out["stats"]["still_in_area"] - 5
    assert [c["block_s"] for c in out["counts_5min"]] == [0, 300, 600]


def test_runs_over_the_limits_are_refused():
    _, _, req = request()
    with pytest.raises(cr.BadRequest):
        cr.run({**req, "agents": req["agents"] * 200}, jps=FakeJuPedSim)
    with pytest.raises(cr.BadRequest):
        cr.run({**req, "minutes": 30}, jps=FakeJuPedSim)
    with pytest.raises(cr.BadRequest):
        cr.run({**req, "model": {"dt": 0.5}}, jps=FakeJuPedSim)


def test_crossing_is_counted_either_way_and_only_within_the_line():
    line = np.array([[0.0, -3.0], [0.0, 3.0]])
    t = np.array([0.0, 0.5, 1.0])
    assert cr.crossings(np.array([[-1, 0], [1, 0], [2, 0]], float), t, line) == [0.5]
    assert cr.crossings(np.array([[1, 1], [-1, 1], [-2, 1]], float), t, line) == [0.5]
    assert cr.crossings(np.array([[-1, 5], [1, 5], [2, 5]], float), t, line) == []


@pytest.mark.parametrize("per_block", [10.0])
def test_a_real_jupedsim_run_on_the_cross(per_block):
    jps = pytest.importorskip("jupedsim")
    _, dem, req = request(per_block)
    started = time.perf_counter()
    out = cr.run(req, jps=jps)
    assert time.perf_counter() - started < 60
    assert out["stats"]["agents_entered"] == len(dem.agents)
    assert sum(c["crossing"] for c in out["counts_5min"]) > 0
    for a in out["agents"][:20]:
        assert all(np.isfinite(p).all() for p in np.asarray(a["track"]))


def test_exits_are_convex_and_inside_where_routes_meet_at_a_gate():
    from shapely.ops import unary_union

    from src.simulation import microsim

    # Two routes ending at one gate from different directions: flat caps leave a notch.
    a = np.array([[-50.0, 0.0], [0.0, 0.0]])
    b = np.array([[0.0, -50.0], [0.0, 0.0]])
    walk = unary_union([LineString(w).buffer(3.0, cap_style="flat") for w in (a, b)])
    for w in (a, b):
        exit_area = microsim.exit_polygon(w, 2.5, walk.buffer(-0.05), walk)
        assert walk.contains(exit_area)
        assert exit_area.convex_hull.area - exit_area.area < 1e-6
    # On a plain corridor the exit is the cut disc, as before.
    plain = LineString(a).buffer(3.0, cap_style="flat")
    exit_area = microsim.exit_polygon(a, 2.5, plain)
    assert exit_area.area == pytest.approx(np.pi * 2.5**2 / 2, rel=0.01)

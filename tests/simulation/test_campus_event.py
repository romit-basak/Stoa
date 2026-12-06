"""Walker invariants for the campus event walkers, on a small synthetic campus."""

from __future__ import annotations

import itertools

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from src.simulation import campus_event as ce


def grid_network() -> ce.Network:
    """A 4 x 4 grid of 50 m blocks, plus a 30 m spur to a single origin node 'home'."""
    rows, geoms = [], []
    n = 4

    def node(i, j):
        return i * n + j

    for i in range(n):
        for j in range(n):
            for di, dj in ((0, 1), (1, 0)):
                a, b = (i, j), (i + di, j + dj)
                if b[0] >= n or b[1] >= n:
                    continue
                rows.append((node(*a), node(*b), f"s{node(*a)}-{node(*b)}", 50.0))
                geoms.append(
                    LineString([(a[1] * 50, a[0] * 50), (b[1] * 50, b[0] * 50)])
                )
    rows.append((node(0, 0), "home", "spur", 30.0))
    geoms.append(LineString([(0, 0), (-30, 0)]))
    edges = gpd.GeoDataFrame(
        pd.DataFrame(rows, columns=["u", "v", "segment_id", "length_m"]),
        geometry=geoms,
        crs=26919,
    )
    xy = {}
    for (u, v), g in zip(edges[["u", "v"]].itertuples(index=False), edges.geometry):
        xy.setdefault(u, g.coords[0])
        xy.setdefault(v, g.coords[-1])
    from src.simulation import walkers

    return ce.Network(walkers.build_graph(edges), edges, xy)


def setup(on: dict | None = None) -> ce.Setup:
    net = grid_network()
    seg = net.edges[["segment_id", "length_m"]].reset_index(drop=True)
    pos = {s: i for i, s in enumerate(seg["segment_id"])}
    zones = {"A": ["s5-6", "s6-7"], "B": ["s9-10", "s10-11", "s10-14"]}
    seg["zone"] = None
    share = {}
    for z, segs in zones.items():
        p = np.array([pos[s] for s in segs])
        seg.loc[p, "zone"] = z
        lens = seg.loc[p, "length_m"].to_numpy()
        share[z] = (p, lens / lens.sum())
    znodes = {"A": 6, "B": 10}
    cfg = {
        "grid": {"t_share_of_rest": 0.5},
        "behaviour": {
            "dwell_minutes": [60, 120],
            "arrival_shape": [1.6, 2.4],
            "arrival_window_minutes": 180,
            "zones_visited": [1, 2],
            "speed_mps": 1.2,
            "route_draws": 3,
            "route_noise": 0.6,
            "block_minutes": 5,
        },
        "hotspots": {"top_n": 5, "robust_share": 0.9, "min_length_m": 10},
    }
    halls = pd.DataFrame(
        {"name": ["Home Hall"], "beds": [100.0], "node": ["home"], "key": ["way/1"]}
    )
    targets = {"home", 15, 3, 6, 10}
    trees = ce.route_trees(net, znodes, targets, 3, 0.6, 7, pos)
    dist = {(z, t): trees[(z, 0)][t].length for z in znodes for t in targets}
    return ce.Setup(
        site="test",
        cfg=cfg,
        segments=seg,
        zone_nodes=znodes,
        zone_share=share,
        zone_tables=on or {"A": 30, "B": 10},
        stations={"North": 15},
        station_weights={"even": {"North": 1.0}},
        halls=halls,
        ring=[3],
        trees=trees,
        zone_dist=dist,
        start=pd.Timestamp("2026-09-08 12:30"),
        end=pd.Timestamp("2026-09-08 16:30"),
    )


def test_every_attendee_arrives_and_leaves_in_the_window():
    s = setup()
    a = ce.draw_attendees(s, 2000, 1.0, "even", np.random.default_rng(1))
    span = (s.end - s.start).total_seconds() / 60
    assert (a.arrive >= 0).all() and (a.arrive <= 180).all()
    assert (a.leave > a.arrive).all() and (a.leave <= span).all()
    assert all(1 <= len(z) <= 2 and len(set(z)) == len(z) for z in a.zones)


def test_zone_visits_follow_table_shares():
    s = setup({"A": 30, "B": 10})
    a = ce.draw_attendees(s, 20000, 1.0, "even", np.random.default_rng(2))
    single = [z[0] for z in a.zones if len(z) == 1]
    share_a = np.mean([z == "A" for z in single])
    assert share_a == pytest.approx(0.75, abs=0.02)


def test_each_walker_passes_the_only_way_home_twice():
    s = setup()
    r = ce.run_once(s, 500, 1.0, "even", seed=3)
    spur = int(s.segments.index[s.segments["segment_id"] == "spur"][0])
    assert r.passes[spur].sum() == pytest.approx(2 * 500)


def test_origin_mix_and_station_returns():
    s = setup()
    r = ce.run_once(s, 1000, 0.6, "even", seed=4)
    assert r.by_kind == {"campus": 600, "t": 200, "walk": 200}
    assert len(r.station_returns) == 200
    assert set(r.station_returns["station"]) == {"North"}


def test_traversals_keep_person_minutes_across_blocks():
    occ = np.zeros((2, 6))
    passes = np.zeros((2, 6))
    ce.add_traversals(
        occ,
        passes,
        np.array([0, 1]),
        np.array([3.0, 9.5]),
        np.array([12.0, 10.0]),
        5.0,
    )
    assert occ[0].tolist() == [2.0, 5.0, 2.0, 0, 0, 0]
    assert occ[1].sum() == pytest.approx(0.5)
    assert passes[0, 0] == 1 and passes[1, 1] == 1


def test_hot_segments_rank_by_peak_density_and_skip_short_ones():
    present = np.array([[1.0, 5.0], [9.0, 2.0], [3.0, 3.0]])
    lengths = np.array([10.0, 100.0, 2.0])
    top, density = ce.hot_segments(present, lengths, lengths >= 5, 2)
    assert list(top) == [0, 1]
    assert density[0] == pytest.approx(50.0)


def test_record_lists_each_attendees_legs_in_walking_order():
    s = setup()
    rec: list = []
    ce.run_once(s, 300, 1.0, "even", seed=5, record=rec)
    spur = int(s.segments.index[s.segments["segment_id"] == "spur"][0])
    by_att: dict = {}
    for att, frm, to, segs, t0, extra in rec:
        assert len(extra) == len(segs) and not extra.any()  # no stalls configured
        by_att.setdefault(att, []).append((frm, to, segs, t0))
    assert len(by_att) == 300
    for legs in by_att.values():
        # From home to the first zone, zone to zone, then back home: the spur first and last.
        assert legs[0][0] is None and legs[-1][1] is None
        assert legs[0][2][0] == spur and legs[-1][2][-1] == spur
        assert all(a[1] == b[0] for a, b in itertools.pairwise(legs))
        assert all(a[3] <= b[3] for a, b in itertools.pairwise(legs))


def test_extends_merges_nested_settings():
    base = {
        "site": "a",
        "origins": {"ring": [1, 2], "stations": {"X": 1}},
        "zones": {"Z": 1},
    }
    over = {"site": "b", "origins": {"station_weights": {"X": 1.0}}}
    out = ce.merge_config(base, over)
    assert out["site"] == "b" and out["zones"] == {"Z": 1}
    assert out["origins"] == {
        "ring": [1, 2],
        "stations": {"X": 1},
        "station_weights": {"X": 1.0},
    }


def test_the_boston_fall_fest_config_is_consistent():
    import json

    cfg = ce.load_event_config("fall_fest_2026_boston")
    assert cfg["site"] == "boston" and cfg["live"]["crowd"] <= cfg["live"]["max_crowd"]
    tables = {z: v["tables"] for z, v in cfg["tables"]["zones"].items()}
    # Every zone's categories add up to its tables, and the saved areas cover every zone.
    assert {
        z: sum(v["tables"].values()) for z, v in cfg["categories"].items()
    } == tables
    areas = json.loads((ce.REPO_ROOT / cfg["zone_areas"]).read_text())
    assert {f["properties"]["zone"] for f in areas["features"]} == set(cfg["zones"])
    assert sum(cfg["origins"]["station_weights"].values()) == pytest.approx(1.0)


def with_stalls(s: ce.Setup, chance: float) -> ce.Setup:
    import dataclasses

    b = {
        **s.cfg["behaviour"],
        "stalls": {"passer_stop_chance": chance, "stop_minutes": [0.5, 1.5]},
    }
    return dataclasses.replace(s, cfg={**s.cfg, "behaviour": b})


def test_stops_happen_only_at_stalls_of_zones_not_picked():
    s = with_stalls(setup(), 0.5)
    zone_of = s.segments["zone"].to_numpy()
    rec: list = []
    ce.run_once(s, 400, 1.0, "even", seed=6, record=rec)
    picked: dict = {}
    for att, frm, to, *_ in rec:
        picked.setdefault(att, set()).update(z for z in (frm, to) if z is not None)
    stopped = 0
    for att, _frm, _to, segs, _t0, extra in rec:
        for k in np.flatnonzero(extra > 0):
            z = zone_of[segs[k]]
            assert z is not None and z not in picked[att]
            stopped += 1
    assert stopped > 0


def test_a_zero_stop_chance_changes_nothing():
    plain = ce.run_once(setup(), 300, 0.6, "even", seed=7)
    zero = ce.run_once(with_stalls(setup(), 0.0), 300, 0.6, "even", seed=7)
    np.testing.assert_allclose(plain.present, zero.present)
    np.testing.assert_allclose(plain.passes, zero.passes)


def race_setup(finish_total: int = 0) -> ce.Setup:
    """The synthetic campus as a race: no halls, two stations chosen by distance, and an
    optional finishers' meeting point at node 0."""
    import dataclasses

    s = setup()
    net = grid_network()
    pos = {sid: i for i, sid in enumerate(s.segments["segment_id"])}
    roots = {**s.zone_nodes, ce.FINISH: 0}
    targets = {"home", 15, 3, 12, 6, 10, 0}
    trees = ce.route_trees(net, roots, targets, 3, 0.6, 7, pos)
    dist = {
        (z, t): trees[(z, 0)][t].length
        for z in roots
        for t in targets
        if t in trees[(z, 0)]
    }
    origins = {"station_choice": {"decay_m": 100, "radius_m": 1000}}
    if finish_total:
        origins["finish"] = {
            "total": finish_total,
            "wave_starts": ["12:30", "13:00"],
            "finish_hours": {"mean": 0.5, "sd": 0.1, "min": 0.2, "max": 1.0},
            "recovery_minutes": [5, 10],
            "meeting_point": [0, 0],
            "t_share": 1.0,
        }
    return dataclasses.replace(
        s,
        cfg={**s.cfg, "origins": origins},
        halls=s.halls.iloc[0:0],
        stations={"North": 15, "South": 12},
        station_weights={"even": {"North": 0.5, "South": 0.5}},
        trees=trees,
        zone_dist=dist,
        finish_node=0 if finish_total else None,
    )


def test_without_halls_everyone_comes_by_t_or_on_foot():
    s = race_setup()
    a = ce.draw_attendees(s, 400, 0.6, "even", np.random.default_rng(8))
    assert set(a.kind) == {"t", "walk"} and (a.kind == "t").sum() == 200


def test_t_riders_arrive_and_leave_by_the_stations_near_their_zones():
    s = race_setup()
    r = ce.run_once(s, 600, 0.0, "even", seed=9)
    sr = r.station_returns
    assert len(sr) == 300 and set(sr["kind"]) == {"attendee"}
    assert set(sr["station"]) <= {"North", "South"}


def test_finishers_leave_the_meeting_point_by_station():
    s = race_setup(finish_total=250)
    rec: list = []
    r = ce.run_once(s, 100, 0.0, "even", seed=10, record=rec)
    fin = r.station_returns[r.station_returns["kind"] == "finisher"]
    assert len(fin) == 250
    legs = [x for x in rec if x[1] == ce.FINISH]
    assert len(legs) == 250 and all(x[2] is None for x in legs)


def test_the_course_is_a_barrier_except_at_crossings(tmp_path):
    import json

    from shapely.geometry import LineString

    net = grid_network()
    # The course runs across the grid between rows 1 and 2 (y = 75 m); one crossing at x = 100.
    line = gpd.GeoSeries([LineString([(-40, 75), (190, 75)])], crs=26919).to_crs(4326)
    cross = gpd.GeoSeries(gpd.points_from_xy([100], [75]), crs=26919).to_crs(4326)
    path = tmp_path / "course.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"part": "course"},
                        "geometry": json.loads(line.to_json())["features"][0][
                            "geometry"
                        ],
                    }
                ],
            }
        )
    )
    cfg = {
        "closed_course": {
            "file": str(path),
            "buffer_m": 5,
            "crossing_radius_m": 10,
            "crossings": [[cross.x.iloc[0], cross.y.iloc[0]]],
        }
    }
    out = ce.close_course(net, cfg, 26919)
    crossing = out.edges[out.edges.intersects(line.to_crs(26919).iloc[0])]
    assert list(crossing["segment_id"]) == ["s6-10"]  # the vertical edge at x = 100
    assert len(out.edges) == len(net.edges) - 3
    cfg["closed_course"]["crossings"] = []
    alone = ce.close_course(net, cfg, 26919)
    assert len(alone.edges) < len(out.edges) - 3  # one side is cut off


def test_the_boston_marathon_config_is_consistent():
    import json

    cfg = ce.load_event_config("boston_marathon_2026_boston")
    o = cfg["origins"]
    assert set(o["stations_closed"]) <= set(o["stations"])
    assert o["finish"]["total"] == 29033 and 0 <= o["finish"]["t_share"] <= 1
    areas = json.loads((ce.REPO_ROOT / cfg["zone_areas"]).read_text())
    assert {f["properties"]["zone"] for f in areas["features"]} == set(cfg["zones"])
    course = json.loads((ce.REPO_ROOT / cfg["closed_course"]["file"]).read_text())
    assert {f["properties"]["part"] for f in course["features"]} == {"course", "finish"}
    assert cfg["caveats"][0].startswith("Planning guidance only")

"""Walker invariants for the campus event walkers, on a small synthetic campus."""

from __future__ import annotations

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

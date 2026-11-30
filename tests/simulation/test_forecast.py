"""The forecast mode on a synthetic street grid: totals, timing and labelled inputs."""

import numpy as np
import pandas as pd
import pytest
import yaml

from src.ingest.common import REPO_ROOT
from src.simulation import forecast as fc
from src.simulation import walkers

SPACING = 100.0
N = 11
GATE = (5, 5)


def grid():
    rows, ends = [], {}
    for i in range(N):
        for j in range(N):
            ends[(i, j)] = (i * SPACING, j * SPACING)
            if i + 1 < N:
                rows.append(((i, j), (i + 1, j), f"h{i}_{j}", SPACING))
            if j + 1 < N:
                rows.append(((i, j), (i, j + 1), f"v{i}_{j}", SPACING))
    edges = pd.DataFrame(rows, columns=["u", "v", "segment_id", "length_m"])
    return walkers.build_graph(edges), ends


def transit():
    return pd.DataFrame(
        {
            "name": ["Central (Platform 1)", "Central (Platform 2)", "Stop 9: Oval"],
            "mode": ["rail_station", "rail_station", "tram_stop"],
            "x": [1000.0, 1000.0, 500.0],
            "y": [500.0, 520.0, 800.0],
        }
    )


def cfg():
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        return yaml.safe_load(f)["forecast"]


T0 = pd.Timestamp("2026-12-12 17:30", tz="Australia/Melbourne")


def plan(**kw):
    base = {
        "crowd": 1000,
        "gate_nodes": [GATE],
        "shares": {"train": 0.6, "tram": 0.2, "walk": 0.2},
        "gates_open": T0,
        "start": T0 + pd.Timedelta(minutes=90),
        "end": T0 + pd.Timedelta(minutes=270),
    }
    base.update(kw)
    return fc.EventPlan(**base)


def run(p=None, background=None):
    g, ends = grid()
    return fc.forecast(
        p or plan(), g, transit(), (500.0, 500.0), cfg(), ends, background=background
    )


def gate_segments(g):
    return {g[GATE][n]["segment_id"] for n in g.neighbors(GATE)}


def test_plan_refuses_incomplete_shares_and_bad_times():
    with pytest.raises(ValueError, match="add up to 80%"):
        plan(shares={"train": 0.6, "tram": 0.2})
    with pytest.raises(ValueError, match="gate"):
        plan(gate_nodes=[])
    with pytest.raises(ValueError, match="gates_open"):
        plan(end=T0)


def test_access_points_merge_platforms_and_share_out_the_crowd():
    out = run()
    a = out.access
    assert a["share"].sum() == pytest.approx(1.0)
    assert (a["name"] == "Central").sum() == 1  # two platforms, one place
    assert a.loc[a["mode"] == "train", "share"].sum() == pytest.approx(0.6)
    assert a.loc[a["mode"] == "walk", "share"].sum() == pytest.approx(0.2)


def test_car_needs_a_confirmed_parking_point():
    with pytest.raises(ValueError, match="confirm the parking"):
        run(plan(shares={"train": 0.5, "car": 0.5}))
    p = plan(
        shares={"train": 0.5, "car": 0.5}, places={"car": [("Car park A", (0, 0))]}
    )
    a = run(p).access
    assert a.loc[a["mode"] == "car", "share"].sum() == pytest.approx(0.5)


def test_every_walker_passes_a_gate_segment_once_each_way():
    g, _ = grid()
    out = run()
    at_gate = out.blocks[out.blocks["segment_id"].isin(gate_segments(g))]
    assert at_gate["to_venue"].sum() == pytest.approx(1000, rel=1e-3)
    assert at_gate["from_venue"].sum() == pytest.approx(1000, rel=1e-3)
    assert out.routes["walkers"].sum() == pytest.approx(1000, rel=1e-6)


def test_arrivals_come_before_the_start_and_departures_after_the_end():
    g, _ = grid()
    p = plan()
    b = run(p).blocks
    at_gate = b[b["segment_id"].isin(gate_segments(g))]
    late = at_gate.loc[at_gate["block"] >= p.start, "to_venue"].sum() / 1000
    assert late == pytest.approx(cfg()["arrival"]["late_share"], abs=0.02)
    assert at_gate.loc[at_gate["block"] < p.end, "from_venue"].sum() == pytest.approx(0)


def test_outer_segments_are_passed_earlier_on_the_way_in():
    b = run().blocks
    near = b[b["segment_id"] == "h5_5"]  # leaves the gate towards the station
    far = b[b["segment_id"] == "h9_5"]  # next to the station, 400 m out
    peak = lambda d, col: d.loc[d[col].idxmax(), "block"]  # noqa: E731
    assert peak(far, "to_venue") < peak(near, "to_venue")
    assert peak(far, "from_venue") > peak(near, "from_venue")


def test_background_is_added_per_hour_and_runs_are_repeatable():
    def bg(segments, hours):
        idx = pd.MultiIndex.from_product(
            [segments, hours], names=["segment_id", "hour"]
        )
        out = idx.to_frame(index=False)
        return out.assign(background=10.0, background_lower=6.0, background_upper=15.0)

    a, b = run(background=bg), run(background=bg)
    h = a.hourly
    assert np.allclose(h["total"], h["event_walkers"] + 10.0)
    pd.testing.assert_frame_equal(a.blocks, b.blocks)


def test_without_events_turns_every_event_flag_off():
    f = pd.DataFrame(
        {"event_pre": [1.0], "event_during": [1.0], "event_dist_m": [120.0], "x": [5.0]}
    )
    out = fc.without_events(f, 3000.0)
    assert out.loc[0, "event_pre"] == 0 and out.loc[0, "event_during"] == 0
    assert out.loc[0, "event_dist_m"] == 3000.0 and out.loc[0, "x"] == 5.0

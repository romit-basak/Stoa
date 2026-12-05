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
    by_phase = out.routes.groupby("phase")["walkers"].sum()
    assert by_phase["arrival"] == pytest.approx(1000, rel=1e-6)
    assert by_phase["departure"] == pytest.approx(1000, rel=1e-6)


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


def test_validation_reads_games_in_local_time_and_fits_a_scale(tmp_path):
    from src.simulation import forecast_validate as fv

    csv = tmp_path / "afl.csv"
    csv.write_text(
        "date,local_time,melbourne_time,attendance,venue,season\n"
        "2024-05-03,7:40 PM,7:40 PM,41000,Docklands,2024\n"
        "2024-05-04,1:45 PM,1:45 PM,,Docklands,2024\n"
        "2024-05-05,3:20 PM,3:20 PM,30000,M.C.G.,2024\n"
    )
    g = fv.games(csv, "Docklands", [2024], "Australia/Melbourne")
    assert len(g) == 1 and g.loc[0, "crowd"] == 41000
    assert g.loc[0, "start"] == pd.Timestamp(
        "2024-05-03 19:40", tz="Australia/Melbourne"
    )

    bg = np.full(50, 100.0)
    walk = np.linspace(0, 400, 50)
    assert fv.fit_scale(bg + 0.5 * walk, bg, walk) == pytest.approx(0.5, abs=0.03)


def test_unit_routes_pass_sensors_once_and_scale_with_the_crowd():
    from src.simulation import forecast_validate as fv

    g, ends = grid()
    corridor = {
        1: {"h7_5", "h8_5"},
        2: {"v5_7"},
    }  # sensor 1's corridor has two segments
    routes, unit = fv.unit_routes(
        plan(), g, transit(), (500.0, 500.0), cfg(), ends, corridor
    )
    assert unit.sum() == pytest.approx(1.0)
    for r in routes:
        assert set(r.segments) <= {"sensor:1", "sensor:2"}
        assert len(r.segments) == len(set(r.segments))  # each sensor once per route
    hours = pd.date_range(T0.floor("h") - pd.Timedelta(hours=1), periods=8, freq="h")
    one = fv.event_walkers(routes, unit, plan(crowd=1000), cfg(), hours)
    two = fv.event_walkers(routes, unit, plan(crowd=2000), cfg(), hours)
    assert two["walkers"].sum() == pytest.approx(2 * one["walkers"].sum())


def test_corridor_takes_parallel_segments_but_not_crossing_ones():
    import geopandas as gpd
    from shapely.geometry import LineString

    from src.simulation import forecast_validate as fv

    edges = gpd.GeoDataFrame(
        {"segment_id": ["a", "b", "c", "d"]},
        geometry=[
            LineString([(0, 0), (100, 0)]),  # the sensor's segment
            LineString([(0, 10), (100, 10)]),  # parallel, 10 m away
            LineString([(50, -40), (50, 40)]),  # crossing
            LineString([(0, 60), (100, 60)]),  # parallel but too far
        ],
    )
    sensors = pd.DataFrame({"location_id": [7], "segment_id": ["a"]})
    assert fv.corridors(edges, sensors, 20, 30)[7] == {"a", "b"}


def test_stations_move_to_their_exit_facing_the_venue_and_busy_streets_cost_less():
    stations = pd.DataFrame(
        {
            "name": ["S", "Stop"],
            "mode": ["rail_station", "tram_stop"],
            "x": [1000.0, 900.0],
            "y": [500.0, 500.0],
        }
    )
    exits = pd.DataFrame({"x": [1080.0, 940.0, 400.0], "y": [500.0, 500.0, 500.0]})
    moved = fc.exits_towards(stations, exits, (500.0, 500.0), ["rail_station"], 150)
    assert moved.loc[0, ["x", "y"]].tolist() == [
        940.0,
        500.0,
    ]  # nearest the venue in reach
    assert moved.loc[1, "x"] == 900.0  # tram stops stay

    from src.simulation import forecast_validate as fv

    pred = pd.Series({"quiet": 10.0, "mid": 100.0, "busy": 1000.0})
    f = fv.busy_factor(pred, 0.5)
    assert f["busy"] < f["mid"] < f["quiet"]
    assert f["mid"] == pytest.approx(1.0)
    assert fv.busy_factor(pred, 0.0) == {}


def test_screen_line_counts_routes_that_cross_it_not_ones_that_end_short():
    import geopandas as gpd
    from shapely.geometry import LineString

    from src.simulation import forecast_validate as fv

    edges = gpd.GeoDataFrame(
        {"segment_id": ["own", "par", "stub", "cross", "far"]},
        geometry=[
            LineString([(0, 0), (100, 0)]),  # the sensor's segment; sensor at x = 50
            LineString([(0, 10), (100, 10)]),  # parallel footway across the street
            LineString(
                [(55, 5), (90, 5)]
            ),  # parallel piece that starts past the sensor
            LineString([(50, -40), (50, 40)]),  # crossing the street at the sensor
            LineString([(0, 60), (100, 60)]),  # parallel, beyond the half width
        ],
    )
    sensors = pd.DataFrame({"location_id": [7], "segment_id": ["own"]})
    seen = fv.screen_lines(edges, sensors, {7: (50.0, 2.0)}, 20, 30)[7]
    assert seen == {"own", "par"}
    # The corridor rule takes the stub too: it lies within 20 m of the segment's middle.
    assert "stub" in fv.corridors(edges, sensors, 20, 30)[7]
    # No surveyed position: the line goes through the segment's middle.
    assert fv.screen_lines(edges, sensors, {}, 20, 30)[7] == {"own", "par"}


def test_by_line_riders_get_off_at_their_lines_nearest_stop():
    c = cfg()
    c = {
        **c,
        "max_points": 4,
        "access": {
            **c["access"],
            "tram": {**c["access"]["tram"], "radius_m": 900, "by_line": True},
        },
    }
    _, ends = grid()
    ids, tree = fc.node_index(ends)
    stops = pd.DataFrame(
        {
            "name": ["Stop 1: Near", "Stop 2: Far", "Stop 2: Far", "Stop 3: Other"],
            "mode": ["tram_stop"] * 4,
            "x": [600.0, 900.0, 900.0, 500.0],
            "y": [500.0, 500.0, 500.0, 1100.0],
            "line": ["tram:1", "tram:1", "tram:2", "tram:3"],
        }
    )
    pts = fc.transit_points(stops, (500.0, 500.0), c, ids, tree)
    names = {p.name: p.weight for p in pts}
    # Line 1 also serves the nearer Stop 1, so Stop 2 keeps only line 2's riders.
    assert set(names) == {"Stop 1: Near", "Stop 2: Far", "Stop 3: Other"}
    d = np.hypot(stops["x"] - 500, stops["y"] - 500)
    lines = fc.line_stops(stops.assign(stem=stops["name"], d=d))["lines"]
    assert lines.to_dict() == {"Stop 1: Near": 1, "Stop 2: Far": 1, "Stop 3: Other": 1}
    assert sum(names.values()) == pytest.approx(1.0)
    off = {
        **c,
        "access": {**c["access"], "tram": {**c["access"]["tram"], "by_line": False}},
    }
    by_distance = {
        p.name for p in fc.transit_points(stops, (500.0, 500.0), off, ids, tree)
    }
    assert by_distance == set(names)  # same places, weighted by distance only


def test_one_name_on_two_streets_makes_two_places():
    t = pd.DataFrame(
        {
            "stem": ["Stop 1", "Stop 1", "Stop 1"],
            "line": ["tram:86", "tram:96", "tram:12"],
            "x": [0.0, 20.0, 300.0],
            "y": [0.0, 0.0, 0.0],
            "d": [500.0, 510.0, 700.0],
        }
    )
    places = fc.line_stops(t, merge_m=100)
    assert places.loc["Stop 1", "lines"] == 2
    assert places.loc["Stop 1", "x"] == pytest.approx(10.0)
    assert places.loc["Stop 1 #2", "lines"] == 1


def test_split_fit_helpers_read_the_rest_scenario_and_flag_overloads():
    from src.simulation import forecast_validate as fv

    vcfg = {
        "share_scenarios": {"balanced": {"train": 0.45, "tram": 0.3, "walk": 0.25}},
        "measured_shares": {"rest_scenario": "balanced"},
    }
    assert fv.split_modes(vcfg) == ["tram", "walk"]
    assert fv.rest_ratio(vcfg) == pytest.approx(
        {"tram": 0.3 / 0.55, "walk": 0.25 / 0.55}
    )
    t = pd.DataFrame(
        {
            "location_id": [1, 1, 2, 2],
            "hour": [0, 1, 0, 1],
            "pedestriancount": [150.0, 150.0, 110.0, 90.0],
            "background": [100.0, 100.0, 100.0, 100.0],
            "walkers": [40.0, 60.0, 300.0, 300.0],
        }
    )
    other = t.assign(walkers=t["walkers"] * 2)
    tab = fv.by_sensor_table({7: t, 11: other})
    assert tab.loc[1, "uplift"] == 50.0 and tab.loc[1, "walkers"] == 75.0
    assert tab.loc[1, "ratio"] == 1.5
    # Sensor 2 sees no extra traffic on average: the ratio divides by at least 1.
    assert tab.loc[2, "ratio"] == 450.0
    later = fv.by_sensor_table({7: t}, lambda d: d["hour"] >= 1)
    assert later.loc[1, "walkers"] == 60.0


def test_venue_profile_overrides_shared_settings_and_merges_dicts():
    from src.simulation import forecast_validate as fv

    vcfg = {
        "venue": "a",
        "game_hours": 3,
        "measured_shares": {"include_vline": True},
        "venues": {
            "a": {"venue": "a", "afl_venue": "A", "measured_shares": {"stations": {}}},
            "b": {"venue": "b", "afl_venue": "B", "game_hours": 2.5},
        },
    }
    a = fv.venue_settings(vcfg)
    assert a["afl_venue"] == "A" and a["game_hours"] == 3
    assert a["measured_shares"] == {"include_vline": True, "stations": {}}
    assert "venues" not in a
    b = fv.venue_settings(vcfg, "b")
    assert b["venue"] == "b" and b["game_hours"] == 2.5
    assert b["measured_shares"] == {"include_vline": True}
    with pytest.raises(ValueError, match="no venue profile"):
        fv.venue_settings(vcfg, "c")
    # Old-style settings without profiles pass through.
    assert fv.venue_settings({"venue": "x", "afl_venue": "X"})["afl_venue"] == "X"


def test_rail_lines_are_direction_free_and_matched_to_the_nearest_station():
    from src.simulation import forecast_run as fr

    assert fr.normal_line("train:SUY => EPH") == "train:EPH=SUY"
    assert fr.normal_line("train:EPH=>SUY") == "train:EPH=SUY"
    assert fr.normal_line("train:FKN") == "train:FKN"
    stations = pd.DataFrame(
        {"osm": ["node/1", "node/2"], "x": [0.0, 1000.0], "y": [0.0, 0.0]}
    )
    stops = pd.DataFrame(
        {
            "line": ["train:A", "train:A", "train:B=>C", "train:C => B", "train:D"],
            "x": [50.0, 980.0, 30.0, 20.0, 5000.0],  # D's stop is near no station
            "y": [0.0, 10.0, 0.0, 0.0, 0.0],
        }
    )
    t = fr.station_line_table(stations, stops, 400)
    assert set(map(tuple, t.to_numpy())) == {
        ("node/1", "train:A"),
        ("node/2", "train:A"),
        ("node/1", "train:B=C"),
    }


def test_pass_rule_needs_every_criterion():
    from src.simulation import forecast_validate as fv

    rule = {"scale_range": [0.5, 2.0], "max_sensor_ratio": 3.0}
    mean = pd.Series(
        {
            "scale": 0.8,
            "after_log_mae_forecast_unscaled": 0.40,
            "after_log_mae_background": 0.42,
        }
    )
    ok = pd.DataFrame({"ratio": [1.5, 0.2]})
    v = fv.pass_verdict(mean, ok, ok, rule)
    assert v["passed"] and v["scale"] == 0.8
    assert not fv.pass_verdict(mean, ok, pd.DataFrame({"ratio": [3.5]}), rule)["passed"]
    low = mean.copy()
    low["scale"] = 0.3
    assert not fv.pass_verdict(low, ok, ok, rule)["scale_in_range"]
    worse = mean.copy()
    worse["after_log_mae_forecast_unscaled"] = 0.45
    assert not fv.pass_verdict(worse, ok, ok, rule)["beats_background"]


def test_configured_profiles_keep_marvels_settings_and_add_the_mcg():
    from src.simulation import forecast_run as fr
    from src.simulation import forecast_validate as fv

    vcfg = fr.settings()["forecast_validation"]
    m = fv.venue_settings(vcfg)
    assert (m["venue"], m["afl_venue"], m["sensor_radius_m"]) == (
        "marvel",
        "Docklands",
        500,
    )
    assert len(m["gates"]) == 9 and m["game_hours"] == 3
    assert m["measured_shares"]["stations"] == {
        "Southern Cross": "Southern Cross",
        "Flinders Street": "Flinders Street",
    }
    assert m["measured_shares"]["afl_venues"] == ["Docklands", "M.C.G."]
    g = fv.venue_settings(vcfg, "mcg")
    assert g["afl_venue"] == "M.C.G." and g["train_access"] == "distance"
    assert "stations" not in g["measured_shares"]
    assert sum(vcfg["frozen"]["rest"].values()) == pytest.approx(1.0)

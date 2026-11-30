import numpy as np
import pandas as pd
import pytest

from src.simulation import walkers

TZ = walkers.TZ


def edges(rows):
    return pd.DataFrame(rows, columns=["u", "v", "segment_id", "length_m"])


def ladder():
    """Origin o, two parallel streets (a and b) to a junction j, then on to d."""
    return edges(
        [
            ("o", "a", "oa", 100.0),
            ("a", "j", "aj", 100.0),
            ("o", "b", "ob", 100.0),
            ("b", "j", "bj", 160.0),
            ("j", "d", "jd", 100.0),
        ]
    )


def test_the_shortest_of_two_parallel_segments_is_kept():
    graph = walkers.build_graph(
        edges([("x", "y", "long", 50.0), ("x", "y", "short", 20.0)])
    )
    assert graph["x"]["y"]["segment_id"] == "short"


def test_routes_reach_each_destination_with_distances_along_them():
    graph = walkers.build_graph(ladder())
    routes = walkers.sample_routes(
        graph, ["o"], {"d": "d"}, draws=30, noise=1.0, seed=1
    )
    assert {r.destination for r in routes} == {"d"}
    assert len(routes) == 2
    for route in routes:
        assert route.segments[-1] == "jd"
        assert route.offsets_m == sorted(route.offsets_m)
        assert route.length_m in (300.0, 360.0)


def test_incidence_marks_the_routes_that_pass_each_sensor():
    routes = [
        walkers.Route("d", ["oa", "aj", "jd"], [50.0, 150.0, 250.0], 300.0),
        walkers.Route("d", ["ob", "bj", "jd"], [50.0, 180.0, 310.0], 360.0),
    ]
    passes, offset = walkers.incidence(routes, {1: "aj", 2: "jd"})
    assert passes.tolist() == [[1.0, 0.0], [1.0, 1.0]]
    assert offset[1].tolist() == [250.0, 310.0]
    assert np.isnan(offset[0, 1])


def test_the_prior_shares_the_crowd_and_favours_shorter_routes():
    routes = [
        walkers.Route("near", ["x"], [1.0], 100.0),
        walkers.Route("near", ["y"], [1.0], 200.0),
        walkers.Route("far", ["z"], [1.0], 500.0),
    ]
    prior = walkers.route_prior(routes, {"near": 3, "far": 1}, crowd=400, beta=2.0)
    assert prior.sum() == pytest.approx(400)
    assert prior[0] + prior[1] == pytest.approx(300)
    assert prior[0] > prior[1]


def test_fitted_trips_reproduce_counts_that_routes_can_explain():
    passes = np.array([[1.0, 0.0], [1.0, 1.0]])
    targets = np.array([80.0, 200.0])
    trips = walkers.fit_trips(passes, targets, np.zeros(2), prior_weight=1e-6)
    assert (trips >= 0).all()
    assert passes @ trips == pytest.approx(targets, rel=1e-3)


def test_block_shares_sum_to_one_and_fall_back_to_even():
    profile = pd.DataFrame({"block_start": [0, 5, 10], "share": [1.0, 3.0, 0.0]})
    shares = walkers.block_shares(profile, 5)
    assert len(shares) == 12 and shares.sum() == pytest.approx(1.0)
    assert shares[1] == pytest.approx(0.75)
    empty = walkers.block_shares(profile.iloc[0:0], 5)
    assert empty == pytest.approx(np.full(12, 1 / 12))


def test_walkers_pass_later_sensors_after_earlier_ones():
    passes = np.array([[1.0], [1.0]])
    offset = np.array([[100.0], [490.0]])
    shares = np.zeros(12)
    shares[2] = 1.0
    start = pd.Timestamp("2026-10-27 23:00", tz=TZ)
    rng = np.random.default_rng(0)
    trips = np.array([10.0])
    out = walkers.crossings(trips, passes, offset, start, shares, 5, 1.3, rng)
    assert len(out) == 20
    first = out[out["sensor_index"] == 0]["time"]
    later = out[out["sensor_index"] == 1]["time"]
    assert first.min() >= start + pd.Timedelta(minutes=10)
    assert first.max() < start + pd.Timedelta(minutes=15)
    gap = later.reset_index(drop=True) - first.reset_index(drop=True)
    assert gap.dt.total_seconds().tolist() == pytest.approx([300.0] * 10)


def test_blocks_and_comparison_with_the_observed_series():
    start = pd.Timestamp("2026-10-27 23:00", tz=TZ)
    passed = pd.DataFrame(
        {
            "sensor_index": [0, 0, 0, 1],
            "time": [start, start + pd.Timedelta(minutes=6), start, start],
        }
    )
    simulated = walkers.to_blocks(passed, [161, 136], 5)
    assert simulated.set_index(["location_id", "block"])["total"].to_dict() == {
        (136, start): 1,
        (161, start): 2,
        (161, start + pd.Timedelta(minutes=5)): 1,
    }
    observed = pd.DataFrame(
        {
            "location_id": [161, 161, 136],
            "block": [start, start + pd.Timedelta(minutes=5), start],
            "total": [5, 1, 2],
        }
    )
    result = walkers.compare(simulated, observed, fitted=[161]).set_index("location_id")
    assert result.loc[161, "observed_total"] == 6
    assert result.loc[161, "simulated_total"] == 3
    assert result.loc[161, "used_in_fit"]
    assert not result.loc[136, "used_in_fit"]
    assert result.loc[161, "obs_peak_block"] == start


def test_the_route_table_keeps_walkers_and_segments_in_order():
    routes = [
        walkers.Route("d", ["oa", "aj", "jd"], [50.0, 150.0, 250.0], 300.0),
        walkers.Route("e", ["ob"], [50.0], 100.0),
    ]
    table = walkers.route_table(routes, np.array([12.5, 0.0]))
    assert list(table["destination"]) == ["d", "e"]
    assert list(table["walkers"]) == [12.5, 0.0]
    assert list(table["segments"][0]) == ["oa", "aj", "jd"]


def test_the_usual_count_is_the_median_of_earlier_weeks_without_event_days():
    rows = []
    for weeks_before, count in [(1, 30), (2, 50), (3, 40), (4, 999)]:
        day = pd.Timestamp("2026-10-27") - pd.Timedelta(weeks=weeks_before)
        start = (day + pd.Timedelta(hours=23)).tz_localize(TZ)
        rows.append({"location_id": 161, "ts_local": start, "pedestriancount": count})
    hourly = pd.DataFrame(rows)
    event_day = (pd.Timestamp("2026-10-27") - pd.Timedelta(weeks=4)).date()
    usual = walkers.background(hourly, "2026-10-27", [23], 4, {event_day})
    assert usual == {(161, 23): 40.0}


def test_the_usual_count_keeps_the_clock_hour_across_daylight_saving():
    before = (pd.Timestamp("2026-10-06") + pd.Timedelta(hours=22)).tz_localize(TZ)
    hourly = pd.DataFrame(
        {"location_id": [161], "ts_local": [before], "pedestriancount": [12]}
    )
    usual = walkers.background(hourly, "2026-10-06", [22], 1, set())
    assert usual == {}
    later = walkers.background(hourly, "2026-10-13", [22], 1, set())
    assert later == {(161, 22): 12.0}


def test_a_low_quantile_ignores_unlisted_event_weeks():
    rows = []
    for weeks_before, count in enumerate([700, 10, 1200, 15, 900, 12, 20, 1100], 1):
        day = pd.Timestamp("2026-10-27") - pd.Timedelta(weeks=weeks_before)
        start = (day + pd.Timedelta(hours=22)).tz_localize(TZ)
        rows.append({"location_id": 161, "ts_local": start, "pedestriancount": count})
    hourly = pd.DataFrame(rows)
    usual = walkers.background(hourly, "2026-10-27", [22], 8, set(), quantile=0.25)
    assert usual[(161, 22)] < 20


def local(text):
    return pd.Timestamp(text, tz=TZ)


def test_random_origins_give_routes_from_more_than_the_nearest_origin():
    # o2 is far from d, so nearest-origin routing never starts there.
    graph = walkers.build_graph(
        edges(
            [
                ("o1", "j", "o1j", 10.0),
                ("o2", "k", "o2k", 10.0),
                ("k", "j", "kj", 300.0),
                ("j", "d", "jd", 50.0),
            ]
        )
    )
    nearest = walkers.sample_routes(graph, ["o1", "o2"], {"d": "d"}, 20, 0.5, 3)
    spread = walkers.sample_routes(
        graph, ["o1", "o2"], {"d": "d"}, 20, 0.5, 3, origin_choice="random"
    )
    assert {r.segments[0] for r in nearest} == {"o1j"}
    assert {r.segments[0] for r in spread} == {"o1j", "o2k"}


def test_a_sensor_catchment_takes_parallel_ways_nearby_but_not_crossing_ones():
    from shapely.geometry import LineString

    ways = pd.DataFrame(
        {
            "segment_id": ["footpath", "roadway", "far", "crossing"],
            "bearing_deg": [90.0, 90.0, 90.0, 0.0],
            "geometry": [
                LineString([(0, 0), (40, 0)]),
                LineString([(0, 8), (40, 8)]),
                LineString([(0, 60), (40, 60)]),
                LineString([(20, -10), (20, 20)]),
            ],
        }
    )
    import geopandas as gpd

    ways = gpd.GeoDataFrame(ways, geometry="geometry")
    catch = walkers.catchments(ways, {1: "footpath"}, within_m=25, max_deg=30)
    assert catch == {1: {"footpath", "roadway"}}
    alone = walkers.catchments(ways, {1: "footpath"}, within_m=0, max_deg=30)
    assert alone == {1: {"footpath"}}


def test_a_route_on_any_way_of_the_catchment_passes_the_sensor_once():
    routes = [
        walkers.Route("d", ["a", "roadway", "b"], [5.0, 20.0, 40.0], 50.0),
        walkers.Route("d", ["a", "footpath", "roadway"], [5.0, 20.0, 40.0], 50.0),
        walkers.Route("d", ["a", "c"], [5.0, 20.0], 30.0),
    ]
    passes, offset = walkers.incidence(routes, {1: {"footpath", "roadway"}})
    assert passes.tolist() == [[1.0, 1.0, 0.0]]
    assert offset[0, :2].tolist() == [20.0, 20.0]


def test_hourly_counts_from_minutes_fill_only_the_hours_the_table_lacks():
    minutes = pd.DataFrame(
        {
            "location_id": [1, 1, 1, 2],
            "ts_local": [
                local("2026-11-27 22:00"),
                local("2026-11-27 22:35"),
                local("2026-11-27 23:05"),
                local("2026-11-27 22:10"),
            ],
            "direction_1": [3, 4, 5, 1],
            "direction_2": [1, 1, 1, 1],
            "total": [4, 5, 6, 2],
        }
    )
    extra = walkers.hourly_from_minutes(minutes)
    got = extra.set_index(["location_id", "ts_local"])
    assert got.loc[(1, local("2026-11-27 22:00")), "pedestriancount"] == 9
    assert got.loc[(1, local("2026-11-27 22:00")), "direction_1"] == 7
    hourly = pd.DataFrame(
        {
            "location_id": [1],
            "ts_local": [local("2026-11-27 22:00")],
            "pedestriancount": [100],
            "direction_1": [60],
        }
    )
    filled = walkers.fill_hourly(hourly, extra).set_index(["location_id", "ts_local"])
    assert len(filled) == 3
    assert filled.loc[(1, local("2026-11-27 22:00")), "pedestriancount"] == 100
    assert filled.loc[(1, local("2026-11-27 23:00")), "pedestriancount"] == 6


def test_a_missing_hour_is_a_zero_unless_the_sensor_was_down():
    hourly = pd.DataFrame(
        {
            "location_id": [1, 2],
            "ts_local": [local("2026-11-14 22:00"), local("2026-11-10 22:00")],
            "pedestriancount": [500, 80],
        }
    )
    up = walkers.reporting(hourly, local("2026-11-14 00:00"), [22, 23])
    assert up == {1}
    # No row for either sensor at 23:00: 1 counted no one, 2 was down.
    counts = pd.Series(dtype=float)
    present, observed_now, targets = walkers.fit_targets(
        counts, {(1, 23): 50.0}, [1, 2], 23, up
    )
    assert present == [1]
    assert observed_now.tolist() == [0.0]
    assert targets.tolist() == [0.0]


def test_departure_shares_come_from_the_other_nights_only():
    blocks = [local("2026-11-14 23:00"), local("2026-11-14 23:05")]
    series = pd.DataFrame(
        {
            "night": ["2026-11-14", "2026-11-14", "2026-11-27", "2026-11-28"],
            "location_id": [135, 135, 135, 135],
            "block": blocks + [local("2026-11-27 23:10"), local("2026-11-28 23:10")],
            "total": [1000, 1000, 30, 10],
        }
    )
    shares = walkers.other_night_shares(
        series, 135, "2026-11-14", local("2026-11-14 23:00"), 5
    )
    assert shares.sum() == pytest.approx(1.0)
    assert shares[2] == pytest.approx(1.0)
    alone = series[series["night"] == "2026-11-14"]
    assert (
        walkers.other_night_shares(
            alone, 135, "2026-11-14", local("2026-11-14 23:00"), 5
        )
        is None
    )


def test_the_pinned_share_counts_walkers_on_routes_past_another_fitted_sensor():
    # Rows: fitted sensor, held-out sensor. Route 0 passes both, route 1 only the
    # held-out one.
    passes = np.array([[1.0, 0.0], [1.0, 1.0]])
    share = walkers.fitted_share(np.array([30.0, 70.0]), passes, fit_rows=[0])
    assert share[1] == pytest.approx(0.3)
    assert share[0] == pytest.approx(0.0)


def test_the_comparison_reports_the_usual_count_and_a_sensor_without_counts():
    start = local("2026-11-28 23:00")
    simulated = pd.DataFrame(
        {"location_id": [135, 133], "block": [start, start], "total": [40, 7]}
    )
    observed = pd.DataFrame({"location_id": [135], "block": [start], "total": [50]})
    result = walkers.compare(
        simulated, observed, [135, 133], {135: 10.0, 133: 4.0}, {135: 0.5, 133: 0.0}
    ).set_index("location_id")
    assert result.loc[135, "usual_total"] == 10
    assert result.loc[135, "pinned_share"] == 0.5
    assert pd.isna(result.loc[133, "observed_total"])
    assert result.loc[133, "simulated_total"] == 7


def two_destinations():
    """Two routes to "a" (one of them past the sensor) and one to "b" (past it too)."""
    routes = [
        walkers.Route("a", ["x"], [1.0], 100.0),
        walkers.Route("a", ["y"], [1.0], 100.0),
        walkers.Route("b", ["z"], [1.0], 100.0),
    ]
    passes = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return routes, passes


def test_route_shape_splits_each_destination_and_the_prior_still_sums_to_the_crowd():
    routes, _ = two_destinations()
    shape = walkers.route_shape(routes, beta=3.0)
    assert shape.tolist() == pytest.approx([0.5, 0.5, 1.0])
    prior = walkers.route_prior(routes, {"a": 3, "b": 1}, crowd=400, beta=3.0)
    assert prior.tolist() == pytest.approx([150.0, 150.0, 100.0])


def test_destination_walkers_are_fitted_with_no_total_imposed():
    routes, passes = two_destinations()
    shape = walkers.route_shape(routes, beta=3.0)
    fit = walkers.fit_destinations(passes, np.array([60.0, 40.0]), routes, shape)
    # Half of a's walkers pass the first sensor, so 60 there means 120 to a.
    assert fit == pytest.approx({"a": 120.0, "b": 40.0})


def test_a_destination_the_sensors_cannot_see_gets_no_walkers():
    routes, passes = two_destinations()
    shape = walkers.route_shape(routes, beta=3.0)
    fit = walkers.fit_destinations(passes[1:], np.array([40.0]), routes, shape)
    assert fit["a"] == 0.0


def test_pooled_shares_weight_each_night_by_its_crowd():
    shares = walkers.pooled_shares([{"a": 300.0, "b": 100.0}, {"a": 0.0, "b": 100.0}])
    assert shares == pytest.approx({"a": 0.6, "b": 0.4})
    assert walkers.pooled_shares([{"a": 0.0}]) == {}


def test_the_fitted_scale_matches_the_targets_and_is_never_negative():
    _, passes = two_destinations()
    unit = np.array([0.25, 0.25, 0.5])
    assert walkers.fitted_scale(passes, np.array([50.0, 100.0]), unit) == pytest.approx(
        200.0
    )
    assert walkers.fitted_scale(passes, np.array([-5.0, -5.0]), unit) == 0.0
    assert walkers.fitted_scale(passes, np.array([1.0, 1.0]), np.zeros(3)) == 0.0


def test_summed_targets_add_the_hours_less_the_usual_count():
    rows = []
    night = pd.Timestamp("2026-11-28")
    for weeks in range(1, 3):
        day = night - pd.Timedelta(weeks=weeks)
        for hour in (22, 23):
            ts = (day + pd.Timedelta(hours=hour)).tz_localize(TZ)
            rows.append({"location_id": 1, "ts_local": ts, "pedestriancount": 10})
    for hour, count in ((22, 110), (23, 60)):
        ts = (night + pd.Timedelta(hours=hour)).tz_localize(TZ)
        rows.append({"location_id": 1, "ts_local": ts, "pedestriancount": count})
    cfg = {"hours": [22, 23], "baseline_weeks": 2, "baseline_quantile": 0.5}
    present, total = walkers.summed_targets(
        pd.DataFrame(rows), "2026-11-28", cfg, [1, 2], set()
    )
    assert present == [1]
    assert total.tolist() == [150.0]


def test_the_destination_table_reports_shares_and_kinds():
    routes, _ = two_destinations()
    table = walkers.destination_table(
        routes, np.array([30.0, 10.0, 60.0]), {"a": 1.0, "b": 3.0}, {"b": "other"}
    ).set_index("destination")
    assert table.loc["a", "walkers"] == 40.0
    assert table.loc["b", "share_of_walkers"] == pytest.approx(0.6)
    assert table.loc["b", "prior_share"] == pytest.approx(0.75)
    assert table.loc["a", "kind"] == "station"
    assert table.loc["b", "kind"] == "other"


def test_group_weights_split_each_group_share_by_the_weights_within_it():
    weights = {"s1": 3.0, "s2": 1.0, "car_park": 1.0, "taxi": 1.0}
    kinds = {"s1": "station", "s2": "station", "car_park": "other", "taxi": "other"}
    got = walkers.group_weights(weights, kinds, {"station": 0.8, "other": 0.2})
    assert got == pytest.approx({"s1": 0.6, "s2": 0.2, "car_park": 0.1, "taxi": 0.1})


def test_only_the_split_between_groups_is_fitted():
    routes = [
        walkers.Route("s1", ["x"], [1.0], 100.0),
        walkers.Route("s2", ["y"], [1.0], 100.0),
        walkers.Route("car_park", ["z"], [1.0], 100.0),
    ]
    # One sensor on s1's route, one on the car park's.
    passes = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shape = walkers.route_shape(routes, beta=3.0)
    weights = {"s1": 1.0, "s2": 1.0, "car_park": 1.0}
    kinds = {"s1": "station", "s2": "station", "car_park": "other"}
    fit = walkers.fit_groups(
        passes, np.array([50.0, 30.0]), routes, shape, weights, kinds
    )
    # Half the station walkers go to s1, so 50 at its sensor means 100 to stations.
    assert fit == pytest.approx({"station": 100.0, "other": 30.0})


def test_other_destinations_are_added_only_when_switched_on():
    cfg = {
        "destinations": {"station": {"lat": -37.8, "lon": 144.9, "weight": 2}},
        "other_destinations": {"car_park": {"osm": "way/1", "weight": 1}},
    }
    assert list(walkers.area_destinations(cfg)) == ["station"]
    both = walkers.area_destinations({**cfg, "use_other_destinations": True})
    assert both["car_park"]["kind"] == "other"
    assert "kind" not in both["station"]


def test_osm_destinations_are_found_in_the_pinned_extract():
    pbf = walkers.REPO_ROOT / "data" / "raw" / "osm" / "melbourne.osm.pbf"
    if not pbf.exists():
        pytest.skip("run python -m src.ingest.osm (or dvc pull) first")
    refs = ("node/60096664", "relation/18687788", "way/7242009", "way/999999999999")
    found = walkers.osm_points(str(pbf), refs)
    assert set(found) == set(refs[:3])
    for lon, lat in found.values():
        assert 144.9 < lon < 145.0 and -37.9 < lat < -37.8

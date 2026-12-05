import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString

from src.analysis import site_day as sd


def edges():
    return gpd.GeoDataFrame(
        {
            "segment_id": ["a", "b", "c", "d"],
            "name": ["Main Street", None, None, "Main Street"],
            "highway": ["residential", "footway", "corridor", "residential"],
            "footway": [None, "sidewalk", None, None],
            "is_indoor": [False, False, True, False],
            "length_m": [50.0, 50.0, 50.0, 4.0],
        },
        geometry=[
            LineString([(0, 0), (50, 0)]),
            LineString([(0, 5), (50, 5)]),
            LineString([(0, 500), (50, 500)]),
            LineString([(50, 0), (54, 0)]),
        ],
        crs=26919,
    )


def test_unnamed_sidewalk_takes_the_nearest_road_name():
    names = sd.street_names(edges())
    assert names["b"] == "by Main Street" and pd.isna(names["c"])


def test_top_lists_leave_out_indoor_and_short_segments():
    assert list(sd.rankable(edges(), 10)) == ["a", "b"]


def test_hourly_totals_mark_night_hours_against_the_peak():
    hourly = pd.DataFrame(
        {
            "day": "2026-09-15",
            "segment_id": ["a", "b", "a", "b"],
            "hour": [3, 3, 17, 17],
            "predicted": [1.0, 1.0, 50.0, 50.0],
            "lower": 0.0,
            "upper": 100.0,
        }
    )
    tot = sd.hourly_totals(hourly, [3])
    assert list(tot["share_of_peak"]) == [0.02, 1.0]
    assert list(tot["is_night"]) == [True, False]
    # Summed hourly bounds aren't an 80% interval for the total, so none are reported.
    assert not {"lower", "upper"} & set(tot.columns)


def test_top_segments_give_the_daily_total_and_the_peak_hours_bounds():
    hourly = pd.DataFrame(
        {
            "day": "2026-09-15",
            "segment_id": ["a", "a", "a", "b", "b", "b"],
            "hour": [3, 8, 17, 3, 8, 17],
            "predicted": [2.0, 40.0, 60.0, 1.0, 10.0, 20.0],
            "lower": [0.0, 20.0, 30.0, 0.0, 5.0, 8.0],
            "upper": [30.0, 90.0, 150.0, 20.0, 25.0, 45.0],
        }
    )
    top = sd.top_segments(hourly, edges(), 2)
    a = top.set_index("segment_id").loc["a"]
    assert list(top["segment_id"]) == ["a", "b"]
    assert a["daily_predicted"] == 102 and a["peak_hour"] == 17
    assert (a["peak_predicted"], a["peak_lower"], a["peak_upper"]) == (60, 30, 150)
    assert not {"daily_lower", "daily_upper"} & set(top.columns)


def test_gated_profile_is_the_median_per_hour_and_day_type():
    t = pd.to_datetime(
        [
            "2026-09-15 16:00",
            "2026-09-15 16:30",
            "2026-09-22 16:00",
            "2026-09-19 16:00",
        ]
    )
    entries = pd.DataFrame(
        {
            "station_name": "Ruggles",
            "period_start_local": t,
            "gated_entries": [10, 20, 50, 7],
        }
    )
    prof = sd.gated_profile(entries, "Ruggles", ["2026-09-01", "2026-10-31"])
    got = {(r.day_type, r.hour): r.gated_entries for r in prof.itertuples()}
    assert got == {("weekday", 16): 40.0, ("saturday", 16): 7.0}

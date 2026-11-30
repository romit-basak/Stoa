import numpy as np
import pandas as pd

from src.models.flow.monitor import (
    Check,
    coverage,
    in_a_row,
    in_period,
    judge,
    summer_alert,
    window_rows,
)

CFG = {
    "window_days": 28,
    "min_days": 21,
    "min_sensors": 2,
    "min_sensor_share": 0.5,
    "max_increase": 0.20,
    "report_only": ["12-15", "01-31"],
    "summer_alert_ratio": 1.45,
}


def hourly(sensor_holdout: dict[int, str], start: str, days: int):
    """Every hour from `start` for each sensor: (holdout, sensors, ts)."""
    hours = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    sensors = np.repeat(list(sensor_holdout), len(hours))
    holdout = np.array([sensor_holdout[s] for s in sensors])
    return holdout, sensors, pd.Series(np.tile(hours, len(sensor_holdout)))


def rows(holdout, sensors, ts, after, days=28, weather=None):
    weather = np.ones(len(ts), bool) if weather is None else weather
    return window_rows(holdout, sensors, ts, after, days, 28, weather)


def test_window_is_the_newest_holdout_hours_after_training():
    holdout, sensors, ts = hourly(
        {1: "", 2: "carlton", 3: "neighbour", 4: "carlton"}, "2026-01-01", 200
    )
    trained = pd.Timestamp("2026-07-01", tz="UTC")
    idx = rows(holdout, sensors, ts, trained)
    # Only the named precinct's sensors: fold sensors and buffer neighbours never count.
    assert set(sensors[idx]) == {2, 4}
    assert (ts.iloc[idx] > trained).all()
    assert ts.iloc[idx].min() > ts.max() - pd.Timedelta(days=28)


def test_the_window_ends_at_the_last_hour_with_weather():
    holdout, sensors, ts = hourly({1: "carlton"}, "2026-01-01", 100)
    weather = (ts < pd.Timestamp("2026-04-01", tz="UTC")).to_numpy()
    idx = rows(holdout, sensors, ts, pd.Timestamp("2025-01-01", tz="UTC"), 28, weather)
    assert ts.iloc[idx].max() < pd.Timestamp("2026-04-01", tz="UTC")
    assert len(idx) == 28 * 24


def test_no_hours_after_training_means_an_empty_window():
    holdout, sensors, ts = hourly({1: "carlton"}, "2026-01-01", 30)
    assert len(rows(holdout, sensors, ts, pd.Timestamp("2026-06-01", tz="UTC"))) == 0


def test_each_sensors_calibration_days_are_left_out_as_in_training():
    holdout, sensors, ts = hourly({1: "carlton"}, "2026-01-01", 40)
    idx = rows(holdout, sensors, ts, pd.Timestamp("2025-01-01", tz="UTC"), 365)
    assert ts.iloc[idx].min() >= pd.Timestamp("2026-01-29", tz="UTC")


def test_coverage_counts_sensors_with_half_the_hours_and_their_precincts():
    holdout, sensors, ts = hourly(
        {1: "carlton", 2: "north_melbourne"}, "2026-03-01", 28
    )
    sparse = (sensors == 1) | (ts.dt.day <= 10).to_numpy()  # sensor 2: 10 of 28 days
    n, precincts = coverage(sensors[sparse], holdout[sparse], ts[sparse], 0.5)
    assert (n, precincts) == (1, {"carlton"})


def test_the_summer_break_spans_the_new_year():
    def ts(s):
        return pd.Timestamp(s, tz="UTC")

    assert in_period(ts("2026-11-20"), ts("2026-12-18"), ["12-15", "01-31"])
    assert in_period(ts("2027-01-20"), ts("2027-02-10"), ["12-15", "01-31"])
    assert not in_period(ts("2027-02-01"), ts("2027-02-28"), ["12-15", "01-31"])


def test_judge():
    ok = {"days": 25, "sensors": 5, "missing": [], "report_only": False, "cfg": CFG}
    assert judge("rich", 1.0, 0.9, **ok)[0] == "ok"  # +11%
    status, why = judge("rich", 1.1, 0.9, **ok)  # +22%
    assert status == "decayed" and "+22.2%" in why
    assert judge("rich", 1.1, 0.9, **ok | {"report_only": True})[0] == "report_only"
    for gap in ({"days": 14}, {"sensors": 1}, {"missing": ["carlton"]}):
        assert judge("rich", 2.0, 0.9, **ok | gap)[0] == "skipped"
    assert judge("rich", 2.0, None, **ok)[0] == "skipped"


def test_summer_windows_are_emailed_only_above_the_worst_summer():
    assert not summer_alert("report_only", 1.30, 1.0, CFG)  # a usual summer
    assert summer_alert("report_only", 1.50, 1.0, CFG)
    assert not summer_alert("ok", 1.50, 1.0, CFG)
    assert not summer_alert("report_only", None, 1.0, CFG)


def test_a_retrain_is_asked_for_only_after_two_weeks_of_decay():
    def checks(rich, portable):
        return [Check("rich", rich, ""), Check("portable", portable, "")]

    # One bad week (a broken sensor, say) asks for nothing.
    assert in_a_row(checks("decayed", "ok"), {"rich": "ok", "portable": "ok"}) == []
    assert in_a_row(checks("decayed", "ok"), {"rich": None}) == []
    asked = in_a_row(
        checks("decayed", "decayed"), {"rich": "decayed", "portable": "report_only"}
    )
    assert [c.variant for c in asked] == ["rich"]

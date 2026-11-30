import numpy as np
import pandas as pd

from src.models.flow.monitor import Check, judge, retrain_due, window_rows

CFG = {
    "window_days": 28,
    "min_days": 14,
    "min_sensors": 2,
    "max_increase": 0.15,
    "cooldown_days": 14,
}
NOW = pd.Timestamp("2026-11-30", tz="UTC")


def hourly(sensor_holdout: dict[int, str], start: str, days: int):
    """Every hour from `start` for each sensor: (holdout, sensors, ts)."""
    hours = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    sensors = np.repeat(list(sensor_holdout), len(hours))
    holdout = np.array([sensor_holdout[s] for s in sensors])
    return holdout, sensors, pd.Series(np.tile(hours, len(sensor_holdout)))


def test_window_is_the_newest_holdout_hours_after_training():
    holdout, sensors, ts = hourly(
        {1: "", 2: "carlton", 3: "neighbour", 4: "carlton"}, "2026-01-01", 200
    )
    trained = pd.Timestamp("2026-07-01", tz="UTC")
    idx = window_rows(holdout, sensors, ts, trained, 28, 28)
    # Only the named precinct's sensors: fold sensors and buffer neighbours never count.
    assert set(sensors[idx]) == {2, 4}
    assert (ts.iloc[idx] > trained).all()
    newest = ts.max()
    assert ts.iloc[idx].min() > newest - pd.Timedelta(days=28)


def test_no_hours_after_training_means_an_empty_window():
    holdout, sensors, ts = hourly({1: "carlton"}, "2026-01-01", 30)
    after = pd.Timestamp("2026-06-01", tz="UTC")
    assert len(window_rows(holdout, sensors, ts, after, 28, 28)) == 0


def test_each_sensors_calibration_days_are_left_out_as_in_training():
    holdout, sensors, ts = hourly({1: "carlton"}, "2026-01-01", 40)
    after = pd.Timestamp("2025-01-01", tz="UTC")
    idx = window_rows(holdout, sensors, ts, after, 365, 28)
    assert ts.iloc[idx].min() >= pd.Timestamp("2026-01-29", tz="UTC")


def test_judge():
    assert judge("rich", 1.0, 0.9, 20, 5, CFG)[0] == "ok"  # +11%
    status, why = judge("rich", 1.1, 0.9, 20, 5, CFG)  # +22%
    assert status == "decayed" and "+22.2%" in why
    assert judge("rich", 2.0, 0.9, 10, 5, CFG)[0] == "skipped"  # too few days
    assert judge("rich", 2.0, 0.9, 20, 1, CFG)[0] == "skipped"  # too few sensors
    assert judge("rich", 2.0, None, 20, 5, CFG)[0] == "skipped"


def check(status: str) -> Check:
    return Check("rich", status, "")


def test_retrain_only_when_decayed_and_not_trained_recently():
    assert not retrain_due([check("ok"), check("skipped")], None, NOW, CFG)[0]
    assert retrain_due([check("ok"), check("decayed")], None, NOW, CFG)[0]
    long_ago = NOW - pd.Timedelta(days=30)
    assert retrain_due([check("decayed")], long_ago, NOW, CFG)[0]
    due, why = retrain_due([check("decayed")], NOW - pd.Timedelta(days=3), NOW, CFG)
    assert not due and "cooldown" in why

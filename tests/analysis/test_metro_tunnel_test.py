import numpy as np
import pandas as pd
import pytest

from src.analysis import metro_tunnel_test as mt
from src.analysis.adjustment_effects import load_analysis_config

TABLE = {
    "more": {"slight": 1.5, "moderate": 2.0, "strong": 4.0},
    "fewer": {"slight": 0.8, "moderate": 0.5, "strong": 0.25},
}


def test_the_statement_goes_through_the_real_objects():
    tcfg = load_analysis_config()["metro_tunnel_test"]
    ex, spec = mt.statement_spec(tcfg, [["s1", "s2"], ["u1"]])
    assert ex.direction.value == "more"
    assert spec.statement == tcfg["statement"]
    assert spec.segment_ids() == ["s1", "s2", "u1"]
    assert spec.strength is None
    assert spec.with_strength("moderate").effect(TABLE) == 2.0


def test_scores():
    s = mt.scores(np.array([100.0, 100.0]), np.array([50.0, 150.0]))
    assert s["wape"] == pytest.approx(0.5)
    assert s["bias"] == pytest.approx(0.0)
    assert s["hours"] == 2


def test_calibration_scales_use_only_the_window():
    ts = pd.date_range("2025-01-01", periods=10, freq="h", tz="UTC")
    rows = pd.DataFrame(
        {"location_id": 1, "ts_utc": ts, "y": [20.0] * 5 + [99.0] * 5, "pred": 10.0}
    )
    scale = mt.calibration_scales(rows, ts[0], ts[5], min_hours=5)
    assert scale.loc[1] == pytest.approx(2.0)
    assert mt.calibration_scales(rows, ts[0], ts[5], min_hours=6).empty


def test_score_window_adjusts_the_named_segments_only():
    tcfg = load_analysis_config()["metro_tunnel_test"]
    tcfg |= {"calibration_days": 1, "test_days": 1, "min_cal_hours": 10}
    _, spec = mt.statement_spec(tcfg, [["s1"], ["u1"]])
    anchor = pd.Timestamp("2025-11-29 13:00", tz="UTC")
    ts = pd.date_range(anchor - pd.Timedelta(days=1), periods=48, freq="h")
    parts = []
    for lid, seg, group in [(1, "s1", "stations"), (2, "c1", "control")]:
        after = ts >= anchor
        parts.append(
            pd.DataFrame(
                {
                    "location_id": lid,
                    "ts_utc": ts,
                    "y": np.where(after, 150.0, 100.0),  # up by half at the opening
                    "pred": 50.0,
                    "segment_id": seg,
                    "group": group,
                    "hour": ts.tz_convert("Australia/Melbourne").tz_localize(None),
                }
            )
        )
    rows = pd.concat(parts, ignore_index=True)
    ctx = pd.DataFrame(
        {"sun_elevation_deg": 10.0, "precipitation_mm": 0.0, "temperature_c": 20.0},
        index=pd.DatetimeIndex(rows["hour"].unique()),
    )
    res, per_sensor = mt.score_window(rows, ctx, spec, TABLE, anchor, tcfg, True)
    r = pd.DataFrame(res).set_index(["group", "strength"])
    # Calibrated to 100 before the opening; the statement's slight level (x1.5) fits exactly.
    assert r.loc[("stations", "none"), "bias"] == pytest.approx(-1 / 3)
    assert r.loc[("stations", "slight"), "bias"] == pytest.approx(0.0)
    assert (
        r.loc[("stations", "slight"), "log_mae"]
        < r.loc[("stations", "none"), "log_mae"]
    )
    assert r.loc[("stations", "moderate"), "bias"] > 0  # overshoots
    # The control sensor is never touched.
    assert (r.loc["control", "max_change"] == 0).all()
    assert set(per_sensor["location_id"]) == {1, 2}

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.pipeline import drift_trigger as dt

CFG = {
    "psi_threshold": 0.25,
    "target": "pedestriancount",
    "min_features": 2,
    "cooldown_days": 14,
}


def test_psi_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 5000))
    same = pd.Series(rng.normal(0, 1, 5000))
    shifted = pd.Series(rng.normal(1.5, 1, 5000))
    assert dt.psi(ref, same, bins=10, min_rows=100) < 0.05
    assert dt.psi(ref, shifted, bins=10, min_rows=100) > 0.25


def test_psi_needs_enough_rows_on_both_sides():
    ref = pd.Series(np.arange(50.0))
    assert dt.psi(ref, pd.Series(np.arange(500.0)), bins=10, min_rows=100) is None


def test_the_windows_are_the_latest_days_and_the_same_days_a_year_earlier():
    days = pd.date_range("2025-10-01", "2026-11-30", freq="D")
    df = pd.DataFrame({"date_local": days.date, "x": range(len(days))})
    recent, earlier, window, reference = dt.windows(df, window_days=28, lag_weeks=52)
    assert window == [date(2026, 11, 3), date(2026, 11, 30)]
    assert reference == [date(2025, 11, 4), date(2025, 12, 1)]
    assert len(recent) == 28 and len(earlier) == 28
    assert pd.Timestamp(reference[0]).day_name() == pd.Timestamp(window[0]).day_name()


def test_scores_cover_the_target_on_a_log_scale_and_skip_missing_columns():
    rng = np.random.default_rng(1)
    earlier = pd.DataFrame(
        {"pedestriancount": rng.poisson(200, 3000), "wx_rain": rng.random(3000)}
    )
    recent = pd.DataFrame(
        {"pedestriancount": rng.poisson(600, 3000), "wx_rain": rng.random(3000)}
    )
    out = dt.scores(recent, earlier, ["wx_rain", "absent"], "pedestriancount", 10, 100)
    assert set(out) == {"pedestriancount", "wx_rain"}
    assert out["pedestriancount"] > 0.25
    assert out["wx_rain"] < 0.05


def test_no_retraining_without_significant_drift():
    scores = {"pedestriancount": 0.02, "a": 0.3}
    retrain, why, drifted = dt.decide(scores, CFG, date(2026, 11, 30), None)
    assert not retrain
    assert drifted == {"a": 0.3}
    assert "no significant drift" in why


def test_retraining_when_the_count_drifts_or_enough_inputs_drift():
    today = date(2026, 11, 30)
    by_count = dt.decide({"pedestriancount": 0.4}, CFG, today, None)
    inputs = {"pedestriancount": 0.1, "a": 0.3, "b": 0.5}
    by_inputs = dt.decide(inputs, CFG, today, None)
    assert by_count[0] and "hourly count" in by_count[1]
    assert by_inputs[0] and "2 inputs drifted" in by_inputs[1]


def test_no_retraining_within_the_cooldown():
    scores = {"pedestriancount": 0.4}
    soon = dt.decide(scores, CFG, date(2026, 11, 30), date(2026, 11, 20))
    later = dt.decide(scores, CFG, date(2026, 11, 30), date(2026, 11, 10))
    assert not soon[0] and "2026-11-20" in soon[1]
    assert later[0]


def test_no_decision_without_scores():
    retrain, why, _ = dt.decide({}, CFG, date(2026, 11, 30), None)
    assert not retrain and "not enough rows" in why


def test_the_last_trigger_is_read_from_the_history(tmp_path):
    history = tmp_path / "retrain_triggers.jsonl"
    assert dt.last_trigger(history) is None
    lines = [
        {"decided_on": "2026-11-01", "retrain": True},
        {"decided_on": "2026-11-05", "retrain": False},
        {"decided_on": "2026-11-09", "retrain": True},
        {"decided_on": "2026-11-12", "retrain": False},
    ]
    history.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert dt.last_trigger(history) == date(2026, 11, 9)


def test_the_email_names_the_drifted_features_and_the_windows():
    decision = dt.Decision(
        True,
        "the hourly count drifted (PSI 0.40)",
        ["2026-11-03", "2026-11-30"],
        ["2025-11-04", "2025-12-01"],
        {"pedestriancount": 0.4},
        {"pedestriancount": 0.4},
    )
    html = dt.email_html(decision, 0.25)
    assert "pedestriancount" in html and "0.40" in html
    assert "2025-11-04" in html and "keeps the current champion" in html


@pytest.mark.parametrize("threshold", [0.1, 0.25])
def test_drifted_features_are_those_above_the_threshold(threshold):
    cfg = {**CFG, "psi_threshold": threshold}
    _, _, drifted = dt.decide({"a": 0.2, "b": 0.3}, cfg, date(2026, 11, 30), None)
    assert set(drifted) == ({"a", "b"} if threshold == 0.1 else {"b"})


def test_a_flag_that_switches_from_0_to_1_scores_as_drift():
    before = pd.Series(np.zeros(1000))
    after = pd.Series(np.ones(1000))
    mixed = pd.Series(np.r_[np.zeros(500), np.ones(500)])
    assert dt.psi(before, after, bins=10, min_rows=100) > 5
    assert dt.psi(before, before.copy(), bins=10, min_rows=100) == pytest.approx(0)
    assert dt.psi(before, mixed, bins=10, min_rows=100) > 0.25

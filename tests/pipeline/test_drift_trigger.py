import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.pipeline import drift_trigger as dt

CFG = {
    "psi_threshold": 0.25,
    "target": "pedestriancount",
    "alert_min_inputs": 2,
    "alert_every_days": 7,
}
TODAY = date(2026, 11, 30)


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


def test_a_flag_that_switches_from_0_to_1_scores_as_drift():
    before = pd.Series(np.zeros(1000))
    after = pd.Series(np.ones(1000))
    assert dt.psi(before, after, bins=10, min_rows=100) > 5
    assert dt.psi(before, before.copy(), bins=10, min_rows=100) == pytest.approx(0)


def test_the_earlier_windows_are_the_same_weeks_in_each_year_back_pooled():
    days = pd.date_range("2023-06-01", "2026-11-30", freq="D")
    df = pd.DataFrame({"date_local": days.date, "x": range(len(days))})
    recent, earlier, window, reference = dt.windows(df, 28, [1, 2, 3])
    assert window == [date(2026, 11, 3), date(2026, 11, 30)]
    assert reference[0] == [date(2025, 11, 4), date(2025, 12, 1)]
    assert len(reference) == 3
    assert len(recent) == 28 and len(earlier) == 3 * 28
    for first, _ in reference:
        assert first.weekday() == window[0].weekday()


def test_scores_cover_the_counts_on_a_log_scale_and_skip_missing_columns():
    rng = np.random.default_rng(1)
    earlier = pd.DataFrame(
        {"pedestriancount": rng.poisson(200, 3000), "wx_cloud_cover": rng.random(3000)}
    )
    recent = pd.DataFrame(
        {"pedestriancount": rng.poisson(600, 3000), "wx_cloud_cover": rng.random(3000)}
    )
    out = dt.scores(
        recent, earlier, ["wx_cloud_cover", "absent"], "pedestriancount", 10, 100
    )
    assert set(out) == {"pedestriancount", "wx_cloud_cover"}
    assert out["pedestriancount"] > 0.25
    assert out["wx_cloud_cover"] < 0.05


def test_drifted_counts_ask_for_a_retrain_without_an_alert():
    retrain, alert, why, _ = dt.decide({"pedestriancount": 0.4}, CFG, TODAY, None)
    assert retrain and not alert
    assert "hourly counts drifted" in why


def test_drifted_inputs_alone_alert_but_never_retrain():
    scores = {"pedestriancount": 0.01, "a": 0.3, "b": 0.5}
    retrain, alert, why, drifted = dt.decide(scores, CFG, TODAY, None)
    assert not retrain and alert
    assert set(drifted) == {"a", "b"}
    assert "no retrain" in why


def test_too_few_drifted_inputs_do_nothing():
    retrain, alert, why, _ = dt.decide(
        {"pedestriancount": 0.01, "a": 0.3}, CFG, TODAY, None
    )
    assert not retrain and not alert
    assert "no significant drift" in why


def test_the_input_alert_waits_between_emails():
    scores = {"pedestriancount": 0.01, "a": 0.3, "b": 0.5}
    soon = dt.decide(scores, CFG, TODAY, date(2026, 11, 27))
    later = dt.decide(scores, CFG, TODAY, date(2026, 11, 20))
    assert not soon[1] and "alerted on 2026-11-27" in soon[2]
    assert later[1]


def test_no_decision_without_a_score_for_the_counts():
    retrain, alert, why, _ = dt.decide({"a": 0.9, "b": 0.9}, CFG, TODAY, None)
    assert not retrain and not alert and "not enough rows" in why


def test_the_last_alert_is_read_from_the_previous_report(tmp_path):
    report = tmp_path / "drift_report.json"
    assert dt.last_alert(report) is None
    report.write_text(json.dumps({"alerted_on": "2026-11-25"}))
    assert dt.last_alert(report) == date(2026, 11, 25)
    report.write_text(json.dumps({"alerted_on": None}))
    assert dt.last_alert(report) is None


def test_the_alert_names_the_drifted_inputs_and_every_earlier_window():
    decision = dt.Decision(
        False,
        True,
        "2 inputs drifted but the counts didn't, so no retrain",
        ["2026-11-03", "2026-11-30"],
        [["2025-11-04", "2025-12-01"], ["2024-11-05", "2024-12-02"]],
        {"wx_cloud_cover": 0.4},
        {"wx_cloud_cover": 0.4},
    )
    page = dt.alert_html(decision, 0.25)
    assert "wx_cloud_cover" in page and "0.40" in page
    assert "2024-11-05" in page and "no retrain was requested" in page

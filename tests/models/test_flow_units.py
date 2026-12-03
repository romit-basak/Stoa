"""Unit tests for the flow model's folds, fold scores, baselines, candidates and selection.

The scoring functions themselves are tested in tests/models/flow/test_evaluate.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from src.models.flow import baselines, candidates, notify, registry, select
from src.models.flow import train as flow_train
from src.models.flow.data import (
    close_sensors,
    final_rows,
    fold_plan,
    neighbours_of_folds,
    summary_plan,
    trainable,
)
from src.models.flow.evaluate import log_mae
from src.models.flow.registry import evaluate_gate

# --- folds ----------------------------------------------------------------------------------


def test_close_sensors_in_other_folds_are_found():
    xy = pd.DataFrame({"x": [0.0, 150, 1000, 1100], "y": 0.0}, index=[1, 2, 3, 4])
    fold = pd.Series([0, 1, 1, 0], index=xy.index)
    near = neighbours_of_folds(xy, fold, 200)
    assert list(near[0]) == [2, 3]  # 2 is 150 m from sensor 1, 3 is 100 m from sensor 4
    assert list(near[1]) == [1, 4]


def test_fold_plan_leaves_test_sensors_neighbours_out_of_training():
    sensors = np.repeat([1, 2, 3, 4, 5, 6], 10)
    fold = np.repeat([0, 0, 1, 1, 2, 2], 10)
    near = {0: np.array([3]), 1: np.array([], dtype=int), 2: np.array([1, 4])}
    plan = fold_plan(fold, 10_000, 7, sensors=sensors, near=near)
    trained = [set(sensors[train].tolist()) for train, _ in plan]
    assert trained == [{4, 5, 6}, {1, 2, 5, 6}, {2, 3}]


def test_close_sensors_lists_each_sensors_neighbours():
    xy = pd.DataFrame({"x": [0.0, 150, 1000, 1100], "y": 0.0}, index=[1, 2, 3, 4])
    close = close_sensors(xy, 200)
    assert {k: list(v) for k, v in close.items()} == {1: [2], 2: [1], 3: [4], 4: [3]}


def test_tuning_folds_leave_test_sensors_neighbours_out_of_training(data):
    from src.models.flow.tune import inner_plan

    # Pair each odd sensor with the next one; the pairs are close but in different groups.
    data.close = {s: np.array([s + 1 if s % 2 else s - 1]) for s in range(1, 13)}
    for train, test in inner_plan(data, 2, 10_000, 7):
        tested = set(data.sensors[test].tolist())
        trained = set(data.sensors[train].tolist())
        near = {int(n) for s in tested for n in data.close[s]} - tested
        assert trained and not trained & near
        assert not trained & tested


def test_fold_plan_never_uses_holdouts(data):
    plan = fold_plan(data.fold, train_rows=10_000, seed=7)
    assert len(plan) == 3
    held = np.flatnonzero(data.fold < 0)
    for k, (train, test) in enumerate(plan):
        assert not np.isin(held, train).any() and not np.isin(held, test).any()
        assert (data.fold[test] == k).all() and (data.fold[train] != k).all()


def test_fold_plan_samples_the_same_rows_every_time(data):
    a = fold_plan(data.fold, train_rows=500, seed=7)
    b = fold_plan(data.fold, train_rows=500, seed=7)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))
    assert all(len(t) == 500 for t, _ in a)


def test_fewer_folds_keeps_the_first_ones(data):
    full = fold_plan(data.fold, train_rows=500, seed=7)
    two = fold_plan(data.fold, train_rows=500, seed=7, n_folds=2)
    assert len(two) == 2
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(full, two))


def test_final_rows_exclude_holdouts(data):
    rows = final_rows(data.fold, 10**6, seed=7)
    assert (data.fold[rows] >= 0).all()


def test_a_training_start_limits_training_rows_but_not_test_rows(data):
    start = str(
        (data.ts.min() + pd.Timedelta(days=5)).tz_convert("Australia/Melbourne").date()
    )
    allowed = trainable(data, start)
    assert 0 < allowed.sum() < len(allowed)
    full = fold_plan(data.fold, 10**6, 7)
    later = fold_plan(data.fold, 10**6, 7, allowed=allowed)
    cutoff = pd.Timestamp(start).tz_localize("Australia/Melbourne")
    for (tr_all, te_all), (tr, te) in zip(full, later):
        assert np.array_equal(te, te_all)
        assert (data.ts.iloc[tr] >= cutoff).all() and len(tr) < len(tr_all)
    rows = final_rows(data.fold, 10**6, 7, allowed)
    assert allowed[rows].all() and (data.fold[rows] >= 0).all()


def test_no_training_start_keeps_the_original_plan(data):
    assert trainable(data, None) is None
    a = fold_plan(data.fold, 500, 7)
    summary = {"train_rows": 500, "seed": 7, "n_folds": None, "train_start": None}
    b = summary_plan(data, summary)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))


def test_plan_tag_names_the_start_only_when_set():
    from src.models.flow.train import plan_tag

    assert plan_tag(5, 600000, 7) == "folds=5;train_rows=600000;seed=7"
    assert plan_tag(5, 600000, 7, "2014-01-01").endswith(";train_start=2014-01-01")


def test_command_line_seed_overrides_the_configured_one():
    import argparse

    from src.models.flow.train import apply_args

    base = {"seed": 7, "train_rows_per_fold": 600000, "train_start": None}
    args = argparse.Namespace(train_rows=None, train_start=None, seed=8)
    assert apply_args(dict(base), args)["seed"] == 8
    args.seed = None
    assert apply_args(dict(base), args) == base


# --- fold scores --------------------------------------------------------------------------


def test_fold_scores_use_the_evaluate_metric_names_and_the_calibrated_hours(data):
    from src.models.flow.train import fold_scores

    plan = fold_plan(data.fold, 10_000, 7)
    m = fold_scores(data, data.y * 1.1, plan, 3)
    assert {"wape_cv", "mae_cv", "rmse_cv", "log_mae_cv", "wape_cv_cal"} <= set(m)
    assert {f"wape_fold{k}" for k in range(3)} <= set(m)
    assert m["wape_cv"] == pytest.approx(0.1, rel=1e-6)
    assert m["wape_cv_cal"] < 0.01  # one scale per sensor fixes a constant 10% bias


def test_calibration_curve_rescales_the_other_sensors(data):
    rows = data.frame.hourly[["location_id", "ts_utc"]]
    curve = select.calibration_curve(rows, data.y, 2 * data.y, 3, [1, 3], 3, 0)
    by_k = curve.groupby("k")["wape"].mean()
    assert by_k[0] == pytest.approx(1.0)
    assert by_k[1] < 0.01 and by_k[3] < 0.01


# --- baselines ------------------------------------------------------------------------------


def test_baseline_rungs_predict_the_test_folds(data):
    plan = fold_plan(data.fold, 10_000, 7)
    osm = data.frame.osm
    tested = np.concatenate([t for _, t in plan])
    for rung in baselines.RUNGS:
        pred = baselines.oof(rung, data.frame.hourly, osm, data.y, plan)
        assert np.isfinite(pred[tested]).all() and (pred[tested] >= 0).all()
        assert np.isnan(np.delete(pred, tested)).all()


def test_network_terms_help_when_they_drive_the_counts(data):
    # Betweenness sets each synthetic sensor's volume, so rung 1 beats the hour profile alone.
    plan = fold_plan(data.fold, 10_000, 7)
    osm = data.frame.osm
    tested = np.concatenate([t for _, t in plan])
    profile_only = np.full(len(data.y), np.nan, dtype="float32")
    for train, test in plan:
        m = baselines.NetworkBaseline(["junctions_400"], alpha=1e6)
        profile_only[test] = m.fit(data.frame.hourly, osm, train, data.y).predict(
            data.frame.hourly, osm, test
        )
    rung1 = baselines.oof("betweenness", data.frame.hourly, osm, data.y, plan)
    assert log_mae(data.y[tested], rung1[tested]) < log_mae(
        data.y[tested], profile_only[tested]
    )


# --- candidates -----------------------------------------------------------------------------


@pytest.mark.parametrize("family", candidates.FAMILIES)
def test_candidates_fit_and_predict(family, data, fcfg):
    rows = np.flatnonzero(data.fold >= 0)
    x = data.frame.matrix(rows)
    params = candidates.capped(family, fcfg["candidates"][family]["params"], 5)
    model = candidates.make(family, params, 7).fit(x, data.y[rows])
    pred = candidates.predict(model, x)
    assert pred.shape == (len(rows),) and (pred >= 0).all()
    q90 = candidates.make(family, params, 7, quantile=0.9).fit(x, data.y[rows])
    assert (candidates.predict(q90, x) >= 0).all()


@pytest.mark.parametrize("family", candidates.FAMILIES)
def test_a_feature_missing_in_every_training_row_is_ignored(family, data, fcfg):
    rows = np.flatnonzero(data.fold >= 0)
    x = data.frame.matrix(rows)
    x[:, 0] = np.nan
    params = candidates.capped(family, fcfg["candidates"][family]["params"], 5)
    model = candidates.fit(candidates.make(family, params, 7), x, data.y[rows])
    with_values = x.copy()
    with_values[:, 0] = 123.0
    assert np.allclose(
        candidates.predict(model, x), candidates.predict(model, with_values)
    )
    assert np.isnan(x[:, 0]).all()


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        candidates.make("svm", {}, 7)


def test_capped():
    assert candidates.capped("hgb", {"max_iter": 300}, 5) == {"max_iter": 5}
    assert candidates.capped("lgbm", {"n_estimators": 3}, 5) == {"n_estimators": 3}
    assert candidates.capped("xgb", {"n_estimators": 300}, None) == {
        "n_estimators": 300
    }


def test_rf_is_a_poisson_random_forest():
    params = {"n_estimators": 50, "max_depth": 8, "min_samples_leaf": 20}
    model = candidates.make("rf", params, 7)
    assert isinstance(model, RandomForestRegressor)
    assert model.criterion == "poisson"
    assert candidates.capped("rf", {"n_estimators": 200}, 5) == {"n_estimators": 5}


def test_rf_intervals_are_quantile_boosting_with_its_depth_and_leaf_size():
    params = {"n_estimators": 50, "max_depth": 8, "min_samples_leaf": 20}
    q10 = candidates.make("rf", params, 7, quantile=0.1)
    assert isinstance(q10, HistGradientBoostingRegressor)
    assert q10.loss == "quantile" and q10.quantile == 0.1
    assert q10.max_depth == 8 and q10.min_samples_leaf == 20


# --- selection ------------------------------------------------------------------------------


def test_selection_trades_a_little_accuracy_for_the_fairer_model():
    rank = pd.DataFrame(
        {
            "model": ["lgbm", "hgb", "xgb", "baseline_space_syntax"],
            "kind": ["candidate", "candidate", "candidate", "baseline"],
            "log_mae_cv": [0.500, 0.510, 0.600, 0.700],
        }
    )
    short = select.shortlist(rank, tolerance=0.03)
    assert short == ["lgbm", "hgb"]
    worst = pd.DataFrame({"model": short, "worst_slice_ratio": [2.4, 1.6]})
    assert select.choose(rank, worst) == "hgb"


def test_bias_check_rows_skip_each_sensors_calibration_window():
    ts = pd.Series(pd.date_range("2025-01-01", periods=40 * 24, freq="h", tz="UTC"))
    oof = pd.DataFrame({"location_id": 1, "ts_utc": ts, "y": 1.0})
    later = pd.DataFrame(
        {"location_id": 2, "ts_utc": ts + pd.Timedelta(days=5), "y": 1.0}
    )
    rows = select.scored_rows(pd.concat([oof, later]), 28)
    first = rows.groupby("location_id")["ts_utc"].min()
    assert first[1] == ts[0] + pd.Timedelta(days=28)
    assert first[2] == ts[0] + pd.Timedelta(days=33)
    assert len(rows) == 2 * 12 * 24


def test_worst_slice_ignores_thin_groups():
    errors = pd.DataFrame(
        {
            "dimension": ["precinct", "precinct", "time_of_day"],
            "group": ["tiny", "CBD", "night"],
            "n_sensors": [2, 40, 60],
            "wape_vs_overall": [5.0, 1.1, 1.8],
        }
    )
    assert select.worst_slice(errors, 5) == (1.8, "time_of_day=night")


def level_errors(n_sensors=60, hours=200, seed=0):
    """Counts whose sensor level the model misses, with an interval that ignores that error."""
    rng = np.random.default_rng(seed)
    sensor = np.repeat(np.arange(n_sensors), hours)
    level = np.exp(rng.normal(0, 0.8, n_sensors))[sensor]
    pred = np.full(len(sensor), 100.0)
    y = rng.poisson(pred * level).astype(float)
    return y, 0.9 * pred, 1.1 * pred, sensor % 5


def test_widened_intervals_cover_new_sensors():
    y, low, high, folds = level_errors()
    q = [0.1, 0.9]
    assert ((y >= low) & (y <= high)).mean() < 0.3
    wide_low, wide_high = select.cross_fold_widen(y, low, high, folds, q)
    cover = ((y >= wide_low) & (y <= wide_high)).mean()
    assert 0.7 < cover < 0.9
    assert (wide_low >= 0).all() and (wide_high >= high).all()
    lower, upper = select.interval_margins(y, low, high, q)
    assert lower > 0 and upper > 0


def test_an_interval_that_is_too_wide_is_narrowed():
    y, low, high, _ = level_errors()
    lower, upper = select.interval_margins(y, low / 50, high * 50, [0.1, 0.9])
    assert lower < 0 and upper < 0
    wide_low, wide_high = select.widen(low / 50, high * 50, (lower, upper))
    assert 0.75 < ((y >= wide_low) & (y <= wide_high)).mean() < 0.85


def test_holdout_scores(data, fcfg):
    rows = np.flatnonzero(data.fold >= 0)
    params = candidates.capped("hgb", fcfg["candidates"]["hgb"]["params"], 20)
    model = candidates.make("hgb", params, 7).fit(data.frame.matrix(rows), data.y[rows])
    table, holdout = select.holdout_scores(data, model, 3)
    assert set(table["precinct"]) == {"carlton"}
    assert set(table["calibrated_on"]) == {
        0,
        1,
    }  # two sensors: calibrate on one, score one
    assert set(holdout) == {"log_mae_holdout", "wape_holdout"}
    assert 0 < holdout["wape_holdout"] < 1


class Zeros:
    def predict(self, x):
        return np.zeros(len(x))


def test_holdout_scores_log_a_part_with_nothing_to_calibrate_on(data, caplog):
    with caplog.at_level("WARNING", logger="stoa.features"):
        table, _ = select.holdout_scores(data, Zeros(), 3)
    assert set(table["calibrated_on"]) == {0, 1}
    assert "nothing to calibrate on" in caplog.text


# --- gate -----------------------------------------------------------------------------------

GATES = {
    "log_mae_improvement": 0.15,
    "coverage80": [0.75, 0.85],
    "max_worst_slice_ratio": None,
}


def test_gate_passes():
    ok, reasons, imp = evaluate_gate(
        {"log_mae_cv": 0.4, "coverage80_cv": 0.8}, {"log_mae_cv": 0.5}, GATES
    )
    assert ok and not reasons and imp == pytest.approx(0.2)


@pytest.mark.parametrize(
    "selected, baseline, why",
    [
        (
            {"log_mae_cv": 0.45, "coverage80_cv": 0.8},
            {"log_mae_cv": 0.5},
            "below Space Syntax",
        ),
        (
            {"log_mae_cv": 0.4, "coverage80_cv": 0.9},
            {"log_mae_cv": 0.5},
            "coverage80_cv",
        ),
        ({"log_mae_cv": 0.4, "coverage80_cv": 0.8}, None, "no baseline"),
    ],
)
def test_gate_fails(selected, baseline, why):
    ok, reasons, _ = evaluate_gate(selected, baseline, GATES)
    assert not ok and any(why in r for r in reasons)


def test_gate_can_block_on_bias():
    gates = {**GATES, "max_worst_slice_ratio": 2.0}
    selected = {"log_mae_cv": 0.4, "coverage80_cv": 0.8, "worst_slice_ratio": 2.5}
    ok, reasons, _ = evaluate_gate(selected, {"log_mae_cv": 0.5}, gates)
    assert not ok and "worst slice" in reasons[0]


@pytest.mark.parametrize(
    "new, champ, tol, ok",
    [
        (0.80, None, 0.0, True),  # nothing to compare with
        (0.80, 0.85, 0.0, True),  # better
        (0.85, 0.85, 0.0, True),  # a tie still replaces (fresher data)
        (0.86, 0.85, 0.0, False),  # worse: keep the champion
        (0.86, 0.85, 0.02, True),  # within the tolerance
        (None, 0.85, 0.0, False),  # can't tell, so don't replace
    ],
)
def test_beats_champion(new, champ, tol, ok):
    assert registry.beats_champion(new, champ, tol)[0] is ok


@pytest.mark.parametrize(
    "scores,ok",
    [
        # 10% lower on the recent window and level on every holdout hour: replace.
        (
            {
                "new_recent": 0.90,
                "champion_recent": 1.00,
                "new_all": 0.88,
                "champion_all": 0.88,
            },
            True,
        ),
        # Only 2% lower recently: not clearly better.
        (
            {
                "new_recent": 0.98,
                "champion_recent": 1.00,
                "new_all": 0.87,
                "champion_all": 0.88,
            },
            False,
        ),
        # Better recently but worse across every holdout hour.
        (
            {
                "new_recent": 0.90,
                "champion_recent": 1.00,
                "new_all": 0.90,
                "champion_all": 0.88,
            },
            False,
        ),
        # No recent hours, or the comparison failed: keep the champion.
        ({"new_recent": None, "champion_recent": 1.00}, False),
        ({"error": "OSError: no data"}, False),
    ],
)
def test_beats_champion_recently(scores, ok):
    assert registry.beats_champion_recently(scores, margin=0.05)[0] is ok


def test_gate_failed_email_lists_reasons():
    manifest = {
        "gates": [
            {
                "variant": "rich",
                "passed": False,
                "reasons": ["log_mae_cv is 8.9% below Space Syntax (needs 15%)"],
                "log_mae_cv": 0.886,
                "improvement": 0.089,
                "coverage80": 0.77,
            }
        ]
    }
    subject, body = notify.gate_failed_email(manifest)
    assert "gate failed" in subject and "nothing was registered" in body
    assert "8.9% below Space Syntax (needs 15%)" in body


def test_success_email_says_when_champion_was_kept():
    manifest = {
        "registered": [
            {
                "name": "stoa-flow-rich",
                "version": "3",
                "alias": "challenger",
                "kept_champion": True,
                "champion_before": "2",
                "champion_check": "log_mae_cv 0.9000 is worse than the champion's 0.8800",
            },
            {
                "name": "stoa-flow-portable",
                "version": "4",
                "alias": "champion",
                "kept_champion": False,
                "champion_before": "1",
            },
        ]
    }
    selected = {"rich": {"family": "lgbm", "metrics": {"log_mae_cv": 0.9}}}
    subject, body = notify.success_email(manifest, selected)
    assert "champion kept" in subject
    assert "not promoted" in body and "champion stays v2" in body
    assert "v4 is now <b>champion</b>" in body and "replaces v1" in body


def test_success_email_gives_the_reason_and_both_comparisons():
    manifest = {
        "reason": "decay",
        "registered": [
            {
                "name": "stoa-flow-rich",
                "version": "5",
                "alias": "champion",
                "kept_champion": False,
                "champion_before": "3",
                "log_mae_cv": 0.866,
                "champion_log_mae_cv": 0.864,
                "decay_check": "recent holdout log MAE 0.9100 vs champion 1.0300",
            }
        ],
    }
    _, body = notify.success_email(manifest, {})
    assert "Started because: <b>decay</b>" in body
    assert "All years: log_mae_cv 0.866 vs champion 0.864" in body
    assert "recent holdout log MAE 0.9100 vs champion 1.0300" in body


def test_send_goes_through_alerts(monkeypatch):
    sent = []
    monkeypatch.setattr(
        notify.alerts, "send_email", lambda s, b, what: sent.append(s) or True
    )
    assert notify.send("subj", "<p>x</p>")
    assert sent == ["subj"]


def test_rf_is_opt_in(fcfg):
    defaults = flow_train.default_families(fcfg)
    assert "rf" not in defaults
    assert {"hgb", "lgbm", "xgb"} <= set(defaults)


def test_params_come_from_an_earlier_run_then_the_tuned_values_then_the_defaults():
    from src.models.flow.train import family_params

    cfg = {"candidates": {"lgbm": {"params": {"n": 1}, "tuned": {"rich": {"n": 2}}}}}
    assert family_params(cfg, "lgbm", "rich") == {"n": 2}
    assert family_params(cfg, "lgbm", "portable") == {"n": 1}
    earlier = {"rich": {"lgbm": {"n": 3}}}
    assert family_params(cfg, "lgbm", "rich", earlier) == {"n": 3}

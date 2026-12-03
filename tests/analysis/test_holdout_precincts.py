import numpy as np
import pandas as pd

from src.analysis import holdout_precincts as hp
from src.models.flow import candidates, select
from src.models.flow.bundle import FlowBundle
from src.models.flow.data import final_rows
from tests.models.conftest import make_data


def fitted_bundle(data):
    rows = final_rows(data.fold, 10_000, 7)
    x, y = data.frame.matrix(rows), data.y[rows]
    params = {"max_iter": 20, "min_samples_leaf": 5}
    mean = candidates.make("hgb", params, 7).fit(x, y)
    low = candidates.make("hgb", params, 7, quantile=0.1).fit(x, y)
    high = candidates.make("hgb", params, 7, quantile=0.9).fit(x, y)
    return FlowBundle(mean, low, high, (0.2, 0.2), data.frame.columns), rows


def test_fixed_hands_back_predictions_in_chunks():
    model = hp.Fixed(np.arange(10.0))
    out = candidates.predict(model, np.zeros((10, 1)), chunk=3)
    assert out.tolist() == list(range(10))


def test_per_choice_means_match_holdout_scores():
    data = make_data()
    bundle, _ = fitted_bundle(data)
    idx = hp.named_rows(data)
    pred = candidates.predict(bundle.mean, data.frame.matrix(idx))
    table, _ = select.holdout_scores(data, bundle.mean, 3)
    choices = hp.per_choice(data, pred, 3)
    # Compared only where both calibrate on the same rows. The per-part rule for
    # select.holdout_scores is held on romit/holdout-calibration-select (it starts a retrain);
    # once it merges, every part should match.
    same = hp.agreeing_parts(data, 3)
    assert same == {("carlton", "all")}
    assert hp.parity_gap(hp.choice_table(choices), table, same) < 1e-12
    # Two sensors: no calibration, then each one calibrates the other.
    assert choices["calibrated_on"].tolist() == [0, 1, 1]


def unimelb_edge(data):
    """The test data with its holdout sensors relabelled as the UniMelb edge, so the precinct
    is split at the Metro Tunnel opening (the sensors start ten days before it)."""
    sensors = np.unique(data.sensors[hp.named_rows(data)])
    data.holdout = np.where(
        np.isin(data.sensors, sensors), "unimelb_edge", data.holdout
    )
    return data


def test_each_part_calibrates_on_its_own_first_days():
    data = unimelb_edge(make_data())
    idx = hp.named_rows(data)
    rng = np.random.default_rng(0)
    pred = rng.uniform(5, 15, len(idx)).astype("float32")
    choices = (
        hp.per_choice(data, pred, 3).set_index(["period", "calibrated_on"]).sort_index()
    )
    assert (choices.loc[("pre_metro_tunnel", 1), "scale"] != 1).all()
    # After the opening the scale comes from the chosen sensor's first post-opening days.
    post = data.frame.hourly["post_metro_tunnel"].to_numpy(dtype=bool)[idx]
    sensors, y = data.sensors[idx], data.y[idx]
    for row in choices.loc[("post_metro_tunnel", 1)].itertuples():
        mine = post & (sensors == int(row.chosen))
        assert row.scale == y[mine].sum() / pred[mine].sum()
    # The old rule (each sensor's first days overall) gives no post-opening rows to fit on.
    assert hp.agreeing_parts(data, 3) == {("unimelb_edge", "pre_metro_tunnel")}


def test_run_writes_tables_and_agrees_with_select(tmp_path):
    data = make_data()
    bundle, rows = fitted_bundle(data)
    result = hp.run(data, bundle, tmp_path, 3, rows)
    _, expected = select.holdout_scores(data, bundle.mean, 3)
    assert result["log_mae_holdout"] == expected["log_mae_holdout"]
    assert 0 <= result["coverage80_holdout"] <= 1
    assert result["space_syntax_log_mae_holdout"] > 0
    sensors = pd.read_csv(tmp_path / "rich_per_sensor.csv")
    assert sorted(sensors["location_id"]) == [13, 14]
    spread = pd.read_csv(tmp_path / "rich_spread.csv")
    assert (spread["log_mae_min"] <= spread["log_mae_max"]).all()
    assert {"rich_space_syntax_spread.csv", "rich_per_precinct.csv"} <= {
        p.name for p in tmp_path.iterdir()
    }

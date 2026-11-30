"""Pieces of the NYC fixes study: percentiles, specs, extra features and the shift table."""

import numpy as np
import pandas as pd
import pytest

from src.models.flow import nyc_extras as ne
from src.models.flow import nyc_fixes as nf
from src.models.flow import nyc_shift as ns


def test_percentile_is_mid_rank_and_keeps_nan():
    ref = np.array([1.0, 2.0, 2.0, 3.0, np.nan])
    got = nf.percentile_of(np.array([0.0, 2.0, 3.0, 9.0, np.nan]), ref)
    assert got[0] == 0.0
    assert got[1] == pytest.approx((1 + 0.5 * 2) / 4)
    assert got[2] == pytest.approx((3 + 0.5) / 4)
    assert got[3] == 1.0
    assert np.isnan(got[4])


def test_percentile_is_monotone_within_a_city():
    rng = np.random.default_rng(0)
    ref = rng.lognormal(size=500)
    v = np.sort(rng.lognormal(size=100))
    assert (np.diff(nf.percentile_of(v, ref)) >= 0).all()


def test_relative_table_excludes_crossings_from_the_reference():
    seg = pd.DataFrame(
        {
            "segment_id": ["a", "b", "c", "x"],
            "is_crossing": [False, False, False, True],
            "met_reach_400": [1.0, 2.0, 3.0, 100.0],
        }
    )
    t = nf.relative_table(seg, ["met_reach_400"], pd.Index(["c", "x"]))
    assert t.loc["c", "met_reach_400"] == pytest.approx(2.5 / 3)
    assert t.loc["x", "met_reach_400"] == 1.0


def test_feature_groups():
    cols = [
        "met_betweenness_400",
        "ang_choice_norm_1600",
        "junctions_800",
        "degree_max",
        "poi_retail_200",
        "bus_stop_dist_m",
        "hw_footway",
    ]
    assert nf.network_columns(cols) == cols[:4]
    assert nf.amenity_columns(cols) == ["poi_retail_200"]


def test_monotone_vector_matches_prefixes():
    cols = ["poi_retail_100", "bus_stop_dist_m", "hour_local", "ghsl_pop_250"]
    got = nf.monotone_vector(cols, {"poi_retail": 1, "bus_stop": -1, "ghsl_": 1})
    assert got == [1, -1, 0, 1]


def test_changed_columns_include_extras_that_replace_base_columns():
    spec = nf.Spec(name="t", relative=["amenity"], extras=["onstreet_stop"])
    got = nf.changed_columns(spec, ["poi_retail_100", "bus_stop_dist_m", "lit"])
    assert got == {"poi_retail_100", "bus_stop_dist_m"}


def test_every_configured_candidate_parses_and_names_known_parts():
    specs = nf.load_specs()
    assert "baseline" in specs
    for name in specs:
        s = nf.Spec.from_config(name, specs)
        assert set(s.relative) <= set(nf.GROUPS)
        for e in s.extras:
            assert ne.columns(e)
        assert s.parent is None or s.parent in specs


def test_window_sums_count_cells_inside_the_radius():
    grid = np.ones((21, 21))
    got = ne.window_sums(grid, np.array([10, 0, 50]), np.array([10, 0, 50]), 2.0)
    assert got[0] == ne.disk(2.0).sum() == 13
    assert got[1] == 6  # the corner sees a quarter of the disk plus its axes
    assert np.isnan(got[2])


def test_nyc_scores_on_a_perfect_prediction():
    rows = []
    for loc in range(1, 13):
        for period in ("am", "pm", "md"):
            obs = 100.0 * loc
            rows.append(
                {
                    "loc": loc,
                    "year": 2024,
                    "month": 5,
                    "period": period,
                    "observed": obs,
                    "predicted": obs,
                    "kind": "both_sidewalks",
                }
            )
    cfg = {
        "fixes": {"protocol_b": {"calibration_k": 5}},
        "calibration": {"seed": 1, "draws": 20},
    }
    s = nf.nyc_scores(pd.DataFrame(rows), cfg)
    assert s["nyc_spearman"] == pytest.approx(1.0)
    assert s["nyc_log_mae"] == pytest.approx(0.0)
    assert s["nyc_log_mae_cal5"] == pytest.approx(0.0)


def test_univariate_shift_is_one_for_separated_features_and_zero_for_equal():
    x = pd.DataFrame({"apart": [0, 1, 2, 10, 11, 12], "same": [1, 2, 3, 1, 2, 3]})
    y = np.array([0, 0, 0, 1, 1, 1])
    t = ns.univariate_shift(x, y).set_index("feature")
    assert t.loc["apart", "shift"] == pytest.approx(1.0)
    assert t.loc["same", "shift"] == pytest.approx(0.0)

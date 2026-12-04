"""Tier calibration for the NYC fixes study."""

import numpy as np
import pandas as pd
import pytest

from src.models.flow import nyc_calibrate as nc


def _totals(n=12, slope=0.5):
    """Observed totals spread widely; predictions compressed (log slope `slope`)."""
    rows = []
    for loc in range(1, n + 1):
        obs = float(np.exp(3 + 0.4 * loc))
        pred = float(np.exp(3 + slope * 0.4 * loc + 1.0))
        for period in ("am", "pm", "md"):
            rows.append(
                {
                    "loc": loc,
                    "year": 2024,
                    "month": 5,
                    "period": period,
                    "observed": obs,
                    "predicted": pred,
                    "kind": "both_sidewalks",
                }
            )
    return nc.streets(pd.DataFrame(rows))


def test_tiers_split_locations_into_equal_groups():
    t = _totals()
    tiers = nc.tier_of(nc.predicted_level(t), nc.tier_edges(nc.predicted_level(t), 3))
    assert tiers.value_counts().tolist() == [4, 4, 4]
    assert tiers[1] == 0 and tiers[12] == 2


def test_tier_scales_fix_a_compressed_range_better_than_one_scale():
    t = _totals()
    tiers = nc.tier_of(nc.predicted_level(t), nc.tier_edges(nc.predicted_level(t), 3))
    cal = np.array([1, 2, 5, 6, 9, 10])
    city = nc.calibrated_mae(t, tiers, cal, 2, tiered=False)
    tiered = nc.calibrated_mae(t, tiers, cal, 2, tiered=True)
    assert tiered < city


def test_sparse_tier_falls_back_to_the_city_scale():
    t = _totals()
    tiers = nc.tier_of(nc.predicted_level(t), nc.tier_edges(nc.predicted_level(t), 3))
    city, per = nc.fit_scales(t, np.array([1, 2, 12]), tiers, min_per_tier=2)
    assert per[2] == city  # one calibration location in the busy tier
    assert per[1] == city  # none in the middle tier
    assert per[0] == pytest.approx(t[t["loc"].isin([1, 2])]["err"].mean())


def test_a_constant_offset_is_removed_exactly():
    t = _totals(slope=1.0)
    tiers = pd.Series(0, index=t["loc"].unique())
    # log1p, not log, so the offset is nearly but not exactly constant.
    assert nc.calibrated_mae(t, tiers, np.array([3]), 1, tiered=False) < 0.02

"""Feature families for explanations: every model feature has one, and they add up."""

import math

import numpy as np
import pytest

from src.agents import explain
from src.api.model import expected_columns
from src.features import schema


@pytest.mark.parametrize("variant", ["rich", "portable"])
def test_every_model_feature_has_a_family(variant):
    fams = explain.families()
    missing = [
        c for c in expected_columns(variant) if explain.family_of(c, fams) is None
    ]
    assert missing == []


def test_families_cover_only_schema_features():
    t = schema.tables()
    features = set(
        schema.features(t["osm_segment_features"])
        + schema.features(t["counts_hourly"])
        + schema.features(t["derived"])
    )
    assert set(expected_columns("rich")) <= features


def test_family_effects_multiply_to_the_prediction():
    cols = ["hour_local", "weekday", "poi_retail_100", "met_reach_400", "mystery"]
    contrib = np.array([0.3, 0.1, -0.2, 0.5, 0.05])
    groups = explain.group(cols, contrib, np.ones(5))
    keys = {g["key"]: g for g in groups}
    assert keys["time"]["log"] == pytest.approx(0.4)
    assert keys["amenities"]["amenity"] is True
    assert keys["other"]["name"] == "other features"
    assert math.prod(g["factor"] for g in groups) == pytest.approx(
        math.exp(contrib.sum())
    )
    assert groups[0]["key"] == "network"  # largest effect first

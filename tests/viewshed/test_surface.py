import geopandas as gpd
import numpy as np
from shapely.geometry import box

from src.viewshed import surface as sf


def test_voids_take_the_nearest_ground():
    a = np.array([[1.0, np.nan, np.nan, 4.0]], dtype=np.float32)
    assert sf.fill_nearest(a).tolist() == [[1.0, 1.0, 4.0, 4.0]]


def test_buildings_burn_at_their_top_and_the_highest_tier_wins():
    transform, h, w = sf.grid((0, 0, 20, 20), 1.0)
    ground = np.full((h, w), 5.0, dtype=np.float32)
    b = gpd.GeoDataFrame(
        {
            "top_m": [30.0, 12.0, 50.0],
            "solid": [True, True, False],
        },
        geometry=[box(2, 2, 10, 10), box(0, 0, 6, 6), box(12, 12, 18, 18)],
    )
    s = sf.burn(ground, transform, b)

    def at(x, y):
        return s[
            int((y - transform.f) / transform.e), int((x - transform.c) / transform.a)
        ]

    assert at(4.5, 4.5) == 30.0  # inside both tiers
    assert at(1.5, 1.5) == 12.0
    assert at(15.5, 15.5) == 5.0  # a non-solid footprint (a bridge)
    assert s.min() == 5.0

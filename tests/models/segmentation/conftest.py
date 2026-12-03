"""Tiny synthetic rasters and OSM ways for the path-segmentation tests."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from src.models.segmentation.config import Grid, load_config


@pytest.fixture
def cfg() -> dict:
    return load_config()


@pytest.fixture
def grid() -> Grid:
    # 60 m x 60 m at 0.3 m, origin on a 300 m multiple.
    return Grid(x0=300.0, y0=900.0, res=0.3, width=200, height=200, crs=6348)


@pytest.fixture
def ways(grid: Grid) -> gpd.GeoDataFrame:
    """A road running east-west, a footway crossing it north-south, and an unpaved path."""
    rows = [
        {
            "way_id": 1,
            "label_class": "road",
            "ptype": "residential",
            "geom_kind": "line",
            "is_informal": False,
            "width_m": 7.0,
            "geometry": LineString([(300, 870), (360, 870)]),
        },
        {
            "way_id": 2,
            "label_class": "path",
            "ptype": "crossing",
            "geom_kind": "line",
            "is_informal": False,
            "width_m": 3.0,
            "geometry": LineString([(330, 900), (330, 840)]),
        },
        {
            "way_id": 3,
            "label_class": "path",
            "ptype": "path",
            "geom_kind": "line",
            "is_informal": True,
            "width_m": 1.5,
            "geometry": LineString([(305, 850), (355, 850)]),
        },
        {
            "way_id": 4,
            "label_class": "ignore",
            "ptype": "ped_area",
            "geom_kind": "area",
            "is_informal": False,
            "width_m": 0.0,
            "geometry": Polygon([(340, 895), (355, 895), (355, 885), (340, 885)]),
        },
    ]
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)


@pytest.fixture
def image(grid: Grid) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(4, *grid.shape), dtype=np.uint8)

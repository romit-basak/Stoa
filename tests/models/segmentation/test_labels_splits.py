"""OSM label rules, label rasters and spatial block splits."""

from __future__ import annotations

import numpy as np

from src.models.segmentation import labels, splits
from src.models.segmentation.config import (
    BUFFER,
    IGNORE,
    PATH,
    ROAD,
    TEST,
    TRAIN,
    Grid,
)
from src.models.segmentation.data import patch_origins


def test_classify_rules(cfg):
    lc = cfg["labels"]
    assert labels.classify(
        {"highway": "footway", "footway": "sidewalk"}, False, lc
    ) == (
        "path",
        "sidewalk",
    )
    assert labels.classify({"highway": "cycleway"}, False, lc) == ("ignore", "cycleway")
    assert (
        labels.classify({"highway": "cycleway", "foot": "yes"}, False, lc)[0] == "path"
    )
    assert (
        labels.classify({"highway": "footway", "tunnel": "yes"}, False, lc)[0]
        == "ignore"
    )
    assert (
        labels.classify({"highway": "footway", "layer": "-1"}, False, lc)[0] == "ignore"
    )
    assert (
        labels.classify({"highway": "path", "covered": "yes"}, False, lc)[0] == "ignore"
    )
    assert (
        labels.classify({"highway": "footway", "bridge": "yes"}, False, lc)[0] == "path"
    )
    assert labels.classify({"highway": "primary"}, False, lc) == ("road", "primary")
    assert labels.classify({"highway": "corridor"}, False, lc)[0] == "skip"
    assert labels.classify({"amenity": "parking"}, True, lc) == ("road", "parking")
    assert labels.classify({"amenity": "parking", "parking": "underground"}, True, lc)[
        0
    ] == ("skip")
    assert labels.classify({"highway": "pedestrian", "area": "yes"}, True, lc) == (
        "ignore",
        "ped_area",
    )


def test_informal_and_width(cfg):
    icfg = cfg["labels"]["informal"]
    assert labels.is_informal({"highway": "path", "surface": "dirt"}, icfg)
    assert labels.is_informal({"highway": "footway", "informal": "yes"}, icfg)
    assert not labels.is_informal({"highway": "footway", "surface": "concrete"}, icfg)
    assert not labels.is_informal({"highway": "residential", "surface": "gravel"}, icfg)
    assert labels.parse_width("2.5 m") == 2.5
    assert abs(labels.parse_width("10'") - 3.048) < 1e-9
    assert labels.parse_width(None) is None
    assert labels.parse_width(float("nan")) is None
    lc = cfg["labels"]
    assert (
        labels.width_of("path", "path", {"width": "40"}, lc)
        == lc["path_width_m"]["path"]
    )
    assert labels.width_of("path", "footway", {"width": "3"}, lc) == 3.0


def test_rasterize_labels(grid, ways, cfg):
    lab = labels.rasterize_labels(ways, grid, cfg["labels"])
    r, c = grid.rowcol(
        np.array([310.0, 330.0, 330.0, 320.0, 347.0]),
        np.array([870.0, 870.0, 890.0, 850.0, 890.0]),
    )
    assert lab[r[0], c[0]] == ROAD  # road centre
    assert lab[r[1], c[1]] == PATH  # the crossing wins over the road under it
    assert lab[r[2], c[2]] == PATH  # footway north of the road
    assert lab[r[3], c[3]] == PATH  # informal path
    assert lab[r[4], c[4]] == IGNORE  # pedestrian area
    # Ignore band just beyond the path's edge (half width 0.75 m + up to 1.2 m).
    rr, cc = grid.rowcol(np.array([320.0]), np.array([851.5]))
    assert lab[rr[0], cc[0]] == IGNORE
    # Far from everything: background.
    rr, cc = grid.rowcol(np.array([315.0]), np.array([860.0]))
    assert lab[rr[0], cc[0]] == 0


def _blocks(grid: Grid, cfg, core=None):
    valid = np.ones(grid.shape, dtype=bool)
    return splits.assign_blocks(grid, valid, cfg["split"], core), valid


def test_block_splits_do_not_depend_on_extent(cfg):
    scfg = {**cfg["split"], "block_m": 30, "buffer_m": 6}
    big = Grid(x0=0.0, y0=300.0, res=1.0, width=300, height=300, crs=6348)
    small = Grid(x0=90.0, y0=210.0, res=1.0, width=120, height=120, crs=6348)
    cfg2 = {**cfg, "split": scfg}
    b_big, _ = _blocks(big, cfg2)
    b_small, _ = _blocks(small, cfg2)
    merged = b_small.merge(b_big, on="block_id", suffixes=("_s", "_b"))
    assert len(merged) == len(b_small)
    assert (merged.split_s == merged.split_b).all()
    assert set(b_big.split) >= {"train", "val", "test"}


def test_core_goes_to_test_and_buffers_separate_splits(cfg):
    scfg = {**cfg["split"], "block_m": 30, "buffer_m": 6}
    grid = Grid(x0=0.0, y0=300.0, res=1.0, width=300, height=300, crs=6348)
    valid = np.ones(grid.shape, dtype=bool)
    blocks = splits.assign_blocks(grid, valid, scfg, (100.0, 100.0, 140.0, 140.0))
    core = blocks[blocks.in_core]
    assert len(core) == 4 and (core.split == "test").all()
    split = splits.split_raster(grid, blocks, valid, scfg)
    # No train pixel touches a test pixel: every train/test pair is >= buffer_m apart.
    from scipy import ndimage

    near_test = ndimage.binary_dilation(split == TEST, np.ones((5, 5), bool))
    assert not (near_test & (split == TRAIN)).any()
    assert (split == BUFFER).any()
    # Training patches never include another split's pixel.
    origins = patch_origins(split, TRAIN, 16, cell=4)
    assert len(origins)
    for r0, c0 in origins[:: max(1, len(origins) // 50)]:
        assert (split[r0 : r0 + 16, c0 : c0 + 16] == TRAIN).all()


def test_invalid_blocks_are_dropped(cfg):
    scfg = {**cfg["split"], "block_m": 30}
    grid = Grid(x0=0.0, y0=60.0, res=1.0, width=60, height=60, crs=6348)
    valid = np.ones(grid.shape, dtype=bool)
    valid[:30, :30] = False
    blocks = splits.assign_blocks(grid, valid, scfg, None)
    assert (
        blocks.loc[(blocks.brow == 0) & (blocks.bcol == 0), "split"].item() == "dropped"
    )
    split = splits.split_raster(grid, blocks, valid, scfg)
    assert (split[:30, :30] == 0).all()

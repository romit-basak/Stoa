"""Spatial block splits for the imagery (core rule 2: split by location, not by time).

The grid is cut into square blocks of `block_m`, aligned to multiples of `block_m` in map
coordinates. Blocks touching the configured test core (the campus) go to test. Every other
block draws a number in [0, 1) from a hash of the seed and its position: below `test_frac` is
test, the next `val_frac` is val, the rest train. A block keeps its split whatever the extent
of the grid, so a wider area never moves a campus test block into training.

Wherever two blocks of different splits meet, a strip of `buffer_m / 2` on each side is left
out of every split, so no training patch sees val or test imagery and evaluation never runs on
pixels next to training pixels.
"""

from __future__ import annotations

import hashlib
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from src.models.segmentation.config import BUFFER, OUTSIDE, TEST, TRAIN, VAL, Grid

NAMES = {TRAIN: "train", VAL: "val", TEST: "test"}


def block_layout(grid: Grid, block_m: float) -> tuple[int, int, int]:
    """(block size in pixels, block rows, block cols)."""
    bpx = round(block_m / grid.res)
    return bpx, int(np.ceil(grid.height / bpx)), int(np.ceil(grid.width / bpx))


def block_draw(seed: int, bx: int, by: int) -> float:
    """A fixed number in [0, 1) for the block at absolute block index (bx, by)."""
    h = hashlib.sha256(f"{seed}:{bx}:{by}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign_blocks(
    grid: Grid,
    valid: np.ndarray,
    scfg: dict[str, Any],
    core_bounds: tuple[float, float, float, float] | None,
) -> gpd.GeoDataFrame:
    """One row per block with its split (train, val, test, or dropped)."""
    bpx, nr, nc = block_layout(grid, scfg["block_m"])
    size = bpx * grid.res
    core = box(*core_bounds) if core_bounds is not None else None
    rows = []
    for i in range(nr):
        for j in range(nc):
            v = valid[i * bpx : (i + 1) * bpx, j * bpx : (j + 1) * bpx]
            x0 = grid.x0 + j * size
            y1 = grid.y0 - i * size
            bx, by = round(x0 / size), round(y1 / size)
            geom = box(x0, y1 - size, x0 + size, y1)
            frac = float(v.mean()) if v.size else 0.0
            in_core = core is not None and geom.intersects(core)
            u = block_draw(scfg["seed"], bx, by)
            if frac < scfg["min_valid_frac"]:
                split = "dropped"
            elif in_core or u < scfg["test_frac"]:
                split = "test"
            elif u < scfg["test_frac"] + scfg["val_frac"]:
                split = "val"
            else:
                split = "train"
            rows.append(
                {
                    "block_id": f"b{bx}_{by}",
                    "brow": i,
                    "bcol": j,
                    "valid_frac": frac,
                    "in_core": bool(in_core),
                    "split": split,
                    "geometry": geom,
                }
            )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=grid.crs)


def split_raster(
    grid: Grid, blocks: gpd.GeoDataFrame, valid: np.ndarray, scfg: dict[str, Any]
) -> np.ndarray:
    """uint8 raster: 1 train, 2 val, 3 test, 255 buffer, 0 dropped or no imagery."""
    bpx, nr, nc = block_layout(grid, scfg["block_m"])
    code = {"train": TRAIN, "val": VAL, "test": TEST, "dropped": OUTSIDE}
    bgrid = np.zeros((nr, nc), dtype=np.uint8)
    bgrid[blocks.brow.to_numpy(), blocks.bcol.to_numpy()] = [
        code[s] for s in blocks.split
    ]
    out = np.kron(bgrid, np.ones((bpx, bpx), dtype=np.uint8))[
        : grid.height, : grid.width
    ]
    b = round(scfg["buffer_m"] / 2 / grid.res)
    for i in range(nr):
        for j in range(nc):
            s = bgrid[i, j]
            if s == OUTSIDE:
                continue
            r0, c0 = i * bpx, j * bpx
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    ni, nj = i + di, j + dj
                    if (di, dj) == (0, 0) or not (0 <= ni < nr and 0 <= nj < nc):
                        continue
                    t = bgrid[ni, nj]
                    if t == OUTSIDE or t == s:
                        continue
                    rs = (
                        slice(r0, r0 + b)
                        if di == -1
                        else slice(r0 + bpx - b, r0 + bpx)
                        if di == 1
                        else slice(r0, r0 + bpx)
                    )
                    cs = (
                        slice(c0, c0 + b)
                        if dj == -1
                        else slice(c0 + bpx - b, c0 + bpx)
                        if dj == 1
                        else slice(c0, c0 + bpx)
                    )
                    out[rs, cs] = BUFFER
    out[~valid] = OUTSIDE
    return out

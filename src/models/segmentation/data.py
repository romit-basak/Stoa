"""Load the prepared rasters, sample training patches and compute per-pixel baseline features.

Torch is not imported here, so the LightGBM baseline can run in a process without it (the two
deadlock on OpenMP when loaded together on macOS).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from src.models.segmentation.config import IGNORE, TRAIN, Grid, Paths
from src.models.segmentation.imagery import read_raster


@dataclass
class Rasters:
    image: np.ndarray  # (4, h, w) uint8 RGBN
    valid: np.ndarray  # (h, w) bool
    labels: np.ndarray  # (h, w) uint8
    split: np.ndarray  # (h, w) uint8
    grid: Grid


def load_rasters(paths: Paths, image_path=None) -> Rasters:
    image, valid = read_raster(image_path or paths.mosaic)
    return Rasters(
        image=image,
        valid=valid,
        labels=read_raster(paths.labels)[0][0],
        split=read_raster(paths.split)[0][0],
        grid=paths.grid(),
    )


def band_stats(
    image: np.ndarray, mask: np.ndarray, step: int = 7
) -> dict[str, list[float]]:
    """Per-band mean and std (0-1 scale) over a strided sample of the masked pixels."""
    sub = image[:, ::step, ::step].reshape(image.shape[0], -1)
    m = mask[::step, ::step].ravel()
    x = sub[:, m].astype(np.float32) / 255.0
    return {"mean": x.mean(axis=1).tolist(), "std": (x.std(axis=1) + 1e-6).tolist()}


def patch_origins(split: np.ndarray, code: int, size: int, cell: int = 8) -> np.ndarray:
    """Top-left (row, col) of every patch, on a lattice of `cell` px, lying wholly in `code`.

    The check runs on a grid of cell x cell blocks (a block counts only if all its pixels are
    in the split), so a patch never includes a pixel of another split or of a buffer strip.
    """
    h, w = split.shape
    hc, wc = h // cell, w // cell
    inside = (split[: hc * cell, : wc * cell] == code).reshape(hc, cell, wc, cell)
    coarse = inside.all(axis=(1, 3)).astype(np.int32)
    k = size // cell
    if hc < k or wc < k:
        return np.zeros((0, 2), dtype=np.int64)
    sat = np.pad(coarse.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    full = sat[k:, k:] - sat[:-k, k:] - sat[k:, :-k] + sat[:-k, :-k]
    rows, cols = np.nonzero(full == k * k)
    return np.stack([rows * cell, cols * cell], axis=1).astype(np.int64)


def origins_touching(
    lines, grid: Grid, origins: np.ndarray, size: int, cell: int = 8
) -> np.ndarray:
    """True for each patch origin whose patch contains any of `lines` (map geometries)."""
    from rasterio.features import rasterize

    coarse = Grid(
        grid.x0,
        grid.y0,
        grid.res * cell,
        grid.width // cell,
        grid.height // cell,
        grid.crs,
    )
    m = np.zeros(coarse.shape, dtype=np.uint8)
    geoms = [g for g in lines if g is not None and not g.is_empty]
    if geoms:
        rasterize(
            ((g, 1) for g in geoms), out=m, transform=coarse.transform, all_touched=True
        )
    k = size // cell
    sat = np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    r = np.minimum(origins[:, 0] // cell, coarse.height - k)
    c = np.minimum(origins[:, 1] // cell, coarse.width - k)
    total = sat[r + k, c + k] - sat[r, c + k] - sat[r + k, c] + sat[r, c]
    return total > 0


def sample_patch(
    r: Rasters, origin: np.ndarray, size: int, code: int = TRAIN
) -> tuple[np.ndarray, np.ndarray]:
    """Image (4, size, size) uint8 and labels (size, size); pixels outside split `code` ignored."""
    r0, c0 = int(origin[0]), int(origin[1])
    img = r.image[:, r0 : r0 + size, c0 : c0 + size]
    lab = r.labels[r0 : r0 + size, c0 : c0 + size].copy()
    lab[r.split[r0 : r0 + size, c0 : c0 + size] != code] = IGNORE
    return img, lab


def augment(
    img: np.ndarray, lab: np.ndarray, rng: np.random.Generator, brightness: float
) -> tuple[np.ndarray, np.ndarray]:
    """Random flips, 90-degree rotations and a brightness/contrast jitter. img is float."""
    k = int(rng.integers(4))
    img, lab = np.rot90(img, k, axes=(1, 2)), np.rot90(lab, k)
    if rng.random() < 0.5:
        img, lab = img[:, :, ::-1], lab[:, ::-1]
    if brightness > 0:
        gain = 1.0 + rng.uniform(-brightness, brightness)
        bias = rng.uniform(-brightness, brightness) * 0.25
        img = img * gain + bias
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


# --- per-pixel features for the LightGBM baseline ---------------------------------------------

FEATURE_NAMES_BASE = ["red", "green", "blue", "nir", "ndvi", "brightness", "grad"]


def feature_names(windows: list[int]) -> list[str]:
    names = list(FEATURE_NAMES_BASE)
    for w in windows:
        names += [
            f"bright_mean_{w}",
            f"bright_std_{w}",
            f"ndvi_mean_{w}",
            f"nir_std_{w}",
        ]
    return names


def pixel_features(img: np.ndarray, windows: list[int]) -> np.ndarray:
    """(n_features, h, w) float32: bands, NDVI, brightness, gradient and local texture."""
    x = img.astype(np.float32) / 255.0
    red, green, blue, nir = x
    ndvi = (nir - red) / (nir + red + 1e-3)
    bright = (red + green + blue) / 3
    grad = np.hypot(ndimage.sobel(bright, 0), ndimage.sobel(bright, 1))
    feats = [red, green, blue, nir, ndvi, bright, grad]
    for w in windows:
        m = ndimage.uniform_filter(bright, w)
        s = np.sqrt(np.maximum(ndimage.uniform_filter(bright * bright, w) - m * m, 0))
        nm = ndimage.uniform_filter(ndvi, w)
        n1 = ndimage.uniform_filter(nir, w)
        ns = np.sqrt(np.maximum(ndimage.uniform_filter(nir * nir, w) - n1 * n1, 0))
        feats += [m, s, nm, ns]
    return np.stack(feats).astype(np.float32)


def chunks(shape: tuple[int, int], size: int, pad: int):
    """Windows over an array: (padded slices, core offset inside them, core slices)."""
    h, w = shape
    for r0 in range(0, h, size):
        for c0 in range(0, w, size):
            r1, c1 = min(r0 + size, h), min(c0 + size, w)
            pr0, pc0 = max(r0 - pad, 0), max(c0 - pad, 0)
            pr1, pc1 = min(r1 + pad, h), min(c1 + pad, w)
            yield (
                (slice(pr0, pr1), slice(pc0, pc1)),
                (r0 - pr0, c0 - pc0),
                (slice(r0, r1), slice(c0, c1)),
            )


def sample_pixels(
    r: Rasters,
    code: int,
    per_class: int,
    windows: list[int],
    rng: np.random.Generator,
    chunk_px: int = 2048,
    classes: tuple[int, ...] = (0, 1, 2),
) -> tuple[np.ndarray, np.ndarray]:
    """Features and labels of up to per_class random labelled pixels of each class in a split."""
    m = (r.split == code) & (r.labels != IGNORE)
    counts = {c: int(((r.labels == c) & m).sum()) for c in classes}
    keep_p = {c: min(1.0, per_class / max(counts[c], 1)) for c in classes}
    pad = max(windows)
    xs, ys = [], []
    for padded, (dr, dc), core in chunks(r.grid.shape, chunk_px, pad):
        mc = m[core]
        if not mc.any():
            continue
        lab = r.labels[core]
        p = np.zeros(lab.shape, dtype=np.float32)
        for c in classes:
            p[lab == c] = keep_p[c]
        pick = mc & (rng.random(lab.shape) < p)
        if not pick.any():
            continue
        f = pixel_features(r.image[(slice(None), *padded)], windows)
        h, w = lab.shape
        f = f[:, dr : dr + h, dc : dc + w]
        xs.append(f[:, pick].T)
        ys.append(lab[pick])
    return np.concatenate(xs), np.concatenate(ys)


def as_float(img: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """uint8 RGBN to standardised float32 using the training-region band stats."""
    mean = np.asarray(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.asarray(stats["std"], dtype=np.float32)[:, None, None]
    return (img.astype(np.float32) / 255.0 - mean) / std

"""Resample the aerial imagery onto the segmentation grid.

The MassGIS tiles are JPEG 2000 inside zips. They are read through GDAL's /vsizip/ at the
target resolution (the JP2 decoder reads a reduced resolution level directly), so the 15 cm
tiles are never unpacked. The result is one compressed GeoTIFF mosaic, 4 bands (RGBN) uint8,
with a mask band where no tile covers the grid.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds

from src.models.segmentation.config import Grid

log = logging.getLogger("stoa.segmentation")


def jp2_path(zip_path: Path) -> str:
    """The GDAL path of the .jp2 inside a MassGIS zip."""
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".jp2"))
    return f"/vsizip/{zip_path}/{member}"


def tiles_bounds(paths: list[str]) -> tuple[float, float, float, float]:
    xs0, ys0, xs1, ys1 = [], [], [], []
    for p in paths:
        with rasterio.open(p) as src:
            b = src.bounds
        xs0.append(b.left)
        ys0.append(b.bottom)
        xs1.append(b.right)
        ys1.append(b.top)
    return min(xs0), min(ys0), max(xs1), max(ys1)


def read_on_grid(path: str, grid: Grid, bands: int = 4) -> tuple[np.ndarray, tuple]:
    """Read one tile onto the part of the grid it covers.

    Returns the array (bands, h, w) and the grid slice (rows, cols) it fills. Tiles aligned to
    the grid are read with a decimated read (fast); others are reprojected.
    """
    with rasterio.open(path) as src:
        b = src.bounds
        left, right = max(b.left, grid.x0), min(b.right, grid.bounds[2])
        bottom, top = max(b.bottom, grid.bounds[1]), min(b.top, grid.y0)
        r0 = round((grid.y0 - top) / grid.res)
        r1 = round((grid.y0 - bottom) / grid.res)
        c0 = round((left - grid.x0) / grid.res)
        c1 = round((right - grid.x0) / grid.res)
        out_shape = (bands, r1 - r0, c1 - c0)
        aligned = src.crs.to_epsg() == grid.crs and abs(src.transform.e) <= grid.res
        if aligned:
            window = from_bounds(left, bottom, right, top, transform=src.transform)
            arr = src.read(
                list(range(1, bands + 1)),
                window=window,
                out_shape=out_shape,
                resampling=Resampling.average,
            )
        else:
            arr = np.zeros(out_shape, dtype=np.uint8)
            sub = Grid(left, top, grid.res, c1 - c0, r1 - r0, grid.crs)
            for i in range(bands):
                reproject(
                    rasterio.band(src, i + 1),
                    arr[i],
                    dst_transform=sub.transform,
                    dst_crs=f"EPSG:{grid.crs}",
                    resampling=Resampling.average,
                )
    return arr, (slice(r0, r1), slice(c0, c1))


def build_mosaic(paths: list[str], grid: Grid, dest: Path) -> Path:
    """Write the tiles onto the grid as a deflate-compressed GeoTIFF with an internal mask."""
    img = np.zeros((4, *grid.shape), dtype=np.uint8)
    valid = np.zeros(grid.shape, dtype=bool)
    for p in paths:
        arr, (rs, cs) = read_on_grid(p, grid)
        img[:, rs, cs] = arr
        valid[rs, cs] = True
        log.info("mosaic: %s", p.rsplit("/", 1)[-1])
    write_raster(dest, img, grid, mask=valid)
    return dest


def write_raster(
    dest: Path,
    arr: np.ndarray,
    grid: Grid,
    mask: np.ndarray | None = None,
    nodata: float | None = None,
) -> Path:
    """Write a (bands, h, w) or (h, w) array on the grid as a tiled, compressed GeoTIFF."""
    if arr.ndim == 2:
        arr = arr[None]
    dest.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": arr.shape[0],
        "dtype": arr.dtype.name,
        "crs": f"EPSG:{grid.crs}",
        "transform": grid.transform,
        "compress": "deflate",
        "predictor": 2 if arr.dtype.kind in "ui" else 3,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "BIGTIFF": "IF_SAFER",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    tmp = dest.with_suffix(".tmp.tif")
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(tmp, "w", **profile) as dst,
    ):
        dst.write(arr)
        if mask is not None:
            dst.write_mask(mask.astype(np.uint8) * 255)
    tmp.replace(dest)
    return dest


def read_raster(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """All bands and the validity mask (True where data) of a raster written by write_raster."""
    with rasterio.open(path) as src:
        arr = src.read()
        mask = src.read_masks(1) > 0
    return arr, mask


def naip_on_grid(path: Path, grid: Grid, dest: Path) -> Path:
    """Reproject the NAIP clip onto the grid (bilinear); outside its footprint is masked."""
    out = np.zeros((4, *grid.shape), dtype=np.uint8)
    with rasterio.open(path) as src:
        for i in range(4):
            reproject(
                rasterio.band(src, i + 1),
                out[i],
                dst_transform=grid.transform,
                dst_crs=f"EPSG:{grid.crs}",
                resampling=Resampling.bilinear,
                dst_nodata=0,
            )
    valid = out.max(axis=0) > 0
    write_raster(dest, out, grid, mask=valid)
    return dest

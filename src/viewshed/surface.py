"""The surface rays march over: bare ground from the DEM with building tops burned in.

The DEM is warped onto a grid in the site's metric CRS (`surface.resolution_m`, 1 m by
default), with its voids filled from the nearest valid ground. Each building footprint is then
burned at its top elevation, the highest where footprints overlap. Two kinds of height source
(`configs/viewshed.yaml` `surface.sites`):

- absolute tops in the DEM's own datum (`top_is_absolute`; a footprint layer that gives each
  stacked tier's top elevation), burned as they are;
- a roof and a ground elevation (`base_field`, with `scale` for feet), whose difference is set
  on the DEM's own ground under the footprint, so the two sources' vertical datums never mix.

Trees are left out (plan step 2). The ground raster is kept beside the surface: eye and face
heights are measured from the ground, not from roofs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from affine import Affine
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy import ndimage

from src.ingest.common import REPO_ROOT


def viewshed_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or REPO_ROOT / "configs" / "viewshed.yaml") as f:
        return yaml.safe_load(f)


@dataclass
class Surface:
    ground: np.ndarray  # bare ground, float32 (H, W)
    surface: np.ndarray  # ground with building tops, float32 (H, W)
    transform: Affine  # north-up, metres
    crs: int
    buildings: gpd.GeoDataFrame  # footprints in the box: top_m, height_m, solid, face

    def sample(self, raster: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Bilinear values of `raster` at world points (NaN off the grid)."""
        t = self.transform
        col = (np.asarray(x, float) - t.c) / t.a - 0.5
        row = (np.asarray(y, float) - t.f) / t.e - 0.5
        out = ndimage.map_coordinates(
            raster, [row, col], order=1, mode="constant", cval=np.nan
        )
        return out.astype(np.float64)

    def ground_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.sample(self.ground, x, y)


def metric_bounds(
    bbox: list[float] | tuple[float, ...], crs: int, pad_m: float = 0.0
) -> tuple[float, float, float, float]:
    """A WGS84 box (lon_min, lat_min, lon_max, lat_max) in the site's CRS, padded."""
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", f"EPSG:{crs}", *bbox)
    return x0 - pad_m, y0 - pad_m, x1 + pad_m, y1 + pad_m


def grid(
    bounds: tuple[float, float, float, float], res: float
) -> tuple[Affine, int, int]:
    """The transform and (height, width) of a north-up grid covering `bounds`."""
    x0, y0, x1, y1 = bounds
    x0, y0 = np.floor(x0 / res) * res, np.floor(y0 / res) * res
    w = int(np.ceil((x1 - x0) / res))
    h = int(np.ceil((y1 - y0) / res))
    return Affine(res, 0, x0, 0, -res, y0 + h * res), h, w


def fill_nearest(a: np.ndarray) -> np.ndarray:
    """NaN cells take the value of the nearest valid cell."""
    bad = ~np.isfinite(a)
    if not bad.any():
        return a
    if bad.all():
        raise ValueError("the DEM has no valid ground in this box")
    idx = ndimage.distance_transform_edt(
        bad, return_distances=False, return_indices=True
    )
    return a[tuple(idx)]


def ground_raster(
    dem_path: Path,
    transform: Affine,
    shape: tuple[int, int],
    crs: int,
    nodata: float | None,
    min_valid: float | None = None,
) -> tuple[np.ndarray, float]:
    """The DEM warped bilinearly onto the grid, voids and pits below `min_valid` filled.
    Returns (ground, share filled)."""
    out = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.open(dem_path) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=out,
            src_nodata=nodata if nodata is not None else src.nodata,
            dst_transform=transform,
            dst_crs=f"EPSG:{crs}",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    if min_valid is not None:
        out[out < min_valid] = np.nan
    filled = float((~np.isfinite(out)).mean())
    return fill_nearest(out).astype(np.float32), filled


def building_tops(
    spec: dict[str, Any],
    raw_dir: Path,
    crs: int,
    bounds: tuple[float, float, float, float],
    ground_at: Any,
) -> gpd.GeoDataFrame:
    """Footprints in `bounds` with their top elevation (top_m), height above the ground
    (height_m), and whether they block sight (solid) and carry storefronts (face)."""
    path = raw_dir / spec["buildings"]
    x0, y0, x1, y1 = bounds
    wgs = transform_bounds(f"EPSG:{crs}", "EPSG:4326", x0, y0, x1, y1)
    b = gpd.read_file(path, bbox=wgs).to_crs(crs)
    b = b[b.geometry.notna() & ~b.geometry.is_empty].reset_index(drop=True)
    scale = float(spec.get("scale", 1.0))
    top = pd.to_numeric(b[spec["top_field"]], errors="coerce") * scale
    c = b.geometry.representative_point()
    ground = ground_at(c.x.to_numpy(), c.y.to_numpy())
    if spec.get("top_is_absolute", True):
        top_m = top.to_numpy()
    else:
        base = pd.to_numeric(b[spec["base_field"]], errors="coerce") * scale
        top_m = ground + (top - base).to_numpy()
    kinds = b[spec["type_field"]] if "type_field" in spec else None
    solid = (
        kinds.isin(spec["solid_types"]).to_numpy()
        if kinds is not None and "solid_types" in spec
        else np.ones(len(b), bool)
    )
    face = (
        kinds.isin(spec["face_types"]).to_numpy()
        if kinds is not None and "face_types" in spec
        else np.ones(len(b), bool)
    )
    out = gpd.GeoDataFrame(
        {
            "top_m": top_m.astype(float),
            "height_m": (top_m - ground).astype(float),
            "solid": solid,
            "face": face,
        },
        geometry=b.geometry.to_numpy(),
        crs=crs,
    )
    return out[np.isfinite(out["top_m"])].reset_index(drop=True)


def burn(
    ground: np.ndarray, transform: Affine, buildings: gpd.GeoDataFrame
) -> np.ndarray:
    """Ground with each solid footprint raised to its top (the highest where they overlap)."""
    solid = buildings[buildings["solid"]].sort_values("top_m")
    if solid.empty:
        return ground.copy()
    # rasterize keeps the last shape drawn on a cell, so drawing low to high keeps the max.
    tops = rasterize(
        zip(solid.geometry, solid["top_m"]),
        out_shape=ground.shape,
        transform=transform,
        fill=np.nan,
        dtype="float32",
    )
    return np.where(np.isfinite(tops), np.maximum(tops, ground), ground).astype(
        np.float32
    )


def build_surface(
    site: str,
    bounds: tuple[float, float, float, float],
    crs: int,
    cfg: dict[str, Any] | None = None,
    raw_dir: Path | None = None,
) -> tuple[Surface, dict[str, Any]]:
    """The surface for a box in the site's CRS, and stats for the run's metadata."""
    cfg = cfg or viewshed_config()
    spec = cfg["surface"]["sites"][site]
    raw_dir = raw_dir or REPO_ROOT / "data" / "raw"
    res = float(cfg["surface"]["resolution_m"])
    transform, h, w = grid(bounds, res)
    ground, filled = ground_raster(
        raw_dir / spec["dem"],
        transform,
        (h, w),
        crs,
        spec.get("dem_nodata"),
        spec.get("dem_min_valid"),
    )
    s = Surface(ground, ground, transform, crs, gpd.GeoDataFrame())
    buildings = building_tops(spec, raw_dir, crs, bounds, s.ground_at)
    surface = burn(ground, transform, buildings)
    stats = {
        "shape": [h, w],
        "resolution_m": res,
        "ground_filled_share": round(filled, 4),
        "buildings": len(buildings),
        "solid": int(buildings["solid"].sum()),
        "building_cells_share": round(float((surface > ground + 0.5).mean()), 4),
        "median_height_m": round(float(buildings["height_m"].median()), 1)
        if len(buildings)
        else None,
    }
    return Surface(ground, surface, transform, crs, buildings), stats

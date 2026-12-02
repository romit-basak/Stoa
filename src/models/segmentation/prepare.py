"""Build the segmentation inputs for a site: imagery mosaic, OSM labels and block splits.

Usage: python -m src.models.segmentation.prepare [--site neu_boston] [--naip] [--force]

Writes to data/interim/segmentation/<site>/: grid.json, mosaic.tif (RGBN uint8 at res_m),
osm_ways.parquet, labels.tif, blocks.parquet, split.tif, split_stats.json, and naip.tif with
--naip. Steps whose output exists are skipped unless --force.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import geopandas as gpd
import numpy as np
from rasterio.warp import transform_bounds

from src.ingest.common import setup_logging
from src.models.segmentation import imagery, labels, splits
from src.models.segmentation.config import (
    PATH,
    ROAD,
    Grid,
    Paths,
    imagery_zips,
    load_config,
    resolve,
    site_cfg,
    site_paths,
)

log = logging.getLogger("stoa.segmentation")


def grid_for(cfg: dict[str, Any], tile_paths: list[str]) -> Grid:
    bounds = imagery.tiles_bounds(tile_paths)
    return Grid.covering(bounds, cfg["res_m"], cfg["crs"])


def path_length_by_split(
    ways: gpd.GeoDataFrame, blocks: gpd.GeoDataFrame
) -> dict[str, dict[str, float]]:
    """Metres of labelled path (and of informal path) inside each split's blocks."""
    paths = ways[(ways.label_class == "path") & (ways.geom_kind == "line")]
    out = {}
    for name in ("train", "val", "test"):
        area = blocks[blocks.split == name].union_all()
        clipped = paths.geometry.intersection(area)
        out[name] = {
            "path_m": float(clipped.length.sum()),
            "informal_m": float(clipped[paths.is_informal.to_numpy()].length.sum()),
            "informal_ways": int(
                (clipped[paths.is_informal.to_numpy()].length > 1).sum()
            ),
            "blocks": int((blocks.split == name).sum()),
        }
    return out


def prepare(
    cfg: dict[str, Any],
    site: str | None = None,
    naip: bool = False,
    force: bool = False,
) -> Paths:
    scfg = site_cfg(cfg, site)
    paths = site_paths(cfg, site)
    paths.interim.mkdir(parents=True, exist_ok=True)
    tiles = [imagery.jp2_path(z) for z in imagery_zips(scfg)]
    if not tiles:
        raise FileNotFoundError(f"no imagery matches {scfg['imagery_globs']}")
    grid = grid_for(cfg, tiles)
    paths.grid_json.write_text(json.dumps(grid.to_json(), indent=2))
    log.info(
        "grid %d x %d at %.2f m over %d tiles",
        grid.width,
        grid.height,
        grid.res,
        len(tiles),
    )

    t = time.time()
    if force or not paths.mosaic.exists():
        imagery.build_mosaic(tiles, grid, paths.mosaic)
        log.info("mosaic written in %.0f s", time.time() - t)
    _, valid = imagery.read_raster(paths.mosaic)

    if naip and (force or not paths.naip.exists()):
        imagery.naip_on_grid(resolve(scfg["naip"]), grid, paths.naip)

    if force or not paths.ways.exists():
        t = time.time()
        bbox = transform_bounds(f"EPSG:{grid.crs}", "EPSG:4326", *grid.bounds)
        ways = labels.read_osm_ways(resolve(scfg["pbf"]), bbox, cfg["labels"], grid.crs)
        ways.to_parquet(paths.ways)
        log.info("%d OSM ways in %.0f s", len(ways), time.time() - t)
    ways = gpd.read_parquet(paths.ways)

    if force or not paths.labels.exists():
        lab = labels.rasterize_labels(ways, grid, cfg["labels"])
        imagery.write_raster(paths.labels, lab, grid)
    else:
        lab = imagery.read_raster(paths.labels)[0][0]

    core = scfg.get("test_core_bbox")
    core_bounds = (
        transform_bounds("EPSG:4326", f"EPSG:{grid.crs}", *core) if core else None
    )
    blocks = splits.assign_blocks(grid, valid, cfg["split"], core_bounds)
    split = splits.split_raster(grid, blocks, valid, cfg["split"])
    for code, name in splits.NAMES.items():
        m = split == code
        log.info(
            "%s: %.2f km2, path px %.2f%%, road px %.2f%%",
            name,
            m.sum() * grid.res**2 / 1e6,
            100 * (lab[m] == PATH).mean() if m.any() else 0,
            100 * (lab[m] == ROAD).mean() if m.any() else 0,
        )
    blocks.to_parquet(paths.blocks)
    imagery.write_raster(paths.split, split, grid)
    stats = {
        "grid": grid.to_json(),
        "tiles": [t.rsplit("/", 1)[-1] for t in tiles],
        "area_km2": {
            name: float((split == code).sum() * grid.res**2 / 1e6)
            for code, name in splits.NAMES.items()
        },
        "buffer_km2": float((split == 255).sum() * grid.res**2 / 1e6),
        "label_share": {
            name: {
                "path": float((lab[split == code] == PATH).mean()),
                "road": float((lab[split == code] == ROAD).mean()),
                "ignore": float((lab[split == code] == 255).mean()),
            }
            for code, name in splits.NAMES.items()
        },
        "osm": path_length_by_split(ways, blocks),
    }
    (paths.interim / "split_stats.json").write_text(json.dumps(stats, indent=2))
    log.info("split stats: %s", json.dumps(stats["osm"]))
    return paths


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--naip", action="store_true", help="also put NAIP on the grid")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    np.seterr(invalid="ignore")
    prepare(load_config(), args.site, naip=args.naip, force=args.force)


if __name__ == "__main__":
    main()

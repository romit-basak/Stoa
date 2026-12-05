"""Download ESA WorldCover 10 m tiles and clip to the site bbox.

Usage: python -m src.ingest.worldcover [--site melbourne]

A bbox can span several 3 x 3 degree tiles; their parts are merged into one clip. Sites drawn
as a box (src/sites) read only the window they need from each tile over HTTP (the tiles are
Cloud Optimized GeoTIFFs), so a small box doesn't download whole tiles.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import rasterio
from rasterio.merge import merge

from src.ingest.common import (
    download,
    load_config,
    log,
    raw_dir,
    record,
    setup_logging,
)

SOURCE = "worldcover"
# GDAL settings for reading remote tiles by range request.
REMOTE_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


def tile_names(bbox) -> list[str]:
    """WorldCover tiles a bbox touches: 3 x 3 degrees, named by lower-left corner (N42W072)."""
    lon_min, lat_min, lon_max, lat_max = bbox
    names = []
    # A box ending exactly on a tile edge doesn't need the tile beyond it.
    for lat in range(3 * math.floor(lat_min / 3), math.ceil(lat_max), 3):
        for lon in range(3 * math.floor(lon_min / 3), math.ceil(lon_max), 3):
            ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
            names.append(f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}")
    return names


def clip_tiles(sources: list[str | Path], bbox, dest: Path) -> None:
    """The part of bbox each tile covers, merged into one GeoTIFF (tiles share one grid)."""
    with rasterio.Env(**REMOTE_ENV):
        opened = [rasterio.open(s) for s in sources]
        try:
            data, transform = merge(opened, bounds=tuple(bbox))
            profile = opened[0].profile | {
                "driver": "GTiff",
                "height": data.shape[1],
                "width": data.shape[2],
                "transform": transform,
                "compress": "deflate",
            }
        finally:
            for s in opened:
                s.close()
    for key in ("blockxsize", "blockysize", "tiled", "interleave"):
        profile.pop(key, None)
    with rasterio.open(dest, "w", **profile) as dst:
        dst.write(data)


def run(
    site: str, cfg: dict[str, Any] | None = None, remote: bool | None = None
) -> Path:
    """Clip the site's tiles to its bbox. Returns the clip's path.

    remote: read windows over HTTP instead of downloading tiles (default: the site's
    `worldcover_remote` setting, which drawn boxes set).
    """
    cfg = cfg or load_config()
    wc = cfg["worldcover"]
    s = cfg["sites"][site]
    bbox = s["bbox"]
    remote = s.get("worldcover_remote", False) if remote is None else remote
    out = raw_dir(cfg, SOURCE)
    urls = [wc["url_template"].format(tile=t) for t in wc["tiles"][site]]

    if remote:
        sources = [f"/vsicurl/{u}" for u in urls]
    else:
        sources = []
        for url in urls:
            tile_path = out / url.rsplit("/", 1)[-1]
            download(url, tile_path)
            record(out, tile_path, url, license="CC-BY-4.0")
            sources.append(tile_path)

    clip_path = out / f"{site}_worldcover_2021.tif"
    clip_tiles(sources, bbox, clip_path)
    log.info("clipped %d tile(s) to %s", len(sources), clip_path.name)
    record(
        out,
        clip_path,
        urls[0],
        derived_from=[str(p).rsplit("/", 1)[-1] for p in sources],
        bbox=bbox,
        license="CC-BY-4.0",
    )
    return clip_path


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="melbourne")
    args = ap.parse_args()
    run(args.site)


if __name__ == "__main__":
    main()

"""Terrain for a site: GA 5 m LiDAR DEM clip (primary) plus 30 m global tiles for comparison.

Usage: python -m src.ingest.dem [--site melbourne|neu_boston]

US sites get a USGS 3DEP 1 m clip from the ImageServer instead. Sites drawn as a box elsewhere
(src/sites) get SRTM 1 arc-second tiles, clipped to the site bbox (`srtm`).

FABDEM is deliberately absent (CC BY-NC-SA). Vicmap 1 m / Greater Melbourne LiDAR 2017-18 are
licensed or CC BY-NC, so they are not pulled either. See docs/data_cards/dem.md.
"""

from __future__ import annotations

import argparse
import gzip
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

import rasterio
from pyproj import Transformer
from rasterio.merge import merge

from src.ingest.common import download, load_config, raw_dir, record, setup_logging

SOURCE = "dem"


def tiles(
    xmin: float, ymin: float, width: int, height: int, res: float, max_px: int
) -> list[tuple[float, float, int, int, float]]:
    """(xmin, ymin, width, height, res) of each tile, none wider or taller than max_px."""
    out = []
    for y0 in range(0, height, max_px):
        for x0 in range(0, width, max_px):
            w, h = min(max_px, width - x0), min(max_px, height - y0)
            out.append((xmin + x0 * res, ymin + y0 * res, w, h, res))
    return out


def usgs_params(
    xmin: float, ymin: float, width: int, height: int, res: float, epsg: int
) -> dict:
    """ImageServer export of a clip whose pixels are exactly res metres."""
    return {
        "bbox": f"{xmin},{ymin},{xmin + width * res},{ymin + height * res}",
        "bboxSR": epsg,
        "imageSR": epsg,
        "size": f"{width},{height}",
        "format": "tiff",
        "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }


def mosaic(paths: list[Path], dest: Path) -> None:
    """Merge tiles that share a grid into one GeoTIFF."""
    sources = [rasterio.open(p) for p in paths]
    try:
        data, transform = merge(sources)
        meta = sources[0].meta | {
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": transform,
        }
    finally:
        for s in sources:
            s.close()
    with rasterio.open(dest, "w", **meta) as dst:
        dst.write(data)


def srtm_tiles(bbox) -> list[str]:
    """Names of the 1 x 1 degree SRTM tiles a bbox touches (lower-left corner, N48E002)."""
    lon_min, lat_min, lon_max, lat_max = bbox
    names = []
    # A box ending exactly on a degree line doesn't need the tile beyond it.
    for lat in range(math.floor(lat_min), math.ceil(lat_max)):
        for lon in range(math.floor(lon_min), math.ceil(lon_max)):
            ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
            names.append(f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}")
    return names


def srtm_url(template: str, tile: str) -> str:
    return template.format(lat=tile[:3], tile=tile)


def clip(paths: list[Path], bbox, dest: Path) -> None:
    """Merge rasters on one grid and keep the part inside bbox (in their CRS) as a GeoTIFF."""
    sources = [rasterio.open(p) for p in paths]
    try:
        data, transform = merge(sources, bounds=tuple(bbox))
        meta = sources[0].meta | {
            "driver": "GTiff",
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": transform,
            "compress": "deflate",
        }
    finally:
        for s in sources:
            s.close()
    with rasterio.open(dest, "w", **meta) as dst:
        dst.write(data)


def fetch_srtm(bbox, dest: Path, template: str, fetch=download) -> list[str]:
    """SRTM 1 arc-second tiles for bbox, merged and clipped to it at dest. Returns the URLs."""
    urls = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for tile in srtm_tiles(bbox):
            url = srtm_url(template, tile)
            gz = Path(tmp) / f"{tile}.hgt.gz"
            fetch(url, gz)
            # GDAL's SRTM driver reads the grid from the file name, so keep it.
            hgt = Path(tmp) / f"{tile}.hgt"
            with gzip.open(gz) as f, open(hgt, "wb") as g:
                shutil.copyfileobj(f, g)
            paths.append(hgt)
            urls.append(url)
        clip(paths, bbox, dest)
    return urls


def dem_path(cfg: dict[str, Any], site: str) -> Path:
    """Where src.ingest.dem writes the site's DEM (as the surroundings stage names it)."""
    s = cfg["sites"][site]
    source = s.get("dem", {}).get("source")
    name = {
        "ga_5m": f"{site}_ga_lidar_5m.tif",
        "usgs_3dep": f"{site}_usgs_3dep_{s.get('dem', {}).get('res_m', 1.0):g}m.tif",
        "srtm": f"{site}_srtm_1arcsec.tif",
    }[source]
    return raw_dir(cfg, SOURCE) / name


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="melbourne")
    args = ap.parse_args()
    run(args.site)


def run(site_name: str, cfg: dict[str, Any] | None = None) -> Path:
    """Fetch the site's DEM (and any comparison tiles). Returns the DEM's path."""
    cfg = cfg or load_config()
    dem = cfg["dem"]
    site = cfg["sites"][site_name]
    lon_min, lat_min, lon_max, lat_max = site["bbox"]
    out = raw_dir(cfg, SOURCE)

    source = site.get("dem", {}).get("source")
    if source == "ga_5m":
        res = dem["ga_5m_res_deg"]
        params = {
            "service": "WCS",
            "version": "1.0.0",
            "request": "GetCoverage",
            "coverage": "1",
            "crs": "EPSG:4283",
            "bbox": f"{lon_min},{lat_min},{lon_max},{lat_max}",
            "resx": res,
            "resy": res,
            "format": "GeoTIFF",
        }
        dest = out / f"{site_name}_ga_lidar_5m.tif"
        download(dem["ga_5m_wcs"], dest, params=params)
        record(out, dest, dem["ga_5m_wcs"], params=params, license="CC-BY-4.0")
    elif source == "usgs_3dep":
        # USGS 3DEP clip in the site's UTM zone, sized so pixels are exactly res metres.
        epsg = site["utm_epsg"]
        to_utm = Transformer.from_crs(4326, epsg, always_xy=True)
        xmin, ymin, xmax, ymax = to_utm.transform_bounds(
            lon_min, lat_min, lon_max, lat_max
        )
        res = site["dem"]["res_m"]
        width, height = math.ceil((xmax - xmin) / res), math.ceil((ymax - ymin) / res)
        dest = out / f"{site_name}_usgs_3dep_{res:g}m.tif"
        parts = tiles(xmin, ymin, width, height, res, dem.get("usgs_max_px", 2500))
        params = usgs_params(xmin, ymin, width, height, res, epsg)
        if len(parts) == 1:
            download(dem["usgs_3dep_imageserver"], dest, params=params)
        else:
            # The service refuses big exports (HTTP 500), so a large clip comes in tiles.
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for i, part in enumerate(parts):
                    path = Path(tmp) / f"tile_{i}.tif"
                    download(
                        dem["usgs_3dep_imageserver"],
                        path,
                        params=usgs_params(*part, epsg),
                    )
                    paths.append(path)
                mosaic(paths, dest)
            params = {"tiles": len(parts), **params}
        record(
            out,
            dest,
            dem["usgs_3dep_imageserver"],
            params=params,
            license="public domain (USGS)",
        )
    elif source == "srtm":
        dest = out / f"{site_name}_srtm_1arcsec.tif"
        urls = fetch_srtm(site["bbox"], dest, dem["srtm_skadi"])
        record(
            out, dest, urls[0], tiles=urls, bbox=site["bbox"], license="public domain"
        )
    else:
        raise SystemExit(
            f"sites.{site_name}.dem.source in configs/data.yaml is {source!r}: "
            "set it to ga_5m (Australia), usgs_3dep (US) or srtm"
        )

    for name, url in dem["global_tiles"].get(site_name, {}).items():
        dest = (
            out / url.rsplit("/", 1)[-1]
        )  # keep tile names; GDAL's SRTM driver needs them
        download(url, dest)
        lic = (
            "Copernicus DEM licence (free, attribution)"
            if "copernicus" in name
            else "public domain"
        )
        record(out, dest, url, license=lic)
    return dest


if __name__ == "__main__":
    main()

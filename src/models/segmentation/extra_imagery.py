"""Pull extra MassGIS 2025 tiles for segmentation training and evaluation.

Usage: python -m src.models.segmentation.extra_imagery [--area <area>]

Same dataset as the site imagery (src/ingest/imagery.py): MassGIS 2025 leaf-off, 15 cm, public
domain. The tile names and the destination come from configs/segmentation.yaml
(`sites.<area>.extra_tiles`, `sites.<area>.extra_dir`); the default area is `extra_area`.
Each zip is recorded in the destination's MANIFEST.json the way the ingest records its own.
Requests carry a generic User-Agent.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import geopandas as gpd

from src.ingest import common
from src.ingest.common import download, load_config, record, setup_logging
from src.models.segmentation.config import load_config as load_seg_config
from src.models.segmentation.config import resolve

GENERIC_USER_AGENT = "stoa-segmentation/0.1"
LICENSE = (
    "public domain (MassGIS FAQ); credit MassGIS (Bureau of Geographic Information), "
    "Commonwealth of Massachusetts EOTSS"
)


def tile_urls(index_zip: Path, names: list[str]) -> dict[str, str]:
    """Download URL of each named tile, from the MassGIS tile index."""
    index = gpd.read_file(f"zip://{index_zip}")
    url_col = next(c for c in index.columns if c.upper() == "URL")
    rows = index[index["TILE_NAME"].isin(names)]
    missing = sorted(set(names) - set(rows["TILE_NAME"]))
    if missing:
        raise KeyError(f"tiles not in the index: {missing}")
    return dict(zip(rows["TILE_NAME"], rows[url_col]))


def pull(area: str) -> list[Path]:
    scfg = load_seg_config()["sites"][area]
    out = resolve(scfg["extra_dir"])
    out.mkdir(parents=True, exist_ok=True)
    index_zip = resolve(scfg["tile_index"])
    common.USER_AGENT = GENERIC_USER_AGENT  # download() reads it per request
    paths = []
    for url in tile_urls(index_zip, scfg["extra_tiles"]).values():
        dest = out / url.rsplit("/", 1)[-1]
        if not dest.exists():
            download(url, dest, timeout=1800)
        with zipfile.ZipFile(dest) as z:
            members = z.namelist()
        record(out, dest, url, members=members, license=LICENSE)
        paths.append(dest)
    return paths


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--area")
    args = ap.parse_args()
    load_config()  # fails early if the data config is missing
    pull(args.area or load_seg_config()["extra_area"])


if __name__ == "__main__":
    main()

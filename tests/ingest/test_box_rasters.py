"""Rasters for drawn boxes: WorldCover clips across tiles, SRTM tile names and clips."""

import gzip

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.ingest import dem, worldcover


def tile(path, west, north, value, size=30, res=0.1, dtype="uint8", driver="GTiff"):
    """A size x size raster in EPSG:4326 filled with value."""
    with rasterio.open(
        path,
        "w",
        driver=driver,
        height=size,
        width=size,
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(west, north, res, res),
    ) as dst:
        dst.write(np.full((1, size, size), value, dtype=dtype))
    return path


def test_worldcover_tile_names():
    assert worldcover.tile_names([-71.1, 42.3, -71.0, 42.4]) == ["N42W072"]
    assert worldcover.tile_names([144.9, -37.9, 145.0, -37.8]) == ["S39E144"]
    assert worldcover.tile_names([-0.01, 51.4, 0.01, 51.5]) == ["N51W003", "N51E000"]
    assert worldcover.tile_names([-71.1, 44.99, -71.0, 45.01]) == [
        "N42W072",
        "N45W072",
    ]


def test_worldcover_clip_keeps_every_tile(tmp_path):
    # Two neighbouring 3 x 3 degree tiles; a bbox over their edge keeps both halves.
    west = tile(tmp_path / "a.tif", 0.0, 48.0, 10)
    east = tile(tmp_path / "b.tif", 3.0, 48.0, 50)
    dest = tmp_path / "clip.tif"
    worldcover.clip_tiles([west, east], (2.0, 46.0, 4.0, 47.0), dest)
    with rasterio.open(dest) as src:
        data = src.read(1)
        assert src.bounds == pytest.approx((2.0, 46.0, 4.0, 47.0))
    assert data.shape == (10, 20)
    assert (data[:, :10] == 10).all() and (data[:, 10:] == 50).all()


def test_worldcover_run_reads_remote_tiles_by_window(tmp_path, monkeypatch):
    seen = {}
    cfg = {
        "raw_dir": str(tmp_path),
        "worldcover": {
            "url_template": "https://x.invalid/{tile}.tif",
            "tiles": {"s": ["T"]},
        },
        "sites": {"s": {"bbox": [1, 2, 3, 4], "worldcover_remote": True}},
    }
    monkeypatch.setattr(worldcover, "raw_dir", lambda cfg, source: tmp_path)
    monkeypatch.setattr(
        worldcover, "clip_tiles", lambda s, b, d: seen.update(sources=s, dest=d)
    )
    monkeypatch.setattr(worldcover, "record", lambda *a, **k: None)
    monkeypatch.setattr(
        worldcover, "download", lambda *a, **k: pytest.fail("downloaded a whole tile")
    )
    worldcover.run("s", cfg)
    assert seen["sources"] == ["/vsicurl/https://x.invalid/T.tif"]
    assert seen["dest"].name == "s_worldcover_2021.tif"


def test_srtm_tile_names_and_urls():
    assert dem.srtm_tiles([2.34, 48.85, 2.35, 48.86]) == ["N48E002"]
    assert dem.srtm_tiles([139.69, 35.65, 139.71, 35.67]) == ["N35E139"]
    assert dem.srtm_tiles([144.9, -37.9, 145.1, -37.8]) == ["S38E144", "S38E145"]
    assert dem.srtm_tiles([-71.1, 42.3, -71.0, 42.4]) == ["N42W072"]
    assert dem.srtm_tiles([-0.1, -0.1, 0.1, 0.1]) == [
        "S01W001",
        "S01E000",
        "N00W001",
        "N00E000",
    ]
    template = "https://elevation-tiles-prod.s3.amazonaws.com/skadi/{lat}/{tile}.hgt.gz"
    assert (
        dem.srtm_url(template, "S38E144")
        == "https://elevation-tiles-prod.s3.amazonaws.com/skadi/S38/S38E144.hgt.gz"
    )


def test_srtm_tiles_are_unzipped_merged_and_clipped(tmp_path):
    # Stand-in tiles as GeoTIFFs: the clip reads whatever GDAL opens.
    tiles = {
        "N48E002": tile(tmp_path / "w.tif", 2.0, 49.0, 100, size=10, dtype="int16"),
        "N48E003": tile(tmp_path / "e.tif", 3.0, 49.0, 200, size=10, dtype="int16"),
    }

    def fetch(url, dest):
        name = url.rsplit("/", 1)[-1].split(".")[0]
        with gzip.open(dest, "wb") as f:
            f.write(tiles[name].read_bytes())

    out = tmp_path / "dem.tif"
    urls = dem.fetch_srtm(
        (2.5, 48.2, 3.5, 48.8), out, "https://x/{lat}/{tile}.hgt.gz", fetch
    )
    assert urls == ["https://x/N48/N48E002.hgt.gz", "https://x/N48/N48E003.hgt.gz"]
    with rasterio.open(out) as src:
        data = src.read(1)
        assert src.bounds == pytest.approx((2.5, 48.2, 3.5, 48.8))
    assert set(np.unique(data)) == {100, 200}

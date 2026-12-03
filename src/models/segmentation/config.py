"""Settings, paths and the shared raster grid for path segmentation."""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from affine import Affine

from src.ingest.common import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "segmentation.yaml"

BACKGROUND, PATH, ROAD, IGNORE = 0, 1, 2, 255
CLASS_NAMES = ("background", "path", "road")

# Split raster codes.
OUTSIDE, TRAIN, VAL, TEST, BUFFER = 0, 1, 2, 3, 255
SPLIT_CODES = {"train": TRAIN, "val": VAL, "test": TEST}


def load_config(path: Path = CONFIG) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


@dataclass(frozen=True)
class Grid:
    """A north-up raster grid: origin at the top-left corner, square pixels of res metres."""

    x0: float
    y0: float
    res: float
    width: int
    height: int
    crs: int

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0.0, self.x0, 0.0, -self.res, self.y0)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.x0,
            self.y0 - self.height * self.res,
            self.x0 + self.width * self.res,
            self.y0,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    def rowcol(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel row and column of map coordinates (floored)."""
        col = np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        row = np.floor((self.y0 - np.asarray(y)) / self.res).astype(np.int64)
        return row, col

    def to_json(self) -> dict[str, Any]:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "res": self.res,
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Grid:
        return cls(**d)

    @classmethod
    def covering(
        cls, bounds: tuple[float, float, float, float], res: float, crs: int
    ) -> Grid:
        """The smallest grid snapped to multiples of res that covers bounds."""
        xmin = np.floor(bounds[0] / res) * res
        ymax = np.ceil(bounds[3] / res) * res
        width = int(np.ceil((bounds[2] - xmin) / res - 1e-9))
        height = int(np.ceil((ymax - bounds[1]) / res - 1e-9))
        return cls(float(xmin), float(ymax), res, width, height, crs)


@dataclass(frozen=True)
class Paths:
    """Where one site's segmentation inputs and outputs live."""

    site: str
    interim: Path
    models: Path
    processed: Path

    @property
    def mosaic(self) -> Path:
        return self.interim / "mosaic.tif"

    @property
    def naip(self) -> Path:
        return self.interim / "naip.tif"

    @property
    def labels(self) -> Path:
        return self.interim / "labels.tif"

    @property
    def split(self) -> Path:
        return self.interim / "split.tif"

    @property
    def blocks(self) -> Path:
        return self.interim / "blocks.parquet"

    @property
    def ways(self) -> Path:
        return self.interim / "osm_ways.parquet"

    @property
    def grid_json(self) -> Path:
        return self.interim / "grid.json"

    @property
    def predictions(self) -> Path:
        return self.interim / "predictions"

    @property
    def results(self) -> Path:
        return self.interim / "results"

    @property
    def detected(self) -> Path:
        return self.processed / "detected_paths.parquet"

    def grid(self) -> Grid:
        return Grid.from_json(json.loads(self.grid_json.read_text()))


def site_paths(cfg: dict[str, Any], site: str | None = None) -> Paths:
    site = site or cfg["site"]
    return Paths(
        site=site,
        interim=REPO_ROOT / cfg["interim_dir"] / site,
        models=REPO_ROOT / cfg["models_dir"] / site,
        processed=REPO_ROOT / cfg["processed_dir"] / site,
    )


def site_cfg(cfg: dict[str, Any], site: str | None = None) -> dict[str, Any]:
    return cfg["sites"][site or cfg["site"]]


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def imagery_zips(scfg: dict[str, Any]) -> list[Path]:
    """Every imagery zip the site's globs match, sorted by name."""
    found: set[Path] = set()
    for pattern in scfg["imagery_globs"]:
        found.update(Path(p) for p in glob.glob(str(resolve(pattern))))
    return sorted(found, key=lambda p: p.name)

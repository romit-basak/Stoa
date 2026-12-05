"""Shared helpers for the feature pipeline: config, site settings, paths and run metadata."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
import yaml

from src.ingest.common import REPO_ROOT, load_config, merge_generated

log = logging.getLogger("stoa.features")


def load_features_config(path: Path | None = None) -> dict[str, Any]:
    """configs/features.yaml, plus the generated sites (only when reading the default file)."""
    with open(path or REPO_ROOT / "configs" / "features.yaml") as f:
        cfg = yaml.safe_load(f)
    return cfg if path else merge_generated(cfg, "features")


def config_hash(cfg: dict[str, Any]) -> str:
    """Short hash of a config dict, stored with outputs so a run can be traced to its settings."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


@dataclass(frozen=True)
class Site:
    name: str
    # lon_min, lat_min, lon_max, lat_max (WGS84)
    bbox: tuple[float, float, float, float]
    crs: int  # projected CRS in metres
    timezone: str
    interim: Path  # data/interim/osm/<site>
    processed: Path  # data/processed/features/<site>
    pbf: Path

    @property
    def graph_dir(self) -> Path:
        return self.interim / "graph"


def site_settings(
    name: str,
    data_cfg: dict[str, Any] | None = None,
    feat_cfg: dict[str, Any] | None = None,
) -> Site:
    data_cfg = data_cfg or load_config()
    feat_cfg = feat_cfg or load_features_config()
    s = data_cfg["sites"][name]
    return Site(
        name=name,
        bbox=tuple(s["bbox"]),
        crs=feat_cfg["sites"][name]["crs"],
        timezone=s["timezone"],
        interim=REPO_ROOT / feat_cfg["interim_dir"] / "osm" / name,
        processed=REPO_ROOT / feat_cfg["processed_dir"] / "features" / name,
        pbf=REPO_ROOT / data_cfg["raw_dir"] / "osm" / f"{name}.osm.pbf",
    )


def feature_mask(site: Site, feat_cfg: dict[str, Any]) -> tuple[Any, float] | None:
    """(shapes, radius_m) where a site needs features only near some shapes, else None.

    NYC's transfer test needs features only at its count locations, not across the city, so
    its build is clipped around them (`sites.<site>.feature_mask` in configs/features.yaml,
    `points`: a file under data/raw). A site drawn as a box (src/sites) gives the box itself
    (`bbox`: lon_min, lat_min, lon_max, lat_max) or an outline (`polygon`: [[lon, lat], ...]),
    with a radius of 0 unless `radius_m` says otherwise.
    """
    spec = feat_cfg["sites"][site.name].get("feature_mask")
    if not spec:
        return None
    if "points" in spec:
        data_cfg = load_config()
        shapes = gpd.read_file(REPO_ROOT / data_cfg["raw_dir"] / spec["points"])
    elif "bbox" in spec:
        shapes = gpd.GeoDataFrame(geometry=[shapely.box(*spec["bbox"])], crs=4326)
    elif "polygon" in spec:
        shapes = gpd.GeoDataFrame(geometry=[shapely.Polygon(spec["polygon"])], crs=4326)
    else:
        raise ValueError(
            f"sites.{site.name}.feature_mask needs `points`, `bbox` or `polygon`"
        )
    return shapes.to_crs(site.crs), float(spec.get("radius_m", 0))


def clip_area(site: Site, feat_cfg: dict[str, Any]) -> Any:
    """The area a masked site is built over: the mask plus the largest metric radius.

    Any shortest path of up to r metres that passes a segment stays within r of it, so metrics
    of segments inside the mask are exact on a graph clipped this far out.
    """
    mask = feature_mask(site, feat_cfg)
    if mask is None:
        return None
    shapes, radius = mask
    margin = radius + max(feat_cfg["network_metrics"]["radii_m"]) + 100
    return shapes.buffer(margin).union_all()


def in_feature_mask(edges: Any, site: Site, feat_cfg: dict[str, Any]) -> np.ndarray:
    """True for segments within the mask's radius of a mask shape (everywhere without one)."""
    mask = feature_mask(site, feat_cfg)
    if mask is None:
        return np.ones(len(edges), dtype=bool)
    shapes, radius = mask
    return edges.geometry.dwithin(shapes.geometry.union_all(), radius).to_numpy()


def write_parquet(gdf: Any, path: Path) -> Path:
    """Write a (Geo)DataFrame to Parquet, creating the folder. GeoDataFrames become GeoParquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(gdf, gpd.GeoDataFrame):
        gdf.to_parquet(path, index=False, schema_version="1.0.0")
    else:
        gdf.to_parquet(path, index=False)
    log.info("wrote %s (%d rows)", path.relative_to(REPO_ROOT), len(gdf))
    return path


def write_meta(path: Path, **meta: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n")


def pbf_sha256(site: Site) -> str | None:
    """SHA-256 of the site's extract as recorded by src.ingest.osm (None if not recorded)."""
    manifest = site.pbf.parent / "MANIFEST.json"
    if not manifest.exists():
        return None
    entry = json.loads(manifest.read_text()).get(site.pbf.name, {})
    return entry.get("sha256")


def tag_matcher(rules: list[str]):
    """Return f(tags) -> bool for rules like "amenity=cafe" or "shop=*"."""
    parsed = [r.split("=", 1) for r in rules]

    def match(tags: dict[str, str]) -> bool:
        for key, value in parsed:
            v = tags.get(key)
            if v is not None and (value == "*" or v == value):
                return True
        return False

    return match

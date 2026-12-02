"""Weak labels for path segmentation, rasterized from OSM ways.

Every way with a highway tag (and every parking or pedestrian area) inside the imagery extent
is sorted into one of:

- path: footways (sidewalks, crossings, traffic islands and plain footways), path, pedestrian,
  steps, track, bridleway, and cycleways where foot access is tagged;
- road: the carriageway of road types, plus parking areas;
- ignore: ways hidden from above (tunnels, covered, indoor, layer < 0), cycleways without foot
  access, and pedestrian areas (walkable, but not paths);
- skip: everything else (corridors, elevators, proposed ways).

Each line is drawn at a width per type (or its own `width` tag) with an ignore band around it,
since OSM lines are often a metre or two off the imagery. Roads also get an ignore strip on
each side where unmapped sidewalks may run. These labels are noisy: unmapped paths appear as
background, so a correct detection of one counts against the model in pixel metrics. The
evaluation is designed around that (src/models/segmentation/evaluate.py).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import osmium
from rasterio.features import rasterize
from shapely.geometry import LineString, Polygon

from src.models.segmentation.config import IGNORE, PATH, ROAD, Grid

log = logging.getLogger("stoa.segmentation")

KEEP_TAGS = (
    "highway",
    "footway",
    "surface",
    "informal",
    "tunnel",
    "covered",
    "indoor",
    "layer",
    "foot",
    "bicycle",
    "segregated",
    "area",
    "area:highway",
    "amenity",
    "parking",
    "width",
    "service",
    "bridge",
    "name",
)

_NUMBER = re.compile(r"^\s*([0-9]+(?:[.,][0-9]+)?)")


def parse_width(value: str | None) -> float | None:
    """Metres from an OSM width tag ('2', '2.5 m', "6'"), or None if unparseable."""
    if not isinstance(value, str) or not value:
        return None
    m = _NUMBER.match(value)
    if not m:
        return None
    w = float(m.group(1).replace(",", "."))
    if "'" in value or "ft" in value:
        w *= 0.3048
    return w


def _layer(value: str | None) -> float:
    try:
        return float(value) if value is not None else 0.0
    except ValueError:
        return 0.0


def is_hidden(tags: dict[str, str], hcfg: dict[str, Any]) -> bool:
    """True for ways that can't be seen from above."""
    for key, visible in (
        ("tunnel", hcfg["tunnel_values_visible"]),
        ("covered", hcfg["covered_values_visible"]),
        ("indoor", hcfg["indoor_values_visible"]),
    ):
        v = tags.get(key)
        if v is not None and v not in visible:
            return True
    return _layer(tags.get("layer")) < 0


def classify(
    tags: dict[str, str], closed: bool, lcfg: dict[str, Any]
) -> tuple[str, str]:
    """(label class, type) of one OSM way.

    Label class is path, road, ignore or skip. Type is the key used for widths and for recall by
    type: sidewalk, crossing, footway, path, steps, ..., a road type, parking or ped_area.
    """
    hw = tags.get("highway")
    area_hw = tags.get("area:highway")
    if closed and tags.get("amenity") == "parking":
        # Garages and underground car parks don't look like a parking surface from above.
        if tags.get("parking") in ("underground", "multi-storey", "rooftop"):
            return "skip", "parking"
        return "road", "parking"
    if area_hw or (closed and tags.get("area") == "yes" and hw):
        kind = area_hw or hw
        if kind in lcfg["road_width_m"]:
            return "road", "road_area"
        return ("ignore" if lcfg["ignore_pedestrian_areas"] else "skip"), "ped_area"
    if hw is None or hw in lcfg["hidden"]["exclude_highway"]:
        return "skip", hw or ""
    if hw == "footway":
        sub = tags.get("footway")
        ptype = sub if sub in lcfg["path_width_m"] else "footway"
    elif hw == "cycleway":
        foot_ok = (
            tags.get("foot") in lcfg["cycleway_foot_values"] or "segregated" in tags
        )
        ptype = "cycleway"
        if not foot_ok:
            return "ignore", ptype
    else:
        ptype = hw
    if ptype in lcfg["path_width_m"]:
        cls = "path"
    elif hw in lcfg["road_width_m"]:
        cls = "road"
    else:
        return "skip", hw
    if is_hidden(tags, lcfg["hidden"]):
        return "ignore", ptype
    return cls, ptype


def is_informal(tags: dict[str, str], icfg: dict[str, Any]) -> bool:
    """Known informal path: informal=yes, or a path type with an unpaved surface."""
    if tags.get("informal") == "yes":
        return True
    return (
        tags.get("highway") in icfg["highway"]
        and tags.get("surface") in icfg["surfaces"]
    )


def width_of(cls: str, ptype: str, tags: dict[str, str], lcfg: dict[str, Any]) -> float:
    table = lcfg["path_width_m"] if cls == "path" else lcfg["road_width_m"]
    default = table.get(ptype, table.get(tags.get("highway", ""), 2.0))
    w = parse_width(tags.get("width"))
    lo, hi = lcfg["width_range_m"]
    return w if w is not None and lo <= w <= hi else float(default)


def read_osm_ways(
    pbf: Path, bbox: tuple[float, float, float, float], lcfg: dict[str, Any], crs: int
) -> gpd.GeoDataFrame:
    """Classified OSM ways with at least one node inside bbox (WGS84), in the grid CRS."""
    rows = []
    fp = (
        osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    )
    for w in fp:
        tags = {k: v for k, v in w.tags}
        if not (
            "highway" in tags
            or "area:highway" in tags
            or tags.get("amenity") == "parking"
        ):
            continue
        coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(coords) < 2 or not any(
            bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3] for x, y in coords
        ):
            continue
        closed = len(coords) >= 4 and w.nodes[0].ref == w.nodes[-1].ref
        cls, ptype = classify(tags, closed, lcfg)
        if cls == "skip":
            continue
        polygon = ptype in ("parking", "road_area", "ped_area")
        geom = Polygon(coords) if polygon else LineString(coords)
        kind = "road" if ptype in lcfg["road_width_m"] else "path"
        width = 0.0 if polygon else width_of(kind, ptype, tags, lcfg)
        rows.append(
            {
                "way_id": w.id,
                "label_class": cls,
                "ptype": ptype,
                "geom_kind": "area" if polygon else "line",
                "is_informal": cls == "path" and is_informal(tags, lcfg["informal"]),
                "width_m": width,
                **{k.replace(":", "_"): tags.get(k) for k in KEEP_TAGS},
                "geometry": geom,
            }
        )
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326).to_crs(crs)
    gdf.loc[~gdf.geometry.is_valid, "geometry"] = gdf.loc[
        ~gdf.geometry.is_valid, "geometry"
    ].buffer(0)
    return gdf


def _burn(arr: np.ndarray, geoms, value: int, grid: Grid) -> None:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return
    rasterize(
        ((g, value) for g in geoms),
        out=arr,
        transform=grid.transform,
        all_touched=False,
    )


def rasterize_labels(
    ways: gpd.GeoDataFrame, grid: Grid, lcfg: dict[str, Any]
) -> np.ndarray:
    """The label raster (uint8): 0 background, 1 path, 2 road, 255 ignore.

    Later layers overwrite earlier ones, so a mapped path wins over a road's side strip and the
    road under a crossing.
    """
    out = np.zeros(grid.shape, dtype=np.uint8)
    edge = lcfg["ignore_edge_m"]
    side = lcfg["road_side_ignore_m"]
    lines = ways[ways.geom_kind == "line"]
    areas = ways[ways.geom_kind == "area"]
    roads = lines[lines.label_class == "road"]
    paths = lines[lines.label_class == "path"]
    ignored = lines[lines.label_class == "ignore"]

    half = roads.width_m.to_numpy() / 2
    _burn(out, roads.geometry.buffer(half + max(side, edge)), IGNORE, grid)
    _burn(out, roads.geometry.buffer(half), ROAD, grid)
    road_areas = areas[areas.label_class == "road"]
    _burn(
        out,
        road_areas.geometry.buffer(edge).difference(road_areas.geometry),
        IGNORE,
        grid,
    )
    _burn(out, road_areas.geometry, ROAD, grid)
    _burn(out, areas[areas.label_class == "ignore"].geometry, IGNORE, grid)
    _burn(
        out,
        ignored.geometry.buffer(ignored.width_m.to_numpy() / 2 + edge),
        IGNORE,
        grid,
    )

    half = paths.width_m.to_numpy() / 2
    _burn(out, paths.geometry.buffer(half + edge), IGNORE, grid)
    _burn(out, paths.geometry.buffer(np.maximum(half, grid.res)), PATH, grid)
    return out

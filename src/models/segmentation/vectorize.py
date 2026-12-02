"""Turn a path-probability map into candidate path lines that OSM doesn't have.

Usage: python -m src.models.segmentation.vectorize [--site neu_boston] [--model NAME]

Steps (thresholds in configs/segmentation.yaml, `vectorize`):

1. threshold the path probability (the model's val-chosen threshold unless set);
2. remove everything within `existing_buffer_m` of a mapped way (graph edges and every OSM way
   used for labels, roads at their full width) and inside mapped road or parking areas;
3. open, close and drop blobs under `min_area_px`;
4. skeletonize each blob, trace the skeleton into lines, prune short spurs and merge;
5. simplify, keep lines of at least `min_length_m`, and snap each end to the nearest graph node
   within `snap_m` (else to the nearest edge, else leave it free).

Writes <processed>/<site>/detected_paths.parquet in the graph's CRS: one row per candidate with
id, geometry, length, mean probability, snapped endpoints, the split of the block it lies in,
model version and imagery date. These are candidates for a planner to confirm, never edges of
the default graph.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from scipy import ndimage
from shapely import STRtree, line_merge
from shapely.geometry import LineString, MultiLineString, Point
from skimage.morphology import disk as sk_disk
from skimage.morphology import remove_small_objects, skeletonize

from src.ingest.common import REPO_ROOT, setup_logging
from src.models.segmentation import imagery
from src.models.segmentation.config import (
    Grid,
    load_config,
    resolve,
    site_cfg,
    site_paths,
)

log = logging.getLogger("stoa.segmentation")

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def existing_mask(
    grid: Grid, ways: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, buffer_m: float
) -> np.ndarray:
    """True within buffer_m of any mapped way or graph edge, and inside mapped areas."""
    shapes = []
    lines = ways[ways.geom_kind == "line"]
    shapes += list(lines.geometry.buffer(lines.width_m.to_numpy() / 2 + buffer_m))
    areas = ways[ways.geom_kind == "area"]
    shapes += list(areas.geometry)
    shapes += list(edges.to_crs(grid.crs).geometry.buffer(buffer_m))
    out = np.zeros(grid.shape, dtype=np.uint8)
    rasterize(
        ((g, 1) for g in shapes if g is not None and not g.is_empty),
        out=out,
        transform=grid.transform,
    )
    return out.astype(bool)


def clean(binary: np.ndarray, vcfg: dict[str, Any]) -> np.ndarray:
    m = binary
    if vcfg["open_radius_px"]:
        m = ndimage.binary_opening(m, sk_disk(vcfg["open_radius_px"]))
    if vcfg["close_radius_px"]:
        m = ndimage.binary_closing(m, sk_disk(vcfg["close_radius_px"]))
    return remove_small_objects(m, max_size=vcfg["min_area_px"])


def trace_skeleton(skel: np.ndarray) -> list[list[tuple[int, int]]]:
    """Branches of a skeleton as pixel paths between junctions and ends (8-connected)."""
    pts = set(zip(*np.nonzero(skel)))
    if not pts:
        return []

    def nbrs(p):
        return [
            (p[0] + dy, p[1] + dx)
            for dy, dx in _NEIGHBOURS
            if (p[0] + dy, p[1] + dx) in pts
        ]

    degree = {p: len(nbrs(p)) for p in pts}
    nodes = {p for p, d in degree.items() if d != 2}
    seen: set[frozenset] = set()
    branches = []
    for start in sorted(nodes):
        for n in nbrs(start):
            if frozenset((start, n)) in seen:
                continue
            path, prev, cur = [start, n], start, n
            seen.add(frozenset((start, n)))
            while cur not in nodes:
                nxt = [
                    q
                    for q in nbrs(cur)
                    if q != prev and frozenset((cur, q)) not in seen
                ]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                seen.add(frozenset((prev, cur)))
                path.append(cur)
            branches.append(path)
    # Loops without any junction or end.
    left = pts - {p for b in branches for p in b}
    while left:
        start = min(left)
        path, prev, cur = [start], None, start
        while True:
            nxt = [q for q in nbrs(cur) if q != prev and q in left and q not in path]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        path.append(start)
        branches.append(path)
        left -= set(path)
    return branches


def skeleton_lines(
    mask: np.ndarray, grid: Grid, spur_m: float, simplify_m: float
) -> list[LineString]:
    """Merged skeleton lines of every blob in mask, in map coordinates."""
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = np.pad(lab[sl] == k, 1)
        skel = skeletonize(sub)
        branches = trace_skeleton(skel)
        r0, c0 = sl[0].start - 1, sl[1].start - 1
        segs = []
        ends = {}
        for b in branches:
            for p in (b[0], b[-1]):
                ends[p] = ends.get(p, 0) + 1
        for b in branches:
            coords = [
                (
                    grid.x0 + (c0 + c + 0.5) * grid.res,
                    grid.y0 - (r0 + r + 0.5) * grid.res,
                )
                for r, c in b
            ]
            if len(coords) < 2:
                continue
            line = LineString(coords)
            is_spur = ends[b[0]] == 1 or ends[b[-1]] == 1
            if is_spur and line.length < spur_m and len(branches) > 1:
                continue
            segs.append(line)
        if not segs:
            continue
        merged = line_merge(MultiLineString(segs))
        parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
        out += [p.simplify(simplify_m) for p in parts]
    return out


def candidate_id(line: LineString, prefix: str) -> str:
    """Stable id from the geometry rounded to 0.5 m: the same line always gets the same id."""
    coords = np.round(np.asarray(line.coords) * 2) / 2
    return f"{prefix}-{hashlib.sha256(coords.tobytes()).hexdigest()[:10]}"


def mean_along(line: LineString, p: np.ndarray, grid: Grid, step: float = 0.5) -> float:
    n = max(int(line.length / step), 2)
    pts = [line.interpolate(d) for d in np.linspace(0, line.length, n)]
    rows, cols = grid.rowcol(np.array([q.x for q in pts]), np.array([q.y for q in pts]))
    rows = np.clip(rows, 0, grid.height - 1)
    cols = np.clip(cols, 0, grid.width - 1)
    return float(p[rows, cols].mean() / 255)


def snap_ends(
    line: LineString,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    node_tree: STRtree,
    edge_tree: STRtree,
    snap_m: float,
) -> tuple[LineString, dict[str, Any]]:
    """Extend each end of line to the nearest node (or edge) within snap_m."""
    coords = list(line.coords)
    info: dict[str, Any] = {}
    for end, idx in (("u", 0), ("v", -1)):
        pt = Point(coords[idx])
        node_id, edge_id, target = None, None, None
        i = node_tree.query_nearest(pt, max_distance=snap_m)
        if len(i):
            node_id = int(nodes["node_id"].iloc[i[0]])
            target = nodes.geometry.iloc[i[0]]
        else:
            j = edge_tree.query_nearest(pt, max_distance=snap_m)
            if len(j):
                e = edges.geometry.iloc[j[0]]
                edge_id = str(edges["segment_id"].iloc[j[0]])
                target = e.interpolate(e.project(pt))
        if target is not None:
            if idx == 0:
                coords.insert(0, (target.x, target.y))
            else:
                coords.append((target.x, target.y))
        info[f"{end}_node"] = node_id
        info[f"{end}_edge"] = edge_id
        info[f"{end}_snapped"] = target is not None
    return LineString(coords), info


def vectorize(
    cfg: dict[str, Any], site: str | None, model: str, threshold: float | None = None
) -> gpd.GeoDataFrame:
    vcfg, acfg = cfg["vectorize"], cfg["augment"]
    paths = site_paths(cfg, site)
    scfg = site_cfg(cfg, site)
    grid = paths.grid()
    probs, pmask = imagery.read_raster(paths.predictions / f"{model}.tif")
    p_path = probs[0]
    if threshold is None:
        threshold = vcfg["threshold"]
    if threshold is None:
        res = json.loads((paths.results / f"{model}_test.json").read_text())
        threshold = res["threshold"]
    ways = gpd.read_parquet(paths.ways)
    graph_dir = resolve(scfg["graph_dir"])
    edges = gpd.read_parquet(graph_dir / "edges.parquet")
    nodes = gpd.read_parquet(graph_dir / "nodes.parquet")
    binary = (p_path >= round(threshold * 255)) & pmask
    binary &= ~existing_mask(grid, ways, edges, vcfg["existing_buffer_m"])
    road = imagery.read_raster(paths.labels)[0][0] == 2
    binary &= ~road
    binary = clean(binary, vcfg)
    lines = skeleton_lines(binary, grid, spur_m=3.0, simplify_m=vcfg["simplify_m"])
    lines = [ln for ln in lines if ln.length >= vcfg["min_length_m"]]
    log.info("%d lines of >= %.0f m before snapping", len(lines), vcfg["min_length_m"])

    gcrs = edges.crs
    lines_g = gpd.GeoSeries(lines, crs=grid.crs).to_crs(gcrs)
    node_tree, edge_tree = STRtree(list(nodes.geometry)), STRtree(list(edges.geometry))
    blocks = gpd.read_parquet(paths.blocks).to_crs(gcrs)
    model_version = model_version_of(paths, model)
    rows = []
    for line, line_grid in zip(lines_g, lines):
        snapped, info = snap_ends(
            line, nodes, edges, node_tree, edge_tree, vcfg["snap_m"]
        )
        rows.append(
            {
                "candidate_id": candidate_id(snapped, acfg["id_prefix"]),
                "length_m": snapped.length,
                "mean_probability": mean_along(line_grid, p_path, grid),
                **info,
                "model_version": model_version,
                "imagery": scfg["imagery_name"],
                "imagery_date": scfg["imagery_date"],
                "threshold": threshold,
                "geometry": snapped,
            }
        )
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=gcrs)
    if out.empty:
        return out
    # Keep candidates inside the graph's extent (snapping needs the graph) and record splits.
    hull = edges.union_all().convex_hull
    out = out[out.intersects(hull)].copy()
    cent = gpd.GeoDataFrame(geometry=out.geometry.centroid, crs=gcrs)
    joined = gpd.sjoin(
        cent, blocks[["block_id", "split", "in_core", "geometry"]], how="left"
    )
    joined = joined[~joined.index.duplicated()]
    out["block_id"] = joined["block_id"].to_numpy()
    out["split"] = joined["split"].fillna("outside").to_numpy()
    out["in_core"] = joined["in_core"].fillna(False).astype(bool).to_numpy()
    out = out.sort_values("mean_probability", ascending=False).reset_index(drop=True)
    out = out.drop_duplicates("candidate_id")
    return out


def model_version_of(paths, model: str) -> str:
    """The model name plus a short hash of its weights (or of its prediction metadata)."""
    for p in (paths.models / f"{model}.pt", paths.predictions / f"{model}.json"):
        if p.exists():
            return f"{model}@{hashlib.sha256(p.read_bytes()).hexdigest()[:8]}"
    return model


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--model", default="unet_mosaic_mean")
    ap.add_argument("--threshold", type=float)
    args = ap.parse_args()
    cfg = load_config()
    out = vectorize(cfg, args.site, args.model, args.threshold)
    paths = site_paths(cfg, args.site)
    paths.processed.mkdir(parents=True, exist_ok=True)
    dest = paths.processed / "detected_paths.parquet"
    out.to_parquet(dest)
    by_split = pd.Series(out["split"]).value_counts().to_dict() if len(out) else {}
    log.info(
        "%d candidates (%.0f m) -> %s; by split %s",
        len(out),
        out["length_m"].sum() if len(out) else 0,
        dest.relative_to(REPO_ROOT),
        by_split,
    )


if __name__ == "__main__":
    main()

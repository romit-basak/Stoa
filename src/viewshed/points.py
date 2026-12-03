"""Eye points along the walking segments and face points along building faces.

Eye points sit every `links.eye_spacing_m` along each segment (at least its midpoint), at
`eye_height_m` above the ground, each with the segment's direction there (its drawn direction,
u to v). Eyes on indoor segments, in tunnels or below ground are skipped, and so are eyes that
land inside a building on the surface (an arcade drawn through a footprint).

Face points sit on the outside of building faces. Footprints that carry storefronts are merged
first, so a party wall between two buildings gets none, and their outlines are simplified so a
curved wall becomes a few straight pieces. Along each straight piece at least
`min_face_length_m` long, points go every `face_spacing_m`, `face_offset_m` out from the wall
(off the wall's own pixels) and `face_height_m` above the ground there. Each face point keeps
its wall piece, its outward normal and its nearest segment (the frontage it would face).
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely import STRtree
from shapely.geometry.polygon import orient

from src.viewshed.surface import Surface

# A point this far above the ground on the surface is inside a building.
INSIDE_M = 2.0


def walkable_edges(edges: gpd.GeoDataFrame, skip_indoor: bool) -> np.ndarray:
    """Which segments get eye points: not indoors, not in a tunnel, not below ground."""
    keep = np.ones(len(edges), bool)
    if skip_indoor:
        if "is_indoor" in edges:
            keep &= ~edges["is_indoor"].fillna(False).astype(bool).to_numpy()
        if "tunnel" in edges:
            t = edges["tunnel"].fillna("no").astype(str)
            keep &= t.isin(["no", "", "None"]).to_numpy()
        if "layer" in edges:
            layer = pd.to_numeric(edges["layer"], errors="coerce").fillna(0)
            keep &= (layer >= 0).to_numpy()
    return keep


def eye_points(
    edges: gpd.GeoDataFrame, surface: Surface, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """eye_id, segment_id, x, y, z, tx, ty (unit direction of travel u -> v), and stats."""
    lcfg = cfg["links"]
    spacing = float(lcfg["eye_spacing_m"])
    keep = walkable_edges(edges, lcfg.get("skip_indoor", True))
    e = edges[keep].reset_index(drop=True)
    geoms = e.geometry.to_numpy()
    lengths = shapely.length(geoms)
    n = np.maximum(1, np.floor(lengths / spacing).astype(int))
    rows = np.repeat(np.arange(len(e)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    k = np.arange(len(rows)) - start
    d = (k + 0.5) / np.repeat(n, n) * lengths[rows]
    g = geoms[rows]
    p = shapely.line_interpolate_point(g, d)
    half = np.minimum(0.5, lengths[rows] / 2)
    pa = shapely.line_interpolate_point(g, np.maximum(d - half, 0))
    pb = shapely.line_interpolate_point(g, np.minimum(d + half, lengths[rows]))
    x, y = shapely.get_x(p), shapely.get_y(p)
    tx = shapely.get_x(pb) - shapely.get_x(pa)
    ty = shapely.get_y(pb) - shapely.get_y(pa)
    norm = np.hypot(tx, ty)
    norm[norm == 0] = 1.0
    ground = surface.ground_at(x, y)
    top = surface.sample(surface.surface, x, y)
    inside = top - ground > INSIDE_M
    ok = np.isfinite(ground) & ~inside
    out = pd.DataFrame(
        {
            "segment_id": e["segment_id"].to_numpy()[rows],
            "x": x,
            "y": y,
            "z": ground + float(lcfg["eye_height_m"]),
            "tx": tx / norm,
            "ty": ty / norm,
        }
    )[ok].reset_index(drop=True)
    out.insert(0, "eye_id", np.arange(len(out), dtype=np.int32))
    stats = {
        "segments": len(edges),
        "segments_skipped_indoor_tunnel": int((~keep).sum()),
        "eyes": len(out),
        "eyes_inside_buildings": int(inside.sum()),
    }
    return out, stats


def face_points(
    surface: Surface,
    edges: gpd.GeoDataFrame,
    area: tuple[float, float, float, float],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Face points in `area` (site CRS box): face_point_id, wall_id, x, y, z, nx, ny (outward
    unit normal), normal_deg (compass bearing it faces), segment_id and segment_dist_m (the
    nearest segment), building_height_m."""
    lcfg = cfg["links"]
    b = surface.buildings
    fb = b[b["face"]]
    if fb.empty:
        return pd.DataFrame(), {"face_points": 0}
    merged = shapely.union_all(shapely.make_valid(fb.geometry.to_numpy()))
    merged = shapely.simplify(merged, float(lcfg["simplify_m"]))
    polys = [
        orient(p, 1.0)
        for p in shapely.get_parts(merged)
        if isinstance(p, shapely.Polygon) and not p.is_empty
    ]
    spacing = float(lcfg["face_spacing_m"])
    min_len = float(lcfg["min_face_length_m"])
    offset = float(lcfg["face_offset_m"])
    xs, ys, nxs, nys, walls = [], [], [], [], []
    wall = 0
    for poly in polys:
        c = np.asarray(poly.exterior.coords)[:, :2]
        a, bb = c[:-1], c[1:]
        vec = bb - a
        length = np.hypot(vec[:, 0], vec[:, 1])
        for i in np.flatnonzero(length >= min_len):
            m = max(1, round(length[i] / spacing))
            t = (np.arange(m) + 0.5) / m
            u = vec[i] / length[i]
            # Exteriors run counter-clockwise, so the outside is on the right.
            nx, ny = u[1], -u[0]
            pts = a[i] + t[:, None] * vec[i]
            xs.append(pts[:, 0] + nx * offset)
            ys.append(pts[:, 1] + ny * offset)
            nxs.append(np.full(m, nx))
            nys.append(np.full(m, ny))
            walls.append(np.full(m, wall))
            wall += 1
    if not xs:
        return pd.DataFrame(), {"face_points": 0}
    x, y = np.concatenate(xs), np.concatenate(ys)
    nx, ny = np.concatenate(nxs), np.concatenate(nys)
    wall_id = np.concatenate(walls)
    x0, y0, x1, y1 = area
    in_area = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    ground = surface.ground_at(x, y)
    top = surface.sample(surface.surface, x, y)
    # A face point inside another building faces a gap narrower than the offset.
    open_air = np.isfinite(ground) & (top - ground <= INSIDE_M)
    keep = in_area & open_air
    x, y, nx, ny, wall_id, ground = (v[keep] for v in (x, y, nx, ny, wall_id, ground))
    pts = shapely.points(x, y)
    # The building each face belongs to: the footprint just behind it.
    behind = shapely.points(x - nx * (offset + 0.5), y - ny * (offset + 0.5))
    btree = STRtree(fb.geometry.to_numpy())
    bi = btree.nearest(behind)
    height = fb["height_m"].to_numpy()[bi]
    # The nearest segment it faces (as the closure engine joins an entrance to a path).
    walk = edges[walkable_edges(edges, cfg["links"].get("skip_indoor", True))]
    walk = walk.reset_index(drop=True)
    etree = STRtree(walk.geometry.to_numpy())
    (fi, ei), dist = etree.query_nearest(
        pts,
        max_distance=float(lcfg["cutoff_m"]),
        return_distance=True,
        all_matches=False,
    )
    seg = np.full(len(pts), None, dtype=object)
    seg_d = np.full(len(pts), np.nan)
    seg[fi] = walk["segment_id"].to_numpy()[ei]
    seg_d[fi] = dist
    has_seg = pd.notna(seg)
    normal_deg = (np.degrees(np.arctan2(nx, ny)) + 360) % 360
    out = pd.DataFrame(
        {
            "wall_id": wall_id.astype(np.int32),
            "x": x,
            "y": y,
            "z": ground + float(lcfg["face_height_m"]),
            "nx": nx,
            "ny": ny,
            "normal_deg": normal_deg.round(1),
            "segment_id": seg,
            "segment_dist_m": seg_d,
            "building_height_m": height.astype(float),
        }
    )[has_seg].reset_index(drop=True)
    out.insert(0, "face_point_id", np.arange(len(out), dtype=np.int32))
    stats = {
        "walls": int(wall),
        "face_points_sampled": len(keep),
        "face_points_outside_area": int((~in_area).sum()),
        "face_points_in_gaps": int((in_area & ~open_air).sum()),
        "face_points_no_segment": int((~has_seg).sum()),
        "face_points": len(out),
    }
    return out, stats

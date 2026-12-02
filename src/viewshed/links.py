"""Which segments see which face points: the visibility links table for one area of a site.

    python -m src.viewshed.links --area <area>      # an area in configs/viewshed.yaml `areas`

Every eye point (src/viewshed/points.py) is paired with every face point within `cutoff_m`
that it stands in front of (the face's outward side), and all pairs are ray cast in batches
(`visible_mask_multi`, src/viewshed/engine.py) on the surface (src/viewshed/surface.py). Eyes
come from segments up to the cutoff outside the area, so a face near the area's edge still
gets all the segments that see it.

Writes <links.out_dir>/<area>/:
- face_points.parquet: one row per face point (position, outward normal, nearest segment,
  height of its building, lon/lat);
- eye_points.parquet: one row per eye point (segment, position, direction of travel);
- eye_links.parquet: one row per visible (eye, face) pair: distance, the angle between the
  eye's direction of travel and the line to the face (`ahead_deg`, 0 = straight ahead for
  someone walking the segment's drawn direction, 180 = straight ahead the other way) and the
  angle between the line of sight and the face's normal (`incidence_deg`);
- visibility_links.parquet: the same per (segment, face point), with the weights exposure
  uses (src/viewshed/exposure.py segment_links);
- links_meta.json: settings, counts and timings.

The eye-level table lets the weights be recomputed with other settings (the case study's
sensitivity runs) without casting again.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.features.common import load_features_config
from src.ingest.common import REPO_ROOT
from src.viewshed import exposure
from src.viewshed.points import eye_points, face_points
from src.viewshed.surface import build_surface, metric_bounds, viewshed_config

log = logging.getLogger("stoa.viewshed")


def candidate_pairs(
    eyes: pd.DataFrame, faces: pd.DataFrame, cutoff: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eye row, face row, distance) for pairs within the cutoff with the eye in front of
    the face, sorted by distance so each batch marches rays of similar length."""
    te = cKDTree(eyes[["x", "y"]].to_numpy())
    tf_ = cKDTree(faces[["x", "y"]].to_numpy())
    sp = te.sparse_distance_matrix(tf_, cutoff, output_type="ndarray")
    i, j, d = sp["i"].astype(np.int64), sp["j"].astype(np.int64), sp["v"]
    dx = eyes["x"].to_numpy()[i] - faces["x"].to_numpy()[j]
    dy = eyes["y"].to_numpy()[i] - faces["y"].to_numpy()[j]
    front = dx * faces["nx"].to_numpy()[j] + dy * faces["ny"].to_numpy()[j] > 0
    i, j, d = i[front], j[front], d[front]
    order = np.argsort(d, kind="stable")
    return i[order], j[order], d[order]


def cast(
    scene: Any,
    eyes: pd.DataFrame,
    faces: pd.DataFrame,
    i: np.ndarray,
    j: np.ndarray,
    batch: int,
) -> np.ndarray:
    """Visibility of each (eye i, face j) pair, in batches of `batch` rays."""
    eye_xyz = eyes[["x", "y", "z"]].to_numpy()
    face_xyz = faces[["x", "y", "z"]].to_numpy()
    vis = np.zeros(len(i), dtype=bool)
    for s in range(0, len(i), batch):
        ii, jj = i[s : s + batch], j[s : s + batch]
        # Each ray gets its own "eye" row so visible_mask_multi's index is the identity.
        vis[s : s + batch] = scene.visible_mask_multi(
            eye_xyz[ii], face_xyz[jj], np.arange(len(ii))
        )
    return vis


def angles(
    eyes: pd.DataFrame, faces: pd.DataFrame, i: np.ndarray, j: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(ahead_deg, incidence_deg) for each pair (see the module docstring)."""
    lx = faces["x"].to_numpy()[j] - eyes["x"].to_numpy()[i]
    ly = faces["y"].to_numpy()[j] - eyes["y"].to_numpy()[i]
    norm = np.maximum(np.hypot(lx, ly), 1e-9)
    lx, ly = lx / norm, ly / norm
    cos_ahead = lx * eyes["tx"].to_numpy()[i] + ly * eyes["ty"].to_numpy()[i]
    cos_inc = -(lx * faces["nx"].to_numpy()[j] + ly * faces["ny"].to_numpy()[j])
    return (
        np.degrees(np.arccos(np.clip(cos_ahead, -1, 1))),
        np.degrees(np.arccos(np.clip(cos_inc, -1, 1))),
    )


def build_links(
    area: str,
    cfg: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    edges_path: Path | None = None,
) -> dict[str, Any]:
    from src.viewshed.engine import HeightfieldScene, select_device

    cfg = cfg or viewshed_config()
    acfg = cfg["areas"][area]
    site = acfg["site"]
    crs = int(load_features_config()["sites"][site]["crs"])
    cutoff = float(cfg["links"]["cutoff_m"])
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    area_box = metric_bounds(acfg["bbox"], crs)
    eye_box = metric_bounds(acfg["bbox"], crs, cutoff)
    # The surface reaches a cutoff beyond the farthest eye.
    surface, sstats = build_surface(
        site, metric_bounds(acfg["bbox"], crs, 2 * cutoff + 5), crs, cfg
    )
    timings["surface_s"] = time.perf_counter() - t0

    t = time.perf_counter()
    edges_path = (
        edges_path or REPO_ROOT / "data/interim/osm" / site / "graph/edges.parquet"
    )
    edges = gpd.read_parquet(edges_path).to_crs(crs)
    edges = edges.cx[eye_box[0] : eye_box[2], eye_box[1] : eye_box[3]].reset_index(
        drop=True
    )
    eyes, estats = eye_points(edges, surface, cfg)
    faces, fstats = face_points(surface, edges, area_box, cfg)
    lonlat = gpd.GeoSeries(gpd.points_from_xy(faces["x"], faces["y"]), crs=crs).to_crs(
        4326
    )
    faces["lon"], faces["lat"] = lonlat.x.round(7), lonlat.y.round(7)
    timings["points_s"] = time.perf_counter() - t

    t = time.perf_counter()
    i, j, d = candidate_pairs(eyes, faces, cutoff)
    timings["pairs_s"] = time.perf_counter() - t

    t = time.perf_counter()
    device = select_device(cfg["engine"].get("device"))
    scene = HeightfieldScene(
        surface.surface,
        surface.transform,
        None,
        device,
        step=float(cfg["engine"]["step_m"]),
    )
    vis = cast(scene, eyes, faces, i, j, int(cfg["engine"]["batch_rays"]))
    timings["cast_s"] = time.perf_counter() - t

    i, j, d = i[vis], j[vis], d[vis]
    ahead, inc = angles(eyes, faces, i, j)
    eye_links = pd.DataFrame(
        {
            "eye_id": eyes["eye_id"].to_numpy()[i],
            "face_point_id": faces["face_point_id"].to_numpy()[j],
            "dist_m": d.astype(np.float32),
            "ahead_deg": ahead.astype(np.float32),
            "incidence_deg": inc.astype(np.float32),
        }
    )
    seg_links = exposure.segment_links(eye_links, eyes, cfg["exposure"])

    out = (out_dir or REPO_ROOT / cfg["links"]["out_dir"]) / area
    out.mkdir(parents=True, exist_ok=True)
    faces.to_parquet(out / "face_points.parquet", index=False)
    eyes.to_parquet(out / "eye_points.parquet", index=False)
    eye_links.to_parquet(out / "eye_links.parquet", index=False)
    seg_links.to_parquet(out / "visibility_links.parquet", index=False)
    timings["total_s"] = time.perf_counter() - t0
    meta = {
        "area": area,
        "site": site,
        "crs": crs,
        "bbox": acfg["bbox"],
        "device": str(device),
        "links_settings": cfg["links"],
        "engine_settings": cfg["engine"],
        "exposure_settings": cfg["exposure"],
        "surface": sstats,
        "eyes": estats,
        "faces": fstats,
        "candidate_pairs": len(vis),
        "visible_pairs": int(vis.sum()),
        "segment_links": len(seg_links),
        "faces_seen": int(seg_links["face_point_id"].nunique()),
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "built_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    (out / "links_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    log.info("links for %s: %s", area, json.dumps(meta["timings_s"]))
    return meta


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--area", required=True, help="an area in configs/viewshed.yaml")
    ap.add_argument("--out-dir", default=None, help="default links.out_dir")
    ap.add_argument("--config", default=None, help="default configs/viewshed.yaml")
    args = ap.parse_args()
    cfg = viewshed_config(Path(args.config)) if args.config else None
    meta = build_links(
        args.area, cfg, out_dir=Path(args.out_dir) if args.out_dir else None
    )
    print(
        json.dumps(
            {k: meta[k] for k in ("surface", "eyes", "faces", "timings_s")}, indent=1
        )
    )
    print(
        f"{meta['candidate_pairs']:,} candidate pairs, {meta['visible_pairs']:,} visible, "
        f"{meta['segment_links']:,} segment links"
    )


if __name__ == "__main__":
    main()

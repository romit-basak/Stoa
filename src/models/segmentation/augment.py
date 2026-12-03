"""Build an augmented copy of a site's walking graph with detected candidate paths.

Usage: python -m src.models.segmentation.augment [--site neu_boston] [--min-probability P]
                                                 [--ids seg-... seg-...]

Detected paths are model output that a planner confirms (core rules 4 and 11), so they never
enter the default graph that serving reads. This writes a separate copy to
data/interim/segmentation/<site>/graph_augmented/ (edges.parquet, nodes.parquet):

- every default edge, unchanged, with `source=osm` and `confirmed=true`;
- each candidate as a new edge with `segment_id` = its candidate id (stable: a hash of the
  geometry), `highway=path`, `is_detected=true`, `source=segmentation`, `confirmed=false`;
- where a candidate's end was snapped to the middle of an edge, that edge is replaced by two
  pieces `<segment_id>.<candidate_id>a` and `...b`, so the new path joins the network.

Candidates with a free end keep it as a new dead-end node with a negative id.

The feature pipeline has its own hook for detected paths (`detected_paths.parquet` in the OSM
interim folder, read by src/features/graph.py). Writing that file would put unconfirmed
candidates into the default graph, so this module does not use it.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import substring

from src.features.graph import node_table
from src.ingest.common import REPO_ROOT, setup_logging
from src.models.segmentation.config import load_config, resolve, site_cfg, site_paths

log = logging.getLogger("stoa.segmentation")


def new_node_id(key: str) -> int:
    """A negative node id from a key (OSM node ids are positive), the same for the same key."""
    return -int(hashlib.sha256(key.encode()).hexdigest()[:12], 16) - 1


def split_edge(edge: pd.Series, point: Point, ref: str) -> list[dict[str, Any]]:
    """Two pieces of an edge at the point closest to `point`, joined at a new node."""
    line: LineString = edge.geometry
    d = line.project(point)
    if d <= 0.01 or d >= line.length - 0.01:
        return []
    mid = new_node_id(f"{edge.segment_id}:{ref}")
    pieces = []
    for suffix, (a, b), (u, v) in (
        ("a", (0, d), (edge.u, mid)),
        ("b", (d, line.length), (mid, edge.v)),
    ):
        row = edge.to_dict()
        row.update(
            segment_id=f"{edge.segment_id}.{ref}{suffix}",
            u=u,
            v=v,
            geometry=substring(line, a, b),
        )
        row["length_m"] = row["geometry"].length
        pieces.append(row)
    return pieces


def augmented_graph(
    edges: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    min_probability: float = 0.0,
    ids: list[str] | None = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """(edges, nodes) of the default graph plus the chosen candidates as unconfirmed edges."""
    cands = candidates[candidates.mean_probability >= min_probability]
    if ids is not None:
        cands = cands[cands.candidate_id.isin(ids)]
    cands = cands.to_crs(edges.crs)
    base = edges.copy()
    base["source"] = "osm"
    base["confirmed"] = True
    base["candidate_id"] = None
    by_id = base.set_index("segment_id", drop=False)
    replaced: dict[str, list[dict[str, Any]]] = {}
    new_rows = []
    for c in cands.itertuples():
        coords = list(c.geometry.coords)
        ends = {}
        for end, pt in (("u", coords[0]), ("v", coords[-1])):
            node = getattr(c, f"{end}_node")
            edge_id = getattr(c, f"{end}_edge")
            if node is not None and not pd.isna(node):
                ends[end] = int(node)
            elif (
                edge_id is not None and not pd.isna(edge_id) and edge_id in by_id.index
            ):
                parent = edge_id
                # An edge already split by an earlier candidate: split the piece nearest.
                if parent in replaced:
                    pieces = replaced.pop(parent)
                    near = min(pieces, key=lambda r: r["geometry"].distance(Point(pt)))
                    others = [r for r in pieces if r is not near]
                    sub = split_edge(
                        pd.Series(near), Point(pt), f"{c.candidate_id}{end}"
                    )
                    replaced[parent] = others + (sub or [near])
                    target = sub[0]["v"] if sub else near["u"]
                else:
                    sub = split_edge(
                        by_id.loc[parent], Point(pt), f"{c.candidate_id}{end}"
                    )
                    if sub:
                        replaced[parent] = sub
                        target = sub[0]["v"]
                    else:
                        target = int(by_id.loc[parent].u)
                ends[end] = int(target)
            else:
                ends[end] = new_node_id(f"{c.candidate_id}:{end}")
        new_rows.append(
            {
                "segment_id": c.candidate_id,
                "way_id": -1,
                "k": 0,
                "u": ends["u"],
                "v": ends["v"],
                "highway": "path",
                "geometry": c.geometry,
                "length_m": c.geometry.length,
                "is_detected": True,
                "is_inferred": False,
                "is_area_edge": False,
                "is_crossing": False,
                "is_sidewalk": False,
                "is_steps": False,
                "is_indoor": False,
                "source": "segmentation",
                "confirmed": False,
                "candidate_id": c.candidate_id,
                "detected_probability": c.mean_probability,
                "model_version": c.model_version,
            }
        )
    kept = base[~base.segment_id.isin(replaced)]
    pieces = [r for rows in replaced.values() for r in rows]
    out = gpd.GeoDataFrame(
        pd.concat(
            [kept, pd.DataFrame(pieces), pd.DataFrame(new_rows)], ignore_index=True
        ),
        geometry="geometry",
        crs=edges.crs,
    )
    out["is_detected"] = out["is_detected"].fillna(False).astype(bool)
    out["confirmed"] = out["confirmed"].fillna(True).astype(bool)
    out["source"] = out["source"].fillna("osm")
    nodes, _, _ = node_table(out)
    return out, nodes


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--min-probability", type=float)
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()
    cfg = load_config()
    paths = site_paths(cfg, args.site)
    scfg = site_cfg(cfg, args.site)
    edges = gpd.read_parquet(resolve(scfg["graph_dir"]) / "edges.parquet")
    candidates = gpd.read_parquet(paths.detected)
    min_p = args.min_probability
    if min_p is None:
        min_p = cfg["augment"]["default_min_probability"]
    out, nodes = augmented_graph(edges, candidates, min_p, args.ids)
    dest = paths.interim / "graph_augmented"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest / "edges.parquet")
    nodes.to_parquet(dest / "nodes.parquet")
    added = int((out.source == "segmentation").sum())
    split = int(out.segment_id.str.contains(r"\.seg-").sum())
    log.info(
        "augmented graph: %d edges (%d candidates, %d split pieces) -> %s",
        len(out),
        added,
        split,
        dest.relative_to(REPO_ROOT),
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()

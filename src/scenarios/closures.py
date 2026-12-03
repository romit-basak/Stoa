"""Close or reopen segments in a scenario and recompute the features that depend on the network.

A closure changes how the walking network connects, so every feature measured along the
network can change: the network metrics (src/features/network_metrics.py), the amenity, jobs
and business counts within walking distance, the distances to transit stops and event venues,
junction degree and whether a segment is in the main connected part. Features of the segment
itself (tags, built form, land cover, slope, shade) don't depend on the network and stay as
they are.

Everything is recomputed with the training code, on the edited graph:

- Network metrics, which are the slow part, are exact without a whole-city run. A source's
  search never goes beyond the radius, so only the sources within the radius of an edited
  segment can change what they add. The training kernels run on just those sources, once on
  the stored network and once on the edited one; the difference is added to the stored
  betweenness and choice, and the per-source measures (closeness, reach, angular depth and
  the rest) are replaced. The other sources' contributions cancel.
- The counts and distances are cheap, so they're rerun on the whole edited graph and replace
  the stored values.
- Venue distances feed the event features through `training_frame.event_columns`, which reads
  them from `fcfg["processed_dir"]`. The edited tables point that at a temporary folder holding
  the edited distance table, so serving reads them without any change to the training code.

Closed segments keep their rows, so their ids stay valid, but they're cut from the graph. The
caller reports them as closed instead of predicting them.

Adding an entrance works the same way. The user confirms a point on the map; it joins the
walking network by a new link, the way the pipeline joins mapped entrances
(graph.routing_graph, configs/features.yaml `entrances`): to the nearest node within
`node_snap_m`, else to the nearest path within `max_link_m`, which is split in two at the
closest point. The link and the pieces get new ids (`entrance-<n>`, `<segment>.e<n>a` and
`<segment>.e<n>b`) that can't collide with OSM ones; a split segment keeps its row, like a
closed one, and is out of the graph. The recompute is the same: the metric kernels on the
sources within the radius of the edit, on both graphs, and the counts on the whole edited
graph. The new segments take the features that don't depend on the network (surroundings,
slope, shade) from the path they join, and the link takes that path's surface and lighting;
its other tags are a footway's.

Adding a path joins a line at both ends. The user draws the line on the map, or confirms a
path that segmentation detected in aerial imagery (a model candidate, never added without
that confirmation). Each end joins the way an entrance's point does, and an end with no open
path within `max_link_m` is left as a dead end; a path that joins nothing at either end is
refused. The path is one new segment (`path-<n>`) running from where its first end joins,
along the line, to where its last end joins; segments it splits become `<segment>.p<n>a` and
`<segment>.p<n>b`. It takes its surroundings, surface and lighting from the segment its
nearer end joins and is tagged `highway=path`. `is_detected` stays False even for a detected
candidate: no Melbourne training segment has it set, so the model has learned nothing for
True. The path joins the network only at its two ends. Where it crosses a street on the way,
it passes over it as a bridge would.
"""

from __future__ import annotations

import copy
import dataclasses
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely import STRtree
from shapely.geometry import LineString, Point
from shapely.ops import substring

from src.api.features import SiteTables, UnknownSegments
from src.features.common import load_features_config, log, site_settings
from src.features.graph import axial_bearing, node_table
from src.features.network_metrics import (
    _dual_chunk,
    _primal_chunk,
    dual_csr,
    node_weights,
    primal_csr,
)
from src.ingest.common import REPO_ROOT, load_config
from src.scenarios.new_ids import ENTRANCE_ID, PATH_ID, is_new_id, piece_ids

PRIMAL = [
    "betweenness",
    "betweenness_lw",
    "closeness",
    "harmonic",
    "reach",
    "reach_len",
]
ANGULAR = [
    "choice",
    "choice_lw",
    "node_count",
    "reach_len",
    "total_depth",
    "integration",
    "choice_norm",
]
MIN_REACH = 10  # as primal_metrics and angular_metrics (their defaults)


@dataclass(frozen=True)
class Edit:
    """One confirmed change to the walking network.

    `close` and `reopen` take segment ids. `add_entrance` takes the point the user confirmed
    on the map (`point`, [lon, lat]) and `ref`, the new link's segment id (`entrance-<n>`).
    `add_path` takes a line of two or more points (`line`, [lon, lat] each), `ref`, the new
    path's segment id (`path-<n>`), and `candidate_id` when the line is a detected path the
    planner confirmed (src/models/segmentation; only kept as a label here).
    """

    kind: Literal["close", "reopen", "add_entrance", "add_path"]
    segment_ids: tuple[str, ...] = ()
    point: tuple[float, float] | None = None
    ref: str | None = None
    label: str | None = None
    line: tuple[tuple[float, float], ...] | None = None
    candidate_id: str | None = None


# The link's own tags; everything else that doesn't depend on the network comes from the path
# it joins. Nearly every footway in the graph has sidewalk_state "no".
LINK_TAGS: dict[str, Any] = {
    "highway": "footway",
    "name": None,
    "footway": None,
    "sidewalk": None,
    "crossing": None,
    "bridge": None,
    "tunnel": None,
    "covered": None,
    "indoor": None,
    "layer": None,
    "level": None,
    "width": None,
    "width_m": np.nan,
    "sidewalk_state": "no",
    "is_steps": False,
    "is_crossing": False,
    "is_sidewalk": False,
    "is_indoor": False,
    "is_inferred": False,
    "is_area_edge": False,
    "is_detected": False,
    "in_metric_graph": True,
}
MIN_LINK_M = 1.0  # a point on the path itself still gets a link this long

# An added path's own tags: a link's, as a mapped `highway=path`. `is_detected` stays False
# even for a detected candidate: every Melbourne training row has False, so the model has
# learned nothing for True and its trees would treat it as an unseen value.
PATH_TAGS: dict[str, Any] = {**LINK_TAGS, "highway": "path"}


class EntranceTooFar(ValueError):
    """No open walkable path near enough to join an entrance to."""


class PathNotJoined(EntranceTooFar):
    """An added path that doesn't join the network at either end, or whose two ends join the
    same point."""


@dataclass
class EditedTables(SiteTables):
    """SiteTables with the edits applied; `build_features` takes it unchanged."""

    closed: frozenset[str] = frozenset()
    changed: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=["segment_id", "feature", "before", "after"]
        )
    )
    notes: list[str] = field(default_factory=list)
    # New segments (entrance links and the pieces of split segments): segment_id, kind
    # ('link' or 'piece'), entrance, template (the stored segment whose surroundings it
    # takes), label, geometry in the site's CRS. Each has a row in `segments`.
    added: gpd.GeoDataFrame | None = None
    # Segments split by an entrance -> their two pieces. A split segment keeps its row but is
    # out of the graph, like a closed one.
    split: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def removed(self) -> frozenset[str]:
        """Segments with a row but out of the graph: closed or split."""
        return frozenset(self.closed | set(self.split))


def closed_after(edits: Sequence[Edit]) -> frozenset[str]:
    """The segment ids closed once the edits are applied in order, as the user gave them
    (a split segment's pieces are resolved by `network_after`)."""
    closed: set[str] = set()
    for e in edits:
        if e.kind == "close":
            closed |= set(e.segment_ids)
        elif e.kind == "reopen":
            closed -= set(e.segment_ids)
        elif e.kind not in ("add_entrance", "add_path"):
            raise ValueError(f"unknown edit kind {e.kind!r}")
    return frozenset(closed)


# --------------------------------------------------------------------------------------------
# The network after the edits, without features (fast: the agent's routes use it too)
# --------------------------------------------------------------------------------------------


@dataclass
class NetworkState:
    """Which segments the edits close or split, and the new segments and nodes."""

    closed: frozenset[str]
    split: dict[str, tuple[str, str]]
    added: (
        gpd.GeoDataFrame
    )  # the stored edges' columns plus kind, entrance, template, label
    nodes: gpd.GeoDataFrame  # new nodes: node_id, geometry
    # Each added path's two ends, in the line's order: joins (the segment or piece it joins,
    # None for a free end), split (whether it split that segment), gap_m (from the drawn end
    # to where it joins).
    path_ends: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def removed(self) -> frozenset[str]:
        return frozenset(self.closed | set(self.split))

    def in_graph(self) -> gpd.GeoDataFrame:
        """The new segments still in the graph (not closed or split again)."""
        return self.added[~self.added["segment_id"].isin(self.removed)]

    def leaves(self, segment_id: str) -> list[str]:
        """A segment's current pieces (itself if it wasn't split)."""
        if segment_id in self.split:
            return [x for p in self.split[segment_id] for x in self.leaves(p)]
        return [segment_id]

    def entrances(self) -> dict[str, str]:
        """Each entrance's link id -> the segment it joins (a piece if it split one)."""
        links = self.added[self.added["kind"] == "link"]
        return dict(zip(links["segment_id"], links["joins"]))

    def paths(self) -> dict[str, list[dict[str, Any]]]:
        """Each added path's id -> its two ends (see `path_ends`)."""
        return dict(self.path_ends)


def entrance_settings(fcfg: dict[str, Any]) -> dict[str, float]:
    """node_snap_m and max_link_m from configs/features.yaml `entrances` (graph.routing_graph)."""
    e = fcfg.get("entrances", {})
    return {
        "node_snap_m": float(e.get("node_snap_m", 10)),
        "max_link_m": float(e.get("max_link_m", 30)),
    }


def network_after(
    edges: gpd.GeoDataFrame,
    edits: Sequence[Edit],
    settings: dict[str, float],
    attachable: np.ndarray | None = None,
    point_crs: Any = 4326,
    tree: STRtree | None = None,
) -> NetworkState:
    """Apply the edits in order to the stored graph's structure.

    `edges` is the stored graph (site CRS). An entrance or a path's end joins only an open
    segment that `attachable` marks (the API's segments in the metric graph, so the new
    segment is in both graphs), or a piece of one. Points are [lon, lat] in `point_crs` (None:
    already in the edges' CRS). Unknown ids raise UnknownSegments; a point too far from any
    open path raises EntranceTooFar, and a path that joins nothing, or joins one point at
    both ends, PathNotJoined. `tree` is an STRtree over `edges.geometry`, to reuse between
    calls.
    """
    ids = edges["segment_id"].to_numpy()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    att = np.ones(len(ids), dtype=bool) if attachable is None else attachable
    tree = tree if tree is not None else STRtree(list(edges.geometry))
    closed: set[str] = set()
    split: dict[str, tuple[str, str]] = {}
    new: dict[str, dict[str, Any]] = {}
    nodes: list[tuple[int, Point]] = []
    path_ends: dict[str, list[dict[str, Any]]] = {}

    def leaves(s: str) -> list[str]:
        if s in split:
            return [x for p in split[s] for x in leaves(p)]
        return [s]

    def row(s: str) -> dict[str, Any]:
        return new[s] if s in new else edges.iloc[int(pos[s])].to_dict()

    def project(pts: Sequence[tuple[float, float]]) -> list[Point]:
        out = [Point(x) for x in pts]
        if point_crs is not None:
            out = list(gpd.GeoSeries(out, crs=point_crs).to_crs(edges.crs))
        return out

    def attach(p: Point, ref: str, label: str | None) -> dict[str, Any]:
        """Join `p` to the network as graph.routing_graph joins an entrance: the nearest
        node within node_snap_m, else the nearest open path within max_link_m, split at the
        closest point. Returns where it joins (node, at, joins, split, gap_m), or {"far": d},
        the distance to the nearest open path (None: none within reach)."""
        reach = max(settings["node_snap_m"], settings["max_link_m"])
        cands = [
            ids[i]
            for i in tree.query(p.buffer(reach))
            if att[i] and ids[i] not in closed and ids[i] not in split
        ]
        cands += [
            s
            for s, r in new.items()
            if r["kind"] == "piece" and s not in closed and s not in split
        ]
        if not cands:
            return {"far": None}
        geoms = {s: row(s)["geometry"] for s in cands}
        # The nearest node first, as graph.routing_graph joins entrances.
        ends = []
        for s in cands:
            r, g = row(s), geoms[s]
            ends += [(Point(g.coords[0]), r["u"], s), (Point(g.coords[-1]), r["v"], s)]
        dists = [(p.distance(pt), str(s), int(n), pt) for pt, n, s in ends]
        d_node, s_node, n_node, pt_node = min(dists, key=lambda t: t[:3])
        if d_node <= settings["node_snap_m"]:
            return {
                "node": n_node,
                "at": pt_node,
                "joins": s_node,
                "split": False,
                "gap_m": d_node,
            }
        d_seg, joins = min((geoms[s].distance(p), str(s)) for s in cands)
        if d_seg > settings["max_link_m"]:
            return {"far": d_seg}
        line, parent = geoms[joins], row(joins)
        frac = line.project(p, normalized=True)
        if frac <= 0.0 or frac >= 1.0:
            at_u = frac <= 0.0
            return {
                "node": int(parent["u"] if at_u else parent["v"]),
                "at": Point(line.coords[0] if at_u else line.coords[-1]),
                "joins": joins,
                "split": False,
                "gap_m": d_seg,
            }
        target = -(len(nodes) + 1)
        end = line.interpolate(frac, normalized=True)
        nodes.append((target, end))
        pieces = piece_ids(joins, ref)
        for k, (pid, f0, f1, a, b) in enumerate(
            (
                (pieces[0], 0.0, frac, int(parent["u"]), target),
                (pieces[1], frac, 1.0, target, int(parent["v"])),
            )
        ):
            g = substring(line, f0, f1, normalized=True)
            new[pid] = {
                **parent,
                "segment_id": pid,
                "u": a,
                "v": b,
                "geometry": g,
                "length_m": g.length,
                "kind": "piece",
                "entrance": ref,
                "template": parent.get("template") or joins,
                "label": label,
                "joins": None,
                "part": k,
            }
        split[joins] = pieces
        return {
            "node": target,
            "at": end,
            "joins": pieces[0],
            "split": True,
            "gap_m": d_seg,
        }

    def check_ref(e: Edit, pattern: Any, what: str) -> None:
        if e.ref is None or not pattern.match(e.ref):
            prefix = pattern.pattern.strip("^$").split("-")[0]
            raise ValueError(f"{e.kind} needs {what} and a ref '{prefix}-<n>'")
        if e.ref in new or e.ref in pos.index:
            raise ValueError(f"{e.ref} is already in the network")

    for e in edits:
        if e.kind in ("close", "reopen"):
            unknown = [s for s in e.segment_ids if s not in pos.index and s not in new]
            if unknown:
                raise UnknownSegments(unknown)
            hit = {x for s in e.segment_ids for x in leaves(s)}
            closed = closed | hit if e.kind == "close" else closed - hit
            continue
        if e.kind == "add_path":
            if e.line is None or len(e.line) < 2:
                raise ValueError("add_path needs a line of two or more points")
            check_ref(e, PATH_ID, "a line")
            new[e.ref] = add_path(
                e, project(e.line), settings, attach, row, nodes, path_ends
            )
            continue
        if e.kind != "add_entrance":
            raise ValueError(f"unknown edit kind {e.kind!r}")
        if e.point is None:
            raise ValueError("add_entrance needs a point and a ref 'entrance-<n>'")
        check_ref(e, ENTRANCE_ID, "a point")
        [p] = project([e.point])
        got = attach(p, e.ref, e.label)
        if "far" in got:
            raise EntranceTooFar(too_far(got["far"], settings, "an entrance"))
        target, end, joins = got["node"], got["at"], got["joins"]
        entrance_node = -(len(nodes) + 1)
        nodes.append((entrance_node, p))
        link = LineString([p, end])
        base = row(joins)
        new[e.ref] = {
            **base,
            **LINK_TAGS,
            "segment_id": e.ref,
            "way_id": -1,
            "k": 0,
            "u": entrance_node,
            "v": int(target),
            "geometry": link,
            "length_m": max(link.length, MIN_LINK_M),
            "bearing_deg": axial_bearing(list(link.coords)) if link.length > 0 else 0.0,
            "kind": "link",
            "entrance": e.ref,
            "template": base.get("template") or joins,
            "label": e.label,
            "joins": joins,
            "part": None,
        }
    cols = [*edges.columns, "kind", "entrance", "template", "label", "joins", "part"]
    added = gpd.GeoDataFrame(
        [{c: r.get(c) for c in cols} for r in new.values()],
        columns=cols,
        geometry="geometry",
        crs=edges.crs,
    )
    if len(added):
        added["u"] = added["u"].astype("int64")
        added["v"] = added["v"].astype("int64")
        added["length_m"] = added["length_m"].astype("float64")
    node_gdf = gpd.GeoDataFrame(
        {"node_id": np.array([n for n, _ in nodes], dtype="int64")},
        geometry=[g for _, g in nodes],
        crs=edges.crs,
    )
    return NetworkState(frozenset(closed), split, added, node_gdf, path_ends)


def too_far(d: float | None, settings: dict[str, float], what: str) -> str:
    """Why a point can't be joined: no open path within reach (d None), or the nearest is d m
    away."""
    m = settings["max_link_m"]
    if d is None:
        return f"no open walkable path within {m:.0f} m of that point"
    return (
        f"that point is {d:.0f} m from the nearest open walkable path; {what} joins one "
        f"within {m:.0f} m"
    )


def add_path(
    e: Edit,
    pts: list[Point],
    settings: dict[str, float],
    attach: Any,
    row: Any,
    nodes: list[tuple[int, Point]],
    path_ends: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """The row of an added path (network_after). Each end joins as an entrance's point does
    (`attach`); an end with no open path within max_link_m is left as a free dead end on a new
    node. The path runs from where its first end joins, along the line, to where its last end
    joins. It takes its surroundings from the segment its nearer end joins (`template`)."""
    if LineString(pts).length <= 0:
        raise ValueError("an added path needs two distinct points")
    ends = []
    for p in (pts[0], pts[-1]):
        got = attach(p, e.ref, e.label)
        if "far" in got:
            got = {"node": None, "at": p, "joins": None, "split": False, "gap_m": 0.0}
        ends.append(got)
    if all(x["joins"] is None for x in ends):
        raise PathNotJoined(
            f"neither end of that path is within {settings['max_link_m']:.0f} m of an open "
            "walkable path; draw it so at least one end meets a path"
        )
    for x in ends:
        if x["node"] is None:
            x["node"] = -(len(nodes) + 1)
            nodes.append((x["node"], x["at"]))
    if ends[0]["node"] == ends[1]["node"]:
        raise PathNotJoined(
            "both ends of that path join the network at the same point; draw it between "
            "two different places"
        )
    coords: list[tuple[float, ...]] = []
    for c in [ends[0]["at"], *pts, ends[1]["at"]]:
        xy = (c.x, c.y)
        if not coords or Point(coords[-1]).distance(c) > 1e-9:
            coords.append(xy)
    geom = LineString(coords)
    joined = [x for x in ends if x["joins"] is not None]
    near = min(joined, key=lambda x: x["gap_m"])["joins"]
    base = row(near)
    path_ends[e.ref] = [
        {
            "joins": x["joins"],
            "split": bool(x["split"]),
            "gap_m": float(x["gap_m"]),
        }
        for x in ends
    ]
    return {
        **base,
        **PATH_TAGS,
        "segment_id": e.ref,
        "way_id": -1,
        "k": 0,
        "u": int(ends[0]["node"]),
        "v": int(ends[1]["node"]),
        "geometry": geom,
        "length_m": max(geom.length, MIN_LINK_M),
        "bearing_deg": axial_bearing(list(geom.coords)),
        "kind": "path",
        "entrance": e.ref,
        "template": base.get("template") or near,
        "label": e.label,
        "joins": near,
        "part": None,
    }


# --------------------------------------------------------------------------------------------
# Network metrics from a subset of sources (the training kernels, run in parallel)
# --------------------------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _primal_sources(sources, nc, indptr, nbr, eid, wt, degree, nw, n_edges, radius):
    n = len(indptr) - 1
    btw = np.zeros((nc, n_edges))
    btw_w = np.zeros((nc, n_edges))
    node = np.zeros((nc, 5, n))
    for c in prange(nc):
        b, bw, r, rl, sd, h, j = _primal_chunk(
            sources[c::nc], indptr, nbr, eid, wt, degree, nw, n_edges, radius
        )
        btw[c] = b
        btw_w[c] = bw
        node[c, 0] = r
        node[c, 1] = rl
        node[c, 2] = sd
        node[c, 3] = h
        node[c, 4] = j
    return btw.sum(axis=0), btw_w.sum(axis=0), node.sum(axis=0)


@njit(parallel=True, cache=True)
def _dual_sources(
    sources, nc, fptr, fdst, fang, fmet, rptr, rsrc, rang, rmet, sw, radius
):
    n_seg = (len(fptr) - 1) // 2
    out = np.zeros((nc, 5, n_seg))
    for c in prange(nc):
        ch, cw, rl, nn, td = _dual_chunk(
            sources[c::nc], fptr, fdst, fang, fmet, rptr, rsrc, rang, rmet, sw, radius
        )
        out[c, 0] = ch
        out[c, 1] = cw
        out[c, 2] = rl
        out[c, 3] = nn
        out[c, 4] = td
    return out.sum(axis=0)


def _n_chunks(n_sources: int) -> int:
    return max(1, min(n_sources, numba.get_num_threads()))


def _scipy_graph(csr, n: int) -> csr_matrix:
    """A scipy matrix from a primal CSR, keeping the shortest of parallel edges (scipy would
    sum them), as transit_features does."""
    indptr, nbr, _, wt, _, _ = csr
    w = pd.DataFrame({"r": np.repeat(np.arange(n), np.diff(indptr)), "c": nbr, "w": wt})
    w = w.groupby(["r", "c"], sort=False)["w"].min().reset_index()
    return csr_matrix(
        (w["w"].to_numpy(), (w["r"].to_numpy(), w["c"].to_numpy())), (n, n)
    )


def metric_updates(
    metric_edges: gpd.GeoDataFrame,
    closed: np.ndarray,
    stored: pd.DataFrame,
    radii: Sequence[int],
) -> pd.DataFrame:
    """New network-metric values for the segments a closure changes.

    `metric_edges` is the metric graph as network_metrics sees it (rows 0..n-1), `closed` a
    boolean mask over it, `stored` its stored metric columns (float64, same row order). Returns
    the changed rows of `stored` (index = row position) with every metric column, new values
    in place. Closed rows aren't returned.
    """
    return network_updates(metric_edges, closed, None, stored, radii)[0]


_GRAPH_COLS = ["segment_id", "u", "v", "length_m", "geometry"]


def network_updates(
    metric_edges: gpd.GeoDataFrame,
    removed: np.ndarray,
    added: gpd.GeoDataFrame | None,
    stored: pd.DataFrame,
    radii: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """New network-metric values after removing segments and adding new ones.

    `metric_edges` is the metric graph as network_metrics sees it (rows 0..n-1), `removed` a
    boolean mask over it (closed segments and segments split by an entrance), `added` the new
    segments (segment_id, u, v, length_m, geometry; node ids may be new), `stored` the stored
    metric columns (float64, same row order as metric_edges).

    Returns the changed rows of `stored` (index = row position, removed rows left out) with
    new values in place, and every metric column for each added segment (index = its id).

    A source's search stops at the radius, so only sources within the radius of an edit can
    change what they add: the ends of removed segments and the existing nodes the new ones
    join. Distances are taken on both graphs (an addition can bring nodes nearer), and new
    nodes are always sources. The kernels run on those sources on the stored graph and on the
    edited one; the difference goes onto betweenness and choice, and the per-source measures
    come from the edited run.
    """
    if added is None:
        added = gpd.GeoDataFrame(columns=_GRAPH_COLS, geometry="geometry")
    cols = list(stored.columns)
    new_vals = pd.DataFrame(
        np.nan, index=pd.Index(added["segment_id"].to_numpy()), columns=cols
    )
    if not removed.any() and added.empty:
        return stored.iloc[0:0], new_vals
    nodes_b = node_table(metric_edges)[0]
    ids_b = nodes_b["node_id"].to_numpy()
    n = len(ids_b)
    keep = np.flatnonzero(~removed)
    n_keep, n_add = len(keep), len(added)
    edited = gpd.GeoDataFrame(
        pd.concat(
            [metric_edges.iloc[keep][_GRAPH_COLS], added[_GRAPH_COLS]],
            ignore_index=True,
        ),
        geometry="geometry",
        crs=metric_edges.crs,
    )
    known = set(ids_b.tolist())
    ends_new = pd.unique(np.concatenate([added["u"], added["v"]]).astype(np.int64))
    new_nodes = np.array([x for x in ends_new if x not in known], dtype=ids_b.dtype)
    ids_e = np.concatenate([ids_b, new_nodes])
    n_e = len(ids_e)
    csr_b = primal_csr(metric_edges, ids_b)
    csr_e = primal_csr(edited, ids_e)
    deg_b = nodes_b["degree"].to_numpy(dtype=np.int64)
    eu, ev = csr_e[4], csr_e[5]
    deg_e = np.bincount(np.concatenate([eu, ev]), minlength=n_e).astype(np.int64)
    nw_b, nw_e = node_weights(metric_edges, ids_b), node_weights(edited, ids_e)
    ub, vb = csr_b[4], csr_b[5]
    pos_b = pd.Series(np.arange(n), index=ids_b)
    joined = pos_b.reindex(ends_new).dropna().to_numpy(dtype=np.int64)
    ends = np.unique(np.concatenate([ub[removed], vb[removed], joined]))
    rmax = float(max(radii))
    dist = dijkstra(_scipy_graph(csr_b, n), indices=ends, min_only=True, limit=rmax)
    if n_add:
        dist_e = dijkstra(
            _scipy_graph(csr_e, n_e), indices=ends, min_only=True, limit=rmax
        )
        dist = np.minimum(dist, dist_e[:n])
    dual_b, dual_e = dual_csr(metric_edges), dual_csr(edited)
    sw_b = metric_edges["length_m"].to_numpy(dtype=np.float64)
    sw_e = edited["length_m"].to_numpy(dtype=np.float64)
    to_b = keep  # edited row -> stored row, for the kept rows
    new_rows = np.arange(n_keep, n_keep + n_add)
    nu, nv = eu[new_rows], ev[new_rows]

    new = stored.copy()
    touched = np.zeros(len(metric_edges), dtype=bool)
    for r in radii:
        rf = float(r)
        src = np.flatnonzero(dist <= rf)
        # Plus their neighbours, so every segment with an end in src has both ends' values.
        starts, stops = csr_b[0][src], csr_b[0][src + 1]
        idx = (
            np.concatenate([np.arange(a, b) for a, b in zip(starts, stops)])
            if len(src)
            else np.array([], dtype=np.int64)
        )
        src = np.unique(np.concatenate([src, csr_b[1][idx]])).astype(np.int64)
        src_e = np.concatenate([src, np.arange(n, n_e, dtype=np.int64)])
        t = time.perf_counter()
        bb, bwb, _ = _primal_sources(
            src, _n_chunks(len(src)), *csr_b[:4], deg_b, nw_b, len(metric_edges), rf
        )
        be, bwe, node_e = _primal_sources(
            src_e, _n_chunks(len(src_e)), *csr_e[:4], deg_e, nw_e, len(edited), rf
        )
        log.info(
            "network edit: primal r=%d, %d sources, %.1f s",
            r,
            len(src_e),
            time.perf_counter() - t,
        )
        d_btw = -bb.copy()
        d_btw[to_b] += be[:n_keep]
        d_btw_w = -bwb.copy()
        d_btw_w[to_b] += bwe[:n_keep]
        new[f"met_betweenness_{r}"] = stored[f"met_betweenness_{r}"] + d_btw / 2.0
        new[f"met_betweenness_lw_{r}"] = (
            stored[f"met_betweenness_lw_{r}"] + d_btw_w / 2.0 / 1e6
        )
        new_vals[f"met_betweenness_{r}"] = be[new_rows] / 2.0
        new_vals[f"met_betweenness_lw_{r}"] = bwe[new_rows] / 2.0 / 1e6
        touched |= d_btw != 0
        # Node measures: exact for every node in src, from the edited run.
        reach, reach_len, sumd, harm, junc = node_e
        with np.errstate(invalid="ignore", divide="ignore"):
            close = np.where((sumd > 0) & (reach >= MIN_REACH), reach / sumd, np.nan)
        in_src = np.zeros(n, dtype=bool)
        in_src[src] = True
        seg = in_src[ub] & in_src[vb]
        for name, arr in (
            ("met_closeness", close),
            ("met_harmonic", harm),
            ("met_reach", reach),
            ("met_reach_len", reach_len),
            ("junctions", junc),
        ):
            new.loc[seg, f"{name}_{r}"] = (arr[ub[seg]] + arr[vb[seg]]) / 2.0
            new_vals[f"{name}_{r}"] = (arr[nu] + arr[nv]) / 2.0
        touched |= seg

        # Angular: source segments with an end within r of an edit (a least-angle route's
        # metric length is at least the shortest one, so no other source reaches it), and
        # every new segment.
        ssrc = np.flatnonzero((dist[ub] <= rf) | (dist[vb] <= rf))
        to_e = np.full(len(metric_edges), -1, dtype=np.int64)
        to_e[keep] = np.arange(n_keep)
        ssrc_e = to_e[ssrc]
        ssrc_e = np.concatenate([ssrc_e[ssrc_e >= 0], new_rows]).astype(np.int64)
        t = time.perf_counter()
        ab = _dual_sources(
            ssrc.astype(np.int64),
            _n_chunks(len(ssrc)),
            *dual_b[0],
            *dual_b[1],
            sw_b,
            rf,
        )
        ae = _dual_sources(
            ssrc_e, _n_chunks(len(ssrc_e)), *dual_e[0], *dual_e[1], sw_e, rf
        )
        log.info(
            "network edit: angular r=%d, %d sources, %.1f s",
            r,
            len(ssrc_e),
            time.perf_counter() - t,
        )
        d_ch = -ab[0].copy()
        d_ch[to_b] += ae[0][:n_keep]
        d_cw = -ab[1].copy()
        d_cw[to_b] += ae[1][:n_keep]
        choice = stored[f"ang_choice_{r}"].to_numpy() + d_ch / 2.0
        new[f"ang_choice_{r}"] = choice
        new[f"ang_choice_lw_{r}"] = stored[f"ang_choice_lw_{r}"] + d_cw / 2.0 / 1e6
        touched |= d_ch != 0
        kept_src = ssrc_e[ssrc_e < n_keep]
        src_b = to_b[kept_src]
        nc_ = ae[3][kept_src]
        td_ = ae[4][kept_src]
        new.iloc[src_b, new.columns.get_loc(f"ang_node_count_{r}")] = nc_
        new.iloc[src_b, new.columns.get_loc(f"ang_reach_len_{r}")] = ae[2][kept_src]
        new.iloc[src_b, new.columns.get_loc(f"ang_total_depth_{r}")] = td_
        with np.errstate(invalid="ignore", divide="ignore"):
            nain = np.where((td_ > 0) & (nc_ >= MIN_REACH), nc_**1.2 / td_, np.nan)
        new.iloc[src_b, new.columns.get_loc(f"ang_integration_{r}")] = nain
        touched[src_b] = True
        td_all = new[f"ang_total_depth_{r}"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            new[f"ang_choice_norm_{r}"] = np.log(choice + 1.0) / np.log(td_all + 3.0)
        # The new segments, all sources in the edited run.
        nch, ntd, nnc = ae[0][new_rows] / 2.0, ae[4][new_rows], ae[3][new_rows]
        new_vals[f"ang_choice_{r}"] = nch
        new_vals[f"ang_choice_lw_{r}"] = ae[1][new_rows] / 2.0 / 1e6
        new_vals[f"ang_node_count_{r}"] = nnc
        new_vals[f"ang_reach_len_{r}"] = ae[2][new_rows]
        new_vals[f"ang_total_depth_{r}"] = ntd
        with np.errstate(invalid="ignore", divide="ignore"):
            new_vals[f"ang_integration_{r}"] = np.where(
                (ntd > 0) & (nnc >= MIN_REACH), nnc**1.2 / ntd, np.nan
            )
            new_vals[f"ang_choice_norm_{r}"] = np.log(nch + 1.0) / np.log(ntd + 3.0)
    touched &= ~removed
    return new.iloc[np.flatnonzero(touched)], new_vals


# --------------------------------------------------------------------------------------------
# The site's stored network and the inputs of the cheap features (cached per site)
# --------------------------------------------------------------------------------------------


@dataclass
class _Network:
    edges: gpd.GeoDataFrame
    nodes: gpd.GeoDataFrame
    in_metric: np.ndarray
    stored: pd.DataFrame  # network-dependent columns, float64, rows as edges
    metric_cols: list[str]
    pois: gpd.GeoDataFrame
    transit: gpd.GeoDataFrame
    jobs: tuple[gpd.GeoDataFrame, np.ndarray] | None
    businesses: tuple[gpd.GeoDataFrame, np.ndarray] | None
    venues: gpd.GeoDataFrame | None
    venue_dist: pd.DataFrame | None
    fcfg: dict[str, Any]
    site: Any


def _metric_columns(radii: Sequence[int]) -> list[str]:
    cols = []
    for r in radii:
        cols += [f"met_{m}_{r}" for m in PRIMAL] + [f"junctions_{r}"]
        cols += [f"ang_{m}_{r}" for m in ANGULAR]
    return cols


@lru_cache(maxsize=4)
def _network(site_name: str) -> _Network:
    """The stored graph, its stored features and the point layers the counts use."""
    from src.features.surroundings import clue_jobs

    fcfg, data_cfg = load_features_config(), load_config()
    site = site_settings(site_name)
    edges = gpd.read_parquet(site.graph_dir / "edges.parquet")
    nodes = gpd.read_parquet(site.graph_dir / "nodes.parquet")
    in_metric = (
        edges["in_metric_graph"].to_numpy(dtype=bool)
        if "in_metric_graph" in edges
        else np.ones(len(edges), dtype=bool)
    )
    metric_cols = _metric_columns(fcfg["network_metrics"]["radii_m"])
    stored = pd.read_parquet(site.processed / "osm_segment_features.parquet")
    stored = stored.drop(columns="geometry", errors="ignore").set_index("segment_id")
    stored = stored.reindex(edges["segment_id"].to_numpy())

    raw = REPO_ROOT / data_cfg["raw_dir"]
    scfg = fcfg["surroundings"]
    files = scfg.get("sites", {}).get(site_name, {})

    def path(key: str):
        return raw / files[key] if key in files else None

    jobs = None
    b = clue_jobs(path("clue_blocks"), path("clue_jobs"))
    if b is not None:
        jobs = (b, b["total_jobs_in_block"].fillna(0).to_numpy())
    businesses = None
    if path("businesses") and path("businesses").exists():
        biz = pd.read_parquet(
            path("businesses"), columns=["census_year", "longitude", "latitude"]
        )
        biz = biz[biz["census_year"] == biz["census_year"].max()].dropna()
        pts = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(biz["longitude"], biz["latitude"]), crs=4326
        )
        businesses = (pts, np.ones(len(pts)))

    venues = venue_dist = None
    ecfg = fcfg.get("events", {})
    dist_path = site.processed / "osm_segment_venue_dist.parquet"
    if site_name in ecfg.get("sites", []) and dist_path.exists():
        from src.features.events import load_log
        from src.features.osm_tables import venue_outlines

        # From the build's venues.parquet: the serving image has no OSM extract.
        venues = venue_outlines(site, load_log()["venues"])
        venue_dist = pd.read_parquet(dist_path)
    return _Network(
        edges=edges,
        nodes=nodes,
        in_metric=in_metric,
        stored=stored,
        metric_cols=metric_cols,
        pois=gpd.read_parquet(site.interim / "pois.parquet"),
        transit=gpd.read_parquet(site.interim / "transit.parquet"),
        jobs=jobs,
        businesses=businesses,
        venues=venues,
        venue_dist=venue_dist,
        fcfg=fcfg,
        site=site,
    )


def count_features(
    net: _Network,
    keep: np.ndarray,
    added: gpd.GeoDataFrame | None = None,
    new_nodes: gpd.GeoDataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The counts and distances on the graph with only `keep` edges plus `added` ones, by the
    training code: amenity counts, transit distances, jobs and businesses within reach,
    degree, the main connected part and venue distances. Rows are the graph's segment ids."""
    from src.features.segment_features import amenity_features, transit_features
    from src.features.surroundings import weighted_reach

    fcfg = net.fcfg
    edges = net.edges.iloc[keep].reset_index(drop=True)
    nodes = net.nodes
    if added is not None and len(added):
        edges = gpd.GeoDataFrame(
            pd.concat([edges, added[edges.columns]], ignore_index=True),
            geometry="geometry",
            crs=net.edges.crs,
        )
    if new_nodes is not None and len(new_nodes):
        nodes = gpd.GeoDataFrame(
            pd.concat([nodes, new_nodes], ignore_index=True),
            geometry="geometry",
            crs=net.nodes.crs,
        )
    csr = primal_csr(edges, nodes["node_id"].to_numpy())
    amen, _, _ = amenity_features(edges, nodes, net.pois, fcfg, csr)
    out = amen.merge(
        transit_features(edges, nodes, net.transit, fcfg, csr), on="segment_id"
    )
    scfg = fcfg["surroundings"]
    for prefix, layer, radii in (
        ("clue_jobs", net.jobs, scfg["jobs_radii_m"]),
        ("businesses", net.businesses, scfg["business_radii_m"]),
    ):
        if layer is not None:
            reach = weighted_reach(
                edges, nodes, layer[0], layer[1], radii, csr, scfg["snap_m"]
            )
            for r in radii:
                out[f"{prefix}_{r}"] = reach[r]
    # Degree and the main part, as graph.py and segment_features do (whole graph).
    eu, ev = csr[4], csr[5]
    deg = np.bincount(np.concatenate([eu, ev]), minlength=len(nodes))
    out["degree_min"] = np.minimum(deg[eu], deg[ev])
    out["degree_max"] = np.maximum(deg[eu], deg[ev])
    g = csr_matrix((np.ones(len(eu)), (eu, ev)), (len(nodes), len(nodes)))
    _, labels = connected_components(g, directed=False)
    # Size by node count over nodes that still touch an edge, as node_table counts them.
    used = np.zeros(len(nodes), dtype=bool)
    used[eu] = used[ev] = True
    sizes = np.bincount(labels[used], minlength=labels.max() + 1)
    out["in_main_component"] = labels[eu] == np.argmax(sizes)
    venue = None
    if net.venues is not None:
        from src.features.events import venue_distances

        venue = venue_distances(edges, nodes, net.venues, csr, fcfg.get("events", {}))
    return out, venue


# --------------------------------------------------------------------------------------------
# The interface
# --------------------------------------------------------------------------------------------


def apply_edits(tables: SiteTables, edits: Sequence[Edit]) -> EditedTables:
    """The site's tables with the edits applied in order, from the stored network."""
    if isinstance(tables, EditedTables):
        raise TypeError("apply edits to the base tables, passing the whole edit list")
    asked = [s for e in edits for s in e.segment_ids]
    # New ids (an entrance's link and pieces) are checked once the entrances are placed.
    unknown = [
        s
        for s in dict.fromkeys(asked)
        if s not in tables.segments.index and not is_new_id(s)
    ]
    if unknown:
        raise UnknownSegments(unknown)
    base = {f.name: getattr(tables, f.name) for f in dataclasses.fields(SiteTables)}
    notes: list[str] = []
    reopened = {s for e in edits if e.kind == "reopen" for s in e.segment_ids} - {
        s for e in edits if e.kind == "close" for s in e.segment_ids
    }
    if reopened:
        notes.append(
            f"{len(reopened)} segment(s) reopened that weren't closed: no change"
        )
    additions = [e for e in edits if e.kind in ("add_entrance", "add_path")]
    if not closed_after(edits) and not additions:
        return EditedTables(**base, closed=frozenset(), notes=notes)

    t0 = time.perf_counter()
    net = _network(tables.site)
    served = net.edges["segment_id"].isin(tables.segments.index).to_numpy()
    state = network_after(
        net.edges,
        edits,
        entrance_settings(net.fcfg),
        attachable=net.in_metric & served,
        point_crs=4326,
        tree=_tree(tables.site),
    )
    sid = net.edges["segment_id"].to_numpy()
    is_removed = np.isin(sid, list(state.removed))
    in_graph = state.in_graph()

    # Network metrics on the metric graph. Entrances join the metric graph only, so every
    # new segment is in it.
    mrows = np.flatnonzero(net.in_metric)
    metric_edges = net.edges.iloc[mrows].reset_index(drop=True)
    stored_m = (
        net.stored.iloc[mrows][net.metric_cols].astype("float64").reset_index(drop=True)
    )
    upd, new_m = network_updates(
        metric_edges,
        is_removed[mrows],
        in_graph,
        stored_m,
        net.fcfg["network_metrics"]["radii_m"],
    )
    upd.index = metric_edges["segment_id"].to_numpy()[upd.index]

    # Counts and distances on the whole edited graph.
    counts, venue = count_features(
        net, np.flatnonzero(~is_removed), in_graph, state.nodes
    )
    counts = counts.set_index("segment_id")

    cols = [
        c for c in tables.segments.columns if c in counts.columns or c in upd.columns
    ]
    stored_ids = counts.index[counts.index.isin(tables.segments.index)]
    before = tables.segments.loc[stored_ids, cols]
    after = before.astype("float64")
    cc = [c for c in cols if c in counts.columns and c not in upd.columns]
    after[cc] = counts.loc[stored_ids, cc].astype("float64")
    mc = [c for c in cols if c in upd.columns]
    after.loc[upd.index, mc] = upd[mc].to_numpy()
    after32 = after.astype("float32")
    moved = ~((after32 == before) | (after32.isna() & before.isna()))
    segments = tables.segments.copy()
    rows = moved.any(axis=1)
    segments.loc[after32.index[rows], cols] = after32.loc[rows].to_numpy()
    stack = moved.stack()
    hit = stack[stack].index
    changed = pd.DataFrame(
        {
            "segment_id": hit.get_level_values(0),
            "feature": hit.get_level_values(1),
            "before": [before.at[s, f] for s, f in hit],
            "after": [after32.at[s, f] for s, f in hit],
        }
    )
    steepness, shade = tables.steepness, tables.shade
    if len(state.added):
        new_rows = new_segment_rows(tables, state.added, counts, new_m, cols)
        segments = pd.concat([segments, new_rows])
        fresh = new_rows.loc[new_rows.index.isin(in_graph["segment_id"]), cols]
        long = fresh.stack(future_stack=True).rename("after").reset_index()
        long.columns = ["segment_id", "feature", "after"]
        changed = pd.concat(
            [changed, long.assign(before=np.nan)[changed.columns]], ignore_index=True
        )
        steepness, shade = copied_rows(tables, state.added)
        notes.append(
            "New segments (an entrance's link, an added path, the pieces of a path either "
            "one splits) take the features that don't depend on the network (buildings, "
            "greenery, land cover, slope, shade) from the path they join, and a link or an "
            "added path takes its surface and lighting; their network features are "
            "recomputed."
        )
        if state.path_ends:
            notes.append(
                "An added path is tagged as a mapped highway=path with is_detected false, "
                "even when it is a detected candidate: the model was trained on Melbourne, "
                "where no segment is detected, so it has learned nothing for true. It joins "
                "the network at its two ends only."
            )

    fcfg = tables.fcfg
    if venue is not None:
        tmp = Path(tempfile.mkdtemp(prefix="stoa-scenario-"))
        dest = tmp / "features" / tables.site
        dest.mkdir(parents=True)
        venue.to_parquet(dest / "osm_segment_venue_dist.parquet", index=False)
        fcfg = copy.deepcopy(tables.fcfg)
        fcfg["processed_dir"] = str(tmp)
    else:
        notes.append("venue distances not recomputed: this site has none")
    if state.closed:
        notes.append(
            "Closed segments keep their stored features; they're cut from the network, "
            "not predicted."
        )
    if state.split:
        notes.append(
            "A segment split by an entrance or a path's end keeps its row but is out of the "
            "network; its pieces are predicted instead."
        )
    log.info(
        "%d closed, %d new segment(s): %d values changed on %d segments in %.1f s",
        len(state.closed),
        len(state.added),
        len(changed),
        changed["segment_id"].nunique(),
        time.perf_counter() - t0,
    )
    base.update(segments=segments, steepness=steepness, shade=shade, fcfg=fcfg)
    return EditedTables(
        **base,
        closed=state.closed,
        changed=changed,
        notes=notes,
        added=state.added,
        split=state.split,
    )


@lru_cache(maxsize=4)
def _tree(site_name: str) -> STRtree:
    return STRtree(list(_network(site_name).edges.geometry))


def new_segment_rows(
    tables: SiteTables,
    added: gpd.GeoDataFrame,
    counts: pd.DataFrame,
    metrics: pd.DataFrame,
    network_cols: list[str],
) -> pd.DataFrame:
    """Feature rows for the new segments: the template's (the stored path each one joins or
    comes from), the tags from the training code's tag_features, and the recomputed network
    features where the segment is in the graph. Closed or split-again ones keep the
    template's network values; they're not predicted."""
    from src.features.segment_features import tag_features

    ids = added["segment_id"].to_numpy()
    rows = tables.segments.loc[added["template"].to_numpy()].astype("float64")
    rows.index = pd.Index(ids, name=tables.segments.index.name)
    tags = tag_features(added.reset_index(drop=True)).set_index("segment_id")
    for c in tags.columns:
        if c in rows.columns:
            rows[c] = tags.loc[ids, c].astype("float64").to_numpy()
    there = [s for s in ids if s in counts.index]
    cc = [c for c in network_cols if c in counts.columns and c not in metrics.columns]
    rows.loc[there, cc] = counts.loc[there, cc].astype("float64").to_numpy()
    mc = [c for c in network_cols if c in metrics.columns]
    there_m = [s for s in there if s in metrics.index]
    rows.loc[there_m, mc] = metrics.loc[there_m, mc].to_numpy()
    return rows.astype("float32")


def copied_rows(
    tables: SiteTables, added: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Steepness and shade for the new segments, copied from their templates."""
    pairs = pd.DataFrame(
        {"segment_id": added["segment_id"].to_numpy(), "template": added["template"]}
    )
    st = tables.steepness.reindex(pairs["template"].to_numpy())
    st.index = pd.Index(
        pairs["segment_id"].to_numpy(), name=tables.steepness.index.name
    )
    if "place_source" in st.columns:
        st["place_source"] = [f"copied from {t}" for t in pairs["template"]]
        steep = tables.steepness.copy()
        steep["place_source"] = steep["place_source"].astype(str)
        steepness = pd.concat([steep, st])
    else:
        steepness = pd.concat([tables.steepness, st])
    shade = tables.shade
    if shade is not None:
        rows = pairs.merge(
            shade.rename(columns={"segment_id": "template"}), on="template"
        ).drop(columns="template")
        shade = pd.concat([shade, rows[shade.columns]], ignore_index=True)
    return steepness, shade

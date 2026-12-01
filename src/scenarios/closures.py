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

from src.api.features import SiteTables, UnknownSegments
from src.features.common import load_features_config, log, site_settings
from src.features.graph import node_table
from src.features.network_metrics import (
    _dual_chunk,
    _primal_chunk,
    dual_csr,
    node_weights,
    primal_csr,
)
from src.ingest.common import REPO_ROOT, load_config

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
    """One confirmed change to the walking network."""

    kind: Literal["close", "reopen"]
    segment_ids: tuple[str, ...]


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


def closed_after(edits: Sequence[Edit]) -> frozenset[str]:
    """The segments closed once the edits are applied in order."""
    closed: set[str] = set()
    for e in edits:
        if e.kind == "close":
            closed |= set(e.segment_ids)
        elif e.kind == "reopen":
            closed -= set(e.segment_ids)
        else:
            raise ValueError(f"unknown edit kind {e.kind!r}")
    return frozenset(closed)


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
    if not closed.any():
        return stored.iloc[0:0]
    nodes_b = node_table(metric_edges)[0]
    ids = nodes_b["node_id"].to_numpy()
    n = len(ids)
    keep = np.flatnonzero(~closed)
    edited = metric_edges.iloc[keep].reset_index(drop=True)
    csr_b = primal_csr(metric_edges, ids)
    csr_e = primal_csr(edited, ids)
    deg_b = nodes_b["degree"].to_numpy(dtype=np.int64)
    eu, ev = csr_e[4], csr_e[5]
    deg_e = np.bincount(np.concatenate([eu, ev]), minlength=n).astype(np.int64)
    nw_b, nw_e = node_weights(metric_edges, ids), node_weights(edited, ids)
    ub, vb = csr_b[4], csr_b[5]
    ends = np.unique(np.concatenate([ub[closed], vb[closed]]))
    rmax = float(max(radii))
    dist = dijkstra(_scipy_graph(csr_b, n), indices=ends, min_only=True, limit=rmax)
    dual_b, dual_e = dual_csr(metric_edges), dual_csr(edited)
    sw_b = metric_edges["length_m"].to_numpy(dtype=np.float64)
    sw_e = edited["length_m"].to_numpy(dtype=np.float64)
    to_b = keep  # edited row -> stored row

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
        t = time.perf_counter()
        bb, bwb, _ = _primal_sources(
            src, _n_chunks(len(src)), *csr_b[:4], deg_b, nw_b, len(metric_edges), rf
        )
        be, bwe, node_e = _primal_sources(
            src, _n_chunks(len(src)), *csr_e[:4], deg_e, nw_e, len(edited), rf
        )
        log.info(
            "closure: primal r=%d, %d sources, %.1f s",
            r,
            len(src),
            time.perf_counter() - t,
        )
        d_btw = -bb.copy()
        d_btw[to_b] += be
        d_btw_w = -bwb.copy()
        d_btw_w[to_b] += bwe
        new[f"met_betweenness_{r}"] = stored[f"met_betweenness_{r}"] + d_btw / 2.0
        new[f"met_betweenness_lw_{r}"] = (
            stored[f"met_betweenness_lw_{r}"] + d_btw_w / 2.0 / 1e6
        )
        touched |= d_btw != 0
        # Node measures: exact for every node in src, from the edited run.
        reach, reach_len, sumd, harm, junc = node_e
        with np.errstate(invalid="ignore", divide="ignore"):
            close = np.where((sumd > 0) & (reach >= MIN_REACH), reach / sumd, np.nan)
        in_src = np.zeros(n, dtype=bool)
        in_src[src] = True
        seg = in_src[ub] & in_src[vb]
        for name, arr in (
            ("closeness", close),
            ("harmonic", harm),
            ("reach", reach),
            ("reach_len", reach_len),
        ):
            new.loc[seg, f"met_{name}_{r}"] = (arr[ub[seg]] + arr[vb[seg]]) / 2.0
        new.loc[seg, f"junctions_{r}"] = (junc[ub[seg]] + junc[vb[seg]]) / 2.0
        touched |= seg

        # Angular: source segments with an end within r of the closure (a least-angle route's
        # metric length is at least the shortest one, so no other source reaches it).
        ssrc = np.flatnonzero((dist[ub] <= rf) | (dist[vb] <= rf))
        to_e = pd.Series(np.arange(len(keep)), index=keep)
        ssrc_e = to_e.reindex(ssrc).dropna().to_numpy(dtype=np.int64)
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
            "closure: angular r=%d, %d sources, %.1f s",
            r,
            len(ssrc),
            time.perf_counter() - t,
        )
        d_ch = -ab[0].copy()
        d_ch[to_b] += ae[0]
        d_cw = -ab[1].copy()
        d_cw[to_b] += ae[1]
        choice = stored[f"ang_choice_{r}"].to_numpy() + d_ch / 2.0
        new[f"ang_choice_{r}"] = choice
        new[f"ang_choice_lw_{r}"] = stored[f"ang_choice_lw_{r}"] + d_cw / 2.0 / 1e6
        touched |= d_ch != 0
        src_e = ssrc_e
        src_b = to_b[src_e]
        nc_ = ae[3][src_e]
        td_ = ae[4][src_e]
        new.iloc[src_b, new.columns.get_loc(f"ang_node_count_{r}")] = nc_
        new.iloc[src_b, new.columns.get_loc(f"ang_reach_len_{r}")] = ae[2][src_e]
        new.iloc[src_b, new.columns.get_loc(f"ang_total_depth_{r}")] = td_
        with np.errstate(invalid="ignore", divide="ignore"):
            nain = np.where((td_ > 0) & (nc_ >= MIN_REACH), nc_**1.2 / td_, np.nan)
        new.iloc[src_b, new.columns.get_loc(f"ang_integration_{r}")] = nain
        touched[src_b] = True
        td_all = new[f"ang_total_depth_{r}"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            new[f"ang_choice_norm_{r}"] = np.log(choice + 1.0) / np.log(td_all + 3.0)
    touched &= ~closed
    return new.iloc[np.flatnonzero(touched)]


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
        from src.features.events import load_log, venue_geometries

        venues = venue_geometries(site.pbf, load_log()["venues"], site.crs)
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
    net: _Network, keep: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The counts and distances on the graph with only `keep` edges, by the training code:
    amenity counts, transit distances, jobs and businesses within reach, degree, the main
    connected part and venue distances. Rows are the kept edges' segment ids."""
    from src.features.segment_features import amenity_features, transit_features
    from src.features.surroundings import weighted_reach

    fcfg = net.fcfg
    edges = net.edges.iloc[keep].reset_index(drop=True)
    nodes = net.nodes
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
    unknown = [s for s in dict.fromkeys(asked) if s not in tables.segments.index]
    if unknown:
        raise UnknownSegments(unknown)
    closed = closed_after(edits)
    base = {f.name: getattr(tables, f.name) for f in dataclasses.fields(SiteTables)}
    notes: list[str] = []
    reopened = {s for e in edits if e.kind == "reopen" for s in e.segment_ids} - {
        s for e in edits if e.kind == "close" for s in e.segment_ids
    }
    if reopened:
        notes.append(
            f"{len(reopened)} segment(s) reopened that weren't closed: no change"
        )
    if not closed:
        return EditedTables(**base, closed=closed, notes=notes)

    t0 = time.perf_counter()
    net = _network(tables.site)
    sid = net.edges["segment_id"].to_numpy()
    missing = closed - set(sid)
    if missing:
        raise UnknownSegments(sorted(missing))
    is_closed = np.isin(sid, list(closed))

    # Network metrics on the metric graph.
    mrows = np.flatnonzero(net.in_metric)
    metric_edges = net.edges.iloc[mrows].reset_index(drop=True)
    mclosed = is_closed[mrows]
    stored_m = (
        net.stored.iloc[mrows][net.metric_cols].astype("float64").reset_index(drop=True)
    )
    upd = metric_updates(
        metric_edges, mclosed, stored_m, net.fcfg["network_metrics"]["radii_m"]
    )
    upd.index = metric_edges["segment_id"].to_numpy()[upd.index]

    # Counts and distances on the whole edited graph.
    counts, venue = count_features(net, np.flatnonzero(~is_closed))
    counts = counts.set_index("segment_id")

    cols = [
        c for c in tables.segments.columns if c in counts.columns or c in upd.columns
    ]
    before = tables.segments.loc[counts.index, cols]
    after = before.astype("float64")
    cc = [c for c in cols if c in counts.columns and c not in upd.columns]
    after[cc] = counts[cc].astype("float64")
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
    notes.append(
        "Closed segments keep their stored features; they're cut from the network, not predicted."
    )
    log.info(
        "closure of %d segment(s): %d values changed on %d segments in %.1f s",
        len(closed),
        len(changed),
        changed["segment_id"].nunique(),
        time.perf_counter() - t0,
    )
    base.update(segments=segments, fcfg=fcfg)
    return EditedTables(**base, closed=closed, changed=changed, notes=notes)

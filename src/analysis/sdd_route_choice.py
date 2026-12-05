"""Check the walkers' route rule against real campus routes (docs/simulation/route_choice_sdd.md).

    python -m src.analysis.sdd_route_choice [--tracks PATH] [--out DIR] [--docs DIR]

The walkers pick routes as noisy shortest paths (walkers.sample_routes) and share walkers
between them by length (walkers.route_shape, beta from configs/simulation.yaml). This script
asks whether that rule matches the paths pedestrians took in the Stanford Drone Dataset,
including shortcuts across open space. Settings: configs/analysis.yaml, `sdd_route_choice`.

1. Each video's tracks are split in time: one-minute blocks alternate between halves A and
   B, and a track goes with the block of its first frame in view. Each half builds the
   walkable space once: cells of an 8 px grid visited by a track of any class, dilated by one
   cell, joined 8-connected (diagonals weigh sqrt 2). The other half's pedestrian tracks are
   the trips. (A split by video doesn't work: the videos of a scene were filmed from
   different spots. `video_split_check` measures how badly it would cover.)
2. Each trip is rasterised to a chain of cells. Its origin and destination snap to the
   nearest walkable cell; trips outside the walkable space are counted and dropped.
3. Routes come from walkers.sample_routes on the grid graph and their shares from
   walkers.route_shape. The search is cut to cells that any route could use (below), which
   doesn't change which routes can be drawn. Baselines: the straight line and the single
   shortest walkable path.
4. Per trip: detour ratio (path length over the shortest walkable path length, both in grid
   steps, so a straight walk scores 1); overlap (share of the observed cells within a few
   cells of a route, weighted by route share); the observed detour's place in the model's
   detour distribution (PIT); and the share of the length spent off the main paths.

Licence: the Stanford Drone Dataset is CC BY-NC-SA 3.0. This is validation only: nothing is
fitted to it, and nothing it produces ships (CLAUDE.md core rule 5). Results stay in pixels,
because the dataset has no scale.
"""

from __future__ import annotations

import argparse
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from src.ingest.common import REPO_ROOT, setup_logging
from src.simulation import walkers

log = logging.getLogger("stoa.analysis.sdd_route_choice")
SQRT2 = math.sqrt(2.0)
# Right, down, down-right and down-left: each undirected grid edge once.
OFFSETS = ((0, 1, 1.0), (1, 0, 1.0), (1, 1, SQRT2), (1, -1, SQRT2))
TOL = 1e-9


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """This analysis's settings, with the route rule's settings from the walkers' config."""
    with open(path or REPO_ROOT / "configs" / "analysis.yaml") as f:
        s = dict(yaml.safe_load(f)["sdd_route_choice"])
    ref = s["route_settings"]
    with open(REPO_ROOT / ref["config"]) as f:
        w = yaml.safe_load(f)["areas"][ref["area"]]["walkers"]
    s["route_draws"] = int(w["route_draws"])
    s["route_noise"] = float(w["route_noise"])
    s["length_beta"] = float(w["length_beta"])
    return s


def video_number(video: str) -> int:
    return int(video.removeprefix("video"))


def load_tracks(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows in view (lost rows dropped), and each video's frame size from all its rows."""
    cols = ["scene", "video", "track_id", "frame", "x", "y", "label", "lost"]
    t = pd.read_parquet(path, columns=cols)
    frames = (
        t.groupby(["scene", "video"], observed=True)[["x", "y"]]
        .max()
        .rename(columns={"x": "width", "y": "height"})
        .reset_index()
    )
    t = t[~t["lost"]].drop(columns="lost").reset_index(drop=True)
    t["label"] = t["label"].astype(str)
    return t, frames


# Views and halves ---------------------------------------------------------------------


def cell_counts(
    tracks: pd.DataFrame, shape: tuple[int, int], cell_px: float
) -> np.ndarray:
    """How many distinct tracks visit each cell (a track counts once per cell)."""
    h, w = shape
    cy = np.clip((tracks["y"].to_numpy() // cell_px).astype(int), 0, h - 1)
    cx = np.clip((tracks["x"].to_numpy() // cell_px).astype(int), 0, w - 1)
    key = pd.DataFrame(
        {
            "video": tracks["video"].to_numpy(),
            "track": tracks["track_id"].to_numpy(),
            "cell": cy * w + cx,
        }
    ).drop_duplicates()
    return np.bincount(key["cell"].to_numpy(), minlength=h * w).reshape(shape)


def lines_up(a: np.ndarray, b: np.ndarray, min_corr: float, ratio: float) -> bool:
    """Whether two standardised track maps line up at zero shift.

    The correlation at zero shift must reach `min_corr` and be at least `ratio` of the best
    correlation over all shifts.
    """
    cc = fftconvolve(a, b[::-1, ::-1], mode="same") / a.size
    zero = cc[a.shape[0] // 2, a.shape[1] // 2]
    return bool(zero >= min_corr and zero >= ratio * cc.max())


def view_groups(scene_tracks: pd.DataFrame, views: dict[str, Any]) -> list[list[str]]:
    """Videos of one scene grouped into views filmed from the same spot."""
    c = views["cell_px"]
    shape = (
        int(scene_tracks["y"].max() // c) + 1,
        int(scene_tracks["x"].max() // c) + 1,
    )
    videos = sorted(scene_tracks["video"].unique(), key=video_number)
    maps = {}
    for v in videos:
        m = np.log1p(cell_counts(scene_tracks[scene_tracks["video"] == v], shape, c))
        m = ndimage.gaussian_filter(m.astype(float), views["blur_cells"])
        maps[v] = (m - m.mean()) / (m.std() or 1.0)
    groups: list[list[str]] = []
    for v in videos:
        for g in groups:
            if all(
                lines_up(maps[v], maps[u], views["min_corr"], views["min_corr_ratio"])
                for u in g
            ):
                g.append(v)
                break
        else:
            groups.append([v])
    return groups


def split_halves(videos: list[str]) -> tuple[list[str], list[str]]:
    """Videos in number order alternate between halves A and B."""
    ordered = sorted(videos, key=video_number)
    return ordered[0::2], ordered[1::2]


# Walkable space and the grid graph -----------------------------------------------------


def walkable(counts: np.ndarray, min_tracks: int, dilate_cells: int) -> np.ndarray:
    mask = counts >= min_tracks
    if dilate_cells > 0:
        mask = ndimage.binary_dilation(
            mask, structure=np.ones((3, 3), bool), iterations=dilate_cells
        )
    return mask


def main_paths(counts: np.ndarray, mask: np.ndarray, share: float) -> np.ndarray:
    """The busiest `share` of walkable cells by track count.

    Counts tie, so the cells at the cut count are all in or all out, whichever leaves the
    share nearer the target.
    """
    if not mask.any():
        return mask.copy()
    cut = np.quantile(counts[mask], 1.0 - share)
    wide, narrow = mask & (counts >= cut), mask & (counts > cut)
    n = mask.sum()
    if abs(narrow.sum() / n - share) < abs(wide.sum() / n - share):
        return narrow
    return wide


def grid_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected 8-connected edges between walkable cells, as flat cell ids and lengths."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    us, vs, ls = [], [], []
    for dy, dx, length in OFFSETS:
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        ok[ok] = mask[y2[ok], x2[ok]]
        us.append(ys[ok] * w + xs[ok])
        vs.append(y2[ok] * w + x2[ok])
        ls.append(np.full(int(ok.sum()), length))
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ls)


@dataclass
class Grid:
    """The walkable space of one video and fold, with its graph in sparse form."""

    mask: np.ndarray
    main: np.ndarray
    main_literal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    length: np.ndarray
    node_of: np.ndarray  # flat cell id -> node index, -1 off the walkable space
    cell_of: np.ndarray  # node index -> flat cell id
    csr: Any
    snap: np.ndarray  # flat cell id -> nearest walkable flat cell id
    snap_dist: np.ndarray  # distance in cells to that cell

    @classmethod
    def build(
        cls, mask: np.ndarray, main: np.ndarray, main_literal: np.ndarray | None = None
    ) -> Grid:
        u, v, length = grid_edges(mask)
        cell_of = np.flatnonzero(mask.ravel())
        node_of = np.full(mask.size, -1)
        node_of[cell_of] = np.arange(len(cell_of))
        n = len(cell_of)
        csr = coo_matrix((length, (node_of[u], node_of[v])), shape=(n, n)).tocsr()
        dist, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
        snap = (iy * mask.shape[1] + ix).ravel()
        literal = main if main_literal is None else main_literal
        return cls(
            mask, main, literal, u, v, length, node_of, cell_of, csr, snap, dist.ravel()
        )

    @property
    def width(self) -> int:
        return self.mask.shape[1]


def candidate_graph(
    grid: Grid, origin: int, target: int, noise: float
) -> tuple[nx.Graph, float, list[int]] | None:
    """The part of the grid any noisy shortest path from origin to target can use.

    Every edge's cost is its length times a factor between 1 and 1 + noise, so a route's
    length is at most (1 + noise) times the shortest length, and so is the length through any
    cell on it. Cells further than that are dropped; the routes that can be drawn don't
    change. Returns the graph (flat cell ids as nodes, as walkers.build_graph's segments),
    the shortest length and the shortest path, or None when the two aren't connected.
    """
    o, d = grid.node_of[origin], grid.node_of[target]
    d_o, pred = dijkstra(grid.csr, directed=False, indices=o, return_predecessors=True)
    best = d_o[d]
    if not np.isfinite(best):
        return None
    bound = (1.0 + noise) * best + 1e-6
    d_d = dijkstra(grid.csr, directed=False, indices=d, limit=bound)
    keep = d_o + d_d <= bound
    nu, nv = grid.node_of[grid.u], grid.node_of[grid.v]
    sel = keep[nu] & keep[nv]
    graph = nx.Graph()
    graph.add_nodes_from([int(origin), int(target)])
    graph.add_edges_from(
        (int(a), int(b), {"length_m": float(c), "segment_id": f"{a}_{b}"})
        for a, b, c in zip(grid.u[sel], grid.v[sel], grid.length[sel])
    )
    path, node = [int(d)], int(d)
    while node != o:
        node = int(pred[node])
        path.append(node)
    shortest = [int(grid.cell_of[n]) for n in reversed(path)]
    return graph, float(best), shortest


def route_cells(route: walkers.Route, origin: int) -> list[int]:
    """A route's cells in order, from its segment ids."""
    cells, here = [origin], origin
    for segment in route.segments:
        a, b = (int(s) for s in segment.split("_"))
        here = b if here == a else a
        cells.append(here)
    return cells


# Observed paths --------------------------------------------------------------------------


def line_cells(y0: int, x0: int, y1: int, x1: int) -> list[tuple[int, int]]:
    """8-connected cells from one cell to another along a straight line (Bresenham)."""
    cells = []
    dy, dx = abs(y1 - y0), abs(x1 - x0)
    sy, sx = (1 if y1 > y0 else -1), (1 if x1 > x0 else -1)
    err = dx - dy
    y, x = y0, x0
    while True:
        cells.append((y, x))
        if y == y1 and x == x1:
            return cells
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def taut(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Drop each cell whose kept predecessor already touches its successor.

    A line rasterised point by point turns some diagonal steps into two side steps, and
    box jitter adds one-cell step-backs; both add length nobody walked. One forward pass,
    so a real walk out and back is not unwound. Applied to observed and model chains alike.
    """
    if len(cells) < 3:
        return list(dict.fromkeys(cells))
    out = [cells[0]]
    for i in range(1, len(cells) - 1):
        c, nxt = cells[i], cells[i + 1]
        if c == out[-1]:
            continue
        if max(abs(out[-1][0] - nxt[0]), abs(out[-1][1] - nxt[1])) <= 1:
            continue
        out.append(c)
    if cells[-1] != out[-1]:
        out.append(cells[-1])
    return out


def chain(cells: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Consecutive positions as an 8-connected chain, made taut."""
    filled: list[tuple[int, int]] = []
    for c in cells:
        if not filled:
            filled.append(c)
        else:
            filled += line_cells(*filled[-1], *c)[1:]
    return taut(filled)


def chain_length(cells: list[tuple[int, int]]) -> float:
    """Length in cells: 1 for a side step, sqrt 2 for a diagonal one."""
    a = np.asarray(cells)
    if len(a) < 2:
        return 0.0
    diag = np.abs(np.diff(a, axis=0)).sum(axis=1) == 2
    return float(len(a) - 1 + (SQRT2 - 1) * diag.sum())


def smoothed(track: pd.DataFrame, window: int, step: int) -> np.ndarray:
    """A track's box centres (x, y), smoothed by a centred moving average, every `step`th."""
    xy = track.sort_values("frame")[["x", "y"]].astype(float)
    xy = xy.rolling(window, center=True, min_periods=1).mean().to_numpy()
    keep = np.r_[np.arange(0, len(xy), step), len(xy) - 1]
    return xy[np.unique(keep)]


def to_cells(xy: np.ndarray, shape: tuple[int, int], cell_px: float) -> list:
    cy = np.clip((xy[:, 1] // cell_px).astype(int), 0, shape[0] - 1)
    cx = np.clip((xy[:, 0] // cell_px).astype(int), 0, shape[1] - 1)
    return list(zip(cy.tolist(), cx.tolist()))


def off_share(cells: list[tuple[int, int]], on: np.ndarray) -> float:
    """Share of a chain's length spent off the cells marked in `on`.

    Each step's length counts half for each of its two cells.
    """
    a = np.asarray(cells)
    if len(a) < 2:
        return float(not on[a[0][0], a[0][1]]) if len(a) else 0.0
    step = np.where(np.abs(np.diff(a, axis=0)).sum(axis=1) == 2, SQRT2, 1.0)
    off = (~on[a[:, 0], a[:, 1]]).astype(float)
    return float((step * (off[:-1] + off[1:]) / 2).sum() / step.sum())


def overlap(observed: np.ndarray, route: np.ndarray, radius: float) -> float:
    """Share of the observed cells within `radius` cells of the route's cells."""
    dist, _ = cKDTree(route).query(observed, distance_upper_bound=radius + 1e-9)
    return float(np.isfinite(dist).mean())


def pit(observed: float, values: np.ndarray, probs: np.ndarray, u: float) -> float:
    """Randomised PIT of an observed value in a discrete distribution (ties split by u)."""
    below = probs[values < observed - TOL].sum()
    equal = probs[np.abs(values - observed) <= TOL].sum()
    return float(min(1.0, below + u * equal))


# One trip --------------------------------------------------------------------------------


def trip_seed(seed: int, key: int) -> int:
    return int(np.random.SeedSequence([seed, key]).generate_state(1)[0])


def as_cells(flat: list[int], width: int) -> list[tuple[int, int]]:
    return [(c // width, c % width) for c in flat]


def score_trip(
    grid: Grid,
    cells: list[tuple[int, int]],
    settings: dict[str, Any],
    key: int,
    keep_routes: bool = False,
) -> dict[str, Any]:
    """Every metric for one trip, given its raw cells; `status` says if it was dropped."""
    w = grid.width
    first, last = cells[0][0] * w + cells[0][1], cells[-1][0] * w + cells[-1][1]
    flat = np.array([y * w + x for y, x in cells])
    out: dict[str, Any] = {
        "outside_share": float((~grid.mask.ravel()[flat]).mean()),
        "snap_cells": float(max(grid.snap_dist[first], grid.snap_dist[last])),
    }
    if (
        out["snap_cells"] > settings["max_snap_cells"]
        or out["outside_share"] > settings["max_outside_walkable"]
    ):
        return out | {"status": "outside"}
    origin, target = int(grid.snap[first]), int(grid.snap[last])
    if origin == target:
        return out | {"status": "same_cell"}
    found = candidate_graph(grid, origin, target, settings["route_noise"])
    if found is None:
        return out | {"status": "no_path"}
    graph, best, shortest = found
    o_yx, d_yx = (origin // w, origin % w), (target // w, target % w)
    obs = chain([o_yx, *cells, d_yx])
    obs_arr = np.asarray(obs)
    radius = settings["overlap_radius_cells"]
    min_share = settings["shortcut_min_share"]
    straight = line_cells(*o_yx, *d_yx)
    sp_cells = as_cells(shortest, w)
    obs_len = chain_length(obs)
    mains = {"": grid.main, "_literal": grid.main_literal}
    out |= {
        "status": "ok",
        "shortest_len": best,
        "straight_len": chain_length(straight),
        "obs_len": obs_len,
        "obs_detour": obs_len / best,
        "overlap_shortest": overlap(obs_arr, np.asarray(sp_cells), radius),
        "overlap_straight": overlap(obs_arr, np.asarray(straight), radius),
    }
    for name, path in (("obs", obs), ("shortest", sp_cells), ("straight", straight)):
        for tag, main in mains.items():
            off = off_share(path, main)
            out[f"{name}_off_main{tag}"] = off
            out[f"{name}_shortcut{tag}"] = float(off >= min_share)
    per_seed, dists, kept = [], [], {}
    for seed in settings["seeds"]:
        s = trip_seed(seed, key)
        routes = walkers.sample_routes(
            graph,
            [origin],
            {"trip": target},
            settings["route_draws"],
            settings["route_noise"],
            s,
        )
        share = walkers.route_shape(routes, settings["length_beta"])
        paths = [taut(as_cells(route_cells(r, origin), w)) for r in routes]
        detour = np.array([chain_length(p) for p in paths]) / best
        laps = np.array([overlap(obs_arr, np.asarray(p), radius) for p in paths])
        u = np.random.default_rng(s).random()
        row = {
            "n_routes": len(routes),
            "model_detour": float(share @ detour),
            "overlap_model": float(share @ laps),
            "pit": pit(out["obs_detour"], detour, share, u),
        }
        for tag, main in mains.items():
            offs = np.array([off_share(p, main) for p in paths])
            row[f"model_off_main{tag}"] = float(share @ offs)
            row[f"model_shortcut{tag}"] = float(share @ (offs >= min_share))
        per_seed.append(row)
        dists.append(pd.DataFrame({"seed": seed, "detour": detour, "share": share}))
        if keep_routes and seed == settings["seeds"][0]:
            kept = {"routes": paths, "shares": share}
    seeds = pd.DataFrame(per_seed)
    out |= seeds.mean().to_dict()
    out["pit_by_seed"] = seeds["pit"].tolist()
    out["detours"] = pd.concat(dists, ignore_index=True)
    if keep_routes:
        out |= kept | {
            "observed": obs,
            "shortest": sp_cells,
            "straight": straight,
        }
    return out


# A video and fold at a time ------------------------------------------------------------------


@dataclass
class Job:
    """One video and fold: the build half's track counts and the test half's trips."""

    scene: str
    video: str
    fold: int
    counts: np.ndarray
    trips: list[
        tuple[int, int, list[tuple[int, int]], float]
    ]  # track, key, cells, euclid
    test_tracks: list[int]


def grid_for(job: Job, settings: dict[str, Any]) -> Grid:
    """The walkable space and main paths of one video and fold.

    Main paths are the busiest share of visited cells (before dilation), dilated like the
    walkable space. The literal version, the busiest share of all walkable cells, is kept
    too: there the ring added by dilation (count zero) is a large part of the cells, so a
    walk along the edge of a path counts as off it.
    """
    share, dilate = settings["main_path_share"], settings["dilate_cells"]
    mask = walkable(job.counts, settings["min_tracks"], dilate)
    visited = job.counts >= settings["min_tracks"]
    main = walkable(main_paths(job.counts, visited, share), 1, dilate) & mask
    return Grid.build(mask, main, main_paths(job.counts, mask, share))


def run_job(
    job: Job, settings: dict[str, Any]
) -> tuple[list[dict], list[pd.DataFrame]]:
    grid = grid_for(job, settings)
    rows, dists = [], []
    for track, key, cells, euclid in job.trips:
        if not grid.mask.any():
            r = {"status": "empty_build_half"}
        else:
            r = score_trip(grid, cells, settings, key)
        base = {
            "scene": job.scene,
            "video": job.video,
            "fold": job.fold,
            "track_id": track,
            "key": key,
            "obs_euclid_detour": euclid,
        }
        d = r.pop("detours", None)
        if d is not None:
            dists.append(d.assign(key=key))
        rows.append(base | r)
    return rows, dists


def time_halves(video_tracks: pd.DataFrame, block_frames: int) -> pd.Series:
    """Each track's half (0 or 1): the parity of the block holding its first frame in view."""
    first = video_tracks.groupby("track_id")["frame"].min()
    return (first // block_frames % 2).astype(int)


def frame_shape(frame: pd.Series, cell_px: float) -> tuple[int, int]:
    return int(frame["height"] // cell_px) + 1, int(frame["width"] // cell_px) + 1


def trip_cells(
    tracks: pd.DataFrame, frame: pd.Series, settings: dict[str, Any]
) -> list[tuple[int, list[tuple[int, int]], float]]:
    """Pedestrian tracks that cross enough of the frame, as raw cells.

    With each, its smoothed length over its straight-line displacement, in pixels: a check
    on the grid's detour ratio.
    """
    cell = settings["cell_px"]
    shape = frame_shape(frame, cell)
    diag = math.hypot(frame["width"], frame["height"])
    out = []
    peds = tracks[tracks["label"] == settings["trip_label"]]
    for track, tr in peds.groupby("track_id"):
        xy = smoothed(tr, settings["smooth_frames"], settings["step_frames"])
        span = float(np.hypot(*(xy[-1] - xy[0])))
        if span >= settings["min_displacement_frac"] * diag:
            length = float(np.hypot(*np.diff(xy, axis=0).T).sum())
            out.append((int(track), to_cells(xy, shape, cell), length / span))
    return out


def make_jobs(
    tracks: pd.DataFrame, frames: pd.DataFrame, settings: dict[str, Any]
) -> list[Job]:
    """Every video and fold, with the build half's counts and the test half's trips."""
    cell = settings["cell_px"]
    jobs, key = [], 0
    frames = frames.set_index(["scene", "video"])
    for (scene, video), vt in tracks.groupby(["scene", "video"], sort=True):
        frame = frames.loc[(scene, video)]
        shape = frame_shape(frame, cell)
        half = time_halves(vt, settings["block_frames"])
        for fold in (0, 1):
            build = vt[vt["track_id"].isin(half.index[half == fold])]
            test = vt[vt["track_id"].isin(half.index[half != fold])]
            trips = []
            for track, cells, euclid in trip_cells(test, frame, settings):
                trips.append((track, key, cells, euclid))
                key += 1
            jobs.append(
                Job(
                    scene,
                    video,
                    fold,
                    cell_counts(build, shape, cell),
                    trips,
                    sorted(int(t) for t in test["track_id"].unique()),
                )
            )
    return jobs


def chunks(job: Job, size: int) -> list[Job]:
    return [
        Job(job.scene, job.video, job.fold, job.counts, job.trips[i : i + size], [])
        for i in range(0, len(job.trips), size)
    ]


def on_walkable(
    counts: np.ndarray, test: pd.DataFrame, settings: dict[str, Any]
) -> float:
    """Share of the test half's pedestrian positions that land on the walkable space."""
    mask = walkable(counts, settings["min_tracks"], settings["dilate_cells"])
    p = test[test["label"] == settings["trip_label"]]
    if p.empty:
        return float("nan")
    h, w = mask.shape
    cy = np.clip((p["y"].to_numpy() // settings["cell_px"]).astype(int), 0, h - 1)
    cx = np.clip((p["x"].to_numpy() // settings["cell_px"]).astype(int), 0, w - 1)
    return float(mask[cy, cx].mean())


def fold_table(
    jobs: list[Job], tracks: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    """Per video and fold: walkable cells, main-path share, coverage of the test half."""
    rows = []
    by_video = dict(iter(tracks.groupby(["scene", "video"])))
    for job in jobs:
        grid = grid_for(job, settings)
        vt = by_video[(job.scene, job.video)]
        test = vt[vt["track_id"].isin(job.test_tracks)]
        rows.append(
            {
                "scene": job.scene,
                "video": job.video,
                "fold": job.fold,
                "walkable_share": float(grid.mask.mean()),
                "main_share": float(grid.main.sum() / max(grid.mask.sum(), 1)),
                "main_literal_share": float(
                    grid.main_literal.sum() / max(grid.mask.sum(), 1)
                ),
                "ped_rows_on_walkable": on_walkable(job.counts, test, settings),
                "trips": len(job.trips),
            }
        )
    return pd.DataFrame(rows)


def video_split_check(
    tracks: pd.DataFrame, frames: pd.DataFrame, settings: dict[str, Any]
) -> pd.DataFrame:
    """How well a split by video would cover: views, halves and coverage of the test half."""
    cell = settings["cell_px"]
    frames = frames.set_index(["scene", "video"])
    rows = []
    for scene in sorted(tracks["scene"].unique()):
        st = tracks[tracks["scene"] == scene]
        for i, group in enumerate(view_groups(st, settings["views"])):
            row = {"scene": scene, "view": i, "videos": " ".join(group)}
            if len(group) < 2:
                rows.append(row | {"fold": None})
                continue
            gf = frames.loc[[(scene, v) for v in group]]
            shape = (
                int(gf["height"].max() // cell) + 1,
                int(gf["width"].max() // cell) + 1,
            )
            halves = split_halves(group)
            for fold, (build, test) in enumerate([halves, halves[::-1]]):
                counts = cell_counts(st[st["video"].isin(build)], shape, cell)
                rows.append(
                    row
                    | {
                        "fold": fold,
                        "build": " ".join(build),
                        "test": " ".join(test),
                        "ped_rows_on_walkable": on_walkable(
                            counts, st[st["video"].isin(test)], settings
                        ),
                    }
                )
    return pd.DataFrame(rows)


# Summaries -------------------------------------------------------------------------------


def bootstrap(values: np.ndarray, stat, n: int, seed: int, level: float) -> tuple:
    """The statistic and its percentile interval over trips resampled with replacement."""
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    draws = np.array([stat(values[i]) for i in idx])
    a = (1 - level) / 2
    return (
        float(stat(values)),
        float(np.quantile(draws, a)),
        float(np.quantile(draws, 1 - a)),
    )


METRICS = {
    # name: (column, statistic)
    "observed detour, median": ("obs_detour", np.median),
    "observed detour, mean": ("obs_detour", np.mean),
    "observed detour, 90th percentile": (
        "obs_detour",
        lambda v: np.quantile(v, 0.9),
    ),
    "observed detour over 1.1": ("obs_detour", lambda v: np.mean(v > 1.1)),
    "observed detour in pixels (smoothed track), median": (
        "obs_euclid_detour",
        np.median,
    ),
    "model detour (share-weighted), median": ("model_detour", np.median),
    "model detour (share-weighted), mean": ("model_detour", np.mean),
    "model detour (unweighted mean of routes), median": (
        "model_detour_unweighted",
        np.median,
    ),
    "longest drawn route's detour, median": ("route_max", np.median),
    "observed detour below every drawn route": ("obs_below_routes", np.mean),
    "observed detour above every drawn route": ("obs_above_routes", np.mean),
    "overlap, model": ("overlap_model", np.mean),
    "overlap, shortest path": ("overlap_shortest", np.mean),
    "overlap, straight line": ("overlap_straight", np.mean),
    "overlap, model minus shortest path": ("d_model_shortest", np.mean),
    "overlap, model minus straight line": ("d_model_straight", np.mean),
    "PIT, mean (0.5 if calibrated)": ("pit", np.mean),
    "PIT below 0.1 (0.1 if calibrated)": ("pit", lambda v: np.mean(v < 0.1)),
    "PIT above 0.9 (0.1 if calibrated)": ("pit", lambda v: np.mean(v > 0.9)),
    "shortcut share, observed": ("obs_shortcut", np.mean),
    "shortcut share, model": ("model_shortcut", np.mean),
    "shortcut share, shortest path": ("shortest_shortcut", np.mean),
    "shortcut share, straight line": ("straight_shortcut", np.mean),
    "shortcut share, observed minus model": ("d_shortcut", np.mean),
    "off-main share of length, observed": ("obs_off_main", np.mean),
    "off-main share of length, model": ("model_off_main", np.mean),
    "literal main paths: shortcut share, observed": ("obs_shortcut_literal", np.mean),
    "literal main paths: shortcut share, model": ("model_shortcut_literal", np.mean),
    "literal main paths: shortcut share, shortest path": (
        "shortest_shortcut_literal",
        np.mean,
    ),
}


def route_range(trips: pd.DataFrame, detours: pd.DataFrame) -> pd.DataFrame:
    """Add where each observed detour sits against the range of the model's routes.

    Per trip and seed: the shortest and longest drawn route's detour, whether the observed
    detour is below or above all of them (then no weighting of these routes could make it a
    typical draw), and the unweighted mean detour next to the share-weighted one. Averaged
    over seeds.
    """
    d = detours.assign(weighted=detours["detour"] * detours["share"])
    per = d.groupby(["key", "seed"]).agg(
        route_min=("detour", "min"),
        route_max=("detour", "max"),
        model_detour_unweighted=("detour", "mean"),
    )
    obs = trips.set_index("key")["obs_detour"]
    o = obs.reindex(per.index.get_level_values("key")).to_numpy()
    per["obs_below_routes"] = (o < per["route_min"] - TOL).astype(float)
    per["obs_above_routes"] = (o > per["route_max"] + TOL).astype(float)
    per = per.groupby("key").mean()
    return trips.drop(columns=per.columns, errors="ignore").merge(
        per, left_on="key", right_index=True, how="left"
    )


def summarise(trips: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Each metric overall and per scene, with bootstrap intervals over trips."""
    ok = trips[trips["status"] == "ok"].copy()
    ok["d_model_shortest"] = ok["overlap_model"] - ok["overlap_shortest"]
    ok["d_model_straight"] = ok["overlap_model"] - ok["overlap_straight"]
    ok["d_shortcut"] = ok["obs_shortcut"] - ok["model_shortcut"]
    b = settings["bootstrap"]
    rows = []
    for scene, part in [("all", ok), *ok.groupby("scene")]:
        for name, (col, stat) in METRICS.items():
            est, lo, hi = bootstrap(part[col], stat, b["n"], b["seed"], b["level"])
            rows.append(
                {
                    "scene": scene,
                    "metric": name,
                    "trips": len(part),
                    "estimate": est,
                    "lower": lo,
                    "upper": hi,
                }
            )
    return pd.DataFrame(rows)


def pit_histogram(trips: pd.DataFrame, bins: int) -> pd.DataFrame:
    """PIT counts per bin, each seed's PIT counted as a third of a trip."""
    ok = trips[trips["status"] == "ok"]
    values = np.concatenate(ok["pit_by_seed"].to_numpy())
    weights = np.full(len(values), len(ok) / max(len(values), 1))
    counts, edges = np.histogram(values, bins=bins, range=(0, 1), weights=weights)
    return pd.DataFrame(
        {
            "lower": edges[:-1],
            "upper": edges[1:],
            "trips": counts,
            "share": counts / len(ok),
        }
    )


# Figures ---------------------------------------------------------------------------------


def figures(
    jobs: list[Job],
    trips: pd.DataFrame,
    detours: pd.DataFrame,
    hist: pd.DataFrame,
    settings: dict[str, Any],
    out: Path,
) -> None:
    """Three small figures for the doc: detour ratios, the PIT histogram, two example trips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid_c = "#191919", "#666666", "#e6e6e6"
    model_c, base_c = "#257de0", "#f47230"  # categorical slots 1 and 2
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": muted,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    ok = trips[trips["status"] == "ok"]

    # 1. Detour ratio, observed against the model: cumulative share of trips. Each trip
    # weighs one on both sides; the model's weight is split by route share and seed.
    w = detours.merge(ok[["key"]], on="key")
    w = w.assign(weight=w["share"] / len(settings["seeds"]) / len(ok)).sort_values(
        "detour"
    )
    obs = np.sort(ok["obs_detour"].to_numpy())
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.grid(axis="y", color=grid_c, lw=0.8)
    ax.step(obs, np.arange(1, len(obs) + 1) / len(obs), where="post", color=ink, lw=2)
    ax.step(w["detour"], w["weight"].cumsum(), where="post", color=model_c, lw=2)
    ax.set_xlim(0.95, 1.6)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Detour ratio (path length / shortest walkable path)")
    ax.set_ylabel("Share of trips at or below")
    ax.legend(
        ["observed", "model routes (share-weighted)"], frameon=False, loc="lower right"
    )
    fig.tight_layout()
    fig.savefig(out / "detour_ratio.png", dpi=150)
    plt.close(fig)

    # 2. PIT histogram.
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    ax.grid(axis="y", color=grid_c, lw=0.8)
    ax.set_axisbelow(True)
    width = hist["upper"] - hist["lower"]
    ax.bar(
        hist["lower"] + 0.004,
        hist["share"],
        width=width - 0.008,
        align="edge",
        color=model_c,
    )
    ax.axhline(1 / len(hist), color=ink, lw=1, ls="--")
    ax.annotate(
        "flat = calibrated",
        (0.5, 1 / len(hist)),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        color=ink,
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Observed detour's place in the model's detour distribution (PIT)")
    ax.set_ylabel("Share of trips")
    fig.tight_layout()
    fig.savefig(out / "pit.png", dpi=150)
    plt.close(fig)

    # 3. Two trips from the video and fold with most trips: the one nearest the median model
    # overlap, and the one that spends the largest share of its length off the main paths
    # among those with a detour under 1.5.
    sizes = ok.groupby(["scene", "video", "fold"]).size().sort_values(ascending=False)
    scene, video, fold = sizes.index[0]
    part = ok[(ok["scene"] == scene) & (ok["video"] == video) & (ok["fold"] == fold)]
    gap = (part["overlap_model"] - part["overlap_model"].median()).abs()
    typical = part.loc[gap.idxmin()]
    calm = part[part["obs_detour"] < 1.5]
    shortcut = (calm if len(calm) else part).nlargest(1, "obs_off_main").iloc[0]
    job = next(j for j in jobs if (j.scene, j.video, j.fold) == (scene, video, fold))
    grid = grid_for(job, settings)
    by_key = {t[1]: t[2] for t in job.trips}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4))
    for ax, row, title in zip(
        axes, [typical, shortcut], ["Median-overlap trip", "Most off-path trip"]
    ):
        key = int(row["key"])
        r = score_trip(grid, by_key[key], settings, key, keep_routes=True)
        bg = np.where(grid.main, 0.70, np.where(grid.mask, 0.90, 1.0))
        ax.imshow(bg, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        top = max(r["shares"])
        for path, s in sorted(zip(r["routes"], r["shares"]), key=lambda t: t[1]):
            a = np.asarray(path)
            ax.plot(
                a[:, 1], a[:, 0], color=model_c, lw=1.2, alpha=0.15 + 0.85 * s / top
            )
        a = np.asarray(r["shortest"])
        ax.plot(a[:, 1], a[:, 0], color=base_c, lw=1.4, ls="--")
        a = np.asarray(r["observed"])
        ax.plot(a[:, 1], a[:, 0], color=ink, lw=2)
        ax.set_title(
            f"{title}\nmodel overlap {r['overlap_model']:.2f}, "
            f"detour {r['obs_detour']:.2f}, off main {r['obs_off_main']:.0%}",
            fontsize=9,
            color=ink,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [
        plt.Line2D([], [], color=ink, lw=2, label="observed"),
        plt.Line2D(
            [], [], color=model_c, lw=1.2, label="model routes (darker = larger share)"
        ),
        plt.Line2D(
            [], [], color=base_c, lw=1.4, ls="--", label="shortest walkable path"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        f"{scene} {video}, fold {fold}. Light grey: walkable; mid grey: main paths",
        fontsize=9,
        color=ink,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out / "example_routes.png", dpi=150)
    plt.close(fig)


# Command line ----------------------------------------------------------------------------


def run(
    tracks_path: Path, out: Path, docs: Path, settings: dict[str, Any]
) -> pd.DataFrame:
    for p in (out, docs):
        if p.is_symlink():
            raise SystemExit(f"{p} is a symlink; write to a real directory")
        p.mkdir(parents=True, exist_ok=True)
    log.info(
        "route rule: draws %d, noise %.2f, beta %.2f, seeds %s",
        settings["route_draws"],
        settings["route_noise"],
        settings["length_beta"],
        settings["seeds"],
    )
    if settings["split"] != "time_blocks":
        raise SystemExit(f"unknown split {settings['split']!r}")
    tracks, frames = load_tracks(tracks_path)
    jobs = make_jobs(tracks, frames, settings)
    folds = fold_table(jobs, tracks, settings)
    views = video_split_check(tracks, frames, settings)
    del tracks
    log.info("%d video folds, %d trips", len(jobs), sum(len(j.trips) for j in jobs))
    tasks = [c for j in jobs for c in chunks(j, 20)]
    rows, dists = [], []
    with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
        futures = [pool.submit(run_job, t, settings) for t in tasks]
        for i, f in enumerate(futures):
            r, d = f.result()
            rows += r
            dists += d
            if (i + 1) % 10 == 0:
                log.info("%d of %d chunks done", i + 1, len(tasks))
    trips = pd.DataFrame(rows)
    detours = pd.concat(dists, ignore_index=True)
    trips.to_parquet(out / "trips.parquet")
    detours.to_parquet(out / "model_detours.parquet")
    views.to_csv(docs / "video_split_check.csv", index=False)
    folds.to_csv(docs / "folds.csv", index=False)
    return report(jobs, trips, detours, docs, settings)


def report(
    jobs: list[Job],
    trips: pd.DataFrame,
    detours: pd.DataFrame,
    docs: Path,
    settings: dict[str, Any],
) -> pd.DataFrame:
    """Summary tables and figures from the per-trip results."""
    trips = route_range(trips, detours)
    status = (
        trips.groupby(["scene", "status"]).size().unstack(fill_value=0).reset_index()
    )
    summary = summarise(trips, settings)
    hist = pit_histogram(trips, settings["pit_bins"])
    status.to_csv(docs / "trip_status.csv", index=False)
    summary.to_csv(docs / "summary.csv", index=False)
    hist.to_csv(docs / "pit_histogram.csv", index=False)
    figures(jobs, trips, detours, hist, settings, docs)
    return summary


def main() -> None:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tracks", type=Path, default=REPO_ROOT / settings["tracks"])
    ap.add_argument("--out", type=Path, default=REPO_ROOT / settings["output_dir"])
    ap.add_argument("--docs", type=Path, default=REPO_ROOT / settings["docs_dir"])
    ap.add_argument("--workers", type=int, default=settings["workers"])
    ap.add_argument(
        "--report-only",
        action="store_true",
        help="rebuild the tables and figures from the saved per-trip results",
    )
    args = ap.parse_args()
    setup_logging()
    settings["workers"] = args.workers
    if args.report_only:
        tracks, frames = load_tracks(args.tracks)
        jobs = make_jobs(tracks, frames, settings)
        del tracks
        summary = report(
            jobs,
            pd.read_parquet(args.out / "trips.parquet"),
            pd.read_parquet(args.out / "model_detours.parquet"),
            args.docs,
            settings,
        )
    else:
        summary = run(args.tracks, args.out, args.docs, settings)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summary[summary["scene"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()

import math

import numpy as np
import pandas as pd
import pytest
import yaml

from src.analysis import sdd_route_choice as sdd
from src.ingest.common import REPO_ROOT
from src.simulation import walkers

SETTINGS = {
    "max_snap_cells": 3,
    "max_outside_walkable": 0.2,
    "route_noise": 0.6,
    "route_draws": 20,
    "length_beta": 3.0,
    "overlap_radius_cells": 1,
    "shortcut_min_share": 0.2,
    "seeds": [7, 11, 23],
}


def walled_grid() -> tuple[sdd.Grid, np.ndarray]:
    """A 21 x 21 open square with a wall down the middle, open at the top."""
    mask = np.ones((21, 21), bool)
    mask[4:, 10] = False
    main = mask.copy()
    main[:, :4] = False  # a strip on the left that isn't main path
    return sdd.Grid.build(mask, main), mask


def test_line_cells_and_lengths():
    diag = sdd.line_cells(0, 0, 5, 5)
    assert diag == [(i, i) for i in range(6)]
    assert sdd.chain_length(diag) == pytest.approx(5 * math.sqrt(2))
    shallow = sdd.line_cells(0, 0, 2, 6)
    assert shallow[0] == (0, 0) and shallow[-1] == (2, 6) and len(shallow) == 7
    # A straight walk scores the grid's shortest length: 4 side steps and 2 diagonals.
    assert sdd.chain_length(shallow) == pytest.approx(4 + 2 * math.sqrt(2))


def test_taut_removes_side_step_pairs_and_jitter_but_not_a_walk_back():
    staircase = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
    assert sdd.taut(staircase) == [(0, 0), (1, 1), (2, 2)]
    jitter = [(0, 0), (0, 1), (0, 0), (0, 1), (0, 2), (0, 3)]
    assert sdd.chain_length(sdd.taut(jitter)) == pytest.approx(3.0)
    out_and_back = [(0, i) for i in range(6)] + [(0, i) for i in range(4, -1, -1)]
    assert sdd.chain_length(sdd.taut(out_and_back)) >= 8.0
    # chain fills the gaps between positions and makes the result taut.
    assert sdd.chain([(0, 0), (0, 3)]) == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_overlap_pit_and_off_share():
    path = np.array([(0, i) for i in range(10)])
    assert sdd.overlap(path, path, 1) == 1.0
    assert sdd.overlap(path, path + [5, 0], 3) == 0.0
    assert sdd.overlap(path, path + [1, 0], 1) == 1.0
    values, probs = np.array([1.0, 1.1, 1.2]), np.array([0.5, 0.3, 0.2])
    assert sdd.pit(1.5, values, probs, 0.3) == pytest.approx(1.0)
    assert sdd.pit(0.9, values, probs, 0.3) == 0.0
    assert sdd.pit(1.1, values, probs, 0.5) == pytest.approx(0.5 + 0.15)
    on = np.zeros((1, 10), bool)
    on[0, :5] = True
    # Nine steps: four off, and the one across the edge counts half.
    assert sdd.off_share([(0, i) for i in range(10)], on) == pytest.approx(4.5 / 9)


def test_main_paths_keeps_about_half_with_ties():
    counts = np.array([[0, 1, 1, 1, 1, 1, 5, 9]])
    mask = np.ones_like(counts, bool)
    main = sdd.main_paths(counts, mask, 0.5)
    # The cut count is 1: taking every 1 keeps 7 of 8, leaving them out keeps 2 of 8.
    assert main.tolist() == [[False] * 6 + [True, True]]


def test_known_route_around_a_wall():
    grid, mask = walled_grid()
    # The walker goes up the left side, through the gap above the wall and down the right.
    up = [(r, 5) for r in range(15, 1, -1)]
    across = [(2, c) for c in range(6, 15)]
    down = [(r, 15) for r in range(3, 16)]
    cells = up + across + down
    r = sdd.score_trip(grid, cells, SETTINGS, key=1, keep_routes=True)
    assert r["status"] == "ok"
    # Shortest walkable path: 5 diagonal and 7 side steps up to the wall's end, the mirror
    # image down.
    assert r["shortest_len"] == pytest.approx(2 * (7 + 5 * math.sqrt(2)))
    assert r["obs_detour"] > 1.0
    assert r["shortest_len"] < r["obs_len"]
    # The straight line goes through the wall; the model's routes go round it.
    assert r["overlap_straight"] < 0.2
    assert r["overlap_model"] > r["overlap_straight"]
    for path in r["routes"]:
        assert all(mask[y, x] for y, x in path)
        assert path[0] == (15, 5) and path[-1] == (15, 15)
        assert any(y < 4 for y, _ in path)
    assert sum(r["shares"]) == pytest.approx(1.0)
    assert 0.0 <= r["pit"] <= 1.0 and len(r["pit_by_seed"]) == 3
    # The observed walk stays off the left strip, so all of it is on main paths.
    assert r["obs_off_main"] == 0.0 and r["obs_shortcut"] == 0.0


def test_trips_outside_the_walkable_space_are_dropped():
    through_wall = [(12, c) for c in range(2, 19)]
    big = np.ones((21, 21), bool)
    big[:, 8:13] = False
    gap = sdd.Grid.build(big, big)
    assert sdd.score_trip(gap, through_wall, SETTINGS, key=2)["status"] == "outside"
    split = np.ones((21, 21), bool)
    split[:, 10] = False
    cut = sdd.Grid.build(split, split)
    assert sdd.score_trip(cut, through_wall, SETTINGS, key=3)["status"] == "no_path"


def test_candidate_graph_keeps_every_route_the_noise_allows():
    grid, _ = walled_grid()
    o, d = 15 * 21 + 5, 15 * 21 + 15
    graph, best, shortest = sdd.candidate_graph(grid, o, d, 0.6)
    assert shortest[0] == o and shortest[-1] == d
    routes = walkers.sample_routes(graph, [o], {"t": d}, 20, 0.6, 7)
    assert len(routes) > 1
    assert all(best - 1e-9 <= r.length_m <= 1.6 * best + 1e-9 for r in routes)
    # With less noise, cells in the far corners can't be on any route and are cut.
    tight, _, _ = sdd.candidate_graph(grid, o, d, 0.2)
    assert 20 * 21 + 0 not in tight and 20 * 21 + 20 not in tight
    assert 2 * 21 + 10 in tight


def tracks_table() -> pd.DataFrame:
    rows = []
    for video in ("video0", "video1"):
        for track in range(6):
            start = track * 1000
            for f in range(start, start + 400, 10):
                rows.append(
                    {
                        "scene": "s",
                        "video": video,
                        "track_id": track,
                        "frame": f,
                        "x": 10.0 + (f - start) * 0.5,
                        "y": 50.0 + track,
                        "label": "Pedestrian" if track % 2 else "Biker",
                    }
                )
    return pd.DataFrame(rows)


def test_time_split_puts_no_track_in_both_halves():
    tracks = tracks_table()
    frames = pd.DataFrame(
        {"scene": "s", "video": ["video0", "video1"], "width": 400.0, "height": 120.0}
    )
    settings = {
        "cell_px": 8,
        "block_frames": 1800,
        "trip_label": "Pedestrian",
        "smooth_frames": 3,
        "step_frames": 2,
        "min_displacement_frac": 0.25,
    }
    jobs = sdd.make_jobs(tracks, frames, settings)
    assert len(jobs) == 4
    keys = [t[1] for j in jobs for t in j.trips]
    assert len(keys) == len(set(keys))
    for video in ("video0", "video1"):
        f0, f1 = [j for j in jobs if j.video == video]
        assert not set(f0.test_tracks) & set(f1.test_tracks)
        assert set(f0.test_tracks) | set(f1.test_tracks) == set(range(6))
        # Fold 0 builds from half 0 and tests half 1, so its counts hold half 0's tracks.
        half = sdd.time_halves(tracks[tracks["video"] == video], 1800)
        assert set(f0.test_tracks) == set(half.index[half == 1])
        assert f0.counts.sum() > 0 and f1.counts.sum() > 0
        # Only pedestrians are trips.
        assert all(t[0] % 2 == 1 for t in f0.trips + f1.trips)


def test_video_split_has_no_video_in_both_halves():
    videos = ["video10", "video2", "video0", "video7", "video3"]
    a, b = sdd.split_halves(videos)
    assert not set(a) & set(b) and set(a) | set(b) == set(videos)
    assert a == ["video0", "video3", "video10"] and b == ["video2", "video7"]


def test_view_groups_separate_shifted_videos():
    rng = np.random.default_rng(0)
    rows = []
    for video, dy in (("video0", 0), ("video1", 0), ("video2", 300)):
        for track in range(40):
            y = 100 + 8 * (track % 3) + dy
            for x in np.linspace(20, 600, 30):
                rows.append((video, track, x, y + rng.normal(0, 2)))
            x = 100 + 8 * (track % 3)
            for y2 in np.linspace(20, 360, 20):
                rows.append((video, 100 + track, x, y2 + dy))
    t = pd.DataFrame(rows, columns=["video", "track_id", "x", "y"])
    views = {"cell_px": 16, "blur_cells": 1.0, "min_corr": 0.4, "min_corr_ratio": 0.9}
    assert sdd.view_groups(t, views) == [["video0", "video1"], ["video2"]]


def test_settings_take_the_route_rule_from_the_walkers():
    s = sdd.load_settings()
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        w = yaml.safe_load(f)["areas"]["melbourne_park"]["walkers"]
    assert s["route_draws"] == w["route_draws"]
    assert s["route_noise"] == w["route_noise"]
    assert s["length_beta"] == w["length_beta"]
    assert s["seeds"] == [7, 11, 23]
    assert s["split"] == "time_blocks"


def test_route_range_flags_observed_detours_outside_the_drawn_routes():
    trips = pd.DataFrame({"key": [1, 2, 3], "obs_detour": [1.0, 1.05, 1.3]})
    detours = pd.DataFrame(
        {
            "key": [1, 1, 2, 2, 3, 3],
            "seed": 7,
            "detour": [1.02, 1.1, 1.02, 1.1, 1.02, 1.1],
            "share": [0.6, 0.4, 0.6, 0.4, 0.6, 0.4],
        }
    )
    out = sdd.route_range(trips, detours).set_index("key")
    assert out["obs_below_routes"].tolist() == [1.0, 0.0, 0.0]
    assert out["obs_above_routes"].tolist() == [0.0, 0.0, 1.0]
    assert out.loc[1, "route_max"] == pytest.approx(1.1)
    assert out.loc[1, "model_detour_unweighted"] == pytest.approx(1.06)


def test_main_paths_are_the_busy_visited_cells_dilated():
    counts = np.zeros((9, 9), int)
    counts[4, :] = 5  # a busy path across the middle
    counts[0, 0] = 1  # one quiet visited cell
    job = sdd.Job("s", "video0", 0, counts, [], [])
    settings = {"min_tracks": 1, "dilate_cells": 1, "main_path_share": 0.5}
    grid = sdd.grid_for(job, settings)
    assert grid.main[3:6, :].all() and not grid.main[0, 0]
    assert grid.mask[0, 0] and grid.mask[1, 1]
    # The literal version leaves out the dilation ring around the path.
    assert grid.main_literal[4, :].all() and not grid.main_literal[3, :].any()

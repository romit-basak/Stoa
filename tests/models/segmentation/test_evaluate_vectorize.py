"""Metrics, vectorizing detections and the augmented graph."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from src.models.segmentation import evaluate
from src.models.segmentation.augment import augmented_graph
from src.models.segmentation.config import TEST, Grid


def test_scores_and_confusion():
    pred = np.array([1, 1, 0, 0, 1], dtype=bool)
    truth = np.array([1, 0, 1, 0, 1], dtype=bool)
    c = evaluate.confusion(pred, truth)
    assert c.tolist() == [2, 1, 1]
    s = evaluate.scores(c)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["iou"] == pytest.approx(0.5)
    assert evaluate.scores(np.zeros(3))["f1"] == 0.0


def test_hits_within_tolerance():
    b = np.zeros((20, 20), dtype=bool)
    b[10, 10] = True
    rows, cols = np.array([10, 12, 15, 0]), np.array([13, 13, 10, 0])
    hit = evaluate.hits_at(b, rows, cols, radius=4)
    assert hit.tolist() == [True, True, False, False]


def test_path_recall_counts_only_the_split_and_informal(ways):
    grid = Grid(x0=300.0, y0=900.0, res=0.3, width=200, height=200, crs=6348)
    samples = evaluate.line_samples(ways, 1.0)
    split = np.full(grid.shape, TEST, dtype=np.uint8)
    split[:, 150:] = 1  # the east quarter is training
    binary = np.zeros(grid.shape, dtype=bool)
    r, _ = grid.rowcol(np.array([0.0]), np.array([850.0]))
    binary[r[0], :] = True  # the informal path at y=850 is detected along its length
    res = evaluate.path_recall(samples, binary, split, TEST, grid, radius=5)
    assert res["informal"]["recall"] == pytest.approx(1.0)
    assert res["informal"]["ways"] == 1
    # Only the 40 m of the informal path west of x=345 are in the test split.
    assert res["informal"]["length_m"] == pytest.approx(40.0, abs=1.5)
    # The crossing (x=330) is found only where it meets y=850.
    assert res["by_type"]["crossing"]["recall"] < 0.1


def test_trace_and_skeleton_lines():
    pytest.importorskip("skimage")
    from src.models.segmentation.vectorize import skeleton_lines, trace_skeleton

    skel = np.zeros((10, 10), dtype=bool)
    skel[2, 2:8] = True
    skel[2:8, 7] = True
    branches = trace_skeleton(skel)
    assert sum(len(b) for b in branches) >= 11
    grid = Grid(x0=0.0, y0=30.0, res=0.3, width=100, height=100, crs=6348)
    mask = np.zeros(grid.shape, dtype=bool)
    mask[48:53, 10:90] = True  # a 24 m long, 1.5 m wide bar
    lines = skeleton_lines(mask, grid, spur_m=3.0, simplify_m=0.5)
    assert len(lines) == 1
    assert lines[0].length == pytest.approx(24.0, abs=2.0)


def test_candidate_ids_are_stable_and_ends_snap():
    pytest.importorskip("skimage")
    from shapely import STRtree

    from src.models.segmentation.vectorize import candidate_id, snap_ends

    a = LineString([(0, 0), (10, 0.1)])
    b = LineString([(0, 0.05), (10, 0.12)])
    assert candidate_id(a, "seg") == candidate_id(b, "seg")
    nodes = gpd.GeoDataFrame({"node_id": [7]}, geometry=[Point(-3, 0)])
    edges = gpd.GeoDataFrame(
        {"segment_id": ["9-0"]}, geometry=[LineString([(14, -10), (14, 10)])]
    )
    line, info = snap_ends(
        a,
        nodes,
        edges,
        STRtree(list(nodes.geometry)),
        STRtree(list(edges.geometry)),
        5.0,
    )
    assert info["u_node"] == 7 and info["v_edge"] == "9-0"
    assert line.coords[0] == (-3.0, 0.0) and line.coords[-1][0] == pytest.approx(14.0)


def _graph():
    edges = gpd.GeoDataFrame(
        {
            "segment_id": ["1-0", "2-0"],
            "way_id": [1, 2],
            "k": [0, 0],
            "u": [10, 11],
            "v": [11, 12],
            "highway": ["footway", "footway"],
            "is_detected": [False, False],
            "length_m": [20.0, 20.0],
        },
        geometry=[LineString([(0, 0), (20, 0)]), LineString([(20, 0), (20, 20)])],
        crs=26919,
    )
    cand = gpd.GeoDataFrame(
        {
            "candidate_id": ["seg-aaaaaaaaaa", "seg-bbbbbbbbbb"],
            "mean_probability": [0.8, 0.3],
            "u_node": [10, None],
            "u_edge": [None, None],
            "v_node": [None, None],
            "v_edge": ["2-0", None],
            "model_version": ["m@1", "m@1"],
        },
        geometry=[LineString([(0, 0), (20, 10)]), LineString([(40, 40), (50, 50)])],
        crs=26919,
    )
    return edges, cand


def test_augmented_graph_flags_and_splits():
    edges, cand = _graph()
    out, nodes = augmented_graph(edges, cand)
    new = out[out.source == "segmentation"]
    assert set(new.segment_id) == {"seg-aaaaaaaaaa", "seg-bbbbbbbbbb"}
    assert (~new.confirmed).all() and new.is_detected.all()
    assert (out[out.source == "osm"].confirmed).all()
    # 2-0 was split where the first candidate meets it; the pieces share the new end node.
    assert "2-0" not in set(out.segment_id)
    pieces = out[out.segment_id.str.startswith("2-0.")]
    assert len(pieces) == 2
    a = new.set_index("segment_id").loc["seg-aaaaaaaaaa"]
    assert a.u == 10 and a.v == pieces.iloc[0].v == pieces.iloc[1].u
    # The free candidate has its own dead-end nodes, negative ids.
    b = new.set_index("segment_id").loc["seg-bbbbbbbbbb"]
    assert b.u < 0 and b.v < 0
    assert len(nodes) == len(pd.unique(pd.concat([out.u, out.v])))
    # The default graph is untouched.
    assert list(edges.segment_id) == ["1-0", "2-0"]


def test_augmented_graph_filters_by_probability_and_id():
    edges, cand = _graph()
    out, _ = augmented_graph(edges, cand, min_probability=0.5)
    assert set(out[out.source == "segmentation"].segment_id) == {"seg-aaaaaaaaaa"}
    out, _ = augmented_graph(edges, cand, ids=["seg-bbbbbbbbbb"])
    assert set(out[out.source == "segmentation"].segment_id) == {"seg-bbbbbbbbbb"}
    assert "2-0" in set(out.segment_id)

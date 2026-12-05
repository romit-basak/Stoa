import numpy as np
import pandas as pd
import pytest

from src.api.features import UnknownSegments
from src.features.graph import node_table
from src.features.network_metrics import network_metrics
from src.scenarios import closures as cl
from tests.features.conftest import make_network

RADII = [150, 300]
CFG = {"radii_m": RADII, "workers": 2}


def grid(n=9, step=60.0, seed=1):
    rng = np.random.default_rng(seed)
    pts = {
        i * n + j: (i * step + rng.normal(0, 6), j * step + rng.normal(0, 6))
        for i in range(n)
        for j in range(n)
    }
    links = []
    for i in range(n):
        for j in range(n):
            if i < n - 1:
                links.append((i * n + j, (i + 1) * n + j))
            if j < n - 1:
                links.append((i * n + j, i * n + j + 1))
    # A few diagonals, so turns aren't all right angles.
    links += [(10, 20), (30, 40), (41, 51)]
    return make_network(pts, links)[0]


def full(edges):
    m, _ = network_metrics(edges, node_table(edges)[0], CFG)
    return m.set_index("segment_id")[cl._metric_columns(RADII)]


@pytest.mark.parametrize("closed_ids", [["s40"], ["s40", "s41", "s100"], ["s144"]])
def test_closure_matches_a_full_recompute(closed_ids):
    edges = grid()
    stored = full(edges).reindex(edges["segment_id"]).reset_index(drop=True)
    closed = edges["segment_id"].isin(closed_ids).to_numpy()
    upd = cl.metric_updates(edges, closed, stored, RADII)
    upd.index = edges["segment_id"].to_numpy()[upd.index]

    expected = full(edges[~closed].reset_index(drop=True))
    got = stored.set_index(edges["segment_id"]).drop(index=closed_ids)
    got.loc[upd.index] = upd
    pd.testing.assert_frame_equal(
        got.sort_index(), expected.sort_index(), check_exact=False, rtol=1e-9, atol=1e-9
    )
    assert len(upd) > 0
    assert not set(upd.index) & set(closed_ids)


def test_no_closure_changes_nothing():
    edges = grid()
    stored = full(edges).reindex(edges["segment_id"]).reset_index(drop=True)
    upd = cl.metric_updates(edges, np.zeros(len(edges), dtype=bool), stored, RADII)
    assert upd.empty


def test_reopen_undoes_a_close_and_order_matters():
    a, b = ("s1", "s2"), ("s2",)
    assert cl.closed_after([cl.Edit("close", a), cl.Edit("reopen", b)]) == {"s1"}
    assert cl.closed_after([cl.Edit("reopen", b), cl.Edit("close", a)]) == {"s1", "s2"}
    assert cl.closed_after([cl.Edit("close", a), cl.Edit("reopen", a)]) == frozenset()


def tables_with(ids):
    t = object.__new__(cl.SiteTables)
    for f in cl.dataclasses.fields(cl.SiteTables):
        object.__setattr__(t, f.name, None)
    t.site = "test"
    t.segments = pd.DataFrame({"x": np.zeros(len(ids), dtype="float32")}, index=ids)
    t.calendar_years = set()
    return t


def test_unknown_ids_are_refused():
    with pytest.raises(UnknownSegments):
        cl.apply_edits(tables_with(["a"]), [cl.Edit("close", ("a", "nope"))])


def test_no_net_closure_returns_the_tables_unchanged_with_a_note():
    t = tables_with(["a", "b"])
    out = cl.apply_edits(t, [cl.Edit("reopen", ("a",))])
    assert isinstance(out, cl.EditedTables)
    assert out.closed == frozenset()
    assert out.changed.empty
    assert out.segments is t.segments
    assert any("reopened" in n for n in out.notes)
    with pytest.raises(TypeError):
        cl.apply_edits(out, [])


# --------------------------------------------------------------------------------------------
# Adding an entrance
# --------------------------------------------------------------------------------------------

SETTINGS = {"node_snap_m": 10.0, "max_link_m": 30.0}


def midpoint_off(edges, segment_id, offset):
    """A point `offset` metres to the side of a segment's middle."""
    line = edges.set_index("segment_id").geometry[segment_id]
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    m = line.interpolate(0.5, normalized=True)
    dx, dy = x1 - x0, y1 - y0
    norm = (dx**2 + dy**2) ** 0.5
    return (m.x - dy / norm * offset, m.y + dx / norm * offset)


def check_against_full(edges, edits):
    stored = full(edges).reindex(edges["segment_id"]).reset_index(drop=True)
    state = cl.network_after(edges, edits, SETTINGS, point_crs=None)
    removed = edges["segment_id"].isin(state.removed).to_numpy()
    added = state.in_graph()
    upd, new_vals = cl.network_updates(edges, removed, added, stored, RADII)
    upd.index = edges["segment_id"].to_numpy()[upd.index]

    edited = pd.concat(
        [edges[~removed], added[edges.columns]], ignore_index=True
    ).set_geometry("geometry")
    expected = full(edited)
    got = stored.set_index(edges["segment_id"]).loc[~removed]
    got.loc[upd.index] = upd
    got = pd.concat([got, new_vals]).rename_axis("segment_id")
    pd.testing.assert_frame_equal(
        got.sort_index(), expected.sort_index(), check_exact=False, rtol=1e-9, atol=1e-9
    )
    return state, upd


def test_an_entrance_that_splits_a_path_matches_a_full_recompute():
    edges = grid()
    state, upd = check_against_full(
        edges,
        [
            cl.Edit(
                "add_entrance", point=midpoint_off(edges, "s40", 12), ref="entrance-1"
            )
        ],
    )
    assert state.split == {"s40": ("s40.e1a", "s40.e1b")}
    assert set(state.added["segment_id"]) == {"entrance-1", "s40.e1a", "s40.e1b"}
    link = state.added.set_index("segment_id").loc["entrance-1"]
    assert link["length_m"] == pytest.approx(12, abs=0.5)
    assert link["joins"] == "s40.e1a" and link["template"] == "s40"
    assert len(upd) > 0


def test_an_entrance_near_a_node_joins_it_without_a_split():
    edges = grid()
    e = edges.set_index("segment_id")
    x, y = e.geometry["s40"].coords[0]
    state, _ = check_against_full(
        edges, [cl.Edit("add_entrance", point=(x + 3, y + 4), ref="entrance-2")]
    )
    assert state.split == {}
    [link] = state.added.itertuples()
    assert link.v == e.loc["s40", "u"] and link.length_m == pytest.approx(5)


def test_closures_and_entrances_together_match_a_full_recompute():
    edges = grid()
    edits = [
        cl.Edit("close", ("s41", "s100")),
        cl.Edit("add_entrance", point=midpoint_off(edges, "s40", 9), ref="entrance-1"),
        cl.Edit(
            "add_entrance", point=midpoint_off(edges, "s70", -15), ref="entrance-2"
        ),
        # Closing a split segment closes its pieces.
        cl.Edit("close", ("s70",)),
    ]
    state, _ = check_against_full(edges, edits)
    assert {"s41", "s100", "s70.e2a", "s70.e2b"} <= state.closed
    assert "s70" in state.split


def test_a_second_entrance_can_split_a_piece_and_closed_paths_are_skipped():
    edges = grid()
    pt = midpoint_off(edges, "s40", 12)
    state = cl.network_after(
        edges,
        [
            cl.Edit("add_entrance", point=pt, ref="entrance-1"),
            cl.Edit("add_entrance", point=(pt[0] + 0.1, pt[1] + 0.1), ref="entrance-2"),
        ],
        SETTINGS,
        point_crs=None,
    )
    assert state.entrances()["entrance-1"] == "s40.e1a"
    assert state.added.set_index("segment_id").loc["entrance-2", "length_m"] > 0
    closed_first = cl.network_after(
        edges,
        [
            cl.Edit("close", ("s40",)),
            cl.Edit("add_entrance", point=pt, ref="entrance-1"),
        ],
        SETTINGS,
        point_crs=None,
    )
    assert closed_first.entrances()["entrance-1"] != "s40"
    with pytest.raises(cl.EntranceTooFar):
        cl.network_after(
            edges,
            [cl.Edit("add_entrance", point=(-500.0, -500.0), ref="entrance-1")],
            SETTINGS,
            point_crs=None,
        )


def test_new_ids_cant_collide_with_osm_ones():
    assert cl.piece_ids("12558458-1", "entrance-3") == (
        "12558458-1.e3a",
        "12558458-1.e3b",
    )
    assert cl.is_new_id("entrance-3") and cl.is_new_id("12558458-1.e3b")
    assert not cl.is_new_id("12558458-1") and not cl.is_new_id("xing-1-2")


# --------------------------------------------------------------------------------------------
# Adding a path
# --------------------------------------------------------------------------------------------


def node_xy(edges, node):
    e = edges[edges["u"] == node]
    if len(e):
        return e.geometry.iloc[0].coords[0]
    return edges[edges["v"] == node].geometry.iloc[0].coords[-1]


def along_off(edges, segment_id, frac, offset):
    """A point `offset` metres to the side of a segment, `frac` of the way along it."""
    line = edges.set_index("segment_id").geometry[segment_id]
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    m = line.interpolate(frac, normalized=True)
    dx, dy = x1 - x0, y1 - y0
    norm = (dx**2 + dy**2) ** 0.5
    return (m.x - dy / norm * offset, m.y + dx / norm * offset)


def path(line, ref="path-1", **kw):
    return cl.Edit("add_path", line=tuple(tuple(p) for p in line), ref=ref, **kw)


def test_a_path_between_two_nodes_matches_a_full_recompute():
    edges = grid().assign(highway="footway", is_detected=False)
    # A diagonal shortcut across two blocks, from near node 20 to near node 40.
    a, b = node_xy(edges, 20), node_xy(edges, 40)
    mid = ((a[0] + b[0]) / 2 + 20, (a[1] + b[1]) / 2)
    line = [(a[0] + 2, a[1] + 3), mid, (b[0] - 4, b[1] + 1)]
    state, upd = check_against_full(edges, [path(line, candidate_id="seg-abc")])
    assert state.split == {}
    p = state.added.set_index("segment_id").loc["path-1"]
    assert (p["u"], p["v"]) == (20, 40) and p["kind"] == "path"
    assert p["highway"] == "path" and not p["is_detected"]
    # From node to node through the drawn points.
    assert p.geometry.coords[0] == pytest.approx(a) and p.geometry.coords[-1] == (
        pytest.approx(b)
    )
    assert len(p.geometry.coords) == 5
    ends = state.paths()["path-1"]
    assert [x["split"] for x in ends] == [False, False]
    assert ends[0]["gap_m"] == pytest.approx(13**0.5)
    assert len(upd) > 0


def test_a_path_that_splits_two_segments_matches_a_full_recompute():
    edges = grid()
    line = [along_off(edges, "s40", 0.5, 8), along_off(edges, "s100", 0.4, -6)]
    state, _ = check_against_full(edges, [path(line, ref="path-3")])
    assert state.split == {
        "s40": ("s40.p3a", "s40.p3b"),
        "s100": ("s100.p3a", "s100.p3b"),
    }
    p = state.added.set_index("segment_id").loc["path-3"]
    # The nearer end (6 m off s100) gives the template.
    assert p["template"] == "s100" and p["joins"] == "s100.p3a"
    assert [x["joins"] for x in state.paths()["path-3"]] == ["s40.p3a", "s100.p3a"]
    assert all(cl.is_new_id(s) for s in state.added["segment_id"])


def test_a_path_with_one_free_end_matches_a_full_recompute():
    edges = grid()
    start = along_off(edges, "s40", 0.5, 12)
    x0 = edges.total_bounds[0]
    line = [start, (x0 - 100.0, start[1])]
    state, _ = check_against_full(edges, [path(line)])
    first, last = state.paths()["path-1"]
    assert first["joins"] == "s40.p1a" and last["joins"] is None
    # Two new nodes: where it splits s40, and its free end.
    assert len(state.nodes) == 2
    p = state.added.set_index("segment_id").loc["path-1"]
    assert p["v"] < 0 and p.geometry.coords[-1] == pytest.approx(line[-1])


def test_a_path_with_both_ends_on_one_segment_matches_a_full_recompute():
    edges = grid()
    line = [
        along_off(edges, "s40", 0.25, 8),
        along_off(edges, "s40", 0.5, 25),
        along_off(edges, "s40", 0.75, 8),
    ]
    state, _ = check_against_full(edges, [path(line)])
    # The first end splits s40; the second splits the piece it falls on.
    assert state.split["s40"] == ("s40.p1a", "s40.p1b")
    assert state.split["s40.p1b"] == ("s40.p1b.p1a", "s40.p1b.p1b")
    p = state.added.set_index("segment_id").loc["path-1"]
    assert p["template"] == "s40"
    assert set(state.in_graph()["segment_id"]) == {
        "s40.p1a",
        "s40.p1b.p1a",
        "s40.p1b.p1b",
        "path-1",
    }


def test_paths_closures_and_entrances_together_match_a_full_recompute():
    edges = grid()
    edits = [
        cl.Edit("close", ("s41",)),
        path([along_off(edges, "s40", 0.5, 8), along_off(edges, "s100", 0.5, 8)]),
        cl.Edit("add_entrance", point=midpoint_off(edges, "s70", 9), ref="entrance-2"),
        # Closing a segment a path's end split closes its pieces.
        cl.Edit("close", ("s100",)),
    ]
    state, _ = check_against_full(edges, edits)
    assert {"s41", "s100.p1a", "s100.p1b"} <= state.closed
    assert "path-1" in set(state.in_graph()["segment_id"])


def test_undoing_a_path_matches_a_full_recompute_without_it():
    from src.agents.runtime import engine_edits
    from src.agents.scenario import Scenario

    edges = grid()
    line = [along_off(edges, "s40", 0.5, 8), along_off(edges, "s100", 0.5, 8)]
    s = (
        Scenario(scenario_id="scn-1", site="test")
        .apply_edit("close", ("s41",))
        .add_path(tuple(line), "path-1", "Courtyard path")
        .apply_edit("close", ("s40.p1a", "s70"))
    )
    with_path = cl.network_after(edges, engine_edits(s.edits), SETTINGS, point_crs=None)
    assert "s40.p1a" in with_path.closed
    undone = s.remove_path("path-1")
    assert [e.segment_ids for e in undone.edits] == [("s41",), ("s70",)]
    state, _ = check_against_full(edges, engine_edits(undone.edits))
    assert state.added.empty and state.closed == {"s41", "s70"}


def test_a_path_that_joins_nothing_or_one_point_is_refused():
    edges = grid()
    x0, y0 = edges.total_bounds[:2]
    with pytest.raises(cl.PathNotJoined, match="neither end"):
        cl.network_after(
            edges,
            [path([(x0 - 200, y0 - 200), (x0 - 100, y0 - 200)])],
            SETTINGS,
            point_crs=None,
        )
    a = node_xy(edges, 40)
    with pytest.raises(cl.PathNotJoined, match="same point"):
        cl.network_after(
            edges,
            [path([(a[0] + 2, a[1]), (a[0] - 50, a[1] - 40), (a[0], a[1] + 3)])],
            SETTINGS,
            point_crs=None,
        )
    with pytest.raises(ValueError, match="path-<n>"):
        cl.network_after(
            edges, [path([a, (0, 0)], ref="entrance-1")], SETTINGS, point_crs=None
        )


def test_path_ids_are_new_ids_and_know_their_edit():
    from src.scenarios.new_ids import made_by, owner

    assert cl.piece_ids("12558458-1", "path-2") == ("12558458-1.p2a", "12558458-1.p2b")
    assert cl.is_new_id("path-2") and cl.is_new_id("12558458-1.p2b")
    assert made_by("s40.p1b.e2a", "path-1") and made_by("s40.p1b.e2a", "entrance-2")
    assert not made_by("s40.p11a", "path-1") and not made_by("s40.e1a", "path-1")
    assert owner("s40.p1b.e2a") == "entrance-2" and owner("path-4") == "path-4"
    assert owner("s40") is None

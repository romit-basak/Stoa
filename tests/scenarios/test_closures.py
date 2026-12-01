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

"""The runtime's trip conservation around closures, and its cache of recomputed tables."""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from src.agents import runtime
from src.agents.scenario import NetworkEdit

HOURS = [pd.Timestamp("2026-12-07 08:00"), pd.Timestamp("2026-12-07 09:00")]
BASE = {"x": 100.0, "a": 50.0, "b": 50.0, "far": 30.0}
# The edited network: a gains, b loses, and the area as a whole loses trips (as the model
# does); far is outside the affected area.
EDITED = {"a": 70.0, "b": 10.0, "far": 30.0}


def predictor(values, hour_bump=0.0):
    def predict(ids):
        rows = [
            {
                "segment_id": s,
                "hour": h,
                "predicted": values[s] + i * hour_bump,
                "lower": 0.5 * values[s],
                "upper": 2.0 * values[s],
            }
            for s in ids
            for i, h in enumerate(HOURS)
        ]
        return pd.DataFrame(
            rows, columns=["segment_id", "hour", "predicted", "lower", "upper"]
        )

    return predict


def test_the_affected_area_keeps_its_base_total_every_hour():
    out = runtime.conserve(
        predictor(BASE, 10),
        predictor(EDITED, 10),
        closed={"x"},
        changed={"a", "b"},
        segment_ids=["a", "b", "far"],
    )
    for i, h in enumerate(HOURS):
        hour = out[out["hour"] == h].set_index("segment_id")["predicted"]
        base_total = sum(BASE[s] + i * 10 for s in ("x", "a", "b"))
        assert hour["a"] + hour["b"] == pytest.approx(base_total)
        # The model's pattern stays: a still gains relative to b.
        assert hour["a"] / hour["b"] == pytest.approx((70 + i * 10) / (10 + i * 10))
        assert hour["far"] == pytest.approx(30 + i * 10)  # outside: unchanged


def test_ranges_scale_with_the_prediction_and_order_is_kept():
    out = runtime.conserve(
        predictor(BASE),
        predictor(EDITED),
        closed={"x"},
        changed={"a", "b"},
        segment_ids=["b", "far", "a"],
    )
    assert list(dict.fromkeys(out["segment_id"])) == ["b", "far", "a"]
    a = out[out["segment_id"] == "a"].iloc[0]
    factor = (100 + 50 + 50) / (70 + 10)
    assert a["predicted"] == pytest.approx(70 * factor)
    assert a["lower"] == pytest.approx(35 * factor)
    assert a["upper"] == pytest.approx(140 * factor)


class FakeEdited:
    def __init__(self, closed, changed):
        self.closed = frozenset(closed)
        self.changed = pd.DataFrame({"segment_id": list(changed)})


def bare_runtime(conserve_trips=True):
    rt = runtime.FlowRuntime.__new__(runtime.FlowRuntime)
    rt.tables = "base"
    rt.conserve_trips = conserve_trips
    rt.conserve_radius_m = None
    rt._cache_size = 2
    rt._edited = OrderedDict()
    rt.cache_hits = 0
    return rt


def test_recomputed_tables_are_cached_per_edit_list(monkeypatch):
    from src.scenarios import closures

    calls = []

    def fake_apply(tables, edits):
        calls.append(tuple(e.segment_ids for e in edits))
        return FakeEdited({s for e in edits for s in e.segment_ids}, [])

    monkeypatch.setattr(closures, "apply_edits", fake_apply)
    rt = bare_runtime()
    e1 = [NetworkEdit(kind="close", segment_ids=("x",))]
    e2 = [*e1, NetworkEdit(kind="close", segment_ids=("y",))]
    first = rt.edited_tables(e1)
    assert rt.edited_tables(e1) is first and rt.cache_hits == 1
    rt.edited_tables(e2)
    rt.edited_tables([NetworkEdit(kind="close", segment_ids=("z",))])  # evicts e1
    rt.edited_tables(e1)
    assert len(calls) == 4 and len(rt._edited) == 2


def test_recomputes_run_one_at_a_time_and_a_waiting_twin_takes_the_cache(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from src.scenarios import closures

    running, overlaps, calls = [0], [], []
    guard = threading.Lock()

    def slow_apply(tables, edits):
        with guard:
            running[0] += 1
            overlaps.append(running[0])
        calls.append(tuple(e.segment_ids for e in edits))
        time.sleep(0.05)
        with guard:
            running[0] -= 1
        return FakeEdited({s for e in edits for s in e.segment_ids}, [])

    monkeypatch.setattr(closures, "apply_edits", slow_apply)
    rt = bare_runtime()
    rt._cache_size = 8
    edits = [[NetworkEdit(kind="close", segment_ids=(s,))] for s in "aabc"]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(rt.edited_tables, edits))
    # Never two recomputes at once (numba's workqueue layer aborts on that), and the
    # second request for "a" waited and took the first one's tables.
    assert max(overlaps) == 1
    assert sorted(calls) == [(("a",),), (("b",),), (("c",),)] and rt.cache_hits == 1


def test_with_conservation_off_the_edited_predictions_are_returned_as_they_are(
    monkeypatch,
):
    rt = bare_runtime(conserve_trips=False)
    edited = FakeEdited({"x"}, ["a", "b"])
    monkeypatch.setattr(rt, "edited_tables", lambda edits: edited)
    seen = []

    def fake_predict(tables, ids, hours):
        seen.append(tables)
        return predictor(BASE if tables == "base" else EDITED)(ids)

    monkeypatch.setattr(rt, "_predict", fake_predict)
    out = rt.predict([NetworkEdit(kind="close", segment_ids=("x",))], ["a"], HOURS)
    assert seen == [edited]
    assert out["predicted"].tolist() == [70.0, 70.0]
    rt.conserve_trips = True
    out = rt.predict([NetworkEdit(kind="close", segment_ids=("x",))], ["a"], HOURS)
    assert out["predicted"].iloc[0] > 70.0  # scaled up to restore the lost trips


def test_only_changed_segments_near_the_closure_are_scaled():
    import geopandas as gpd
    from shapely.geometry import LineString

    rt = bare_runtime()
    rt.conserve_radius_m = 400
    rt._geom = gpd.GeoSeries(
        {
            "x": LineString([(0, 0), (10, 0)]),
            "a": LineString([(0, 100), (10, 100)]),
            "b": LineString([(0, 1000), (10, 1000)]),
        }
    )
    edited = FakeEdited({"x"}, ["a", "b"])
    assert rt.near_closure(edited) == {"a"}
    rt.conserve_radius_m = None
    assert rt.near_closure(edited) == {"a", "b"}


def test_an_entrances_new_segments_count_in_the_edited_total_only():
    base = {**BASE}
    edited = {"a": 40.0, "b": 40.0, "far": 30.0, "entrance-1": 20.0, "x.e1a": 5.0}
    out = runtime.conserve(
        predictor(base),
        predictor(edited),
        closed={"x"},  # split by the entrance: out of the network, like a closed one
        changed={"a", "b"},
        segment_ids=["a", "entrance-1", "x.e1a", "far"],
        new={"entrance-1", "x.e1a"},
    )
    hour = out[out["hour"] == HOURS[0]].set_index("segment_id")["predicted"]
    factor = (100 + 50 + 50) / (40 + 40 + 20 + 5)
    assert hour["entrance-1"] == pytest.approx(20 * factor)
    assert hour["a"] == pytest.approx(40 * factor)
    assert hour["far"] == pytest.approx(30.0)


class FakeAdded:
    def __init__(self):
        import geopandas as gpd

        self.closed = frozenset({"p.e1b"})
        self.split = {"p": ("p.e1a", "p.e1b")}
        self.added = gpd.GeoDataFrame(
            {"segment_id": ["p.e1a", "p.e1b", "entrance-1"]}, geometry=[None] * 3
        )
        self.removed = frozenset(self.closed | set(self.split))
        self.changed = pd.DataFrame({"segment_id": []})


def test_runs_show_a_split_segments_open_pieces_and_every_entrance_link():
    ids = runtime.with_new_segments(FakeAdded(), ["q", "p"])
    assert ids == ["q", "p.e1a", "entrance-1"]
    assert runtime.new_in_graph(FakeAdded()) == {"p.e1a", "entrance-1"}


def test_route_graph_finds_the_shortest_walk_and_says_when_theres_none():
    import geopandas as gpd
    from shapely.geometry import LineString

    pts = {
        1: (0, 0),
        2: (100, 0),
        3: (200, 0),
        4: (100, 150),
        5: (900, 900),
        6: (950, 900),
    }
    links = [("s12", 1, 2), ("s23", 2, 3), ("s14", 1, 4), ("s43", 4, 3), ("s56", 5, 6)]
    edges = gpd.GeoDataFrame(
        {
            "segment_id": [s for s, _, _ in links],
            "u": [u for _, u, _ in links],
            "v": [v for _, _, v in links],
        },
        geometry=[LineString([pts[u], pts[v]]) for _, u, v in links],
    )
    edges["length_m"] = edges.length
    g = runtime.RouteGraph.build(edges)
    length, segs = g.shortest(g.segment_nodes("s12")[:1], g.segment_nodes("s23")[1:])
    assert length == pytest.approx(200) and segs == ["s12", "s23"]
    without = runtime.RouteGraph.build(
        edges[edges["segment_id"] != "s23"], g.main_nodes
    )
    length, segs = without.shortest([0], without.positions(np.array([3]))[:1])
    assert segs == ["s14", "s43"] and length == pytest.approx(
        2 * (100**2 + 150**2) ** 0.5
    )
    assert g.shortest([0], g.segment_nodes("s56")) == (None, [])
    # Points snap only to the main part, so a point by the island still reaches the network.
    node, _ = g.snap((930, 900))
    assert g.node_ids[node] in {1, 2, 3, 4}


def test_adjustments_are_applied_beside_the_base_predictions(monkeypatch):
    from src.agents.adjustment_spec import AdjustmentExtraction, AdjustmentSpec
    from src.agents.places import ConfirmedPlace

    rt = bare_runtime()
    monkeypatch.setattr(rt, "_predict", lambda tables, ids, hours: predictor(BASE)(ids))
    monkeypatch.setattr(
        rt,
        "hour_context",
        lambda hours: pd.DataFrame(
            {"sun_elevation_deg": 30.0, "precipitation_mm": 0.0, "temperature_c": 20.0},
            index=pd.DatetimeIndex(hours),
        ),
    )
    text = "The lane at a is quiet in the morning"

    def u(value, evidence):
        return {"value": value, "source": "user_text", "evidence": evidence}

    ex = AdjustmentExtraction.model_validate(
        {
            "statement": text,
            "places": [u({"mention": "The lane at a"}, "The lane at a")],
            "conditions": u({"hours": [9, 12]}, "in the morning"),
            "direction": u("fewer", "quiet"),
        },
        context={"text": text},
    )
    spec = (
        AdjustmentSpec.from_extraction(ex, "melbourne", text)
        .confirm(0, ConfirmedPlace(label="a", segment_ids=("a",)))
        .with_strength("strong")
    )
    plain = rt.predict([], ["a", "b"], HOURS)
    assert "adjusted" not in plain
    out = rt.predict([], ["a", "b"], HOURS, adjustments=[spec])
    pd.testing.assert_frame_equal(out[plain.columns], plain)
    m = spec.effect()
    a = out[out["segment_id"] == "a"].set_index("hour")
    assert a.loc[HOURS[0], "adjusted"] == 50.0  # 8 o'clock: before the condition
    assert a.loc[HOURS[1], "adjusted"] == pytest.approx(50.0 * m)
    assert not out.loc[out["segment_id"] == "b", "applies_0"].any()


def test_edit_keys_tell_paths_apart_by_their_line():
    a = NetworkEdit(kind="add_path", line=((0.0, 0.0), (1.0, 1.0)), ref="path-1")
    b = NetworkEdit(kind="add_path", line=((0.0, 0.0), (1.0, 2.0)), ref="path-1")
    assert runtime.edits_key([a]) != runtime.edits_key([b])
    assert runtime.edits_key([a]) == runtime.edits_key([a.model_copy()])
    [e] = runtime.engine_edits([a.model_copy(update={"candidate_id": "seg-1"})])
    assert e.kind == "add_path" and e.line == a.line and e.candidate_id == "seg-1"


def test_runs_show_an_added_paths_segment_and_pieces():
    import geopandas as gpd

    edited = FakeAdded()
    edited.split = {"p": ("p.p2a", "p.p2b")}
    edited.closed = frozenset()
    edited.removed = frozenset({"p"})
    edited.added = gpd.GeoDataFrame(
        {"segment_id": ["p.p2a", "p.p2b", "path-2"]}, geometry=[None] * 3
    )
    assert runtime.with_new_segments(edited, ["q", "p"]) == [
        "q",
        "p.p2a",
        "p.p2b",
        "path-2",
    ]


def path_runtime():
    """A bare runtime on the closure tests' grid (projected, EPSG:28355)."""
    from shapely import STRtree

    from tests.scenarios.test_closures import grid

    rt = bare_runtime()
    edges = grid()
    rt._gedges = edges
    rt._gtree = STRtree(list(edges.geometry))
    rt._attachable = np.ones(len(edges), dtype=bool)
    rt._states, rt._routing = OrderedDict(), OrderedDict()
    rt._names = pd.DataFrame(
        {"name": None, "highway": "footway"}, index=edges["segment_id"]
    )

    from types import SimpleNamespace

    rt.tables = SimpleNamespace(
        fcfg={"entrances": {"node_snap_m": 10, "max_link_m": 30}}
    )
    return rt, edges


def lonlat(edges, pts):
    import geopandas as gpd
    from shapely.geometry import Point

    g = gpd.GeoSeries([Point(p) for p in pts], crs=edges.crs).to_crs(4326)
    return [(p.x, p.y) for p in g]


def test_a_path_preview_says_where_each_end_joins_and_names_the_path():
    from tests.scenarios.test_closures import along_off

    rt, edges = path_runtime()
    x0 = edges.total_bounds[0]
    start = along_off(edges, "s40", 0.5, 8)
    line = lonlat(edges, [start, (x0 - 100.0, start[1])])
    prev = rt.path_preview([], line, "path-1")
    first, last = prev["ends"]
    assert first["joins"] == "s40.p1a" and first["split"] is True
    assert first["joins_label"] == "unnamed footway s40"
    assert first["gap_m"] == pytest.approx(8, abs=0.1)
    assert last == {"joins": None, "joins_label": None, "gap_m": 0.0, "split": False}
    assert prev["length_m"] > 100
    edit = NetworkEdit(
        kind="add_path", line=tuple(line), ref="path-1", label="Lawn cut"
    )
    rt.network_state([edit])
    assert rt.segment_label("path-1") == "new path (Lawn cut)"
    assert rt.segment_label("s40.p1b").endswith("second part, split at Lawn cut")
    from src.scenarios.closures import PathNotJoined

    far = lonlat(edges, [(x0 - 300.0, 0.0), (x0 - 200.0, 0.0)])
    with pytest.raises(PathNotJoined):
        rt.path_preview([], far, "path-2")


def test_detected_paths_load_in_wgs84_or_come_back_empty(tmp_path, monkeypatch):
    import geopandas as gpd
    from shapely.geometry import LineString

    from src.features import common

    class Site:
        processed = tmp_path

    monkeypatch.setattr(common, "site_settings", lambda site: Site())
    empty = runtime.load_detected_paths("nowhere")
    assert empty.empty and "candidate_id" in empty.columns
    gpd.GeoDataFrame(
        {
            "candidate_id": ["seg-1"],
            "length_m": [40.0],
            "mean_probability": [0.9],
            "u_node": [1.0],
        },
        geometry=[LineString([(327674.0, 4690436.0), (327700.0, 4690400.0)])],
        crs=26919,
    ).to_parquet(tmp_path / "detected_paths.parquet")
    d = runtime.load_detected_paths("neu_boston")
    assert d.crs.to_epsg() == 4326 and "u_node" not in d.columns
    lon, lat = d.geometry.iloc[0].coords[0]
    assert -72 < lon < -70 and 42 < lat < 43
    rt = bare_runtime()
    rt.site = "neu_boston"
    rt._detected = d
    assert rt.detected_line("seg-1")[0] == pytest.approx((lon, lat))
    assert rt.detected_line("seg-9") is None


def test_a_piece_split_again_is_left_out_of_the_base_total():
    # path-1's first end split p, its second end split the piece p.p1a again.
    asked = []

    def base(ids):
        asked.extend(ids)
        return predictor({"p": 60.0, "a": 50.0})(ids)

    edited = {"a": 40.0, "p.p1b": 20.0, "p.p1a.p1a": 10.0, "path-1": 10.0}
    out = runtime.conserve(
        base,
        predictor(edited),
        closed={"p", "p.p1a"},
        changed={"a"},
        segment_ids=["a", "path-1"],
        new={"p.p1b", "p.p1a.p1a", "path-1"},
    )
    assert sorted(asked) == ["a", "p"]
    hour = out[out["hour"] == HOURS[0]].set_index("segment_id")["predicted"]
    assert hour["path-1"] == pytest.approx(10 * 110 / 80)

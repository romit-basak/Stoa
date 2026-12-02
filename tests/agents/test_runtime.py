"""The runtime's trip conservation around closures, and its cache of recomputed tables."""

from collections import OrderedDict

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

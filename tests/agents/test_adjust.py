import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.agents import adjust
from src.agents.adjustment_spec import (
    AdjustmentExtraction,
    AdjustmentSpec,
    Conditions,
    EffectTableMissing,
)
from src.agents.event_spec import EventExtraction, EventSpec
from src.agents.places import ConfirmedPlace

TABLE = {
    "more": {"slight": 1.5, "moderate": 2.0, "strong": 4.0},
    "fewer": {"slight": 0.8, "moderate": 0.5, "strong": 0.25},
}
CCFG = {"dark_below_deg": -6, "rain_min_mm": 0.1, "hot_min_c": 30, "cold_below_c": 10}
TEXT = (
    "Flinders Lane is always packed after games, and the underpass is quiet after dark."
)
EVENT_TEXT = (
    "A game at Marvel Stadium on 5 December, starting at 7:30pm, ending at 10pm."
)


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def spec(
    direction="more",
    evidence="packed",
    mention="Flinders Lane",
    conditions=None,
    segments=("a",),
    strength="moderate",
):
    raw = {
        "statement": TEXT,
        "places": [u({"mention": mention}, mention)],
        "direction": u(direction, evidence),
    }
    if conditions is not None:
        raw["conditions"] = conditions
    ex = AdjustmentExtraction.model_validate(raw, context={"text": TEXT})
    s = AdjustmentSpec.from_extraction(ex, "melbourne", TEXT)
    if segments is not None:
        s = s.confirm(0, ConfirmedPlace(label=mention, segment_ids=tuple(segments)))
    return s.with_strength(strength) if strength else s


def event():
    ex = EventExtraction.model_validate(
        {
            "date": u("2026-12-05", "5 December"),
            "start": u("19:30", "starting at 7:30pm"),
            "end": u("22:00", "ending at 10pm"),
        },
        context={"text": EVENT_TEXT},
    )
    return EventSpec.from_extraction(ex, "melbourne", EVENT_TEXT)


HOURS = [pd.Timestamp("2026-12-05") + pd.Timedelta(hours=h) for h in range(24)]


def context(sun=None, rain=None, temp=None):
    """Saturday 5 December 2026: dark before 6 and from 21, rain at 8, hot at 15."""
    h = np.arange(24)
    return pd.DataFrame(
        {
            "sun_elevation_deg": sun
            if sun is not None
            else np.where((h >= 6) & (h < 21), 30.0, -20.0),
            "precipitation_mm": rain
            if rain is not None
            else np.where(h == 8, 2.0, 0.0),
            "temperature_c": temp
            if temp is not None
            else np.where(h == 15, 33.0, np.where(h < 6, 8.0, 20.0)),
        },
        index=pd.DatetimeIndex(HOURS),
    )


def pred(segments=("a", "b")):
    rows = [
        {"segment_id": s, "hour": h, "predicted": 100.0, "lower": 50.0, "upper": 200.0}
        for s in segments
        for h in HOURS
    ]
    return pd.DataFrame(rows)


def on_hours(cond, phases=None):
    c = Conditions.model_validate(cond) if cond is not None else None
    m = adjust.holds(c, context(), phases or {}, CCFG)
    return [h.hour for h, v in m.items() if v]


def test_no_conditions_means_every_hour():
    assert on_hours(None) == list(range(24))


def test_hours_and_wrapping_past_midnight():
    assert on_hours({"hours": [17, 20]}) == [17, 18, 19]
    assert on_hours({"hours": [22, 2]}) == [0, 1, 22, 23]


def test_day_type_uses_the_local_clock():
    assert on_hours({"day_type": "weekend"}) == list(range(24))  # a Saturday
    assert on_hours({"day_type": "weekday"}) == []


def test_light_comes_from_sun_elevation():
    assert on_hours({"light": "dark"}) == [*range(6), 21, 22, 23]
    assert on_hours({"light": "daylight"}) == list(range(6, 21))


def test_weather_thresholds_come_from_config():
    assert on_hours({"weather": "rain"}) == [8]
    assert 8 not in on_hours({"weather": "dry"})
    assert on_hours({"weather": "hot"}) == [15]
    assert on_hours({"weather": "cold"}) == list(range(6))


def test_missing_weather_never_holds():
    c = Conditions(weather="dry")
    m = adjust.holds(c, context(rain=np.full(24, np.nan)), {}, CCFG)
    assert not m.any()


def test_event_phases_use_the_event_features_spans():
    phases = adjust.event_phases(event(), HOURS, dt.date(2026, 12, 1))
    # pre_hours and post_hours are 2 (configs/features.yaml events).
    assert {h.hour for h, p in phases.items() if "pre" in p} == {17, 18, 19}
    assert {h.hour for h, p in phases.items() if "during" in p} == {19, 20, 21}
    assert {h.hour for h, p in phases.items() if "post" in p} == {22, 23}
    assert on_hours({"event_phase": "post"}, phases) == [22, 23]


def test_without_an_event_an_event_phase_never_holds():
    assert adjust.event_phases(None, HOURS, dt.date(2026, 12, 1)) == {}
    assert on_hours({"event_phase": "post"}) == []


def test_apply_multiplies_only_matching_segments_and_hours():
    s = spec(conditions=u({"hours": [17, 20]}, "after games"))
    out = adjust.apply(pred(), context(), [s], table=TABLE, ccfg=CCFG)
    hit = out["applies_0"]
    assert set(out.loc[hit, "segment_id"]) == {"a"}
    assert sorted(out.loc[hit, "hour"].dt.hour) == [17, 18, 19]
    assert (out.loc[hit, "adjusted"] == 200.0).all()
    assert (out.loc[hit, "adjusted_lower"] == 100.0).all()
    assert (out.loc[hit, "adjusted_upper"] == 400.0).all()
    assert (out.loc[~hit, "adjusted"] == out.loc[~hit, "predicted"]).all()
    # The base is never changed.
    pd.testing.assert_frame_equal(out[pred().columns], pred())


def test_two_adjustments_multiply_together():
    more = spec()
    fewer = spec(direction="fewer", evidence="quiet", mention="the underpass")
    fewer = fewer.confirm(0, ConfirmedPlace(label="x", segment_ids=("a", "b")))
    fewer = fewer.with_strength("slight")
    out = adjust.apply(pred(), context(), [more, fewer], table=TABLE, ccfg=CCFG)
    a = out[out["segment_id"] == "a"]
    b = out[out["segment_id"] == "b"]
    assert a["adjusted"].tolist() == pytest.approx([100.0 * 2.0 * 0.8] * 24)
    assert b["adjusted"].tolist() == pytest.approx([80.0] * 24)


def test_apply_refuses_what_cant_be_applied():
    with pytest.raises(ValueError, match="confirmed"):
        adjust.apply(pred(), context(), [spec(segments=None)], table=TABLE, ccfg=CCFG)
    with pytest.raises(EffectTableMissing):
        adjust.apply(pred(), context(), [spec()], table={}, ccfg=CCFG)


def test_not_applicable_reasons():
    assert adjust.not_applicable(spec()) is None
    assert "strength" in adjust.not_applicable(spec(strength=None))
    assert "confirmed" in adjust.not_applicable(spec(segments=None))
    point = spec(segments=None).confirm(
        0, ConfirmedPlace(label="here", point=(144.96, -37.81))
    )
    assert "points" in adjust.not_applicable(point.with_strength("slight"))


def test_effects_table_is_none_until_derived():
    assert adjust.effects_table({"adjustments": {"effects": None}}) is None
    assert adjust.effects_table({"adjustments": {"effects": TABLE}}) == TABLE
    assert (
        adjust.effects_table() is not None
    )  # the derived table in configs/agents.yaml

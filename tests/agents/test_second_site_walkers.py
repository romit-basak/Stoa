"""The walker forecast on a second site: its own graph (not Melbourne's), entry and exit gates,
route lines and starts for the animation, and route costs from local knowledge."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.agents import forecast_walkers as fw
from src.agents.adjustment_spec import AdjustmentSpec
from src.api.agent_routes import form_spec
from tests.agents import second_site as ss

TODAY = dt.date(2026, 12, 1)


@pytest.fixture
def layers(tmp_path, monkeypatch):
    return ss.install(tmp_path, monkeypatch)


def forecast(layers, spec=None, **kw):
    spec = spec or form_spec(ss.form(), ss.SITE, None)
    return fw.run_forecast(layers, spec, [], TODAY, ss.TZ, **kw)


def test_the_sites_own_graph_is_loaded_not_melbournes(layers):
    run = forecast(layers)
    segs = {s for route in run.routes["segments"] for s in route}
    assert segs and all(s.startswith("tb") for s in segs)
    assert set(run.hourly["segment_id"]) <= segs


def test_arrivals_use_entry_gates_and_departures_exit_gates(layers):
    run = forecast(layers)
    r = run.routes
    assert set(r.loc[r["phase"] == "arrival", "gate"]) == {0}
    assert set(r.loc[r["phase"] == "departure", "gate"]) == {1}
    # Lines run from the access point to the gate on arrival, from the gate on departure.
    entry, exit_ = np.array(ss.lonlat(*ss.ENTRY)), np.array(ss.lonlat(*ss.EXIT))
    for coords, phase in zip(r["coordinates"], r["phase"]):
        end = np.array(coords[-1] if phase == "arrival" else coords[0])
        assert np.abs(end - (entry if phase == "arrival" else exit_)).max() < 1e-5


def test_a_gate_for_both_is_used_both_ways(layers):
    spec = form_spec(
        ss.form(gates=[{"point": ss.lonlat(*ss.ENTRY), "role": "both"}]), ss.SITE, None
    )
    r = forecast(layers, spec).routes
    assert set(r["gate"]) == {0} and set(r["phase"]) == {"arrival", "departure"}


def test_no_gate_for_leaving_is_refused(layers):
    spec = form_spec(
        ss.form(gates=[{"point": ss.lonlat(*ss.ENTRY), "role": "entry"}]), ss.SITE, None
    )
    with pytest.raises(ValueError, match="no gate is open for leaving"):
        forecast(layers, spec)


def test_starts_add_up_to_the_crowd_and_blocks_to_the_hours(layers):
    run = forecast(layers)
    for phase in ("arrival", "departure"):
        starts = run.routes.loc[run.routes["phase"] == phase, "starts"]
        assert sum(float(np.sum(s)) for s in starts) == pytest.approx(1000, rel=1e-6)
        assert all(len(s) == len(run.block_times) for s in starts)
    b = run.blocks.assign(w=run.blocks["to_venue"] + run.blocks["from_venue"])
    by_seg = b.groupby("segment_id")["w"].sum()
    hourly = run.hourly.groupby("segment_id")["event_walkers"].sum()
    pd.testing.assert_series_equal(
        by_seg.sort_index(), hourly.sort_index(), check_names=False
    )
    # Arrivals start before they reach the gate, so the first walkers set off early.
    first = run.block_times[0]
    assert first <= pd.Timestamp("2026-12-12 17:30") - pd.Timedelta(minutes=30)


def test_people_per_dot_keeps_dots_under_the_cap(layers):
    run = forecast(layers)
    assert fw.people_per_dot(run.routes, 5, run.speed_mps, 3000) == 1
    assert fw.people_per_dot(run.routes, 5, run.speed_mps, 10) > 1


def adjustment(direction, light, segments):
    text = f"{direction} people here at night"
    return AdjustmentSpec.model_validate(
        {
            "site": {"value": ss.SITE, "source": "map", "evidence": "the map's site"},
            "text": text,
            "statement": text,
            "places": [
                {
                    "value": {
                        "query": {"mention": "here"},
                        "confirmed": {"label": "here", "segment_ids": segments},
                    },
                    "source": "user_text",
                    "evidence": "here",
                }
            ],
            "conditions": {
                "value": {"light": light},
                "source": "user_text",
                "evidence": "at night",
            },
            "direction": {
                "value": direction,
                "source": "user_text",
                "evidence": "people",
            },
            "strength": "strong",
        }
    )


def dark(hours):
    return pd.DataFrame(
        {"sun_elevation_deg": -20.0, "precipitation_mm": 0.0, "temperature_c": 20.0},
        index=pd.DatetimeIndex(hours),
    )


def walkers_on(run, segments):
    return run.hourly[run.hourly["segment_id"].isin(segments)]["event_walkers"].sum()


def test_fewer_at_night_makes_its_segments_costlier_for_walkers(layers):
    base = forecast(layers)
    busiest = (
        base.hourly.groupby("segment_id")["event_walkers"]
        .sum()
        .sort_values(ascending=False)
        .index[:6]
        .tolist()
    )
    adj = adjustment("fewer", "dark", busiest)
    run = forecast(layers, adjustments=[adj], context=dark)
    assert walkers_on(run, busiest) < walkers_on(base, busiest)
    assert any("costlier" in n and "assumption" in n for n in run.adjustment_notes)
    # A condition that doesn't hold (daylight, at a dark hour) changes nothing.
    day = adjustment("fewer", "daylight", busiest)
    same = forecast(layers, adjustments=[day], context=dark)
    assert walkers_on(same, busiest) == pytest.approx(walkers_on(base, busiest))
    assert any("doesn't change" in n for n in same.adjustment_notes)


def incident(i, j):
    return {f"tbh{i - 1}_{j}-0", f"tbh{i}_{j}-0", f"tbv{i}_{j - 1}-0", f"tbv{i}_{j}-0"}


def test_route_segments_run_in_walking_order_for_the_chokepoint(layers):
    run = forecast(layers)
    fr = fw.forecast_routes(run)
    assert {"route", "phase", "length_m", "segments", "starts"} <= set(fr.routes)
    assert len(fr.blocks) == len(fr.routes["starts"].iloc[0])
    assert fr.speed_mps == pytest.approx(1.3)
    for segs, phase in zip(fr.routes["segments"], fr.routes["phase"]):
        if phase == "arrival":  # access point to the gate
            assert segs[-1] in incident(*ss.ENTRY)
        else:  # the gate outwards
            assert segs[0] in incident(*ss.EXIT)


def test_no_weather_for_the_hours_leaves_routes_as_they_are(layers):
    def no_weather(hours):
        raise ValueError("no weather covers those hours")

    base = forecast(layers)
    adj = adjustment("fewer", "dark", base.hourly["segment_id"].head(3).tolist())
    run = forecast(layers, adjustments=[adj], context=no_weather)
    assert walkers_on(run, adj.segment_ids()) == pytest.approx(
        walkers_on(base, adj.segment_ids())
    )
    assert "isn't applied to the walkers' routes" in run.adjustment_notes[0]

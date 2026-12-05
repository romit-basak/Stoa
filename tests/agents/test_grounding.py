import math

import pytest

from src.agents.bundle import (
    CLOSURE_CAVEAT,
    EXPLAIN_CAVEAT,
    PLANNING_CAVEAT,
    Bundle,
    Figure,
    PlaceRef,
    count_text,
    distance_text,
    effect_text,
    minutes_text,
    percent_text,
    route_caveat,
)
from src.agents.grounding import check, required_caveats
from src.agents.narrate import template

CFG = {"narration": {"max_segments": 8, "banned": ["safe", "safety", "customers"]}}
HOURS = [f"2026-12-05T{h:02d}:00:00" for h in range(17, 23)]
PEAK_HOUR = "2026-12-05T19:00:00"
KNOWN = {"Flinders Lane", "Elizabeth Street", "Swanston Street", "Degraves Street"}


def count(key, value, seg=None, hour=None, unit="people"):
    return Figure(
        key=key,
        value=value,
        unit=unit,
        text=count_text(value),
        segment_id=seg,
        hour=hour,
    )


def seg(ref, label, kind="segment"):
    return PlaceRef(ref=ref, label=label, kind=kind)


def prediction(closed=True, caveats=None):
    figs = []
    for s, peak, total in (("1-0", 1234, 5432), ("2-0", 2810, 13050)):
        figs += [
            count(f"total:{s}", total, s),
            count(f"peak:{s}", peak, s, PEAK_HOUR, "people per hour"),
            count(f"peak_low:{s}", 0.75 * peak, s, PEAK_HOUR, "people per hour"),
            count(f"peak_high:{s}", 1.25 * peak, s, PEAK_HOUR, "people per hour"),
        ]
    places = [
        seg("1-0", "Flinders Lane (footway)"),
        seg("2-0", "Elizabeth Street (primary)"),
    ]
    if closed:
        places.append(seg("3-0", "Degraves Street (pedestrian)", "closed_segment"))
    if caveats is None:
        caveats = [PLANNING_CAVEAT, CLOSURE_CAVEAT] if closed else [PLANNING_CAVEAT]
    return Bundle(
        bundle_id="res-1",
        kind="prediction",
        scenario_id="scn-1",
        model="stoa-flow-rich v4",
        hours=HOURS,
        figures=figs,
        places=places,
        caveats=caveats,
        labels=["closure"] if closed else [],
    )


def comparison():
    figs, places = [], []
    rows = (
        ("1-0", "Flinders Lane (footway)", 340, 15.2),
        ("2-0", "Elizabeth Street (primary)", -120, -3.9),
        # Two blocks of one street, going opposite ways.
        ("4-0", "Swanston Street (primary)", 100, 2.0),
        ("5-0", "Swanston Street (primary)", -50, -1.0),
    )
    for s, label, d, pct in rows:
        figs += [
            count(f"change:{s}", d, s),
            Figure(
                key=f"change_pct:{s}",
                value=pct,
                unit="percent",
                text=percent_text(pct),
                segment_id=s,
            ),
        ]
        places.append(seg(s, label))
    places.append(seg("3-0", "Degraves Street (pedestrian)", "closed_segment"))
    return Bundle(
        bundle_id="res-3",
        kind="comparison",
        scenario_id="scn-1",
        model="stoa-flow-rich v4",
        hours=HOURS,
        figures=figs,
        places=places,
        caveats=[PLANNING_CAVEAT, CLOSURE_CAVEAT],
        labels=["closure"],
        compared=("res-1", "res-2"),
    )


def route():
    def dist(key, m):
        return Figure(key=key, value=m, unit="metres", text=distance_text(m))

    def mins(key, m):
        return Figure(key=key, value=m, unit="minutes", text=minutes_text(m))

    return Bundle(
        bundle_id="res-4",
        kind="route",
        scenario_id="scn-1",
        model="walking network (OpenStreetMap)",
        hours=[],
        figures=[
            dist("route_m", 1432),
            mins("walk_min", 17.05),
            dist("route_m:unedited", 1180),
            mins("walk_min:unedited", 14.05),
            dist("detour_m", 252),
            mins("detour_min", 3.0),
        ],
        places=[
            PlaceRef(ref="node/1", label="Southern Cross", kind="place"),
            PlaceRef(ref="node/2", label="Flinders Street", kind="place"),
            PlaceRef(ref="6-0", label="Collins Street", kind="street"),
        ],
        caveats=[route_caveat(1.4)],
        labels=["route", "closure"],
        detail={
            "origin": {"label": "Southern Cross"},
            "destination": {"label": "Flinders Street"},
            "streets": ["Collins Street"],
        },
    )


def explanation():
    effects = (("transit", math.log(1.3)), ("time", math.log(0.8)))
    return Bundle(
        bundle_id="res-5",
        kind="explanation",
        scenario_id="scn-1",
        model="stoa-flow-rich v4",
        hours=[PEAK_HOUR],
        figures=[
            count("prediction:1-0", 1234, "1-0", PEAK_HOUR, "people per hour"),
            count("model_average", 300, unit="people per hour"),
            *(
                Figure(
                    key=f"effect:{k}",
                    value=100 * (math.exp(c) - 1),
                    unit="percent",
                    text=effect_text(c),
                    segment_id="1-0",
                    hour=PEAK_HOUR,
                )
                for k, c in effects
            ),
        ],
        places=[seg("1-0", "Flinders Lane (footway)")],
        caveats=[EXPLAIN_CAVEAT],
        labels=["explanation"],
        detail={
            "families": [
                {"key": "transit", "name": "walking distance to public transport"},
                {"key": "time", "name": "the hour and day of the week"},
            ]
        },
    )


def forecast():
    return Bundle(
        bundle_id="res-6",
        kind="forecast",
        scenario_id="scn-1",
        model="forecast mode walkers; background stoa-flow-rich v4",
        hours=HOURS,
        figures=[
            count("crowd", 40000),
            Figure(key="share:train", value=50.0, unit="percent", text="50%"),
            count("walkers_peak:1-0", 3000, "1-0", PEAK_HOUR, "people per hour"),
            count("walkers_total:1-0", 9000, "1-0"),
            count("with_event:1-0", 4234, "1-0", PEAK_HOUR, "people per hour"),
        ],
        places=[seg("1-0", "Flinders Lane (footway)")],
        caveats=[PLANNING_CAVEAT],
        labels=["forecast"],
    )


def text(words, *bundles):
    return "\n\n".join([words, *required_caveats(bundles)])


@pytest.mark.parametrize("make", [prediction, comparison, route, explanation, forecast])
def test_every_template_passes_its_own_check(make):
    b = make()
    assert check(template([b], CFG), [b], KNOWN, CFG) == []


def test_a_summary_with_the_results_numbers_places_and_caveats_passes():
    b = prediction()
    words = (
        "Elizabeth Street is the busiest, peaking at about 2,800 people an hour at 7pm; "
        "Flinders Lane peaks at 1,200 (likely 930 to 1,500). Degraves Street is closed."
    )
    # The planning caveat says "crowd-safety": the caveats are code's, so it isn't banned.
    assert check(text(words, b), [b], KNOWN, CFG) == []


def test_a_number_not_in_the_results_is_caught():
    b = prediction()
    problems = check(text("The two streets carry 18,500 people.", b), [b], KNOWN, CFG)
    assert any("18,500" in p for p in problems)  # a sum the model worked out
    assert any("says 2," in p for p in problems)  # "two" streets: a count of its own


def test_a_percentage_may_drop_its_sign():
    b = comparison()
    ok = text("Flinders Lane rises by 340 people, about 15%.", b)
    assert check(ok, [b], KNOWN, CFG) == []


def test_a_place_outside_the_results_is_caught():
    b = prediction(closed=False)
    words = "Swanston Street is quieter than Flinders Lane."
    assert any("Swanston Street" in p for p in check(text(words, b), [b], KNOWN, CFG))


def test_a_change_needs_a_comparison_going_that_way():
    c, p = comparison(), prediction(closed=False)
    assert check(text("Flinders Lane gets busier.", c), [c], KNOWN, CFG) == []
    wrong = check(text("Elizabeth Street gets busier.", c), [c], KNOWN, CFG)
    assert any("direction" in x for x in wrong)
    # Without a comparison, "busier" is a claim the model worked out from two numbers.
    no_cmp = check(text("Elizabeth Street is busier.", p), [p], KNOWN, CFG)
    assert any("no comparison" in x for x in no_cmp)


def test_a_name_shared_by_blocks_going_both_ways_needs_the_number():
    c = comparison()
    vague = check(text("Swanston Street gets busier.", c), [c], KNOWN, CFG)
    assert any("direction" in x for x in vague)
    quoted = text("Swanston Street rises by 100 people.", c)
    assert check(quoted, [c], KNOWN, CFG) == []


def test_busiest_must_be_the_highest_peak():
    b = prediction(closed=False)
    right = text("Elizabeth Street is the busiest.", b)
    assert check(right, [b], KNOWN, CFG) == []
    wrong = check(text("Flinders Lane is the busiest.", b), [b], KNOWN, CFG)
    assert any("busiest" in x for x in wrong)


def test_banned_words_are_caught():
    b = prediction(closed=False)
    problems = check(text("Flinders Lane is safe for customers.", b), [b], KNOWN, CFG)
    assert {"uses the banned word 'safe'", "uses the banned word 'customers'"} <= set(
        problems
    )


def test_the_closure_caveat_is_required_even_when_a_tool_left_it_out():
    b = prediction(closed=True, caveats=[PLANNING_CAVEAT])
    assert CLOSURE_CAVEAT in required_caveats([b])
    without = f"Flinders Lane peaks at 1,200 people an hour.\n\n{PLANNING_CAVEAT}"
    assert any("leaves out the caveat" in x for x in check(without, [b], KNOWN, CFG))

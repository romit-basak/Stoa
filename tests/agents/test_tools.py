"""The agent's tools: known-ID rule, pending changes, budgets, and the results bundles."""

import json
from typing import ClassVar

import pandas as pd
import pytest

from src.agents import adjust, tools
from src.agents.adjustment_spec import AdjustmentSpec
from src.agents.bundle import (
    ADJUSTMENTS_NOT_DERIVED,
    CLOSURE_CAVEAT,
    PLANNING_CAVEAT,
    count_text,
    round_count,
)
from src.agents.places import ConfirmedPlace

TEXT = "We're closing the Bourke Street footpath for a festival on Saturday"


class FakeRuntime:
    """Every segment predicts 100 an hour, and its open neighbour 'b' gains 50 per closure."""

    model_label = "stoa-flow-rich v4"
    segments: ClassVar[set[str]] = {"a", "b", "c"}

    def has_segment(self, s):
        return s in self.segments

    def segment_label(self, s):
        return {
            "a": "Bourke Street (footway)",
            "b": "Little Bourke Street (footway)",
        }.get(s, f"unnamed footway {s}")

    def predict(self, edits, segment_ids, hours, adjustments=(), event=None):
        closed = sum(e.kind == "close" for e in edits) - sum(
            e.kind == "reopen" for e in edits
        )
        rows = []
        for s in segment_ids:
            for i, h in enumerate(hours):
                p = 100.0 + i + (50.0 * closed if s == "b" else 0.0)
                rows.append(
                    {
                        "segment_id": s,
                        "hour": h,
                        "predicted": p,
                        "lower": p * 0.7,
                        "upper": p * 1.4,
                    }
                )
        pred = pd.DataFrame(rows)
        if not adjustments:
            return pred
        # Daylight from 6 to 20, dry, 20 degrees.
        ctx = pd.DataFrame(
            {
                "sun_elevation_deg": [
                    30.0 if 6 <= h.hour < 20 else -20.0 for h in hours
                ],
                "precipitation_mm": 0.0,
                "temperature_c": 20.0,
            },
            index=pd.DatetimeIndex(hours),
        )
        return adjust.apply(pred, ctx, adjustments, event)

    def find_places(self, query):
        return [
            {
                "place_id": "way/1",
                "name": "Bourke Street",
                "kind": "street",
                "reason": "name match",
            }
        ]


@pytest.fixture
def session():
    s = tools.Session(runtime=FakeRuntime())
    s.start_turn(TEXT)
    scn = s.new_scenario("melbourne")
    s.confirm_segments(["a", "b"])  # the user picked these on the map
    return s, scn.scenario_id


def run(session, sid, ids=("a", "b"), **kw):
    args = {
        "scenario_id": sid,
        "segment_ids": list(ids),
        "date": "2026-12-05",
        "from_hour": 8,
        "to_hour": 11,
        **kw,
    }
    return tools.call(session, "run_prediction", args)


def test_unknown_ids_are_refused(session):
    s, sid = session
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ["c"]}
    )
    assert not r.ok and "unknown IDs ['c']" in r.error
    r = tools.call(s, "get_scenario", {"scenario_id": "scn-99"})
    assert not r.ok and "unknown IDs" in r.error


def test_a_closure_waits_for_the_user_and_runs_use_confirmed_changes_only(session):
    s, sid = session
    before = run(s, sid)
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ["a"]}
    )
    assert r.ok and r.data["status"] == "pending"
    assert "Bourke Street (footway)" in r.data["summary"]
    pending = run(s, sid)  # not confirmed yet: nothing closed
    assert {
        p["ref"] for p in pending.data["places"] if p["kind"] == "closed_segment"
    } == set()
    s.confirm(sid, r.data["change_id"])
    after = run(s, sid)
    closed = [p for p in after.data["places"] if p["kind"] == "closed_segment"]
    assert [p["ref"] for p in closed] == ["a"]
    assert not any(f["segment_id"] == "a" for f in after.data["figures"])
    assert CLOSURE_CAVEAT in after.data["caveats"] and "closure" in after.data["labels"]
    assert PLANNING_CAVEAT in before.data["caveats"]


def test_the_model_cannot_confirm_or_reject(session):
    _, _ = session
    assert "confirm" not in tools.TOOLS and "reject" not in tools.TOOLS
    names = {d["name"] for d in tools.declarations()}
    assert names == {n for n, t in tools.TOOLS.items() if t.on()}


def test_compare_gives_changes_with_template_text(session):
    s, sid = session
    b0 = run(s, sid).data["bundle_id"]
    chg = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ["a"]}
    ).data["change_id"]
    s.confirm(sid, chg)
    b1 = run(s, sid).data["bundle_id"]
    c = tools.call(s, "compare", {"before": b0, "after": b1})
    assert c.ok and c.data["kind"] == "comparison"
    figs = {f["key"]: f for f in c.data["figures"]}
    assert figs["change:b"]["value"] == pytest.approx(150.0)  # 3 hours x 50
    assert figs["change:b"]["text"] == "150"
    assert figs["change_pct:b"]["text"] == "+50%"  # 150 / 303
    assert "change:a" not in figs  # closed after: no prediction to compare
    kinds = {p["ref"]: p["kind"] for p in c.data["places"]}
    assert kinds["a"] == "closed_segment"


def test_run_bundle_has_totals_peaks_and_ranges(session):
    s, sid = session
    r = run(s, sid, ids=["b"])
    figs = {f["key"]: f for f in r.data["figures"]}
    assert figs["total:b"]["value"] == pytest.approx(303.0)
    assert figs["peak:b"]["hour"] == "2026-12-05T10:00:00"
    assert (
        figs["peak_low:b"]["value"]
        < figs["peak:b"]["value"]
        < figs["peak_high:b"]["value"]
    )
    assert r.data["model"] == "stoa-flow-rich v4"


def test_budgets_cap_runs_and_calls(session):
    s, sid = session
    s.max_runs = 1
    assert run(s, sid).ok
    r = run(s, sid)
    assert not r.ok and "model runs are used up" in r.error
    s.start_turn("and now?")
    assert run(s, sid).ok
    s.max_calls = s.calls
    r = tools.call(s, "get_scenario", {"scenario_id": sid})
    assert not r.ok and "tool calls are used up" in r.error


def test_bad_arguments_come_back_as_reasons(session):
    s, sid = session
    r = tools.call(
        s,
        "run_prediction",
        {
            "scenario_id": sid,
            "segment_ids": ["a"],
            "date": "2026-12-05",
            "from_hour": 30,
            "to_hour": 31,
        },
    )
    assert not r.ok and "from_hour" in r.error
    r = tools.call(s, "nonexistent", {})
    assert not r.ok


def test_event_fields_must_quote_the_user_and_wait_for_confirmation(session):
    s, sid = session
    invented = {
        "expected_crowd": {
            "value": 5000,
            "source": "user_text",
            "evidence": "5,000 people",
        }
    }
    r = tools.call(s, "set_event_fields", {"scenario_id": sid, "fields": invented})
    assert not r.ok and "not in the user's text" in r.error
    claimed = {"date": {"value": "2026-12-05", "source": "default", "evidence": "x"}}
    r = tools.call(s, "set_event_fields", {"scenario_id": sid, "fields": claimed})
    assert not r.ok and "source must be user_text" in r.error
    ok = {
        "date": {
            "value": {"day": "weekday", "weekday": "saturday"},
            "source": "user_text",
            "evidence": "on Saturday",
        }
    }
    r = tools.call(s, "set_event_fields", {"scenario_id": sid, "fields": ok})
    assert r.ok and r.data["status"] == "pending"
    assert s.scenarios[sid].event is None
    s.confirm(sid, r.data["change_id"])
    assert s.scenarios[sid].event.date.value.weekday == "saturday"


def test_declarations_offer_only_user_text_sources():
    decl = {d["name"]: d for d in tools.declarations()}
    schema = decl["set_event_fields"]["parameters_json_schema"]
    assert schema["$defs"]["Source"]["enum"] == ["user_text"]
    json.dumps(schema)  # serialisable for the SDK


def test_template_rounding():
    assert (
        round_count(7.4) == 7 and round_count(147) == 150 and round_count(1249) == 1200
    )
    assert count_text(12345) == "12,300"


def test_event_fields_are_named_in_plain_words():
    from src.agents.event_spec import EventExtraction

    text = "The concert starts at 7:30pm on Saturday, about 5,000 people, half by train"
    ex = EventExtraction.model_validate(
        {
            "start": {"value": "19:30", "source": "user_text", "evidence": "7:30pm"},
            "expected_crowd": {
                "value": 5000,
                "source": "user_text",
                "evidence": "5,000",
            },
            "arrival_modes": {
                "value": {"train": 0.5},
                "source": "user_text",
                "evidence": "half by train",
            },
        },
        context={"text": text},
    )
    assert tools.event_fields_text(ex) == (
        "the start time, the crowd size and how people arrive"
    )


# --------------------------------------------------------------------------------------------
# Adjustments
# --------------------------------------------------------------------------------------------

ADJ_TEXT = "Bourke Street is always packed in the morning"


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def propose(s, sid, conditions=None):
    s.start_turn(ADJ_TEXT)
    adjustment = {
        "statement": ADJ_TEXT,
        "places": [u({"mention": "Bourke Street", "kind": "street"}, "Bourke Street")],
        "direction": u("more", "packed"),
    }
    if conditions is not None:
        adjustment["conditions"] = conditions
    r = tools.call(
        s, "propose_adjustment", {"scenario_id": sid, "adjustment": adjustment}
    )
    assert r.ok, r.error
    return r.data["change_id"]


def confirm_place(session, sid, cid, segments=("a",)):
    """What the UI does when the user confirms the place on the map."""
    scn = session.scenarios[sid]
    spec = AdjustmentSpec.model_validate(scn.change(cid).payload)
    spec = spec.confirm(0, ConfirmedPlace(label="Bourke Street", segment_ids=segments))
    session.scenarios[sid] = scn.update_pending(cid, spec.model_dump(mode="json"))


def figures(bundle):
    return {f["key"]: f for f in bundle["figures"]}


def test_a_confirmed_adjustment_adds_adjusted_figures_beside_the_base(session):
    s, sid = session
    cid = propose(s, sid)
    confirm_place(s, sid, cid)
    s.confirm(sid, cid, strength="moderate")
    r = run(s, sid)
    assert r.ok, r.error
    f = figures(r.data)
    m = adjust.effects_table()["more"]["moderate"]
    # The base stays the model's; the adjusted figures sit beside it.
    assert f["total:a"]["value"] == 100 + 101 + 102
    assert f["adjusted_total:a"]["value"] == pytest.approx(m * (100 + 101 + 102))
    assert f["adjusted_peak:a"]["value"] == pytest.approx(m * 102)
    assert f["adjusted_peak_high:a"]["value"] == pytest.approx(m * 102 * 1.4)
    assert "adjusted_total:b" not in f  # b isn't in the statement
    assert f["adjustment_effect:1"]["text"] == f"+{100 * (m - 1):.0f}%"
    assert "adjustment" in r.data["labels"]
    caveat = [c for c in r.data["caveats"] if ADJ_TEXT in c]
    assert len(caveat) == 1 and "moderate" in caveat[0]
    assert f["adjustment_effect:1"]["text"] in caveat[0]
    assert not any("aren't applied" in c for c in r.data["caveats"])


def test_an_adjustment_applies_only_in_the_hours_its_conditions_hold(session):
    s, sid = session
    cid = propose(s, sid, conditions=u({"hours": [9, 10]}, "in the morning"))
    confirm_place(s, sid, cid)
    s.confirm(sid, cid, strength="slight")
    r = run(s, sid)  # 8, 9 and 10 o'clock
    f = figures(r.data)
    m = adjust.effects_table()["more"]["slight"]
    assert f["adjusted_total:a"]["value"] == pytest.approx(100 + m * 101 + 102)
    assert "in the hours its conditions hold" in " ".join(r.data["caveats"])


def test_an_adjustment_without_confirmed_places_is_not_applied(session):
    s, sid = session
    cid = propose(s, sid)
    s.confirm(sid, cid, strength="strong")
    r = run(s, sid)
    assert r.ok
    assert not any(k.startswith("adjusted") for k in figures(r.data))
    assert "adjustment" not in r.data["labels"]
    assert any("places aren't confirmed" in c for c in r.data["caveats"])


def test_an_adjustment_outside_the_run_says_so(session):
    s, sid = session
    cid = propose(s, sid)
    confirm_place(s, sid, cid, segments=("c",))
    s.confirm(sid, cid, strength="strong")
    r = run(s, sid)  # a and b only
    assert not any(k.startswith("adjust") for k in figures(r.data))
    assert any("none of its segments" in c for c in r.data["caveats"])


def test_without_an_effect_table_runs_refuse_adjustments_cleanly(session, monkeypatch):
    s, sid = session
    cid = propose(s, sid)
    confirm_place(s, sid, cid)
    s.confirm(sid, cid, strength="moderate")
    monkeypatch.setattr(tools, "effects_table", lambda: None)
    r = run(s, sid)
    assert r.ok
    assert ADJUSTMENTS_NOT_DERIVED in r.data["caveats"]
    assert not any(k.startswith("adjust") for k in figures(r.data))


def test_get_scenario_says_why_an_adjustment_isnt_applied(session):
    s, sid = session
    cid = propose(s, sid)
    s.confirm(sid, cid, strength="slight")
    r = tools.call(s, "get_scenario", {"scenario_id": sid})
    assert "confirmed" in r.data["adjustments"][0]["not_applied"]

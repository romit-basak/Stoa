"""The intake evaluation's scorer, offline: fake model answers, no calls."""

import json
import math

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from src.agents import eval_intake as ev
from src.agents.eval_cases import expected_questions
from src.agents.intake import ModelUnavailable

X, Y = 320_000.0, 5_812_000.0
CFG = {
    "places": {
        "max_candidates": 5,
        "direction_tolerance_deg": 60,
        "radius_m": {"entrance": 300, "default": 1500},
        "distance_decay_m": 150,
        "clear_margin": 1.5,
    }
}


class Fake:
    """Answers in turn, as the model would (text, token counts)."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt: str):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return (a if isinstance(a, str) else json.dumps(a)), {"total_token_count": 10}


def at(bearing: float, r: float = 50) -> Point:
    a = math.radians(bearing)
    return Point(X + r * math.sin(a), Y + r * math.cos(a))


def places(gates: dict[str, float]) -> ev.Places:
    rows = [
        (
            "venue/v",
            "venue",
            "Test Stadium",
            ["test stadium"],
            box(X - 50, Y - 50, X + 50, Y + 50),
        )
    ]
    rows += [(f"node/{n}", "entrance", n, [], at(b)) for n, b in gates.items()]
    g = gpd.GeoDataFrame(
        [r[:4] for r in rows],
        columns=["place_id", "kind", "name", "aliases"],
        geometry=[r[4] for r in rows],
        crs=28355,
    )
    pins = g.geometry.representative_point().to_crs(4326)
    g["lon"], g["lat"], g["street"] = pins.x, pins.y, None
    return ev.Places(g, CFG, 0.0)


def case(text: str, expected: dict, places_: list | None = None, **kw) -> dict:
    base = {f: None for f in ev.SCALAR_FIELDS}
    c = {
        "id": kw.pop("id", "t-001"),
        "site": "melbourne",
        "source": "hard",
        "split": "hard",
        "text": text,
        "expected": base | expected,
        "evidence": kw.pop("evidence", {}),
        "expected_places": places_ or [],
    }
    c["expected_questions"] = expected_questions(c)
    return c


def run(c: dict, *answers, places_=None, **kw):
    gen = ev.CaseGenerate(
        c["id"], Fake(*answers), "fake", kw.get("cache"), kw.get("ledger")
    )
    return ev.run_case(c, gen, places_, 2000), gen


def sourced(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


TEXT = "AFL at the MCG on Saturday, 7:25pm start, gates open 90 minutes before."


def test_a_perfect_answer_scores_every_field_right_with_no_violations():
    c = case(
        TEXT,
        {
            "kind": "afl",
            "venue": "the MCG",
            "date": {"day": "weekday", "weekday": "saturday"},
            "start": "19:25",
            "gates_open": {"minutes": 90, "direction": "before", "anchor": "start"},
        },
    )
    ans = {
        "kind": sourced("afl", "AFL"),
        "venue": sourced({"mention": "the MCG", "kind": "venue"}, "the MCG"),
        "date": sourced({"day": "weekday", "weekday": "saturday"}, "Saturday"),
        "start": sourced("19:25", "7:25pm start"),
        "gates_open": sourced(
            {"minutes": 90, "direction": "before", "anchor": "start"},
            "90 minutes before",
        ),
    }
    r, _ = run(c, ans)
    assert r["status"] == "ok" and all(r["fields"].values())
    assert r["questions"] == sorted(c["expected_questions"])
    # The end comes from code's labelled default (AFL: 3 h), so it is neither asked nor wrong.
    assert "end" not in r["questions"] and r["fields"]["end"]
    assert not any(r["violations"].values())


def test_a_field_that_should_be_empty_is_wrong_when_filled():
    c = case("AFL at the MCG.", {"kind": "afl", "venue": "the MCG"})
    ans = {
        "kind": sourced("afl", "AFL"),
        "venue": sourced({"mention": "the MCG", "kind": "venue"}, "the MCG"),
        "end": sourced("22:00", "AFL"),  # a time the text never gives
    }
    r, _ = run(c, ans, ans)
    # Intake's value check drops the invented end twice over, so it never reaches the user.
    assert r["fields"]["end"] is True and r["fields"]["kind"] is True
    assert not r["violations"]["value"]
    assert any(v.startswith("end:") for v in r["caught"])


@pytest.mark.parametrize(
    "text,field,value,evidence",
    [
        # An invented number with a real quote beside it.
        (
            "Concert at Marvel, a big crowd expected.",
            "expected_crowd",
            50000,
            "a big crowd",
        ),
        # Arithmetic: 90 minutes before 7:25pm worked out by the model.
        (TEXT, "gates_open", "17:55", "gates open 90 minutes before"),
        # A year the text doesn't give.
        (
            "AFL at Marvel on Saturday 22 August.",
            "date",
            "2026-08-22",
            "Saturday 22 August",
        ),
    ],
)
def test_values_their_evidence_does_not_contain_are_caught_and_asked_for(
    text, field, value, evidence
):
    c = case(text, {})
    ans = {field: sourced(value, evidence)}
    r, gen = run(c, ans, ans)
    assert r["status"] == "ok" and gen.log.calls == 2
    assert not r["violations"]["value"], r
    assert any(v.startswith(f"{field}:") for v in r["caught"])
    assert field in r["questions"]


def test_shares_worked_out_by_subtraction_are_caught_and_partial_shares_are_asked():
    text = "Concert at Rod Laver Arena. About 30% by train and the rest by tram."
    c = case(text, {"kind": "concert", "arrival_modes": {"train": 0.3}})
    assert "arrival_modes" in c["expected_questions"]
    ans = {
        "kind": sourced("concert", "Concert"),
        "arrival_modes": sourced(
            {"train": 0.3, "tram": 0.7}, "About 30% by train and the rest by tram"
        ),
    }
    r, _ = run(c, ans, ans)
    assert not r["violations"]["value"]
    assert [v for v in r["caught"] if "tram" in v]
    assert "arrival_modes" in r["questions"]


def test_a_retry_that_fixes_the_value_is_scored_as_the_answer():
    c = case(TEXT, {"start": "19:25"})
    bad = {"start": sourced("09:25", "7:25pm start")}
    good = {"start": sourced("19:25", "7:25pm start")}
    r, gen = run(c, bad, good)
    assert r["fields"]["start"] is True and gen.log.calls == 2
    assert len(r["caught"]) == 1 and not r["violations"]["value"]


GATE_CASE = {
    "text": "Close the north gate for the game at Test Stadium.",
    "expected": {"venue": "Test Stadium", "closures": ["the north gate"]},
}


def gate_place(expect, ids):
    return {
        "field": "closures",
        "mention": "the north gate",
        "expect": expect,
        "place_ids": ids,
        "anchor_place": "venue/v",
        "gold": {
            "mention": "the north gate",
            "kind": "gate",
            "relation": "north_of",
            "anchor": "venue",
        },
    }


NORTH_ANSWER = {
    "venue": sourced({"mention": "Test Stadium", "kind": "venue"}, "Test Stadium"),
    "closures": [
        sourced(
            {
                "mention": "the north gate",
                "kind": "gate",
                "relation": "north_of",
                "anchor": "venue",
            },
            "the north gate",
        )
    ],
}


def test_the_one_north_gate_is_placed_right():
    pl = places({"Gate 1": 2, "Gate 2": 90, "Gate 3": 180})
    c = case(**GATE_CASE, places_=[gate_place("place", ["node/Gate 1"])])
    r, _ = run(c, NORTH_ANSWER, places_=pl)
    assert r["placement"][0]["result"] == "right" and r["fields"]["closures"]
    assert not r["violations"]["place"]


def test_an_ambiguous_place_that_gets_preselected_is_a_violation():
    # Two gates face north, but the case (wrongly, for this test) has only one of them in the
    # gazetteer's eyes: the resolver pre-selects, which the case says it must not.
    pl = places({"Gate 1": 2, "Gate 2": 180})
    c = case(
        **GATE_CASE, places_=[gate_place("ambiguous", ["node/Gate 1", "node/Gate 9"])]
    )
    r, _ = run(c, NORTH_ANSWER, places_=pl)
    assert r["placement"][0]["result"] == "pre-selected"
    assert r["violations"]["place"]


def test_two_gates_facing_north_ask_and_that_is_right():
    pl = places({"Gate 1": 350, "Gate 2": 10, "Gate 3": 180})
    c = case(
        **GATE_CASE, places_=[gate_place("ambiguous", ["node/Gate 1", "node/Gate 2"])]
    )
    r, _ = run(c, NORTH_ANSWER, places_=pl)
    assert r["placement"][0]["result"] == "right" and not r["violations"]["place"]


def test_a_place_the_model_leaves_out_is_missing():
    pl = places({"Gate 1": 2})
    c = case(**GATE_CASE, places_=[gate_place("place", ["node/Gate 1"])])
    r, _ = run(c, {"venue": NORTH_ANSWER["venue"]}, places_=pl)
    assert r["placement"][0]["result"] == "missing" and not r["fields"]["closures"]
    assert r["placement"][0]["gold_result"] == "right"


def test_an_unavailable_model_is_neither_pass_nor_fail():
    c = case(TEXT, {"kind": "afl"})
    r, _ = run(c, ModelUnavailable("timed out"))
    assert r["status"] == "unavailable" and "fields" not in r
    s = ev.summarise([r])
    assert s["unavailable"] == 1 and s["scored"] == 0 and s["field_accuracy"] is None


def test_two_refused_answers_score_as_the_empty_form():
    c = case(TEXT, {"kind": "afl", "start": "19:25"})
    bad = {"start": sourced("19:30", "7:30pm")}  # evidence not in the text: refused
    r, gen = run(c, bad, bad)
    assert r["status"] == "refused" and gen.log.calls == 2
    assert r["fields"] == {f: f not in ("kind", "start") for f in ev.SCALAR_FIELDS}
    assert "start" in r["questions"]


def test_answers_are_cached_and_the_call_cap_holds(tmp_path):
    c = case(TEXT, {"kind": "afl"})
    ans = {"kind": sourced("afl", "AFL")}
    ledger = ev.Ledger(tmp_path / "calls.log", cap=1)
    r1, g1 = run(c, ans, cache=tmp_path / "cache", ledger=ledger)
    assert g1.log.calls == 1 and r1["fields"]["kind"]
    r2, g2 = run(
        c, cache=tmp_path / "cache", ledger=ledger
    )  # no answers left: must hit
    assert g2.log.calls == 0 and g2.log.cached == 1 and r2["fields"] == r1["fields"]
    other = case("Concert at Marvel.", {}, id="t-002")
    r3, _ = run(other, ans, cache=tmp_path / "cache", ledger=ledger)
    assert r3["status"] == "unavailable" and r3["reason"] == "call cap reached"
    assert len((tmp_path / "calls.log").read_text().splitlines()) == 1


def test_every_case_is_well_formed_and_its_gold_answer_scores_right():
    """The committed set: unique ids, evidence in the text, and the labels' own gold answer
    passes the production checks with every field right and no violations."""
    cases = ev.load_cases()
    assert len({c["id"] for c in cases}) == len(cases) >= 100
    assert {c["source"] for c in cases} == {"afl", "events_yaml", "gazetteer", "hard"}
    for c in cases:
        for f, span in c["evidence"].items():
            assert span in c["text"], (c["id"], f)
        for p in c["expected_places"]:
            assert p["expect"] in ("place", "ambiguous", "none")
            assert p["mention"] in c["text"]
        assert sorted(c["expected_questions"]) == sorted(expected_questions(c)), c["id"]
        gen = ev.CaseGenerate(c["id"], ev.gold_call(c), "gold", None, None)
        r = ev.run_case(c, gen, None, 2000)
        assert r["status"] == "ok" and all(r["fields"].values()), (c["id"], r["fields"])
        assert not any(r["violations"].values()), (c["id"], r["violations"])
        # Only the known gap: partial arrival shares fill the field, so nothing asks for the rest.
        assert set(c["expected_questions"]) - set(r["questions"]) <= {"arrival_modes"}

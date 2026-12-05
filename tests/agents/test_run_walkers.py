"""The run_walkers tool: confirmed inputs only, closures, the bundle's figures and caveats, and
the config flag that offers it to the model."""

import datetime as dt

import pandas as pd
import pytest

from src.agents import forecast_walkers as fw
from src.agents import tools
from src.agents.bundle import CLOSURE_CAVEAT, PLANNING_CAVEAT
from src.agents.event_spec import EventSpec
from src.agents.fields import Sourced
from tests.agents.test_tools import FakeRuntime

TEXT = (
    "AFL game at Marvel Stadium on 12 December 2026, gates open 5:40pm, starts 7:10pm, "
    "ends 10:10pm. About 30,000 people. Gate 1 open. Half come by train, 30% by tram and "
    "20% walk."
)
HOURS = [pd.Timestamp("2026-12-12 17:00") + pd.Timedelta(hours=i) for i in range(6)]


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def place(mention, kind, evidence, confirmed=None):
    return u(
        {"query": {"mention": mention, "kind": kind}, "confirmed": confirmed}, evidence
    )


def spec_dict(**over):
    d = {
        "site": {"value": "melbourne", "source": "map", "evidence": "the map's site"},
        "text": TEXT,
        "kind": u("afl", "AFL"),
        "venue": place(
            "Marvel Stadium",
            "venue",
            "Marvel Stadium",
            {"label": "Marvel Stadium", "osm": "way/22971441"},
        ),
        "date": u("2026-12-12", "12 December 2026"),
        "gates_open": u("17:40", "gates open 5:40pm"),
        "start": u("19:10", "starts 7:10pm"),
        "end": u("22:10", "ends 10:10pm"),
        "expected_crowd": u(30000, "About 30,000 people"),
        "gates": [
            place("Gate 1", "gate", "Gate 1", {"label": "Gate 1", "osm": "node/1"})
        ],
        "arrival_modes": u(
            {"train": 0.5, "tram": 0.3, "walk": 0.2},
            "Half come by train, 30% by tram and 20% walk",
        ),
    }
    d.update(over)
    return d


def spec(**over):
    return EventSpec.model_validate(spec_dict(**over))


class WalkerRuntime(FakeRuntime):
    """FakeRuntime plus walkers: 'a' carries 2,000 walkers an hour at 18:00, 'b' 500 and
    'c' 50; closing a segment moves its walkers to 'c'."""

    def __init__(self):
        self.calls = []

    def background(self, edits, segment_ids, hours):
        return self.predict(edits, segment_ids, hours)

    def forecast_walkers(self, spec, edits, today, adjustments=()):
        self.calls.append((spec, list(edits), today))
        self.adjustments = list(adjustments)
        closed = set()
        for e in edits:
            closed = closed | set(e.segment_ids) if e.kind == "close" else closed
        base = {"a": 2000.0, "b": 500.0, "c": 50.0, "x": 10.0}  # x: no features
        for s in closed:
            base["c"] += base.pop(s, 0.0)
        rows = [
            {"segment_id": s, "hour": h, "event_walkers": v * (1.0 if i == 1 else 0.25)}
            for s, v in base.items()
            for i, h in enumerate(HOURS)
        ]
        access = pd.DataFrame(
            {
                "name": ["Southern Cross", "Stop D1", "walk ring 7"],
                "mode": ["train", "tram", "walk"],
                "share": [0.5, 0.3, 0.2],
            }
        )
        return fw.WalkerRun(
            hourly=pd.DataFrame(rows),
            access=access,
            crowd=Sourced[int](
                value=30000, source="user_text", evidence="About 30,000"
            ),
            closed_routed=tuple(sorted(closed)),
        )


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(
        fw, "walkers_config", lambda: {"enabled": True, "report_segments": 2}
    )
    monkeypatch.setattr(tools, "today", lambda: dt.date(2026, 12, 1))


def session_with(event=None):
    s = tools.Session(runtime=WalkerRuntime())
    s.start_turn(TEXT)
    scn = s.new_scenario("melbourne")
    if event is not None:
        s.scenarios[scn.scenario_id] = scn.model_copy(update={"event": event})
    return s, scn.scenario_id


def walkers(s, sid, **kw):
    return tools.call(s, "run_walkers", {"scenario_id": sid, **kw})


def test_shipped_config_is_on_but_not_validated():
    # On for the demo; the tool's configuration hasn't passed the validation, so it stays
    # labelled unvalidated and every bundle carries the validation summary.
    assert fw.walkers_enabled() is True
    assert fw.walkers_config()["validated"] is False
    for words in ("Marvel Stadium", "MCG", "river path", "outside Melbourne"):
        assert words in fw.UNVALIDATED_CAVEAT


def test_off_neither_offered_nor_run(monkeypatch):
    monkeypatch.setattr(fw, "walkers_config", lambda: {"enabled": False})
    names = {d["name"] for d in tools.declarations()}
    assert "run_walkers" not in names and "run_prediction" in names
    s, sid = session_with(spec())
    r = walkers(s, sid)
    assert not r.ok and "turned off" in r.error


def test_offered_when_the_flag_is_on(on):
    assert "run_walkers" in {d["name"] for d in tools.declarations()}


def test_refuses_without_a_confirmed_event(on):
    s, sid = session_with()
    r = walkers(s, sid)
    assert not r.ok and "no confirmed event" in r.error
    assert s.runtime.calls == []


@pytest.mark.parametrize(
    "over, words",
    [
        ({"gates": []}, "gates"),
        ({"expected_crowd": None}, "expected_crowd"),
        ({"arrival_modes": None}, "arrival_modes"),
        (
            {"venue": place("Marvel Stadium", "venue", "Marvel Stadium")},
            "venue: confirm on the map",
        ),
        (
            {"gates": [place("Gate 1", "gate", "Gate 1")]},
            "gates[0]: confirm on the map",
        ),
    ],
)
def test_refuses_until_venue_gates_crowd_and_modes_are_confirmed(on, over, words):
    s, sid = session_with(spec(**over))
    r = walkers(s, sid)
    assert not r.ok and words in r.error and "never by you" in r.error
    assert s.runtime.calls == []


def test_refuses_shares_that_leave_part_of_the_crowd_out(on):
    modes = u({"train": 0.5, "tram": 0.3}, "Half come by train, 30% by tram")
    s, sid = session_with(spec(arrival_modes=modes))
    r = walkers(s, sid)
    assert not r.ok and "add up to 80%" in r.error


def test_runtime_refusals_come_back_for_the_model(on, monkeypatch):
    s, sid = session_with(spec())

    def no_capacity(*a):
        raise ValueError("'sellout' needs a listed venue's capacity: ask for a number")

    monkeypatch.setattr(s.runtime, "forecast_walkers", no_capacity)
    r = walkers(s, sid)
    assert not r.ok and "ask for a number" in r.error


def test_bundle_has_walkers_background_and_caveats(on):
    s, sid = session_with(spec())
    r = walkers(s, sid)
    assert r.ok, r.error
    b = r.data
    assert b["kind"] == "forecast" and b["labels"] == ["forecast"]
    figs = {f["key"]: f for f in b["figures"]}
    # The two busiest segments, reported_segments = 2.
    assert {f["segment_id"] for f in b["figures"] if f["segment_id"]} == {"a", "b"}
    assert figs["walkers_peak:a"]["value"] == 2000.0
    assert figs["walkers_peak:a"]["text"] == "2,000"
    assert figs["walkers_peak:a"]["hour"] == "2026-12-12T18:00:00"
    assert figs["background:a"]["value"] == pytest.approx(101.0)  # the fake's 18:00
    assert figs["with_event:a"]["value"] == pytest.approx(2101.0)
    assert figs["with_event:a"]["text"] == "2,100"
    assert figs["walkers_total:a"]["value"] == pytest.approx(2000 + 5 * 500)
    assert figs["walkers@2026-12-12T17:00:00:a"]["value"] == 500.0
    assert figs["crowd"]["text"] == "30,000"
    assert figs["share:train"]["text"] == "50%"
    assert figs["access_share:Southern Cross"]["text"] == "50%"
    labels = {p["label"] for p in b["places"]}
    assert {"Bourke Street (footway)", "Southern Cross", "Stop D1"} <= labels
    assert not any("walk ring" in x for x in labels)
    for c in (
        PLANNING_CAVEAT,
        fw.WALKERS_CAVEAT,
        fw.ASSUMPTIONS_CAVEAT,
        fw.BACKGROUND_CAVEAT,
        fw.UNVALIDATED_CAVEAT,
    ):
        assert c in b["caveats"]
    assert "crowd-safety" in fw.WALKERS_CAVEAT
    # Reported segments can be used in later calls.
    assert {"a", "b"} <= s.known_ids
    assert s.runtime.calls[0][2] == dt.date(2026, 12, 1)


def test_named_segments_must_be_known_and_are_reported(on):
    s, sid = session_with(spec())
    r = walkers(s, sid, segment_ids=["c"])
    assert not r.ok and "unknown IDs ['c']" in r.error
    s.confirm_segments(["c"])
    r = walkers(s, sid, segment_ids=["c"])
    assert r.ok
    assert {f["segment_id"] for f in r.data["figures"] if f["segment_id"]} == {"c"}


def test_walkers_are_routed_around_confirmed_closures_only(on):
    s, sid = session_with(spec())
    s.confirm_segments(["a"])
    chg = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ["a"]}
    ).data["change_id"]
    pending = walkers(s, sid)
    assert s.runtime.calls[-1][1] == []  # not confirmed: no edits
    assert "closure" not in pending.data["labels"]
    s.confirm(sid, chg)
    r = walkers(s, sid)
    edits = s.runtime.calls[-1][1]
    assert [e.segment_ids for e in edits] == [("a",)]
    b = r.data
    assert "closure" in b["labels"] and CLOSURE_CAVEAT in b["caveats"]
    assert fw.CLOSED_ROUTES_CAVEAT in b["caveats"]
    reported = {f["segment_id"] for f in b["figures"] if f["segment_id"]}
    assert "a" not in reported  # closed: no walkers reported on it
    kinds = {p["ref"]: p["kind"] for p in b["places"]}
    assert kinds["a"] == "closed_segment"


def test_validated_drops_the_rough_guidance_caveat(monkeypatch):
    monkeypatch.setattr(
        fw, "walkers_config", lambda: {"enabled": True, "validated": True}
    )
    s, sid = session_with(spec())
    r = walkers(s, sid)
    assert r.ok and fw.UNVALIDATED_CAVEAT not in r.data["caveats"]


def test_run_counts_against_the_turns_model_runs(on):
    s, sid = session_with(spec())
    s.max_runs = 1
    assert walkers(s, sid).ok
    r = walkers(s, sid)
    assert not r.ok and "model runs are used up" in r.error


def test_segments_without_features_get_walkers_but_no_background(on):
    s, sid = session_with(spec())
    s.confirm_segments(["a"])
    s.register("x")  # e.g. from an earlier walkers result
    r = walkers(s, sid, segment_ids=["a", "x"])
    assert r.ok, r.error
    keys = {f["key"] for f in r.data["figures"]}
    assert "walkers_peak:x" in keys and "background:x" not in keys
    assert "background:a" in keys


def test_only_segments_with_features_become_usable_ids(on, monkeypatch):
    monkeypatch.setattr(
        fw, "walkers_config", lambda: {"enabled": True, "report_segments": 4}
    )
    s, sid = session_with(spec())
    r = walkers(s, sid)
    assert r.ok and "x" in {p["ref"] for p in r.data["places"]}
    assert "a" in s.known_ids and "x" not in s.known_ids
    r = tools.call(
        s, "edit_graph", {"scenario_id": sid, "action": "close", "segment_ids": ["x"]}
    )
    assert not r.ok and "unknown IDs" in r.error


def test_is_drawn_box_reads_the_site_record():
    from types import SimpleNamespace

    def rt(record):
        cfg = {"sites": {"s": record}}
        return SimpleNamespace(site="s", tables=SimpleNamespace(data_cfg=cfg))

    assert tools.is_drawn_box(rt({"box": [0, 0, 0.01, 0.01]}))
    assert not tools.is_drawn_box(rt({"bbox": [0, 0, 1, 1]}))
    assert not tools.is_drawn_box(SimpleNamespace(site="s"))  # a fake runtime

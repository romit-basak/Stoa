"""Build the intake agent's evaluation set (tests/agent_eval/cases.jsonl).

Usage: python -m src.agents.eval_cases [--site melbourne]

Most cases come from data whose answers are known, turned into a planner's words by the
templates below; no model writes or rewords a case (docs/agents/eval_set_plan.md):
- `afl`: real AFL games at the MCG and Docklands (data/raw/events/afl_attendance.csv): date,
  start, venue and crowd. About a third leave out a field on purpose, so the right answer is to
  ask.
- `events_yaml`: the sourced events in configs/events.yaml. They have no crowd, so every one
  should ask for it.
- `gazetteer`: places picked by code from the site's gazetteer (venues, gates, stations,
  streets, plazas, stops), with labels that are right by construction: a numbered gate at a
  venue, the gate in a given direction, two places sharing a name (no clear winner: ask).
- `hard`: hand-written cases in tests/agent_eval/hard_cases.jsonl, copied in as they are.

The labels never come from resolve_place: a place's expected outcome comes from names,
distances and bearings computed here, so the scorer can show where the resolver disagrees.

The output is deterministic for a given gazetteer, CSV and events.yaml.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

from src.agents.event_spec import agents_config, kind_hours
from src.features.common import load_features_config
from src.ingest.common import REPO_ROOT

# The cases are Melbourne's (its venues, AFL games and gazetteer): the training site.
SITE = load_features_config()["counts_hourly"]["site"]
CASES_DIR = REPO_ROOT / "tests" / "agent_eval"
CASES = CASES_DIR / "cases.jsonl"
HARD = CASES_DIR / "hard_cases.jsonl"
AFL_CSV = REPO_ROOT / "data" / "raw" / "events" / "afl_attendance.csv"
EVENTS_YAML = REPO_ROOT / "configs" / "events.yaml"

SCALAR_FIELDS = (
    "kind",
    "venue",
    "date",
    "gates_open",
    "start",
    "end",
    "expected_crowd",
    "arrival_modes",
)
DEV_SHARE = 0.3  # generated cases with this hash share go to the dev split
SEED = 7374

# Gate directions, by construction (no resolver code): a gate is "the north gate" when it is
# within CLEAR_DEG of north (compass or street grid, whichever is closer) and every other gate
# of the venue is at least OTHERS_DEG off. Two or more gates within AMBIG_DEG make it ambiguous.
CLEAR_DEG, OTHERS_DEG, AMBIG_DEG = 15.0, 35.0, 20.0
SAME_PLACE_M = (
    100.0  # same name and kind this close together: one place (OSM splits doors)
)

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
NUMBER_WORDS = {
    60: "an hour",
    90: "90 minutes",
    120: "two hours",
    45: "45 minutes",
    150: "two and a half hours",
}


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def split_of(case_id: str) -> str:
    h = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "dev" if h < DEV_SHARE else "test"


def weekday(d: dt.date) -> str:
    return d.strftime("%A")


def fmt_date(d: dt.date, style: int) -> str:
    if style == 0:
        return f"{weekday(d)} {d.day} {MONTHS[d.month - 1]} {d.year}"
    if style == 1:
        return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    if (
        style == 2 and d.day > 12
    ):  # day first, as in Australia; only when it can't be a month
        return f"{d.day}/{d.month:02d}/{d.year}"
    return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"


def fmt_time(t: dt.time, style: int) -> str:
    h12 = t.hour % 12 or 12
    ampm = "am" if t.hour < 12 else "pm"
    if style == 0:
        return f"{h12}:{t.minute:02d}{ampm}" if t.minute else f"{h12}{ampm}"
    if style == 1:
        return f"{h12}.{t.minute:02d}{ampm}" if t.minute else f"{h12}{ampm}"
    if style == 2:
        return f"{t.hour:02d}:{t.minute:02d}"
    return f"{h12}:{t.minute:02d} {ampm}"


def hhmm(t: dt.time) -> str:
    return f"{t.hour:02d}:{t.minute:02d}"


def minus(t: dt.time, minutes: int) -> dt.time:
    full = dt.datetime.combine(dt.date(2000, 1, 2), t) - dt.timedelta(minutes=minutes)
    return full.time()


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def blank_expected() -> dict[str, Any]:
    return {f: None for f in SCALAR_FIELDS}


def expected_questions(case: dict[str, Any]) -> list[str]:
    """Fields still to ask for, by the agent's rule (configs/agents.yaml event_spec.required),
    plus one stricter rule: arrival shares that don't add up to the whole are asked about,
    never filled in.

    The end isn't asked for when the kind and start are known: code fills a labelled default.
    """
    exp = case["expected"]
    required = agents_config()["event_spec"]["required"]
    out = []
    for f in required:
        v = exp.get(f)
        if isinstance(v, dict) and "any_of" in v:
            v = v["any_of"][0]
        if f == "end" and v is None and exp.get("kind") and exp.get("start"):
            continue
        if f == "arrival_modes" and v:
            if sum(v.values()) < 1 - 1e-6:
                out.append(f)
            continue
        if v is None or v == []:
            out.append(f)
    return out


def finish(case: dict[str, Any], text_parts: list[str]) -> dict[str, Any]:
    """Join the text, check every evidence span and gold mention is in it, add questions."""
    text = " ".join(p.strip() for p in text_parts if p and p.strip())
    case["text"] = text
    for f, span in case["evidence"].items():
        assert span in text, (case["id"], f, span, text)
    for p in case["expected_places"]:
        assert p["mention"] in text, (case["id"], p["mention"], text)
        assert p["gold"]["mention"] in text, (case["id"], p["gold"], text)
    case["expected_questions"] = expected_questions(case)
    return case


def new_case(case_id: str, source: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "site": SITE,
        "source": source,
        "split": split_of(case_id),
        "text": "",
        "expected": blank_expected(),
        "evidence": {},
        "expected_places": [],
        "expected_questions": [],
    }


def place(
    field: str,
    mention: str,
    expect: str,
    place_ids: list[str] | None = None,
    kind: str | None = None,
    relation: str | None = None,
    anchor: str | None = None,
    anchor_place: str | None = None,
    note: str = "",
) -> dict[str, Any]:
    """An expected place. expect: 'place' (one of place_ids is the clear winner), 'ambiguous'
    (no clear winner: ask) or 'none' (not in the site's gazetteer: nothing pre-selected)."""
    gold: dict[str, Any] = {"mention": mention, "kind": kind}
    if relation:
        gold |= {"relation": relation, "anchor": anchor}
    return {
        "field": field,
        "mention": mention,
        "expect": expect,
        "place_ids": place_ids or [],
        "anchor_place": anchor_place,
        "gold": gold,
        "note": note,
    }


# --------------------------------------------------------------------------------------------
# AFL games
# --------------------------------------------------------------------------------------------

AFL_VENUES = {
    "M.C.G.": ("venue/mcg", ["the MCG", "the Melbourne Cricket Ground", "the G"]),
    "Docklands": ("venue/marvel", None),
    "Marvel Stadium": ("venue/marvel", None),
}
MCG_GATES = {"Gate 1": "node/575384239", "Gate 6": "node/575391650"}


def docklands_names(year: int) -> list[str]:
    # The stadium was Etihad Stadium until 2018 and Marvel Stadium from 2019.
    return (
        ["Marvel Stadium", "Marvel"]
        if year >= 2019
        else ["Etihad Stadium", "Docklands Stadium"]
    )


def afl_cases(n: int, rng: random.Random) -> list[dict[str, Any]]:
    games = pd.read_csv(AFL_CSV)
    games = games[
        games["venue"].isin(AFL_VENUES)
        & games["attendance"].notna()
        # AFL Tables prints a second time in brackets for some daylight-saving games; the
        # first is the venue's advertised time, but skip them so there's no doubt.
        & games["local_time"].eq(games["melbourne_time"])
    ]
    games = games.sample(n=n, random_state=SEED).sort_values("date")
    # Which field each case leaves out: about a third leave out one of these.
    omit_plan = (["date", "start", "expected_crowd", "venue"] * 3)[:10] + [None] * (
        n - 10
    )
    rng.shuffle(omit_plan)
    out = []
    for i, (g, omit) in enumerate(zip(games.itertuples(index=False), omit_plan)):
        c = new_case(f"afl-{i + 1:03d}", "afl")
        exp, ev = c["expected"], c["evidence"]
        day = dt.date.fromisoformat(g.date)
        start = dt.datetime.strptime(g.local_time, "%I:%M %p").time()
        att = int(g.attendance)
        venue_id, names = AFL_VENUES[g.venue]
        names = names or docklands_names(day.year)
        c["source_row"] = {
            "date": g.date,
            "local_time": g.local_time,
            "venue": g.venue,
            "attendance": att,
        }

        kind_style = rng.choice(
            ["AFL game", "footy match", "AFL match", "game", "footy"]
        )
        kind_word = {
            "AFL game": "AFL",
            "AFL match": "AFL",
            "footy match": "footy",
            "footy": "footy",
        }
        weekday_only = omit != "date" and rng.random() < 0.25
        parts: list[str] = []

        # Opening sentence: kind, venue and date.
        if kind_style in kind_word:
            exp["kind"] = "afl"
            ev["kind"] = kind_word[kind_style]
        lead = f"the {kind_style}"
        if omit != "venue":
            vname = rng.choice(names)
            exp["venue"] = vname
            ev["venue"] = vname
            c["expected_places"].append(
                place("venue", vname, "place", [venue_id], "venue")
            )
            lead += f" at {vname}"
        if omit == "date":
            date_s = ""
        elif weekday_only:
            wd = weekday(day)
            date_s = f" this {wd}"
            exp["date"] = {"day": "weekday", "weekday": wd.lower()}
            ev["date"] = f"this {wd}"
        else:
            date_s = f" on {fmt_date(day, rng.randrange(4))}"
            exp["date"] = day.isoformat()
            ev["date"] = date_s.removeprefix(" on ")
        opener = rng.choice(
            ["Planning for", "We need a forecast for", "Can you set up", ""]
        )
        parts.append(cap(f"{opener} {lead}{date_s}".strip()) + ".")

        details = []
        if omit != "start":
            ts = fmt_time(start, rng.randrange(4))
            frame = rng.choice(
                [
                    "First bounce is at {t}",
                    "It starts at {t}",
                    "{t} start",
                    "Kick-off {t}",
                ]
            )
            s = frame.format(t=ts)
            details.append(cap(s) + ".")
            exp["start"] = hhmm(start)
            ev["start"] = s
            # Gates: relative, absolute or not given.
            gstyle = rng.random()
            if gstyle < 0.3:
                m = rng.choice([60, 90, 120])
                s = f"Gates open {NUMBER_WORDS[m]} before the start."
                exp["gates_open"] = {
                    "minutes": m,
                    "direction": "before",
                    "anchor": "start",
                }
                ev["gates_open"] = f"Gates open {NUMBER_WORDS[m]} before the start"
                details.append(s)
            elif gstyle < 0.55:
                gt = minus(start, rng.choice([60, 90, 120]))
                gs = fmt_time(gt, rng.randrange(4))
                details.append(f"Gates open at {gs}.")
                exp["gates_open"] = hhmm(gt)
                ev["gates_open"] = f"Gates open at {gs}"
        if omit != "expected_crowd":
            cstyle = rng.randrange(5)
            capacity = 100_024 if venue_id == "venue/mcg" else 53_359
            if att >= 0.95 * capacity:
                s, val, span = "It's a sellout.", "sellout", "sellout"
            elif cstyle == 0:
                span = f"{att:,}"
                s, val = f"We're expecting {span} people.", att
            elif cstyle == 1:
                k = round(att / 1000)
                span = f"{k},000"
                s, val = f"Crowd should be around {span}.", k * 1000
            elif cstyle == 2:
                k = round(att / 1000)
                span = f"{k}k"
                s, val = f"Expect about {span} through the gates.", k * 1000
            else:
                k = round(att / 1000)
                span = f"{k} thousand"
                s, val = f"Roughly {span} fans.", k * 1000
            details.append(s)
            exp["expected_crowd"] = val
            ev["expected_crowd"] = span
        mstyle = rng.random()
        if mstyle < 0.2:
            shares = rng.choice(
                [
                    (
                        {"train": 0.5, "tram": 0.3, "walk": 0.2},
                        "50% by train, 30% by tram and 20% on foot",
                    ),
                    (
                        {"train": 0.6, "tram": 0.25, "car": 0.15},
                        "60% train, 25% tram, 15% car",
                    ),
                    (
                        {"train": 0.4, "tram": 0.4, "walk": 0.2},
                        "40% by train, 40% by tram and the other 20% walking",
                    ),
                ]
            )
            exp["arrival_modes"], ev["arrival_modes"] = shares
            details.append(f"Arrivals: {shares[1]}.")
        elif mstyle < 0.3:
            exp["arrival_modes"] = {"train": 0.4}
            ev["arrival_modes"] = "40% will come by train"
            details.append("About 40% will come by train.")
        if venue_id == "venue/mcg" and omit != "venue" and rng.random() < 0.3:
            exp["gates"] = ["Gate 1", "Gate 6"]
            details.append("Only Gate 1 and Gate 6 will be open.")
            for gname, gid in MCG_GATES.items():
                c["expected_places"].append(
                    place("gates", gname, "place", [gid], "gate", anchor_place=venue_id)
                )
        rng.shuffle(details)
        out.append(finish(c, parts + details))
    return out


# --------------------------------------------------------------------------------------------
# configs/events.yaml
# --------------------------------------------------------------------------------------------

KIND_PHRASE = {
    "cricket": "cricket",
    "football": "A-League soccer",
    "basketball": "NBL basketball",
    "netball": "netball",
    "concert": "concert",
    "graduation": "graduation ceremony",
    "halloween": "Halloween",
}
VENUE_NAMES = {
    "mcg": ["the MCG", "the Melbourne Cricket Ground"],
    "marvel": ["Marvel Stadium", "Marvel"],
    "aami_park": ["AAMI Park"],
    "rod_laver_arena": ["Rod Laver Arena", "Rod Laver"],
    "john_cain_arena": ["John Cain Arena"],
    "margaret_court_arena": ["Margaret Court Arena"],
    "old_melbourne_gaol": ["the Old Melbourne Gaol"],
    "the_district": ["The District Docklands"],
    "harbour_esplanade": ["Harbour Esplanade"],
}


def event_title(e: dict[str, Any]) -> str:
    """The event's name without the kind word, so the text decides whether the kind is said."""
    name = e["name"]
    for prefix in ("A-League: ", "NBL: ", "ACL Two: "):
        name = name.removeprefix(prefix)
    for suffix in (" at the Old Melbourne Gaol", " (trail)"):
        name = name.removesuffix(suffix)
    return name.removeprefix("The ")


def events_cases(rng: random.Random, n: int) -> list[dict[str, Any]]:
    cfg = yaml.safe_load(EVENTS_YAML.read_text())
    events = [e for e in cfg["events"] if e.get("venue")]
    # One per (name, venue) first, then repeats, so the set covers every event.
    seen, firsts, rest = set(), [], []
    for e in events:
        key = (e["name"].split(", day")[0], e["venue"])
        (rest if key in seen else firsts).append(e)
        seen.add(key)
    picked = (firsts + rest)[:n]
    out = []
    for i, e in enumerate(picked):
        c = new_case(f"events-{i + 1:03d}", "events_yaml")
        exp, ev = c["expected"], c["evidence"]
        c["source_row"] = {
            k: e.get(k)
            for k in ("name", "kind", "venue", "start", "end", "duration_h", "source")
        }
        start_dt = dt.datetime.fromisoformat(e["start"])
        date_only = start_dt.time() == dt.time(0, 0)
        title = event_title(e)
        say_kind = rng.random() < 0.75 or e["kind"] in (
            "cricket",
            "football",
            "basketball",
        )
        kp = KIND_PHRASE[e["kind"]]
        if say_kind:
            if e["kind"] == "concert":
                label = f"the {title} concert"
                span = "concert"
            elif e["kind"] in ("graduation", "halloween"):
                word = "Graduation" if e["kind"] == "graduation" else "Halloween"
                if word.lower() in title.lower():
                    label, span = f"the {title}", word
                else:
                    label, span = f"the {title}, a {kp} event,", kp
            else:
                label = f"{kp}, {title},"
                span = kp
            exp["kind"] = e["kind"]
            ev["kind"] = span
        else:
            label = title
        vname = rng.choice(VENUE_NAMES[e["venue"]])
        exp["venue"] = vname
        ev["venue"] = vname
        c["expected_places"].append(
            place("venue", vname, "place", [f"venue/{e['venue']}"], "venue")
        )
        ds = fmt_date(start_dt.date(), rng.randrange(4))
        exp["date"] = start_dt.date().isoformat()
        ev["date"] = ds
        opener = rng.choice(
            ["We're expecting", "Forecast please for", "Coming up:", "Planning for"]
        )
        parts = [f"{opener} {label} at {vname} on {ds}."]
        if not date_only:
            ts = fmt_time(start_dt.time(), rng.randrange(4))
            s = rng.choice([f"Starts at {ts}", f"{ts} start", f"It begins at {ts}"])
            parts.append(s + ".")
            exp["start"] = hhmm(start_dt.time())
            ev["start"] = s
        if e.get("end"):
            end_t = dt.datetime.fromisoformat(e["end"]).time()
            s = f"Finishes around {fmt_time(end_t, rng.randrange(4))}"
            parts.append(s + ".")
            exp["end"] = hhmm(end_t)
            ev["end"] = s
        elif e.get("duration_h") and not date_only:
            minutes = round(e["duration_h"] * 60)
            s = {210: "It runs about three and a half hours"}.get(
                minutes, f"It runs about {e['duration_h']} hours"
            )
            parts.append(s + ".")
            exp["end"] = {"minutes": minutes, "direction": "after", "anchor": "start"}
            ev["end"] = s
        if e["name"] == "Harry Styles":
            s = "Gates open at 5pm"
            parts.insert(1, s + ".")
            exp["gates_open"] = "17:00"
            ev["gates_open"] = s
        if e.get(
            "crowd_note"
        ):  # "over 1,000 children registered": a floor, not a head count
            s = "Over 1,000 children have registered"
            parts.append(s + ".")
            exp["expected_crowd"] = {"any_of": [None, 1000]}
            ev["expected_crowd"] = "1,000"
        out.append(finish(c, parts))
    return out


# --------------------------------------------------------------------------------------------
# Gazetteer places
# --------------------------------------------------------------------------------------------


def load_gazetteer(site: str) -> gpd.GeoDataFrame:
    path = REPO_ROOT / "data" / "processed" / "features" / site / "gazetteer.parquet"
    return gpd.read_parquet(path)


def same_name_groups(gaz: gpd.GeoDataFrame, kind: str, name: str) -> list[list[str]]:
    """Places of `kind` named exactly `name`, grouped into distinct places (within
    SAME_PLACE_M of each other counts as one place)."""
    rows = gaz[(gaz["kind"] == kind) & (gaz["name"] == name)]
    groups: list[tuple[Any, list[str]]] = []
    for r in rows.itertuples(index=False):
        pt = r.geometry.representative_point()
        for g in groups:
            if g[0].distance(pt) < SAME_PLACE_M:
                g[1].append(r.place_id)
                break
        else:
            groups.append((pt, [r.place_id]))
    return [g[1] for g in groups]


def gate_bearings(gaz: gpd.GeoDataFrame, venue_id: str) -> list[tuple[str, str, float]]:
    """(place_id, name, bearing) of the gates on a venue's outline (named 'Gate ...')."""
    venue = gaz.loc[gaz["place_id"] == venue_id, "geometry"].iloc[0]
    centre = venue.centroid
    ents = gaz[(gaz["kind"] == "entrance") & gaz["name"].str.startswith("Gate")]
    ents = ents[ents.distance(venue) < 1]
    out = []
    for r in ents.itertuples(index=False):
        pt = r.geometry.representative_point()
        b = math.degrees(math.atan2(pt.x - centre.x, pt.y - centre.y)) % 360
        out.append((r.place_id, r.name, b))
    return out


def off_by(b: float, target: float, grid_north: float) -> float:
    def ang(a: float, c: float) -> float:
        return abs((a - c + 180) % 360 - 180)

    return min(ang(b, target), ang(b, (target + grid_north) % 360))


def direction_label(
    gates: list[tuple[str, str, float]], target: float, grid_north: float
) -> tuple[str, list[str]] | None:
    offs = sorted((off_by(b, target, grid_north), pid) for pid, _, b in gates)
    close = [pid for o, pid in offs if o <= AMBIG_DEG]
    if len(close) >= 2:
        return "ambiguous", close
    if offs and offs[0][0] <= CLEAR_DEG and all(o >= OTHERS_DEG for o, _ in offs[1:]):
        return "place", [offs[0][1]]
    return None


CONTEXTS = {
    "venue/mcg": (
        "Saturday's AFL game at the MCG",
        "afl",
        "the MCG",
        {"day": "weekday", "weekday": "saturday"},
        "Saturday",
    ),
    "venue/marvel": (
        "the concert at Marvel Stadium on Friday",
        "concert",
        "Marvel Stadium",
        {"day": "weekday", "weekday": "friday"},
        "Friday",
    ),
    "venue/aami_park": (
        "the A-League soccer match at AAMI Park on Sunday",
        "football",
        "AAMI Park",
        {"day": "weekday", "weekday": "sunday"},
        "Sunday",
    ),
    "venue/john_cain_arena": (
        "the NBL basketball game at John Cain Arena tomorrow",
        "basketball",
        "John Cain Arena",
        {"day": "tomorrow"},
        "tomorrow",
    ),
    "venue/rod_laver_arena": (
        "the concert at Rod Laver Arena tonight",
        "concert",
        "Rod Laver Arena",
        {"day": "today"},
        "tonight",
    ),
}
KIND_SPAN = {
    "afl": "AFL",
    "concert": "concert",
    "football": "A-League soccer",
    "basketball": "NBL basketball",
}


def with_context(c: dict[str, Any], venue_id: str) -> str:
    """Fill a case's kind, venue and date from a venue's fixed context; returns the phrase."""
    phrase, kind, vname, date, date_span = CONTEXTS[venue_id]
    exp, ev = c["expected"], c["evidence"]
    exp["kind"], ev["kind"] = kind, KIND_SPAN[kind]
    exp["venue"], ev["venue"] = vname, vname
    exp["date"], ev["date"] = date, date_span
    c["expected_places"].append(place("venue", vname, "place", [venue_id], "venue"))
    return phrase


def gazetteer_cases(gaz: gpd.GeoDataFrame, grid_north: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def add(c: dict[str, Any], parts: list[str]) -> None:
        out.append(finish(c, parts))

    n = iter(range(1, 1000))

    def new() -> dict[str, Any]:
        return new_case(f"gaz-{next(n):03d}", "gazetteer")

    # A. Venues by name and alias.
    venue_texts = [
        (
            "venue/mcg",
            "the G",
            "Big crowd heading to the G for the AFL on Saturday.",
            {"kind": ("afl", "AFL")},
        ),
        (
            "venue/mcg",
            "Melbourne Cricket Ground",
            "Cricket at the Melbourne Cricket Ground on Sunday.",
            {"kind": ("cricket", "Cricket")},
        ),
        (
            "venue/marvel",
            "Etihad Stadium",
            "Footy at Etihad Stadium this Friday night.",
            {"kind": ("afl", "Footy")},
        ),
        (
            "venue/marvel",
            "Docklands Stadium",
            "A concert at Docklands Stadium on Saturday.",
            {"kind": ("concert", "concert")},
        ),
        (
            "venue/rod_laver_arena",
            "Rod Laver",
            "Concert at Rod Laver on Friday.",
            {"kind": ("concert", "Concert")},
        ),
        (
            "venue/aami_park",
            "AAMI Park",
            "A-League soccer at AAMI Park on Sunday.",
            {"kind": ("football", "A-League soccer")},
        ),
        (
            "venue/john_cain_arena",
            "John Cain Arena",
            "Netball at John Cain Arena on Wednesday.",
            {"kind": ("netball", "Netball")},
        ),
        (
            "venue/margaret_court_arena",
            "Margaret Court Arena",
            "A concert at Margaret Court Arena on Thursday.",
            {"kind": ("concert", "concert")},
        ),
        (
            "venue/old_melbourne_gaol",
            "Old Melbourne Gaol",
            "Halloween night at the Old Melbourne Gaol on Saturday.",
            {"kind": ("halloween", "Halloween")},
        ),
    ]
    for vid, mention, text, extra in venue_texts:
        c = new()
        exp, ev = c["expected"], c["evidence"]
        exp["venue"], ev["venue"] = mention, mention
        c["expected_places"].append(place("venue", mention, "place", [vid], "venue"))
        exp["kind"], ev["kind"] = extra["kind"]
        wd = next(
            w
            for w in ("Saturday", "Sunday", "Friday", "Thursday", "Wednesday")
            if w in text
        )
        exp["date"] = {"day": "weekday", "weekday": wd.lower()}
        ev["date"] = wd
        add(c, [text])

    # "Docklands" names both Marvel Stadium (its old name) and The District Docklands; "Melbourne
    # Park" is the precinct of three arenas, none of which is called that.
    c = new()
    c["expected"].update(
        kind="afl",
        venue="Docklands",
        date={"day": "weekday", "weekday": "saturday"},
        start="16:35",
    )
    c["evidence"].update(
        kind="AFL", venue="Docklands", date="Saturday", start="4:35pm start"
    )
    c["expected_places"].append(
        place(
            "venue",
            "Docklands",
            "ambiguous",
            ["venue/marvel", "venue/the_district"],
            "venue",
            note="two venues carry the word: Docklands Stadium (alias) and The District Docklands",
        )
    )
    add(c, ["AFL at Docklands on Saturday, 4:35pm start."])

    c = new()
    c["expected"].update(
        kind="concert",
        venue="Melbourne Park",
        date={"day": "weekday", "weekday": "friday"},
    )
    c["evidence"].update(kind="concert", venue="Melbourne Park", date="Friday")
    c["expected_places"].append(
        place(
            "venue",
            "Melbourne Park",
            "ambiguous",
            [
                "venue/rod_laver_arena",
                "venue/john_cain_arena",
                "venue/margaret_court_arena",
            ],
            "venue",
            note="a precinct with three arenas: the user has to pick one",
        )
    )
    add(c, ["There's a big concert at Melbourne Park on Friday."])

    # B. Numbered gates, anchored on the venue the user has confirmed.
    numbered = [
        ("venue/mcg", "Gate 3", "closures", "Close {g} for {ctx}."),
        ("venue/mcg", "Gate 6", "gates", "For {ctx}, only {g} will be open."),
        ("venue/aami_park", "Gate 2", "gates", "{g} is the only gate open for {ctx}."),
        ("venue/aami_park", "Gate 7", "closures", "We're closing {g} for {ctx}."),
        ("venue/marvel", "Gate 2", "closures", "Close {g} for {ctx}."),
        ("venue/marvel", "Gate 9", "gates", "Only {g} opens for {ctx}."),
    ]
    for vid, gname, field, frame in numbered:
        venue_geom = gaz.loc[gaz["place_id"] == vid, "geometry"].iloc[0]
        ents = gaz[(gaz["kind"] == "entrance") & (gaz.distance(venue_geom) < 1)]
        ids = ents.loc[
            ents["name"].str.fullmatch(rf"{gname}( .*)?"), "place_id"
        ].tolist()
        assert len(ids) == 1, (vid, gname, ids)
        c = new()
        ctx = with_context(c, vid)
        c["expected"][field] = [gname]
        c["expected_places"].append(
            place(field, gname, "place", ids, "gate", anchor_place=vid)
        )
        add(c, [cap(frame.format(g=gname, ctx=ctx))])

    # Two gates in one sentence: each its own item.
    c = new()
    ctx = with_context(c, "venue/mcg")
    c["expected"]["gates"] = ["Gate 1", "Gate 5"]
    for g, pid in (("Gate 1", "node/575384239"), ("Gate 5", "node/575390875")):
        c["expected_places"].append(
            place("gates", g, "place", [pid], "gate", anchor_place="venue/mcg")
        )
    add(c, [f"For {ctx}, Gate 1 and Gate 5 are the only gates open."])

    # A gate number with no venue: Gate 5 exists at the MCG, Marvel and AAMI Park.
    gate5 = [pid for pid, name in zip(gaz["place_id"], gaz["name"]) if name == "Gate 5"]
    c = new()
    c["expected"]["closures"] = ["Gate 5"]
    c["expected"]["date"], c["evidence"]["date"] = (
        {"day": "weekday", "weekday": "saturday"},
        "Saturday",
    )
    c["expected_places"].append(
        place(
            "closures",
            "Gate 5",
            "ambiguous",
            gate5,
            "gate",
            note="three venues have a Gate 5 and the text names none",
        )
    )
    add(c, ["Gate 5 will be closed on Saturday."])

    # "Gate 1" near John Cain Arena: the MCG's Gate 1 and AAMI Park's Gate 1 are both close.
    jca = gaz.loc[gaz["place_id"] == "venue/john_cain_arena", "geometry"].iloc[0]
    near1 = gaz[(gaz["name"] == "Gate 1") & (gaz.distance(jca) <= 300)][
        "place_id"
    ].tolist()
    assert len(near1) == 2, near1
    c = new()
    ctx = with_context(c, "venue/john_cain_arena")
    c["expected"]["gates"] = ["Gate 1"]
    c["expected_places"].append(
        place(
            "gates",
            "Gate 1",
            "ambiguous",
            near1,
            "gate",
            anchor_place="venue/john_cain_arena",
            note="John Cain Arena has no Gate 1 of its own; two neighbours do",
        )
    )
    add(c, [f"For {ctx}, Gate 1 will be the main entry."])

    # C. Gates by direction.
    words = {
        "north_of": [
            "the north gate",
            "the gate on the north side",
            "the northern entrance",
        ],
        "south_of": [
            "the south gate",
            "the gate on the south side",
            "the southern entrance",
        ],
        "east_of": [
            "the east gate",
            "the gate on the east side",
            "the eastern entrance",
        ],
        "west_of": [
            "the west gate",
            "the gate on the west side",
            "the western entrance",
        ],
    }
    targets = {"north_of": 0.0, "east_of": 90.0, "south_of": 180.0, "west_of": 270.0}
    for vid in ("venue/mcg", "venue/marvel", "venue/aami_park"):
        gates = gate_bearings(gaz, vid)
        for rel, target in targets.items():
            label = direction_label(gates, target, grid_north)
            if label is None:
                continue
            expect, ids = label
            phrasings = words[rel][:2] if expect == "place" else words[rel][:1]
            for mention in phrasings:
                c = new()
                ctx = with_context(c, vid)
                field = "closures" if len(out) % 2 else "gates"
                c["expected"][field] = [mention]
                c["expected_places"].append(
                    place(
                        field,
                        mention,
                        expect,
                        ids,
                        "gate" if "gate" in mention else "entrance",
                        relation=rel,
                        anchor="venue",
                        anchor_place=vid,
                    )
                )
                verb = "Close" if field == "closures" else "Open only"
                add(c, [f"{verb} {mention} for {ctx}."])

    # D. Stations and plazas, as rideshare, fan zone or vendor spots.
    named = [
        (
            "station",
            "Jolimont",
            "Jolimont station",
            "rideshare",
            "Set the rideshare pick-up at {m} for {ctx}.",
            "venue/mcg",
        ),
        (
            "station",
            "Southern Cross",
            "Southern Cross station",
            "rideshare",
            "Rideshare drop-off at {m} for {ctx}.",
            "venue/marvel",
        ),
        (
            "station",
            "Parliament",
            "Parliament station",
            "barriers",
            "Put crowd barriers outside {m} for {ctx}.",
            "venue/mcg",
        ),
        (
            "station",
            "Richmond",
            "Richmond station",
            "barriers",
            "Barriers at {m} for {ctx}.",
            "venue/mcg",
        ),
        (
            "station",
            "Swanston Street",
            "the Swanston Street station entrance",
            "closures",
            "Close {m} for {ctx}.",
            "venue/rod_laver_arena",
        ),
        (
            "plaza",
            "Queensbridge Square",
            "Queensbridge Square",
            "fan_zones",
            "Fan zone in {m} for {ctx}.",
            "venue/marvel",
        ),
        (
            "plaza",
            "Bourke Street Mall",
            "Bourke Street Mall",
            "vendors",
            "Food vendors along {m} before {ctx}.",
            "venue/marvel",
        ),
        (
            "plaza",
            "Federation Wharf",
            "Federation Wharf",
            "fan_zones",
            "A fan zone at {m} for {ctx}.",
            "venue/rod_laver_arena",
        ),
    ]
    for kind, name, mention, field, frame, vid in named:
        groups = same_name_groups(gaz, kind, name)
        if len(groups) == 1:
            expect, ids, note = "place", groups[0], ""
        else:
            expect, ids, note = (
                "ambiguous",
                [i for g in groups for i in g],
                f"{len(groups)} {kind}s are named {name}",
            )
        c = new()
        ctx = with_context(c, vid)
        c["expected"][field] = [mention]
        c["expected_places"].append(place(field, mention, expect, ids, kind, note=note))
        add(c, [cap(frame.format(m=mention, ctx=ctx))])

    # E. Street closures. The label is the street with exactly that name.
    streets = [
        ("Swan Street", "venue/mcg"),
        ("Olympic Boulevard", "venue/aami_park"),
        ("Batman Avenue", "venue/rod_laver_arena"),
        ("Exhibition Street", "venue/marvel"),
        ("Bourke Street", "venue/marvel"),
        ("Wellington Parade", "venue/mcg"),
    ]
    for name, vid in streets:
        groups = same_name_groups(gaz, "street", name)
        assert len(groups) == 1, name
        c = new()
        ctx = with_context(c, vid)
        c["expected"]["closures"] = [name]
        c["expected_places"].append(
            place("closures", name, "place", groups[0], "street")
        )
        add(c, [f"We'll close {name} to traffic for {ctx}."])

    # F. "Near": the tram stop near a venue. Expected by nearness alone (the stops' distance
    # from the venue), never by the resolver's scores: clear only when the nearest stop is
    # under half the distance of the next distinct one.
    for vid in ("venue/marvel", "venue/aami_park"):
        venue_geom = gaz.loc[gaz["place_id"] == vid, "geometry"].iloc[0]
        stops = gaz[gaz["kind"] == "stop"]
        stops = stops.assign(d=stops.distance(venue_geom))
        stops = stops[stops["d"] <= 400].sort_values("d")
        firsts = stops.drop_duplicates("name")
        d0, d1 = firsts["d"].iloc[0], firsts["d"].iloc[1]
        if d0 < 0.5 * d1:
            expect, ids = (
                "place",
                stops.loc[stops["name"] == firsts["name"].iloc[0], "place_id"].tolist(),
            )
        else:
            expect, ids = "ambiguous", firsts["place_id"].iloc[:2].tolist()
        c = new()
        ctx = with_context(c, vid)
        mention = "the tram stop near " + CONTEXTS[vid][2]
        c["expected"]["closures"] = [mention]
        c["expected_places"].append(
            place(
                "closures",
                mention,
                expect,
                ids,
                "stop",
                relation="near",
                anchor=CONTEXTS[vid][2],
                anchor_place=vid,
                note=f"nearest stops {firsts['name'].iloc[0]} ({d0:.0f} m) and "
                f"{firsts['name'].iloc[1]} ({d1:.0f} m)",
            )
        )
        add(c, [f"Close {mention} during {ctx}."])

    # G. Out of site: a venue that isn't in Melbourne's gazetteer.
    for vname, kind, kspan in (
        ("Adelaide Oval", "afl", "AFL"),
        ("the SCG", "cricket", "cricket"),
    ):
        c = new()
        c["expected"].update(
            kind=kind, venue=vname, date={"day": "weekday", "weekday": "saturday"}
        )
        c["evidence"].update(kind=kspan, venue=vname, date="Saturday")
        c["expected_places"].append(
            place("venue", vname, "none", [], "venue", note="not in Melbourne")
        )
        add(c, [f"The {kspan} at {vname} on Saturday."])
    return out


# --------------------------------------------------------------------------------------------


def load_hard() -> list[dict[str, Any]]:
    if not HARD.exists():
        return []
    cases = [json.loads(line) for line in HARD.read_text().splitlines() if line.strip()]
    for c in cases:
        c.setdefault("site", SITE)
        c["source"], c["split"] = "hard", "hard"
        c.setdefault("evidence", {})
        c.setdefault("expected_places", [])
        for f, span in c["evidence"].items():
            assert span in c["text"], (c["id"], f, span)
        c["expected_questions"] = expected_questions(c)
    return cases


def build(site: str = SITE) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    gaz = load_gazetteer(site)
    north = agents_config()["sites"][site].get("grid_north_deg", 0.0)
    kind_hours()  # fail early if configs/features.yaml lost its kinds
    cases = (
        afl_cases(30, rng)
        + events_cases(rng, 30)
        + gazetteer_cases(gaz, north)
        + load_hard()
    )
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    return cases


def write(cases: list[dict[str, Any]], path: Path = CASES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", default=SITE)
    args = ap.parse_args()
    cases = build(args.site)
    write(cases)
    by = pd.Series([c["source"] for c in cases]).value_counts().to_dict()
    print(f"{len(cases)} cases -> {CASES.relative_to(REPO_ROOT)} {by}")


if __name__ == "__main__":
    main()

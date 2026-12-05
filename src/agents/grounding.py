"""The grounding check: a narration may say only what the run's results say (core rules 1, 7, 8).

`check(text, bundles, known_places)` lists what's wrong with a narration; an empty list passes.
The narration is the model's words with the required caveats appended by code
(src/agents/narrate.py). On the model's words, the check needs:
- numbers: each one is in the bundles: a figure's `text` or exact value, a number in a place
  label, a caveat or the model's name, or the run's hours and date;
- places: each name from the site's place table that it uses is one of the bundles' places;
- direction: "busier", "rises", "falls" and the like about a place need a comparison whose
  change for that place goes that way; "busiest" and "quietest" need the highest or lowest peak;
- wording: none of the banned words (configs/agents.yaml `narration.banned`).
And on the whole text: every bundle caveat is there, and the closure caveat whenever a run has a
closure, even if a tool left it out.

Anything that fails blocks the model's words, and the planner sees the template instead.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from functools import cache
from typing import Any

import pandas as pd

from src.agents.bundle import CLOSURE_CAVEAT, Bundle
from src.agents.event_spec import agents_config
from src.agents.value_check import numbers_in
from src.features.common import site_settings

RUNS = {"prediction", "comparison", "forecast"}  # the kinds the closure caveat is about
UP = {
    "busier",
    "rise",
    "rises",
    "rising",
    "increase",
    "increases",
    "increased",
    "gains",
}
DOWN = {
    "quieter",
    "fall",
    "falls",
    "falling",
    "decrease",
    "decreases",
    "decreased",
    "drops",
}
UP_PHRASES = ("more people", "more walkers", "more foot traffic")
DOWN_PHRASES = ("fewer people", "fewer walkers", "less foot traffic")
CLAUSES = re.compile(r"(?<=[.!?])\s+|\n+|;|,? while |,? whereas |,? but ")


def required_caveats(bundles: Sequence[Bundle]) -> list[str]:
    """Every bundle's caveats, plus the closure caveat for a run with a closure."""
    out = [c for b in bundles for c in b.caveats]
    if any(
        b.kind in RUNS
        and ("closure" in b.labels or any(p.kind == "closed_segment" for p in b.places))
        for b in bundles
    ):
        out.append(CLOSURE_CAVEAT)
    return list(dict.fromkeys(out))


def bare(label: str) -> str:
    """A place label without the path kind the runtime adds: 'Flinders Lane (footway)'."""
    return re.sub(r"\s*\([^)]*\)$", "", label)


def check(
    text: str,
    bundles: Sequence[Bundle],
    known_places: Iterable[str] = (),
    cfg: dict[str, Any] | None = None,
) -> list[str]:
    """What's wrong with `text` as a narration of `bundles`; empty when it passes."""
    cfg = cfg if cfg is not None else agents_config()
    caveats = required_caveats(bundles)
    problems = [
        f"leaves out the caveat {c[:60]!r}..." for c in caveats if c not in text
    ]
    words = text
    for c in caveats:  # the caveats are code's: only the model's own words are checked
        words = words.replace(c, " ")
    return (
        problems
        + number_problems(words, bundles)
        + place_problems(words, bundles, known_places)
        + direction_problems(words, bundles)
        + wording_problems(words, cfg["narration"]["banned"])
    )


def allowed_numbers(bundles: Sequence[Bundle]) -> set[float]:
    out: set[float] = set()
    for b in bundles:
        out |= numbers_in(b.model)
        for f in b.figures:
            out |= numbers_in(f.text) | {abs(f.value)}
        for s in [*(p.label for p in b.places), *b.caveats]:
            out |= numbers_in(s)
        for h in [*b.hours, *(f.hour for f in b.figures if f.hour)]:
            t = dt.datetime.fromisoformat(h)
            for hour in (
                t.hour,
                (t.hour + 1) % 24,
            ):  # "6pm to 7pm" names the hour's end
                out |= {hour, hour % 12 or 12}
            out |= {0, t.day, t.year}
    return {round(n, 2) for n in out}


def number_problems(words: str, bundles: Sequence[Bundle]) -> list[str]:
    allowed = allowed_numbers(bundles)
    # shortcut: "one" is left out ("one of the busiest"), so "one street" isn't checked.
    said = numbers_in(re.sub(r"\bone\b", " ", words, flags=re.IGNORECASE))
    return [
        f"says {n:,g}, which isn't a number in the results"
        for n in sorted(said)
        if round(n, 2) not in allowed
    ]


def place_problems(
    words: str, bundles: Sequence[Bundle], known_places: Iterable[str]
) -> list[str]:
    labels = [p.label for b in bundles for p in b.places]
    return [
        f"names {n!r}, which isn't one of the places in the results"
        for n in sorted(set(known_places))
        if n in words
        and re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", words)
        and not any(n in label for label in labels)
    ]


def direction_problems(words: str, bundles: Sequence[Bundle]) -> list[str]:
    change = {
        f.segment_id: f
        for b in bundles
        if b.kind == "comparison"
        for f in b.figures
        if f.key.startswith("change:")
    }
    peak = {
        f.segment_id: f.value
        for b in bundles
        if b.kind == "prediction"
        for f in b.figures
        if f.key.startswith("peak:")
    }
    names: dict[str, set[str]] = {}
    for b in bundles:
        for p in b.places:
            names.setdefault(bare(p.label), set()).add(p.ref)
    problems = []
    for clause in filter(str.strip, CLAUSES.split(words)):
        low = clause.casefold()
        ws = set(re.findall(r"[a-z]+", low))
        up = bool(ws & UP) or any(x in low for x in UP_PHRASES)
        down = bool(ws & DOWN) or any(x in low for x in DOWN_PHRASES)
        named = {n: refs for n, refs in names.items() if n and n in clause}
        quote = clause.strip()[:80]
        if up or down:
            if up and down:
                problems.append(f"{quote!r} says both up and down in one clause")
            elif not named:
                problems.append(f"{quote!r} says something changes but names no place")
            for n, refs in named.items():
                problems += _direction(n, refs, change, numbers_in(clause), up, quote)
        for word, pick in (("busiest", max), ("quietest", min)):
            if word in ws:
                top = pick(peak, key=peak.get) if peak else None
                if not any(top in refs for refs in named.values()):
                    problems.append(
                        f"{quote!r} calls a place the {word} without its peak"
                    )
    return problems


def _direction(
    name: str, refs: set[str], change: dict, quoted: set[float], up: bool, quote: str
) -> list[str]:
    """A clause says `name` went up (or down): every segment with that name must have, or the
    one whose change the clause quotes."""
    have = {r: change[r] for r in refs if r in change}
    if not have:
        return [f"{quote!r} says {name} changed, but no comparison covers it"]
    picked = [r for r, f in have.items() if numbers_in(f.text) & quoted] or list(have)
    if any((have[r].value > 0) != up or have[r].value == 0 for r in picked):
        return [f"{quote!r} gets the direction of {name}'s change wrong"]
    return []


def wording_problems(words: str, banned: list[str]) -> list[str]:
    found = {w for w in re.findall(r"[a-z]+", words.casefold()) if w in banned}
    return [f"uses the banned word {w!r}" for w in sorted(found)]


@cache
def site_place_names(site: str) -> frozenset[str]:
    """Every name and nickname in the site's place table, for `check`'s `known_places`.
    Empty when the table isn't built: then the check can't see names outside the results."""
    path = site_settings(site).processed / "gazetteer.parquet"
    if not path.exists():
        return frozenset()
    g = pd.read_parquet(path, columns=["name", "aliases"])
    return frozenset([*g["name"], *(a for al in g["aliases"] for a in al)])

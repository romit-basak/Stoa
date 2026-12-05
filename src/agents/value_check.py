"""Check that every number, time and date the intake model writes is in its own evidence.

The intake model must quote the planner's words as the evidence for each value
(src.agents.fields), but a real quote can sit beside a value the model worked out itself: "the
rest by tram" next to a tram share of 0.7, or "10:00 UTC" next to a start of 21:00. Those are
computed numbers, which core rule 1 forbids. This module reads the numbers, clock times,
durations, shares and dates written in an evidence string and reports any value that isn't one
of them.

`intake.extract` runs `unsupported` on every answer: an answer with such a value is sent back
once with the reasons, and if the value is still unsupported the field is dropped, so the
planner is asked for it instead (intake.questions). The evaluation (src.agents.eval_intake)
counts what this check finds before that, as grounding violations.

The parsing errs towards accepting: a time without am or pm may be either, and a number in the
evidence may be a share or a head count. So it catches values that appear nowhere in their
quote, not every misreading of a quote.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from src.agents.event_spec import EventExtraction, EventSpec, RelativeDate, RelativeTime
from src.agents.fields import Source

SHARE_TOL = 0.006  # a share written as a percentage, rounded to 1 point


UNIT_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
)
UNITS = {w: i for i, w in enumerate(UNIT_WORDS.split())}
TENS = {
    w: 10 * (i + 2)
    for i, w in enumerate(
        ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
    )
}
SCALES = {"hundred": 100, "thousand": 1000, "k": 1000, "million": 1_000_000}
MONTH_WORDS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
FRACTIONS = {
    "half": 0.5,
    "quarter": 0.25,
    "third": 1 / 3,
    "fifth": 0.2,
    "tenth": 0.1,
    "two thirds": 2 / 3,
    "three quarters": 0.75,
}


def tokens(s: str) -> list[str]:
    s = s.casefold().replace("-", " ")
    return re.findall(r"\d[\d,]*(?:\.\d+)?|[a-z]+", s)


def numbers_in(s: str) -> set[float]:
    """Every number written in `s`: digits (with thousands commas, 'k' or a scale word after
    them) and number words ('eighty-five thousand')."""
    out: set[float] = set()
    toks = tokens(re.sub(r"(\d)\s*k\b", r"\1 thousand", s.casefold()))
    total = current = None
    for i, t in enumerate(toks + [""]):
        if re.fullmatch(r"\d[\d,]*(?:\.\d+)?", t):
            if current is not None or total is not None:
                out.add((total or 0) + (current or 0))
                total = None
            current = float(t.replace(",", ""))
            out.add(current)
            continue
        if t in UNITS or t in TENS:
            n = UNITS.get(t, TENS.get(t, 0))
            current = (current or 0) + n
            continue
        if t in SCALES and (current is not None):
            if SCALES[t] == 100:
                current *= 100
            else:
                total = (total or 0) + current * SCALES[t]
                current = None
            continue
        if t == "and" and (current is not None or total is not None):
            continue
        if current is not None or total is not None:
            out.add((total or 0) + (current or 0))
        total = current = None
    return out


def times_in(s: str) -> set[tuple[int, int]]:
    """Clock times written in `s`, as (hour, minute); a time without am/pm may be either."""
    low = s.casefold()
    out: set[tuple[int, int]] = set()

    def both(h: int, m: int) -> None:
        out.add((h % 24, m))
        if h < 12:
            out.add((h + 12, m))

    for m in re.finditer(r"(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?)", low):
        h, mi = int(m[1]) % 12, int(m[2] or 0)
        out.add((h + (12 if m[3].startswith("p") else 0), mi))
    for m in re.finditer(r"\b(\d{1,2})[:.](\d{2})\b(?!\s*[ap]\.?m)", low):
        both(int(m[1]), int(m[2]))
    if re.search(r"\b(noon|midday)\b", low):
        out.add((12, 0))
    if "midnight" in low:
        out.add((0, 0))
    toks = tokens(low)

    def word_num(i: int) -> tuple[int | None, int]:
        """A number written in words starting at token i: (value, tokens used)."""
        if i >= len(toks):
            return None, 0
        t = toks[i]
        if t.isdigit():
            return int(t), 1
        if t in TENS:
            if i + 1 < len(toks) and toks[i + 1] in UNITS and UNITS[toks[i + 1]] < 10:
                return TENS[t] + UNITS[toks[i + 1]], 2
            return TENS[t], 1
        if t in UNITS:
            return UNITS[t], 1
        return None, 0

    for i in range(len(toks)):
        h, n = word_num(i)
        if h is None or not 1 <= h <= 12 or toks[i].isdigit():
            continue
        both(h, 0)  # "seven o'clock", "seven in the evening"
        mi, _ = word_num(i + n)
        if mi is not None and 0 < mi < 60 and not toks[i + n].isdigit():
            both(h, mi)  # "seven forty-five"
    for m in re.finditer(
        r"(half|quarter|\w+(?: \w+)?) (past|to) (\w+)", low.replace("-", " ")
    ):
        hs = tokens(m[3])
        h = (
            int(hs[0])
            if hs and hs[0].isdigit()
            else UNITS.get(hs[0] if hs else "", None)
        )
        if h is None:
            continue
        mi = {"half": 30, "quarter": 15}.get(m[1])
        if mi is None:
            ns = numbers_in(m[1])
            mi = int(max(ns)) if ns else None
        if mi is None:
            continue
        if m[2] == "past":
            both(h, mi)
        else:
            both((h - 1) % 12, 60 - mi)
    return out


def minutes_in(s: str) -> set[float]:
    low = s.casefold()
    nums = numbers_in(low)
    out = {n for n in nums} | {n * 60 for n in nums}
    if re.search(r"\b(an|one) hour\b", low):
        out |= {60.0}
    if "half" in low:
        out |= {30.0, 90.0} if re.search(r"hour and a half", low) else {30.0}
        out |= {n * 60 + 30 for n in nums}
    return out


def shares_in(s: str) -> set[float]:
    low = s.casefold().replace("-", " ")
    out = {
        float(m[1]) / 100
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:%|per ?cent)", low)
    }
    out |= {n for n in numbers_in(low) if 0 < n <= 1}
    out |= {
        float(m[1]) / float(m[2])
        for m in re.finditer(r"(\d+) (?:in|out of) (\d+)", low)
    }
    for w, v in FRACTIONS.items():
        if re.search(rf"\b{w}s?\b", low):
            out.add(v)
    return out


def date_supported(d: dt.date, ev: str) -> bool:
    low = ev.casefold()
    nums = {int(n) for n in numbers_in(low) if n == int(n)}
    nums |= {int(m) for m in re.findall(r"(\d{1,2})(?:st|nd|rd|th)\b", low)}
    month = MONTH_WORDS[d.month - 1]
    slash = re.search(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", low)
    if slash:
        y = int(slash[3]) + (2000 if len(slash[3]) == 2 else 0)
        return (int(slash[1]), int(slash[2]), y) == (d.day, d.month, d.year)
    iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", low)
    if iso:
        return dt.date(int(iso[1]), int(iso[2]), int(iso[3])) == d
    has_month = month in low or re.search(rf"\b{month[:3]}\b", low)
    return bool(has_month) and d.day in nums and d.year in nums


def show(v: Any) -> Any:
    """A value as the reasons quote it."""
    if isinstance(v, dt.time):
        return f"{v.hour:02d}:{v.minute:02d}"
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, (RelativeDate, RelativeTime)):
        return v.model_dump(exclude_none=True)
    return v


def unsupported(spec: EventExtraction | EventSpec) -> dict[str, list[str]]:
    """The fields with a number, time or date that their own evidence doesn't contain, and why.

    Only values the model wrote (source user_text) are checked; defaults are labelled as such."""
    out: dict[str, list[str]] = {}

    def bad(name: str, v: Any, ev: str) -> None:
        out.setdefault(name, []).append(f"{show(v)!r} is not in its evidence {ev!r}")

    for name in ("gates_open", "start", "end"):
        s = getattr(spec, name)
        if s is None or s.source != Source.USER_TEXT:
            continue
        v = s.value
        if isinstance(v, dt.time):
            if (v.hour, v.minute) not in times_in(s.evidence):
                bad(name, v, s.evidence)
        elif not any(abs(v.minutes - m) < 0.5 for m in minutes_in(s.evidence)):
            bad(name, v, s.evidence)
    s = spec.expected_crowd
    if s is not None and s.source == Source.USER_TEXT:
        if s.value == "sellout":
            if not re.search(r"sell|sold|full|capacity", s.evidence.casefold()):
                bad("expected_crowd", s.value, s.evidence)
        elif float(s.value) not in numbers_in(s.evidence):
            bad("expected_crowd", s.value, s.evidence)
    s = spec.arrival_modes
    if s is not None and s.source == Source.USER_TEXT:
        found = shares_in(s.evidence)
        for mode, share in s.value.items():
            if not any(abs(share - f) <= SHARE_TOL for f in found):
                out.setdefault("arrival_modes", []).append(
                    f"{mode} {share} is not in its evidence {s.evidence!r}"
                )
    s = spec.date
    if s is not None and s.source == Source.USER_TEXT:
        v, low = s.value, s.evidence.casefold()
        if isinstance(v, dt.date):
            if not date_supported(v, s.evidence):
                bad("date", v, s.evidence)
        elif v.day == "weekday":
            if not re.search(rf"\b{v.weekday[:3]}", low):
                bad("date", v, s.evidence)
        elif v.day == "today":
            if not re.search(r"today|tonight|this (morning|afternoon|evening)", low):
                bad("date", v, s.evidence)
        elif "tomorrow" not in low:
            bad("date", v, s.evidence)
    return out


def value_problems(spec: EventExtraction | EventSpec) -> list[str]:
    """`unsupported` as one line per value, for reports and refusals."""
    return [
        f"{name}: {why}" for name, whys in unsupported(spec).items() for why in whys
    ]

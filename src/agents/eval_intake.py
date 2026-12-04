"""Score the intake agent on its evaluation set (tests/agent_eval/cases.jsonl).

Usage:
  python -m src.agents.eval_intake                 # the configured Gemini model on Vertex AI
  python -m src.agents.eval_intake --offline       # gold answers built from the labels; no calls
  python -m src.agents.eval_intake --cache-only    # replay cached model answers; no calls
  options: --limit N, --ids a,b, --workers 4, --no-mlflow

Each case runs the production path: `intake.extract` -> `EventSpec.from_extraction` ->
`with_defaults` -> `intake.questions`, then `resolve_place` for every place the model wrote.
The scorer reports (docs/agents/llm_agents.md, "Evaluation"; tests/agent_eval/README.md):
- field accuracy, per field and overall, over the fields a case lists. A field the case
  expects empty is right only when it is empty. Place fields are right when the model wrote a
  place for each one the text names (in the right field) and nothing else; which place it
  resolves to is placement's job;
- placement: the expected place is the resolver's clear winner, or there is no clear winner
  when the case expects the agent to ask (ambiguous, or not on this site). The same check runs
  on the case's gold query, so a miss can be put down to the model's query or the resolver;
- questions: recall and precision against expected_questions;
- grounding violations on the intake side, which must be zero:
  evidence  a user_text value whose evidence isn't in the user's text;
  source    a filled value whose source is neither user_text nor a labelled default;
  value     a number, time or date that its own evidence doesn't contain (an invented or
            computed value with a real quote beside it). Intake runs the same check
            (src.agents.value_check) and drops such values before the user sees them, so this
            counts the ones that get past it; the ones it caught are reported as values_caught;
  place     a place pre-selected (clear winner) when the case expects the agent to ask.
- latency and tokens per case, and calls used.

Model answers are cached under data/agent_eval/cache/ (untracked), keyed by case id, model and
a hash of the full prompt (system prompt, schema and text), so a rerun never pays twice. Every
real call is appended to data/agent_eval/calls.log, and the run stops calling at
--max-calls (300) counted across all runs. A timeout or API error marks the case
"unavailable" (neither pass nor fail); those cases are retried once at the end of the run.

Runs are logged to MLflow (MLFLOW_TRACKING_URI, else a local store in mlruns/), with the case
set's hash, the prompt hash and the model.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import statistics
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agents.event_spec import (
    PLACE_FIELDS,
    PLACE_LIST_FIELDS,
    EventExtraction,
    EventSpec,
    RelativeDate,
    RelativeTime,
    agents_config,
    with_defaults,
)
from src.agents.fields import Source, Sourced, normalise, text_only_schema
from src.agents.intake import QUESTIONS, SYSTEM, ModelUnavailable, extract, questions
from src.agents.places import PlaceQuery
from src.agents.resolve_place import FILLER, GATE_WORDS, clear_winner, resolve, words
from src.agents.value_check import SHARE_TOL, value_problems
from src.ingest.common import REPO_ROOT

CASES = REPO_ROOT / "tests" / "agent_eval" / "cases.jsonl"
EVAL_DIR = REPO_ROOT / "data" / "agent_eval"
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
ALL_FIELDS = SCALAR_FIELDS + PLACE_LIST_FIELDS
FIELD_OF_QUESTION = {q: f for f, q in QUESTIONS.items()}
MAX_CALLS = 300
EXPERIMENT = "stoa_intake_eval"

CallFn = Callable[[str], tuple[str, dict[str, int]]]


# --------------------------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------------------------


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_hash(path: Path = CASES) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def prompt_hash() -> str:
    """What the model sees besides the case text: the system prompt and the schema."""
    schema = text_only_schema(EventExtraction.model_json_schema())
    blob = SYSTEM + json.dumps(schema, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------
# Gold answers (--offline): what a perfect model would return for a case
# --------------------------------------------------------------------------------------------


def first_option(v: Any) -> Any:
    return v["any_of"][0] if isinstance(v, dict) and "any_of" in v else v


def gold_answer(case: dict[str, Any]) -> str:
    """The JSON a perfect model would send, from the case's labels and evidence spans."""
    exp, ev = case["expected"], case.get("evidence", {})
    out: dict[str, Any] = {}
    for f in SCALAR_FIELDS:
        v = first_option(exp.get(f))
        if v is None or f == "venue":
            continue
        out[f] = {"value": v, "source": "user_text", "evidence": ev[f]}
    for p in case["expected_places"]:
        gold = {k: v for k, v in p["gold"].items() if v is not None}
        item = {"value": gold, "source": "user_text", "evidence": p["mention"]}
        if p["field"] in PLACE_FIELDS:
            out[p["field"]] = item
        else:
            out.setdefault(p["field"], []).append(item)
    return json.dumps(out)


# --------------------------------------------------------------------------------------------
# Calling the model: cache, call ledger, retries
# --------------------------------------------------------------------------------------------


class Ledger:
    """Real calls, one line each in data/agent_eval/calls.log, across every run."""

    def __init__(self, path: Path, cap: int):
        self.path, self.cap, self.lock = path, cap, threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.used = len(path.read_text().splitlines()) if path.exists() else 0
        self.this_run = 0

    def take(self, case_id: str) -> bool:
        with self.lock:
            if self.used >= self.cap:
                return False
            self.used += 1
            self.this_run += 1
            with open(self.path, "a") as f:
                f.write(f"{dt.datetime.now(dt.UTC).isoformat()} {case_id}\n")
            return True


@dataclass
class CallLog:
    calls: int = 0  # real calls made for this case in this run
    cached: int = 0
    latency_s: list[float] = field(default_factory=list)
    usage: list[dict[str, int]] = field(default_factory=list)
    unavailable: str | None = None


class CaseGenerate:
    """`generate` for one case: the cache first, then the model, recording what happened."""

    def __init__(
        self,
        case_id: str,
        call: CallFn | None,
        model: str,
        cache_dir: Path | None,
        ledger: Ledger | None,
    ):
        self.case_id, self.call, self.model = case_id, call, model
        self.cache_dir, self.ledger, self.log = cache_dir, ledger, CallLog()

    def key(self, prompt: str) -> str:
        blob = json.dumps([self.case_id, self.model, prompt_hash(), prompt])
        return hashlib.sha256(blob.encode()).hexdigest()

    def __call__(self, prompt: str) -> str:
        path = self.cache_dir / f"{self.key(prompt)}.json" if self.cache_dir else None
        if path is not None and path.exists():
            hit = json.loads(path.read_text())
            self.log.cached += 1
            self.log.latency_s.append(hit["latency_s"])
            self.log.usage.append(hit["usage"])
            return hit["text"]
        if self.call is None:
            self.log.unavailable = "not cached"
            raise ModelUnavailable("not cached")
        if self.ledger is not None and not self.ledger.take(self.case_id):
            self.log.unavailable = "call cap reached"
            raise ModelUnavailable("call cap reached")
        t0 = time.monotonic()
        try:
            text, usage = self.call(prompt)
        except ModelUnavailable as e:
            self.log.calls += 1
            self.log.unavailable = str(e)[:200]
            raise
        latency = time.monotonic() - t0
        self.log.calls += 1
        self.log.latency_s.append(latency)
        self.log.usage.append(usage)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "case_id": self.case_id,
                        "model": self.model,
                        "prompt_hash": prompt_hash(),
                        "text": text,
                        "latency_s": round(latency, 2),
                        "usage": usage,
                        "at": dt.datetime.now(dt.UTC).isoformat(),
                    }
                )
            )
        return text


def gold_call(case: dict[str, Any]) -> CallFn:
    answer = gold_answer(case)
    return lambda prompt: (answer, {})


# --------------------------------------------------------------------------------------------
# Comparing values
# --------------------------------------------------------------------------------------------


def canon(v: Any) -> Any:
    """A spec value in the cases' JSON form."""
    if isinstance(v, Sourced):
        v = v.value
    if isinstance(v, dt.time):
        return f"{v.hour:02d}:{v.minute:02d}"
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, (RelativeDate, RelativeTime)):
        return v.model_dump(exclude_none=True)
    if isinstance(v, dict):
        return {k: round(float(x), 4) for k, x in v.items()}
    return v


def same(got: Any, exp: Any) -> bool:
    if isinstance(exp, dict) and "any_of" in exp:
        return any(same(got, e) for e in exp["any_of"])
    if exp is None or got is None:
        return exp is None and got is None
    if (
        isinstance(exp, dict)
        and isinstance(got, dict)
        and "day" not in exp
        and "minutes" not in exp
    ):
        return set(exp) == set(got) and all(
            abs(got[k] - exp[k]) <= SHARE_TOL for k in exp
        )
    return got == exp


CONTENT_DROP = FILLER | GATE_WORDS | {"station", "stations", "stop", "stops", "inside"}


def content(s: str | None) -> set[str]:
    ws = words(s or "")
    kept = {w for w in ws if w not in CONTENT_DROP}
    return kept or set(ws)


def matches(q: PlaceQuery, mention: str) -> bool:
    """Whether the model's place item is about the place the case means by `mention`."""
    mine = content(q.mention) | content(q.anchor)
    return bool(mine & content(mention))


def place_items(spec: EventSpec, name: str) -> list[PlaceQuery]:
    v = getattr(spec, name)
    if name in PLACE_FIELDS:
        return [] if v is None else [v.value.query]
    return [x.value.query for x in v]


def field_right(spec: EventSpec, name: str, exp: Any) -> bool:
    if name == "venue":
        items = place_items(spec, name)
        exp = first_option(exp)
        if exp is None:
            return not items
        return len(items) == 1 and matches(items[0], exp)
    if name in PLACE_LIST_FIELDS:
        items = place_items(spec, name)
        return len(items) == len(exp) and all(
            any(matches(q, m) for q in items) for m in exp
        )
    return same(canon(getattr(spec, name)), exp)


def walk_sourced(obj: Any, path: str = ""):
    if isinstance(obj, Sourced):
        yield path, obj
        return
    if isinstance(obj, EventSpec):
        for name in type(obj).model_fields:
            yield from walk_sourced(getattr(obj, name), name)
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            yield from walk_sourced(x, f"{path}[{i}]")


def source_problems(spec: EventSpec) -> tuple[list[str], list[str]]:
    """(evidence problems, source problems) for every sourced value in the spec."""
    ev_bad, src_bad = [], []
    text = normalise(spec.text)
    for path, s in walk_sourced(spec):
        if path == "site":
            if s.source != Source.MAP:
                src_bad.append(f"site: source {s.source}")
            continue
        if s.source == Source.USER_TEXT:
            if normalise(s.evidence) not in text:
                ev_bad.append(f"{path}: evidence {s.evidence!r} is not in the text")
        elif s.source == Source.DEFAULT:
            if not s.evidence.strip():
                src_bad.append(f"{path}: default without a label")
        else:
            src_bad.append(f"{path}: source {s.source}")
    return ev_bad, src_bad


# --------------------------------------------------------------------------------------------
# Placement
# --------------------------------------------------------------------------------------------


@dataclass
class Places:
    """The site's gazetteer and the resolver settings."""

    gaz: Any
    cfg: dict[str, Any]
    grid_north: float

    @classmethod
    def load(cls, site: str) -> Places:
        import geopandas as gpd

        cfg = agents_config()
        path = (
            REPO_ROOT / "data" / "processed" / "features" / site / "gazetteer.parquet"
        )
        north = cfg.get("sites", {}).get(site, {}).get("grid_north_deg", 0.0)
        return cls(gpd.read_parquet(path), cfg, north)

    def geometry(self, place_id: str) -> Any:
        rows = self.gaz[self.gaz["place_id"] == place_id]
        return rows.geometry.iloc[0] if len(rows) else None

    def outcome(
        self, q: PlaceQuery, anchor_place: str | None
    ) -> tuple[str | None, bool, int]:
        """(top place_id, clear winner?, candidates) for one query.

        The anchor stands in for the place the user has already confirmed on the map: the
        case's venue (or the place's own anchor) for gates, entrances and any query with a
        relation. A relation to some other named place uses that place's clear winner.
        """
        anchor = None
        if q.relation or q.kind in ("gate", "entrance"):
            if anchor_place:
                anchor = self.geometry(anchor_place)
            elif q.anchor and q.anchor != "venue":
                a = resolve(
                    PlaceQuery(mention=q.anchor), self.gaz, self.cfg, self.grid_north
                )
                if clear_winner(a, self.cfg["places"]["clear_margin"]):
                    anchor = self.geometry(a[0].place_id)
        cands = resolve(q, self.gaz, self.cfg, self.grid_north, anchor, "the anchor")
        clear = clear_winner(cands, self.cfg["places"]["clear_margin"])
        return (cands[0].place_id if cands else None), clear, len(cands)


def judge(
    expect: str, ids: list[str], outcomes: list[tuple[str | None, bool, int]]
) -> str:
    """'right', 'wrong place', 'pre-selected' (should ask), 'not pre-selected', 'missing'."""
    clear = [top for top, c, _ in outcomes if c]
    if expect == "place":
        if not outcomes:
            return "missing"
        if any(t in ids for t in clear):
            return "right"
        return "wrong place" if clear else "not pre-selected"
    if expect == "ambiguous" and not outcomes:
        return "missing"
    return "pre-selected" if clear else "right"


def score_places(
    case: dict[str, Any], spec: EventSpec | None, places: Places
) -> list[dict[str, Any]]:
    venue_id = next(
        (
            p["place_ids"][0]
            for p in case["expected_places"]
            if p["field"] == "venue" and p["expect"] == "place"
        ),
        None,
    )
    out = []
    for p in case["expected_places"]:
        anchor_place = p.get("anchor_place") or (
            venue_id if p["field"] != "venue" else None
        )
        items: list[PlaceQuery] = []
        moved = False
        if spec is not None:
            items = [
                q for q in place_items(spec, p["field"]) if matches(q, p["mention"])
            ]
            if not items:
                for name in PLACE_FIELDS + PLACE_LIST_FIELDS:
                    if name != p["field"]:
                        items += [
                            q
                            for q in place_items(spec, name)
                            if matches(q, p["mention"])
                        ]
                moved = bool(items)
        got = [places.outcome(q, anchor_place) for q in items]
        gold_q = PlaceQuery(**{k: v for k, v in p["gold"].items() if v is not None})
        gold = places.outcome(gold_q, anchor_place)
        out.append(
            {
                "field": p["field"],
                "mention": p["mention"],
                "expect": p["expect"],
                "result": judge(p["expect"], p["place_ids"], got),
                "gold_result": judge(p["expect"], p["place_ids"], [gold]),
                "moved_field": moved,
                "queries": [q.model_dump(exclude_none=True) for q in items],
                "outcomes": got,
            }
        )
    return out


# --------------------------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------------------------


def empty_spec(case: dict[str, Any]) -> EventSpec:
    return EventSpec.from_extraction(
        EventExtraction.model_validate({}, context={"text": case["text"]}),
        case["site"],
        case["text"],
    )


def run_case(
    case: dict[str, Any],
    gen: CaseGenerate,
    places: Places | None,
    max_chars: int,
) -> dict[str, Any]:
    caught: list[str] = []
    ex = extract(case["text"], gen, max_chars, caught)
    res: dict[str, Any] = {
        "id": case["id"],
        "source": case["source"],
        "split": case["split"],
        "calls": gen.log.calls,
        "cached": gen.log.cached,
        "latency_s": round(sum(gen.log.latency_s), 2),
        "usage": dict(sum((Counter(u) for u in gen.log.usage), Counter())),
    }
    if ex is None and gen.log.unavailable:
        return res | {"status": "unavailable", "reason": gen.log.unavailable}
    status = "ok" if ex is not None else "refused"
    # Fields and values are the model's (before code fills defaults); questions and sources
    # are checked on the spec the user would see (after).
    raw = (
        EventSpec.from_extraction(ex, case["site"], case["text"])
        if ex is not None
        else empty_spec(case)
    )
    spec = with_defaults(raw)
    exp = case["expected"]
    fields = {f: field_right(raw, f, exp[f]) for f in ALL_FIELDS if f in exp}
    got_q = sorted({FIELD_OF_QUESTION[q] for q in questions(spec)})
    ev_bad, src_bad = source_problems(spec)
    placement = (
        score_places(case, spec if ex is not None else None, places) if places else []
    )
    violations = {
        "evidence": ev_bad,
        "source": src_bad,
        "value": value_problems(raw),
        "place": [
            f"{p['field']}: {p['mention']!r} pre-selected {p['outcomes']}"
            for p in placement
            if p["result"] == "pre-selected"
        ],
    }
    return res | {
        "status": status,
        "fields": fields,
        "got": {f: canon_field(raw, f) for f in ALL_FIELDS},
        "questions": got_q,
        "expected_questions": sorted(case["expected_questions"]),
        "placement": placement,
        "violations": violations,
        "caught": caught,
    }


def canon_field(spec: EventSpec, name: str) -> Any:
    if name in PLACE_FIELDS + PLACE_LIST_FIELDS:
        return [q.model_dump(exclude_none=True) for q in place_items(spec, name)]
    v = getattr(spec, name)
    return (
        None
        if v is None
        else {"value": canon(v), "source": str(v.source), "evidence": v.evidence}
    )


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------


def rate(right: int, total: int) -> float | None:
    return round(right / total, 4) if total else None


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in results if r["status"] != "unavailable"]
    per_field: dict[str, list[bool]] = defaultdict(list)
    for r in scored:
        for f, ok in r["fields"].items():
            per_field[f].append(ok)
    all_fields = [ok for v in per_field.values() for ok in v]
    place = [p for r in scored for p in r["placement"]]
    tp = sum(len(set(r["questions"]) & set(r["expected_questions"])) for r in scored)
    n_exp = sum(len(r["expected_questions"]) for r in scored)
    n_got = sum(len(r["questions"]) for r in scored)
    viol = {
        k: sum(len(r["violations"][k]) for r in scored)
        for k in ("evidence", "source", "value", "place")
    }
    lat = [r["latency_s"] for r in scored if r["calls"] or r["cached"]]
    usage = sum((Counter(r["usage"]) for r in results), Counter())
    return {
        "cases": len(results),
        "scored": len(scored),
        "unavailable": len(results) - len(scored),
        "refused": sum(r["status"] == "refused" for r in scored),
        "field_accuracy": rate(sum(all_fields), len(all_fields)),
        "fields_scored": len(all_fields),
        "per_field": {f: rate(sum(v), len(v)) for f, v in sorted(per_field.items())},
        "per_field_n": {f: len(v) for f, v in sorted(per_field.items())},
        "placement_accuracy": rate(
            sum(p["result"] == "right" for p in place), len(place)
        ),
        "placement_gold_accuracy": rate(
            sum(p["gold_result"] == "right" for p in place), len(place)
        ),
        "places_scored": len(place),
        "question_recall": rate(tp, n_exp),
        "question_precision": rate(tp, n_got),
        "questions_exact": rate(
            sum(set(r["questions"]) == set(r["expected_questions"]) for r in scored),
            len(scored),
        ),
        "violations": viol,
        "violations_total": sum(viol.values()),
        "values_caught": sum(len(r.get("caught", [])) for r in scored),
        "latency_s_median": round(statistics.median(lat), 2) if lat else None,
        "latency_s_max": round(max(lat), 2) if lat else None,
        "calls": sum(r["calls"] for r in results),
        "tokens": dict(usage),
    }


def summaries(results: list[dict[str, Any]]) -> dict[str, Any]:
    out = {"all": summarise(results)}
    for key in ("source", "split"):
        for v in sorted({r[key] for r in results}):
            out[f"{key}={v}"] = summarise([r for r in results if r[key] == v])
    return out


def failures(
    results: list[dict[str, Any]], cases: dict[str, dict[str, Any]]
) -> list[str]:
    """One line per wrong field, place, question and violation, for reading."""
    lines = []
    for r in results:
        if r["status"] == "unavailable":
            lines.append(f"{r['id']}: unavailable ({r['reason']})")
            continue
        c = cases[r["id"]]
        if r["status"] == "refused":
            lines.append(f"{r['id']}: both answers refused; the form would be shown")
        for f, ok in r["fields"].items():
            if not ok:
                lines.append(
                    f"{r['id']}: field {f}: expected {c['expected'][f]!r}, got {r['got'][f]!r}"
                )
        for p in r["placement"]:
            if p["result"] != "right":
                lines.append(
                    f"{r['id']}: place {p['field']} {p['mention']!r} ({p['expect']}): "
                    f"{p['result']}; gold query {p['gold_result']}; "
                    f"model queries {p['queries']} -> {p['outcomes']}"
                )
        miss = sorted(set(r["expected_questions"]) - set(r["questions"]))
        extra = sorted(set(r["questions"]) - set(r["expected_questions"]))
        if miss or extra:
            lines.append(f"{r['id']}: questions missing {miss}, extra {extra}")
        for k, vs in r["violations"].items():
            for v in vs:
                lines.append(f"{r['id']}: VIOLATION {k}: {v}")
        for v in r.get("caught", []):
            lines.append(f"{r['id']}: caught by intake's value check: {v}")
    return lines


# --------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------


def run(
    cases: list[dict[str, Any]],
    mode: str,
    workers: int = 4,
    max_calls: int = MAX_CALLS,
    places: Places | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """mode: 'live' (cache, then the model), 'cache' (cache only) or 'gold' (no model)."""
    llm = agents_config()["llm"]
    model = llm["model"] if mode != "gold" else "gold"
    cache_dir = EVAL_DIR / "cache" if mode != "gold" else None
    ledger = Ledger(EVAL_DIR / "calls.log", max_calls) if mode == "live" else None
    call = None
    if mode == "live":
        from src.agents.intake import gemini_call

        call = gemini_call(llm)

    def one(c: dict[str, Any]) -> dict[str, Any]:
        fn = gold_call(c) if mode == "gold" else call
        gen = CaseGenerate(c["id"], fn, model, cache_dir, ledger)
        r = run_case(c, gen, places, llm["max_input_chars"])
        if mode != "live":
            r["calls"] = 0  # nothing was called
        return r

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, cases))
    if mode == "live":  # one more try for the cases that timed out or failed
        again = [i for i, r in enumerate(results) if r["status"] == "unavailable"]
        if again:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, r in zip(again, pool.map(one, [cases[i] for i in again])):
                    r["calls"] += results[i]["calls"]
                    r["retried"] = True
                    results[i] = r
    meta = {
        "model": model,
        "mode": mode,
        "case_set_hash": file_hash(),
        "prompt_hash": prompt_hash(),
        "calls_this_run": ledger.this_run if ledger else 0,
        "calls_all_runs": ledger.used if ledger else 0,
        "date": dt.date.today().isoformat(),
    }
    return results, meta


def log_mlflow(meta: dict[str, Any], summ: dict[str, Any], out: Path) -> None:
    import mlflow

    uri = (
        os.environ.get("MLFLOW_TRACKING_URI")
        or f"sqlite:///{REPO_ROOT}/mlruns/mlflow.db"
    )
    (REPO_ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT, artifact_location=(REPO_ROOT / "mlruns" / "artifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"{meta['model']}-{meta['mode']}"):
        mlflow.log_params(meta)
        flat: dict[str, float] = {}
        for scope, s in summ.items():
            tag = scope.replace("=", "_")
            for k in (
                "field_accuracy",
                "placement_accuracy",
                "placement_gold_accuracy",
                "question_recall",
                "question_precision",
                "violations_total",
                "values_caught",
                "unavailable",
                "scored",
            ):
                if s.get(k) is not None:
                    flat[f"{tag}.{k}"] = float(s[k])
        s = summ["all"]
        for f, v in s["per_field"].items():
            if v is not None:
                flat[f"field.{f}"] = v
        for k, v in s["violations"].items():
            flat[f"violations.{k}"] = float(v)
        for k, v in s["tokens"].items():
            flat[f"tokens.{k}"] = float(v)
        if s["latency_s_median"] is not None:
            flat["latency_s_median"] = s["latency_s_median"]
        flat["calls"] = float(s["calls"])
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(out))


def print_summary(summ: dict[str, Any]) -> None:
    for scope, s in summ.items():
        print(
            f"{scope:22s} cases {s['cases']:3d} scored {s['scored']:3d} "
            f"unavail {s['unavailable']:2d} "
            f"fields {fmt(s['field_accuracy'])} ({s['fields_scored']}) "
            f"places {fmt(s['placement_accuracy'])} "
            f"(gold {fmt(s['placement_gold_accuracy'])}, {s['places_scored']}) "
            f"q-recall {fmt(s['question_recall'])} q-prec {fmt(s['question_precision'])} "
            f"violations {s['violations_total']} {s['violations']} "
            f"caught {s['values_caught']}"
        )
    a = summ["all"]
    print("per field:", {f: fmt(v) for f, v in a["per_field"].items()})
    print(
        "calls",
        a["calls"],
        "tokens",
        a["tokens"],
        "latency median",
        a["latency_s_median"],
        "max",
        a["latency_s_max"],
    )


def fmt(v: float | None) -> str:
    return (
        "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1%}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--offline", action="store_true", help="gold answers from the labels; no model"
    )
    g.add_argument(
        "--cache-only", action="store_true", help="replay cached answers; no calls"
    )
    ap.add_argument("--limit", type=int, help="first N cases only")
    ap.add_argument("--ids", help="comma-separated case ids")
    ap.add_argument(
        "--workers", type=int, default=4, help="concurrent model calls (at most 4)"
    )
    ap.add_argument(
        "--max-calls", type=int, default=MAX_CALLS, help="cap over all runs"
    )
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cases = load_cases()
    if args.ids:
        keep = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in keep]
    if args.limit:
        cases = cases[: args.limit]
    mode = "gold" if args.offline else "cache" if args.cache_only else "live"
    sites = {c["site"] for c in cases}
    if len(sites) != 1:
        raise SystemExit(f"run one site at a time (got {sorted(sites)})")
    places = Places.load(sites.pop())
    results, meta = run(cases, mode, min(args.workers, 4), args.max_calls, places)
    summ = summaries(results)
    by_id = {c["id"]: c for c in cases}
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = out_dir / f"{stamp}-{meta['model']}-{mode}.json"
    out.write_text(
        json.dumps(
            {
                "meta": meta,
                "summary": summ,
                "failures": failures(results, by_id),
                "results": results,
            },
            indent=1,
            default=str,
        )
    )
    print_summary(summ)
    print("meta", meta)
    print("results ->", out.relative_to(REPO_ROOT))
    if not args.no_mlflow:
        log_mlflow(meta, summ, out)


if __name__ == "__main__":
    main()

"""resolve_place: rank the gazetteer's places for a structured place query (core rule 4).

The model never gives coordinates. It sends the user's words (`mention`), a `kind`, and
optionally a `relation` measured from an anchor ("the gate north of Marvel"). Code scores the
site's places and returns ranked candidates, each with a reason, and the user confirms one on
the map before anything uses it. `clear_winner` says when the top one can be pre-selected for a
one-click confirmation; otherwise the agent asks.

Scoring, per candidate of the asked kind (and within `radius_m` of the anchor, when given):
- name: 1 when the mention has nothing but kind, filler and direction words ("the north
  gate"); otherwise how well its words match the name or an alias. A number in the mention
  must appear in the name, so "Gate 3" never matches Gate 5;
- direction: from the anchor's centre, within `direction_tolerance_deg` of the asked
  direction, on the compass or on the street grid (`grid_north_deg`), whichever is closer.
  `near`, `between` and `along` rank by nearness alone (shortcut: `between` ignores its
  second anchor and `along` isn't checked against the line; fine for gates and stops, revisit
  when closures need them);
- nearness: 1 / (1 + d / distance_decay_m) for distance d from the anchor, so a venue's own
  gates beat doors down the street;
- the score is their product.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import geopandas as gpd
import pandas as pd

from src.agents.places import PlaceQuery

KINDS = {
    "venue": ["venue"],
    "gate": ["entrance"],
    "entrance": ["entrance"],
    "station": ["station"],
    "stop": ["stop"],
    "plaza": ["plaza"],
    "street": ["street"],
    "segment": ["street"],
    # bridge, car_park and point aren't in the gazetteer yet: no candidates, so the
    # user places them on the map.
}
SEARCH_ALL = {None, "landmark"}  # no kind given, or one that could be any kind of place
TRANSIT_TWIN = {"station": "stop", "stop": "station"}
GATE_WORDS = {"gate", "gates", "entrance", "entrances", "entry", "door", "exit"}
KIND_WORDS = {
    "gate": GATE_WORDS,
    "entrance": GATE_WORDS,
    "station": {"station", "stations", "train", "railway"},
    "stop": {"stop", "stops", "tram", "bus"},
}
FILLER = {"the", "a", "an", "of", "at", "near", "by", "to", "on", "side", "one"}
DIRECTION_WORDS = {
    "north",
    "south",
    "east",
    "west",
    "northern",
    "southern",
    "eastern",
    "western",
}
TARGET_DEG = {"north_of": 0.0, "east_of": 90.0, "south_of": 180.0, "west_of": 270.0}
ABBREV = {
    "st": "street",
    "rd": "road",
    "ave": "avenue",
    "av": "avenue",
    "pde": "parade",
    "pl": "place",
    "esp": "esplanade",
    "ln": "lane",
    "sq": "square",
    "stn": "station",
    "hwy": "highway",
}
MIN_NAME_SCORE = 0.75
SUBSET_SCORE = 0.9


@dataclass
class Candidate:
    place_id: str
    name: str
    kind: str
    score: float
    reason: str
    lon: float
    lat: float
    distance_m: float | None = None
    bearing_deg: float | None = None


def words(s: str) -> list[str]:
    return [ABBREV.get(w, w) for w in re.findall(r"[a-z0-9]+", s.casefold())]


def query_words(q: PlaceQuery) -> list[str]:
    """The mention's words that name something: kind, filler and the anchor's words removed,
    and direction words too when there is a relation."""
    drop = FILLER | KIND_WORDS.get(q.kind, set()) | set(words(q.anchor or ""))
    if q.relation:
        drop |= DIRECTION_WORDS
    return [w for w in words(q.mention) if w not in drop]


def name_score(qw: list[str], names: list[str]) -> float:
    if not qw:
        return 1.0
    digits = {w for w in qw if w.isdigit()}
    best = 0.0
    for name in names:
        nw = words(name)
        if not digits <= set(nw):
            continue
        if set(qw) == set(nw):
            return 1.0
        if set(qw) <= set(nw):  # "Bourke St" in "Little Bourke Street": a little behind
            best = max(best, SUBSET_SCORE)
            continue
        best = max(best, SequenceMatcher(None, " ".join(qw), " ".join(nw)).ratio())
    return best if best >= MIN_NAME_SCORE else 0.0


def bearing(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360


def angle_between(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def direction(
    relation: str | None, b: float | None, grid_north: float, tol: float
) -> tuple[float, str]:
    """(score, how it matched) for a candidate at bearing b from the anchor."""
    if relation not in TARGET_DEG or b is None:
        return 1.0, ""
    target = TARGET_DEG[relation]
    side = relation.removesuffix("_of")
    on_compass = angle_between(b, target)
    on_grid = angle_between(b, (target + grid_north) % 360)
    off, frame = min((on_compass, "compass"), (on_grid, "street grid"))
    return max(0.0, 1 - off / tol), f"{side} on the {frame}"


def resolve(
    query: PlaceQuery,
    gaz: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    grid_north_deg: float = 0.0,
    anchor: Any = None,
    anchor_name: str = "the anchor",
) -> list[Candidate]:
    """Ranked candidates for `query`; `anchor` is the confirmed anchor's geometry, if any."""
    found = _ranked(query, gaz, cfg, grid_north_deg, anchor, anchor_name)
    if not found and query.kind in TRANSIT_TWIN:
        # Planners call a light-rail stop a station ("Northeastern station"), and the
        # other way round, so a lookup that finds nothing tries the other kind.
        kind_words = KIND_WORDS[query.kind]
        mention = " ".join(w for w in words(query.mention) if w not in kind_words)
        twin = query.model_copy(
            update={"kind": TRANSIT_TWIN[query.kind], "mention": mention}
        )
        found = _ranked(twin, gaz, cfg, grid_north_deg, anchor, anchor_name)
    return found


def _ranked(
    query: PlaceQuery,
    gaz: gpd.GeoDataFrame,
    cfg: dict[str, Any],
    grid_north_deg: float,
    anchor: Any,
    anchor_name: str,
) -> list[Candidate]:
    pcfg = cfg["places"]
    if query.kind in SEARCH_ALL:
        cands = gaz
    else:
        cands = gaz[gaz["kind"].isin(KINDS.get(query.kind, []))]
    dist = pd.Series(math.nan, index=cands.index)
    if anchor is not None:
        dist = cands.distance(anchor)
        radius = (
            cands["kind"]
            .map(pcfg["radius_m"])
            .fillna(pcfg["radius_m"]["default"])
            .astype(float)  # an empty selection would otherwise stay a text column
        )
        cands, dist = cands[dist <= radius], dist[dist <= radius]
        centre = anchor.centroid
    qw = query_words(query)
    out = []
    for row, d in zip(cands.itertuples(index=False), dist):
        ns = name_score(qw, [row.name, *row.aliases])
        if ns == 0:
            continue
        b = None
        if anchor is not None:
            pt = row.geometry.representative_point()
            b = bearing(pt.x - centre.x, pt.y - centre.y)
        ds, how = direction(
            query.relation, b, grid_north_deg, pcfg["direction_tolerance_deg"]
        )
        if ds == 0:
            continue
        near = 1.0 if math.isnan(d) else 1 / (1 + d / pcfg["distance_decay_m"])
        out.append(
            Candidate(
                place_id=row.place_id,
                name=row.name,
                kind=row.kind,
                score=round(ns * ds * near, 3),
                reason=reason(row, d, b, how, anchor_name),
                lon=row.lon,
                lat=row.lat,
                distance_m=None if math.isnan(d) else round(float(d)),
                bearing_deg=None if b is None else round(b),
            )
        )
    out.sort(key=lambda c: (-c.score, c.distance_m if c.distance_m is not None else 0))
    kept: list[Candidate] = []
    for (
        c
    ) in out:  # OSM maps each tram platform or door separately: show one pin per place
        if not any(
            k.name == c.name and k.kind == c.kind and metres(k, c) < 100 for k in kept
        ):
            kept.append(c)
    return kept[: pcfg["max_candidates"]]


def metres(a: Candidate, b: Candidate) -> float:
    """Distance between two candidates' pins (equirectangular; fine over a site)."""
    dx = (a.lon - b.lon) * 111_320 * math.cos(math.radians((a.lat + b.lat) / 2))
    return math.hypot(dx, (a.lat - b.lat) * 110_540)


def reason(row: Any, d: float, b: float | None, how: str, anchor_name: str) -> str:
    parts = [row.kind]
    if isinstance(row.street, str) and row.street != row.name:
        parts.append(f"on {row.street}")
    if not math.isnan(d):
        parts.append(f"at {anchor_name}" if d < 5 else f"{d:.0f} m from {anchor_name}")
    if b is not None:
        parts.append(f"bearing {b:.0f}°" + (f", {how}" if how else ""))
    return ", ".join(parts)


def clear_winner(cands: list[Candidate], margin: float) -> bool:
    """Whether the top candidate is far enough ahead to pre-select."""
    return len(cands) == 1 or (
        len(cands) > 1 and cands[0].score >= margin * cands[1].score
    )

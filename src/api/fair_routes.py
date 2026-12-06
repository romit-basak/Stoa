"""POST /agent/sessions/{sid}/fair: a campus fair's walkers, run live.

The contract is docs/api/explore_api.md, "Campus fairs". A fair is a config under configs/
with a `live` block and the site this API serves (configs/fall_fest_2026_boston.yaml). The
route builds the fair's setup once per process (src/simulation/campus_event.py: the graph cut
to the campus, zones, halls, stations and route trees, about 5 s), then runs one simulation
per request (well under a second for 6,000 people) and returns:
- per zone: its tables and club categories, how many attendees chose it, how many walked
  along its table paths without choosing it, and its busiest 5 minutes;
- the walkers' legs as routes with starts per 5-minute block, and people on each path per
  block, in the shape the forecast animation uses, so the page plays them the same way;
- the caveats.

Register it next to the agent routes in src/api/app.py:

    app.include_router(fair_routes.router(agent_deps))
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

NAME = re.compile(r"^[a-z0-9_]{1,64}$")

PLANNING = (
    "Planning guidance only: simulated walkers at a campus fair, not a crowd-safety or "
    "capacity assessment. Outdoor paths only."
)
TABLES = (
    "The organisers' list gives each table's zone, not its spot. Tables are spread along each "
    "zone's paths (an assumption), so how crowded a zone looks depends on how much path it "
    "was given."
)
BLIND = (
    "Attendees go in blind: each picks 2 to 5 zones in proportion to their tables, with no "
    "interest in particular clubs, visits them nearest first and stays 1 to 2 hours. Walkers "
    "don't slow down or reroute when paths fill."
)
EXPOSURE = (
    "'Walked through' counts attendees who crossed a zone's table paths without picking it, "
    "and 'stopped in passing' those of them who stopped at a stall: visible impressions of "
    "its tables, not visits to any club."
)


def unchecked_caveat(case_study: str | None) -> str:
    where = f" ({case_study})" if case_study else ""
    return (
        "Nothing here is checked against counts: there are none on campus. The walkers are "
        f"built from published facts and labelled assumptions{where}."
    )


ORIGINS = (
    "Attendees start from residence halls (weighted by beds: 2012 figures where published, "
    "footprint area otherwise), T stations (shares from gated entries) and the streets about "
    "1 km out."
)


def stalls_caveat(chance: float, minutes: list[float]) -> str:
    lo, hi = (round(m * 60) for m in minutes)
    return (
        "Stall positions aren't published, so each zone's stalls stand evenly along its paths. "
        f"At each stall, someone walking past who didn't pick the zone stops with a "
        f"{chance:.0%} chance for {lo} to {hi} seconds, and people who picked a zone spend "
        "their time there at its stalls. Both are assumptions."
    )


def categories_caveat(note: str | None) -> str:
    return note or (
        "Club categories are our grouping of the organisers' table list by club name, not the "
        "organisers' own."
    )


class FairBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event: str = Field(description="A fair config's name under configs/")
    crowd: int | None = Field(
        None, ge=1, description="Attendees; default from the config"
    )
    on_campus_share: float | None = Field(None, ge=0, le=1)
    passer_stop_chance: float | None = Field(
        None, ge=0, le=0.5, description="Chance a passer-by stops at each stall"
    )
    seed: int | None = Field(None, ge=0, le=1000)


def load_fair(event: str) -> dict[str, Any]:
    """The fair's config; HTTPException when the name is bad or isn't a live fair."""
    from src.simulation import campus_event as ce

    if not NAME.match(event):
        raise HTTPException(422, "a fair's name is letters, digits and underscores")
    try:
        cfg = ce.load_event_config(event)
    except FileNotFoundError as e:
        raise HTTPException(404, f"no fair called {event}") from e
    if not isinstance(cfg, dict) or "live" not in cfg or "zones" not in cfg:
        raise HTTPException(404, f"{event} isn't a fair that runs live")
    return cfg


@lru_cache(maxsize=2)
def fair_setup(event: str) -> Any:
    """The fair's Setup plus what the payload needs, built once per process."""
    from src.simulation import campus_event as ce

    cfg = load_fair(event)
    s = ce.build_setup(cfg, None, int(cfg["live"].get("seed", 1)))
    return s, segment_lines(s)


def segment_lines(s: Any) -> list[list[list[float]]]:
    """Each segment position's line in WGS84, as [[lon, lat], ...]."""
    import geopandas as gpd

    from src.simulation import campus_event as ce

    net = ce.load_network(s.site, s.cfg.get("network_clip"))
    geo = net.edges.drop_duplicates("segment_id").set_index("segment_id").geometry
    geo = gpd.GeoSeries(geo, crs=net.edges.crs).to_crs(4326)
    out = []
    for sid in s.segments["segment_id"]:
        g = geo.get(sid)
        out.append(
            [] if g is None else np.round(np.asarray(g.coords)[:, :2], 6).tolist()
        )
    return out


def leg_line(segs: np.ndarray, lines: list[list[list[float]]]) -> list[list[float]]:
    """A leg's polyline in walking order: each segment flipped to join the last."""
    return leg_line_spans(segs, lines)[0]


def leg_line_spans(
    segs: np.ndarray, lines: list[list[list[float]]]
) -> tuple[list[list[float]], list[tuple[int, int, int]]]:
    """The polyline and, per segment drawn, (its place in the leg, first vertex, last vertex)."""
    out: list[list[float]] = []
    spans: list[tuple[int, int, int]] = []
    for k, i in enumerate(segs):
        c = lines[int(i)]
        if not c:
            continue
        first = max(len(out) - 1, 0)
        if out:
            last = out[-1]
            d0 = (c[0][0] - last[0]) ** 2 + (c[0][1] - last[1]) ** 2
            d1 = (c[-1][0] - last[0]) ** 2 + (c[-1][1] - last[1]) ** 2
            if d1 < d0:
                c = c[::-1]
            out.extend(c[1:])
        else:
            if len(segs) > 1:
                nxt = lines[int(segs[1])]
                if nxt and min(
                    (c[0][0] - p[0]) ** 2 + (c[0][1] - p[1]) ** 2
                    for p in (nxt[0], nxt[-1])
                ) < min(
                    (c[-1][0] - p[0]) ** 2 + (c[-1][1] - p[1]) ** 2
                    for p in (nxt[0], nxt[-1])
                ):
                    c = c[::-1]
            out.extend(c)
        spans.append((k, first, len(out) - 1))
    return out, spans


def vertex_seconds(
    line: list[list[float]], spans: list[tuple[int, int, int]], seg_seconds: np.ndarray
) -> list[float]:
    """Seconds from the leg's start at each vertex: each segment's time spread over its
    vertices by distance, so a dot slows where people stop at stalls."""
    xy = np.asarray(line, dtype=float)
    xy[:, 0] *= np.cos(np.radians(xy[:, 1].mean()))
    t = np.zeros(len(line))
    clock = 0.0
    for k, a, b in spans:
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy[a : b + 1], axis=0).T))]
        frac = d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(d))
        t[a : b + 1] = clock + frac * seg_seconds[k]
        clock += seg_seconds[k]
    return np.round(t, 1).tolist()


def stall_points(coords: list[list[list[float]]], n: int) -> list[list[float]]:
    """n points spread evenly along a zone's table paths (where its stalls are assumed)."""
    if n <= 0 or not coords:
        return []
    pieces = []
    for c in coords:
        xy = np.asarray(c, dtype=float)
        pieces.extend(itertools.pairwise(xy))
    scale = np.cos(np.radians(np.mean([p[0][1] for p in pieces])))
    lens = np.array([np.hypot((b[0] - a[0]) * scale, b[1] - a[1]) for a, b in pieces])
    cum = np.r_[0.0, np.cumsum(lens)]
    out = []
    for d in (np.arange(n) + 0.5) * cum[-1] / n:
        j = min(int(np.searchsorted(cum, d, side="right")) - 1, len(pieces) - 1)
        a, b = pieces[j]
        f = (d - cum[j]) / lens[j] if lens[j] > 0 else 0.0
        out.append(
            [round(a[0] + (b[0] - a[0]) * f, 6), round(a[1] + (b[1] - a[1]) * f, 6)]
        )
    return out


def is_special(zone: Any) -> bool:
    """A leg end that isn't a zone: the finishers' meeting point ("@finish")."""
    return isinstance(zone, str) and zone.startswith("@")


WORDS = {
    "in_zones": "at the tables",
    "zones_title": "Zones, by people who walked through without picking them",
    "chose": "chose it",
    "through": "walked through",
}


def station_table(
    returns: pd.DataFrame, start: pd.Timestamp, slot_minutes: int = 30
) -> dict[str, Any]:
    """People entering each station per slot (spectators and finishers leaving by T).
    `returns` minutes count from `start`, the event's start."""
    if returns.empty:
        return {"slot_minutes": slot_minutes, "slots": [], "stations": []}
    at = start + pd.to_timedelta(returns["minute"], unit="min")
    slot = at.dt.floor(f"{slot_minutes}min")
    slots = pd.date_range(slot.min(), slot.max(), freq=f"{slot_minutes}min")
    out = []
    for st, g in returns.assign(slot=slot).groupby("station"):
        per = g.groupby("slot").size().reindex(slots, fill_value=0)
        kinds = g["kind"].value_counts().to_dict() if "kind" in g else {}
        out.append(
            {
                "station": st,
                "total": len(g),
                "by_kind": {str(k): int(v) for k, v in kinds.items()},
                "per_slot": [int(x) for x in per],
            }
        )
    out.sort(key=lambda x: -x["total"])
    return {
        "slot_minutes": slot_minutes,
        "slots": [t.isoformat() for t in slots],
        "stations": out,
    }


def course_geojson(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """The closed course and finish as GeoJSON (WGS84), for the map; None without one."""
    import json

    from src.simulation import campus_event as ce

    cc = cfg.get("closed_course")
    if not cc:
        return None
    g = json.loads((ce.REPO_ROOT / cc["file"]).read_text())
    return {"type": "FeatureCollection", "features": g.get("features", [])}


def figure(
    key: str, value: float, unit: str, text: str | None = None
) -> dict[str, Any]:
    return {"key": key, "value": value, "unit": unit, "text": text or f"{value:,.0f}"}


def summarise(
    s: Any,
    lines: list[list[list[float]]],
    result: Any,
    record: list,
    chose: dict[str, int],
    block_times: pd.DatetimeIndex,
    max_routes: int,
    categories: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The response's zones, animation and figures from one run."""
    block = float(s.cfg["behaviour"]["block_minutes"])
    speed = float(s.cfg["behaviour"]["speed_mps"])
    nb = len(block_times)
    lengths = s.segments["length_m"].to_numpy()
    zone_of = s.segments["zone"].to_numpy()

    # Who walked along each zone's table paths without having picked that zone.
    through: dict[str, set[int]] = defaultdict(set)
    stopped: dict[str, set[int]] = defaultdict(set)
    picked: dict[int, set[str]] = defaultdict(set)
    routes: dict[tuple, dict[str, Any]] = {}
    for att, frm, to, *_ in record:
        if frm is not None:
            picked[att].add(frm)
        if to is not None:
            picked[att].add(to)
    for att, frm, to, segs, t0, *rest in record:
        extra = rest[0] if rest else np.zeros(len(segs))
        for k, i in enumerate(segs):
            z = zone_of[i]
            if is_special(frm):
                break  # finishers aren't spectators: they don't count towards a zone
            if z is not None and z not in picked[att]:
                through[z].add(att)
                if extra[k] > 0:
                    stopped[z].add(att)
        if not len(segs):
            continue
        key = tuple(int(i) for i in segs)
        r = routes.get(key)
        if r is None:
            phase = (
                "arrival" if frm is None else ("departure" if to is None else "between")
            )
            r = routes[key] = {
                "phase": phase,
                "starts": np.zeros(nb),
                "segs": segs,
                "extra": np.zeros(len(segs)),
            }
        r["extra"] += extra
        b = int(t0 // block)
        if 0 <= b < nb:
            r["starts"][b] += 1

    ranked = sorted(routes.values(), key=lambda r: -r["starts"].sum())
    kept, folded = ranked[:max_routes], ranked[max_routes:]
    walks = sum(r["starts"].sum() for r in ranked)
    shown = sum(r["starts"].sum() for r in kept)
    ppd = max(1, round(shown / 6000))
    anim_routes = []
    for k, r in enumerate(kept):
        line, spans = leg_line_spans(r["segs"], lines)
        if len(line) < 2:
            continue
        route = {
            "route_id": f"f{k}",
            "phase": r["phase"],
            "length_m": round(float(lengths[r["segs"]].sum()), 1),
            "geometry": {"type": "LineString", "coordinates": line},
            "starts": np.round(r["starts"], 3).tolist(),
        }
        n_walks = r["starts"].sum()
        if n_walks and r["extra"].any():
            # The average stop on each segment over everyone who walked this route.
            secs = lengths[r["segs"]] / speed + r["extra"] / n_walks * 60.0
            route["t"] = vertex_seconds(line, spans, secs)
        anim_routes.append(route)

    # People on each path per block (walkers plus people at the tables), busiest paths only.
    present = result.present
    busy = np.flatnonzero(present.max(axis=1) >= 1.0)
    seg_ids = s.segments["segment_id"].to_numpy()
    segments = [
        {"segment_id": str(seg_ids[i]), "walkers": np.round(present[i], 2).tolist()}
        for i in busy
    ]
    features = [
        {
            "type": "Feature",
            "properties": {"segment_id": str(seg_ids[i]), "zone": zone_of[i]},
            "geometry": {"type": "LineString", "coordinates": lines[i]},
        }
        for i in busy
        if len(lines[i]) > 1
    ]

    zp = result.zone_present.pivot(index="block", columns="zone", values="people")
    cats = categories or {}
    zones = []
    at_stalls = {}
    for z, (pos, _share) in s.zone_share.items():
        tables = (cats.get(z) or {}).get("tables", {})
        top = max(tables, key=tables.get) if tables else None
        coords = [lines[i] for i in pos if len(lines[i]) > 1]
        pts = np.array([p for c in coords for p in c])
        peak_b = int(zp[z].to_numpy().argmax()) if z in zp else 0
        stalls = (
            stall_points(coords, int(s.zone_tables.get(z, 0)))
            if s.cfg["behaviour"].get("stalls")
            else []
        )
        # Where people in the zone are drawn: its stalls, else spots every 6 m of its paths.
        spots = stalls or stall_points(
            coords, min(400, max(10, int(lengths[pos].sum() // 6)))
        )
        if z in zp:
            at_stalls[z] = np.round(zp[z].reindex(range(nb), fill_value=0), 2).tolist()
        zones.append(
            {
                "zone": z,
                "tables": None
                if s.cfg.get("zone_weights") == "path_length"
                else int(s.zone_tables.get(z, 0)),
                "categories": tables,
                "mostly": top,
                "path_m": round(float(lengths[pos].sum())),
                "chose_it": int(chose.get(z, 0)),
                "walked_through": len(through.get(z, ())),
                "stopped_in_passing": len(stopped.get(z, ())),
                "stalls": stalls,
                "spots": spots,
                "peak_at_tables": round(float(zp[z].max()) if z in zp else 0.0),
                "peak_block": block_times[peak_b].isoformat() if nb else None,
                "centre": np.round(pts.mean(axis=0), 6).tolist() if len(pts) else None,
                "paths": {"type": "MultiLineString", "coordinates": coords},
            }
        )
    zones.sort(key=lambda z: -z["walked_through"])
    return {
        "zones": zones,
        "animation": {
            "kind": "forecast",
            "block_minutes": block,
            "blocks": [t.isoformat() for t in block_times],
            "speed_mps": speed,
            "people_per_dot": ppd,
            "routes": anim_routes,
            "routes_folded": len(folded),
            "walks_shown_share": round(shown / walks, 3) if walks else 1.0,
            "segments": segments,
            # People at each zone's stalls per block: the attendees who picked it.
            "at_stalls": at_stalls,
        },
        "geojson": {"type": "FeatureCollection", "features": features},
    }


def router(
    get_deps: Callable[[], Any],
    setup_for: Callable[[str], Any] = fair_setup,
) -> APIRouter:
    """`get_deps` returns the agent routes' AgentDeps (its `sessions` and `site`)."""
    r = APIRouter()

    @r.post("/agent/sessions/{sid}/fair")
    def fair(sid: str, body: FairBody) -> dict[str, Any]:
        from src.simulation import campus_event as ce

        deps = get_deps()
        deps.sessions.get(sid)  # 404 when the session is gone
        cfg = load_fair(body.event)
        if cfg["site"] != deps.site:
            raise HTTPException(
                422,
                f"{body.event} is set up for the {cfg['site']} site, not {deps.site}",
            )
        live = cfg["live"]
        crowd = body.crowd if body.crowd is not None else int(live["crowd"])
        if crowd > int(live.get("max_crowd", 20000)):
            raise HTTPException(
                422, f"at most {int(live.get('max_crowd', 20000)):,} attendees here"
            )
        share = (
            body.on_campus_share
            if body.on_campus_share is not None
            else float(live["on_campus_share"])
        )
        seed = body.seed if body.seed is not None else int(live.get("seed", 1))
        s, lines = setup_for(body.event)
        stalls_cfg = s.cfg["behaviour"].get("stalls")
        stop_chance = None
        if stalls_cfg:
            stop_chance = (
                body.passer_stop_chance
                if body.passer_stop_chance is not None
                else float(stalls_cfg["passer_stop_chance"])
            )
            behaviour = {
                **s.cfg["behaviour"],
                "stalls": {**stalls_cfg, "passer_stop_chance": stop_chance},
            }
            s = dataclasses.replace(s, cfg={**s.cfg, "behaviour": behaviour})
        record: list = []
        result = ce.run_once(s, crowd, share, live["t_split"], seed, record=record)
        chose: dict[str, int] = defaultdict(int)
        seen: set[tuple[int, str]] = set()
        for att, frm, to, *_ in record:
            for z in (frm, to):
                if z is not None and not is_special(z) and (att, z) not in seen:
                    seen.add((att, z))
                    chose[z] += 1
        times = ce.block_times(s, result.present.shape[1])
        out = summarise(
            s,
            lines,
            result,
            record,
            chose,
            times,
            int(live.get("max_routes", 1500)),
            cfg.get("categories"),
        )
        on_site = result.zone_present.groupby("block")["people"].sum()
        peak_b = int(on_site.idxmax()) if len(on_site) else 0
        ev = cfg["event"]
        sourced = {
            "crowd": {
                "value": crowd,
                "source": "user_text" if body.crowd is not None else "default",
                "evidence": "entered on the page"
                if body.crowd is not None
                else f"configs/{body.event}.yaml live.crowd (no attendance is published)",
            },
        }
        if not s.halls.empty:
            sourced["on_campus_share"] = {
                "value": share,
                "source": "user_text"
                if body.on_campus_share is not None
                else "default",
                "evidence": "entered on the page"
                if body.on_campus_share is not None
                else f"configs/{body.event}.yaml live.on_campus_share (an assumption)",
            }
        if stop_chance is not None:
            sourced["passer_stop_chance"] = {
                "value": stop_chance,
                "source": "user_text"
                if body.passer_stop_chance is not None
                else "default",
                "evidence": "entered on the page"
                if body.passer_stop_chance is not None
                else f"configs/{body.event}.yaml behaviour.stalls (an assumption)",
            }
        if "caveats" in cfg:
            # An event with its own caveats (a race, say): they lead, the user's numbers follow.
            caveats = list(cfg["caveats"])
            if body.crowd is not None:
                caveats.append(f"The crowd of {crowd:,} is the figure you entered.")
            caveats.append(unchecked_caveat(cfg.get("case_study")))
        else:
            caveats = None
        crowd_caveat = (
            f"No attendance has been published for this fair; {crowd:,} is "
            + (
                "the figure you entered."
                if body.crowd is not None
                else "an assumption."
            )
        )
        return {
            "kind": "fair",
            "event": body.event,
            "name": cfg.get("name"),
            "date": ev["date"],
            "start": ev["start"],
            "end": ev["end"],
            "source": ev.get("source"),
            "inputs": sourced,
            "figures": [
                figure("attendees", crowd, "people"),
                figure(
                    "in_zones_peak",
                    round(float(on_site.max())) if len(on_site) else 0,
                    "people",
                ),
                figure(
                    "peak_time",
                    0,
                    "time",
                    times[peak_b].strftime("%H:%M") if len(times) else "",
                ),
                figure("zones", len(s.zone_share), "zones"),
            ],
            **out,
            "words": {**WORDS, **(live.get("words") or {})},
            # station_returns minutes count from the event's start (campus_event.run_once).
            "stations": station_table(result.station_returns, s.start),
            "course": course_geojson(cfg),
            "caveats": caveats
            or [
                PLANNING,
                crowd_caveat,
                BLIND,
                TABLES,
                *(
                    [stalls_caveat(stop_chance, stalls_cfg["stop_minutes"])]
                    if stop_chance is not None
                    else []
                ),
                EXPOSURE,
                categories_caveat(cfg.get("categories_note")),
                ORIGINS,
                unchecked_caveat(cfg.get("case_study")),
            ],
        }

    return r

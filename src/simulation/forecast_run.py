"""Run the forecast mode from a confirmed event spec (src/simulation/forecast.py).

    python -m src.simulation.forecast_run --spec spec.json [--today 2026-11-30]
        [--model-uri models:/stoa-flow-rich@champion] [--out data/simulation/forecast/<name>]

`spec.json` is a stored `EventSpec` (src/agents/event_spec.py) whose venue and gates are
confirmed on the map. Code resolves its times, snaps the gates and the confirmed parking and
drop-off points to the routing graph, and forecasts the crowd's walk in and out. With
`--model-uri`, the flow model's prediction for the same segments and hours, with the event
flags off, is added as the background; without it, only the event crowd is reported.

Outputs (not DVC-tracked): blocks.parquet, hourly.parquet, routes.parquet, access.csv and
meta.json, which records every input with its source and every assumption used.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from pyproj import Transformer

from src.ingest.common import REPO_ROOT, load_config
from src.simulation import forecast as fc
from src.simulation import walkers

log = logging.getLogger("stoa.simulation.forecast_run")


def settings() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        return yaml.safe_load(f)


def load_graph(
    s: dict[str, Any],
    centre: tuple[float, float],
    radius_m: float,
    site: str | None = None,
) -> tuple[gpd.GeoDataFrame, Any, dict[Any, tuple[float, float]]]:
    """The routing graph within `radius_m` of the venue, and each node's coordinates.

    With `site`, the site's own graph (`forecast.routing_edges`); without it, the walkers'
    graph (`routing_edges`, Melbourne's), as the Marvel Stadium validation uses.
    """
    path = (
        s["forecast"]["routing_edges"].format(site=site) if site else s["routing_edges"]
    )
    edges = gpd.read_parquet(REPO_ROOT / path)
    edges = edges[edges["in_main_component"].fillna(False).astype(bool)]
    x, y = centre
    edges = edges.cx[x - radius_m : x + radius_m, y - radius_m : y + radius_m]
    ends: dict[Any, tuple[float, float]] = {}
    for u, v, geom in edges[["u", "v", "geometry"]].itertuples(index=False):
        coords = list(geom.coords)
        ends.setdefault(u, coords[0])
        ends.setdefault(v, coords[-1])
    return edges, walkers.build_graph(edges), ends


def transit_table(path: Path, crs: Any) -> pd.DataFrame:
    t = gpd.read_parquet(path).to_crs(crs)
    pt = t.geometry.representative_point()
    out = pd.DataFrame({"name": t["name"], "mode": t["mode"], "x": pt.x, "y": pt.y})
    if {"osm_type", "osm_id"} <= set(t.columns):
        out["osm"] = (t["osm_type"] + "/" + t["osm_id"].astype(str)).to_numpy()
    return out


def transit_lines(pbf: Path, routes: list[str]) -> pd.DataFrame:
    """Each line's stops from the extract's route relations: line ('<route>:<ref>', so the
    variants and both directions of a line are one line) and osm ('node/<id>')."""
    import osmium

    rows = []
    fp = (
        osmium.FileProcessor(str(pbf))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION))
        .with_filter(osmium.filter.KeyFilter("route"))
    )
    for rel in fp:
        route = rel.tags.get("route")
        if route not in routes:
            continue
        line = f"{route}:{rel.tags.get('ref') or rel.tags.get('name') or rel.id}"
        rows += [
            (line, f"node/{m.ref}")
            for m in rel.members
            if m.type == "n" and m.role.startswith(("stop", "platform"))
        ]
    return pd.DataFrame(rows, columns=["line", "osm"]).drop_duplicates()


def with_lines(transit: pd.DataFrame, fcfg: dict[str, Any], site: str) -> pd.DataFrame:
    """The transit table with one row per stop and line for the modes set `by_line`.

    Stops of those modes on no line keep one row with no line; other modes are unchanged.
    The lines come from the site build's transit_lines.parquet, else from the extract
    (src/features/osm_tables.py).
    """
    from src.features.common import site_settings
    from src.features.osm_tables import stop_lines

    routes = [
        m["route"] for m in fcfg["access"].values() if m.get("by_line") and "route" in m
    ]
    if not routes or "osm" not in transit:
        return transit
    lines = stop_lines(site_settings(site), routes)
    log.info("%d %s lines in the extract", lines["line"].nunique(), routes)
    return transit.merge(lines, on="osm", how="left")


def normal_line(line: str) -> str:
    """One name for a line whatever its direction: 'train:SUY => EPH' and 'train:EPH=>SUY'
    are both 'train:EPH=SUY'. Lines without '=' are unchanged."""
    route, _, ref = line.partition(":")
    parts = [p.strip() for p in re.split(r"=>?", ref)]
    return f"{route}:{'='.join(sorted(parts))}" if len(parts) > 1 else line


def station_line_table(
    stations: pd.DataFrame, stops: pd.DataFrame, match_m: float
) -> pd.DataFrame:
    """Which lines call at each station.

    The extract keeps a station as one point, and its route relations list stop positions
    and platforms, not the station, so each line's stop is matched to the nearest station
    within `match_m`. `stations`: osm, x, y; `stops`: line, x, y. Returns osm, line (one row
    per station and line, line names direction-free).
    """
    if stations.empty or stops.empty:
        return pd.DataFrame(columns=["osm", "line"])
    from scipy.spatial import cKDTree

    tree = cKDTree(stations[["x", "y"]].to_numpy())
    d, i = tree.query(stops[["x", "y"]].to_numpy())
    near = d <= match_m
    return (
        pd.DataFrame(
            {
                "osm": stations["osm"].to_numpy()[i[near]],
                "line": stops["line"].to_numpy()[near],
            }
        )
        .assign(line=lambda t: t["line"].map(normal_line))
        .drop_duplicates()
        .reset_index(drop=True)
    )


def with_station_lines(
    transit: pd.DataFrame, site: str, crs: Any, match_m: float
) -> pd.DataFrame:
    """The transit table with one row per rail station and line (`line` 'train:<ref>').

    For `by_line` train access. Lines and their stops come from the extract's route=train
    relations (the site build's transit_lines.parquet keeps only trams and buses). Station
    rows keep their (exit-moved) position; a station on no line keeps one row with no line.
    """
    from src.features.common import site_settings
    from src.simulation.walkers import osm_points

    s = site_settings(site)
    lines = transit_lines(s.pbf, ["train"])
    pos = osm_points(str(s.pbf), tuple(lines["osm"].unique()))
    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lines = lines[lines["osm"].isin(pos)]
    xy = np.array([to_grid.transform(*pos[o]) for o in lines["osm"]]).reshape(-1, 2)
    stops = lines.assign(x=xy[:, 0], y=xy[:, 1])
    # Match on the stations' own points, before exits_towards moved them, and only on
    # stations: the layer's rail_station mode also holds subway entrances, named after their
    # street, which would take the lines of the station they belong to.
    layer = settings()["forecast"]["transit_layer"].format(site=site)
    raw = transit_table(REPO_ROOT / layer, crs)
    tags = pd.read_parquet(REPO_ROOT / layer, columns=["tags"])["tags"]
    is_station = tags.fillna("").str.contains('"railway": "station"').to_numpy()
    stations = raw[(raw["mode"] == "rail_station").to_numpy() & is_station]
    stations = stations[["osm", "x", "y"]]
    table = station_line_table(stations, stops, match_m)
    log.info(
        "%d rail lines at %d stations", table["line"].nunique(), table["osm"].nunique()
    )
    rail = transit["mode"] == "rail_station"
    base = transit[rail].drop(columns="line", errors="ignore")
    return pd.concat(
        [transit[~rail], base.merge(table, on="osm", how="left")], ignore_index=True
    )


def point_table(path: Path, crs: Any) -> pd.DataFrame:
    """x, y of every feature in an extract layer (site CRS)."""
    g = gpd.read_parquet(path).to_crs(crs)
    pt = g.geometry.representative_point()
    return pd.DataFrame({"x": pt.x.to_numpy(), "y": pt.y.to_numpy()})


def access_transit(site: str, crs: Any, fcfg: dict[str, Any], venue_xy) -> pd.DataFrame:
    """The transit layer, with stations moved to their exit facing the venue, and stops
    listed per line for the modes set `by_line`."""
    transit = with_lines(
        transit_table(REPO_ROOT / fcfg["transit_layer"].format(site=site), crs),
        fcfg,
        site,
    )
    train = fcfg["access"]["train"]
    entrances = point_table(
        REPO_ROOT / f"data/interim/osm/{site}/entrances.parquet", crs
    )
    return fc.exits_towards(
        transit,
        entrances,
        venue_xy,
        train["transit_modes"],
        train.get("exit_radius_m", 0),
    )


def osm_points(paths: list[Path], crs: Any) -> dict[str, tuple[float, float]]:
    """'node/123' -> x, y for the extract's entrances and stops, to place confirmed gates."""
    out: dict[str, tuple[float, float]] = {}
    for p in paths:
        if p.exists():
            g = gpd.read_parquet(p).to_crs(crs)
            pt = g.geometry.representative_point()
            keys = g["osm_type"] + "/" + g["osm_id"].astype(str)
            out.update(zip(keys, zip(pt.x, pt.y)))
    return out


def locator(crs: Any, known: dict[str, tuple[float, float]]):
    to_grid = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

    def locate(place) -> tuple[float, float]:
        """A confirmed place's position: its map point, else its OSM object."""
        if place.point is not None:
            return to_grid.transform(*place.point)
        if place.osm in known:
            return known[place.osm]
        raise ValueError(
            f"can't place {place.label!r}: no map point and no known OSM object"
        )

    return locate


def plan_from_spec(spec, today: dt.date, tz: str, locate, ids, tree) -> fc.EventPlan:
    """The forecast's inputs from a confirmed spec. Refuses anything unconfirmed or unknown."""
    from src.agents.event_spec import missing, resolve_times
    from src.agents.venues import crowd_size

    gaps = [g for g in missing(spec) if not g.startswith(("closures", "barriers"))]
    if gaps:
        raise ValueError(f"the spec isn't ready: {gaps}")
    # A sellout becomes the venue's listed capacity for the event's kind (configs/venues.yaml);
    # CapacityMissing, a ValueError, when there's none: the agent asks for a number.
    size = crowd_size(spec)
    crowd = size.value
    log.info("crowd %d (%s: %s)", crowd, size.source, size.evidence)
    times = resolve_times(spec, today)

    def node(place_v):
        return fc.snap(np.array([locate(place_v.value.confirmed)]), ids, tree)[0]

    places = {
        "car": [(p.value.confirmed.label, node(p)) for p in spec.parking],
        "rideshare": [(p.value.confirmed.label, node(p)) for p in spec.rideshare],
    }
    entries, exits = gate_nodes_by_role(spec, node)
    return fc.EventPlan(
        crowd=float(crowd),
        gate_nodes=entries,
        shares=dict(spec.arrival_modes.value),
        gates_open=pd.Timestamp(times["gates_open"], tz=tz),
        start=pd.Timestamp(times["start"], tz=tz),
        end=pd.Timestamp(times["end"], tz=tz),
        places={k: v for k, v in places.items() if v},
        exit_nodes=None if exits == entries else exits,
    )


def gate_role(gate) -> str:
    """A confirmed gate's role: entry, exit or both (the default)."""
    c = gate.value.confirmed
    return (getattr(c, "role", None) if c is not None else None) or "both"


def gate_nodes_by_role(spec, node) -> tuple[list[Any], list[Any]]:
    """The graph nodes of the gates used on arrival and on departure.

    Raises ValueError when no gate is open for one of them."""
    roles = [(gate_role(g), node(g)) for g in spec.gates]
    entries = list(dict.fromkeys(n for r, n in roles if r in ("entry", "both")))
    exits = list(dict.fromkeys(n for r, n in roles if r in ("exit", "both")))
    if not entries:
        raise ValueError("no gate is open for arrivals: mark a gate entry or both")
    if not exits:
        raise ValueError("no gate is open for leaving: mark a gate exit or both")
    return entries, exits


def model_background(model, tables, weather: pd.DataFrame, variant: str, cap_m: float):
    """fc.Background from the flow model, with the event flags off (core rule 1: the
    numbers come from the model)."""
    from src.api.features import build_features

    def background(segments: list[str], hours: list[pd.Timestamp]) -> pd.DataFrame:
        known = [s for s in segments if s in tables.segments.index]
        if len(known) < len(segments):
            log.warning(
                "%d segments have no features; no background for them",
                len(segments) - len(known),
            )
        naive = [h.tz_localize(None) for h in hours]
        rows, feats, _ = build_features(tables, known, naive, weather, variant)
        pred = model.predict(fc.without_events(feats, cap_m))
        return pd.DataFrame(
            {
                "segment_id": rows["segment_id"].to_numpy(),
                "hour": pd.to_datetime(rows["ts_local"]).to_numpy(),
                "background": pred["predicted"].to_numpy(),
                "background_lower": pred["lower"].to_numpy(),
                "background_upper": pred["upper"].to_numpy(),
            }
        ).assign(
            hour=lambda d: (
                pd.to_datetime(d["hour"])
                .dt.tz_localize(None)
                .dt.tz_localize(hours[0].tz)
            )
        )

    return background


def weather_for(tables, day: dt.date) -> pd.DataFrame:
    """Archive weather for a past day (as replays use), the forecast for a future one."""
    from src.api.weather import ForecastWeather
    from src.features import counts_hourly as ch

    if day < dt.date.today() - dt.timedelta(days=5):
        return ch.read_weather(
            REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", tables.site
        )
    return ForecastWeather(tables.data_cfg, tables.site).table()


def main() -> None:
    from src.agents.event_spec import EventSpec

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, help="a stored EventSpec as JSON")
    ap.add_argument("--today", default=str(dt.date.today()), help="for relative dates")
    ap.add_argument("--model-uri", default=None, help="add the flow model's background")
    ap.add_argument("--variant", default="rich")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = EventSpec.model_validate_json(Path(args.spec).read_text())
    site = spec.site.value
    s, fcfg = settings(), settings()["forecast"]
    from src.features.common import site_settings

    site_cfg = load_config()["sites"][site]
    crs = site_settings(site).crs
    known = osm_points(
        [
            REPO_ROOT / f"data/interim/osm/{site}/entrances.parquet",
            REPO_ROOT / fcfg["transit_layer"].format(site=site),
        ],
        crs,
    )
    locate = locator(crs, known)
    venue_xy = locate(spec.venue.value.confirmed)
    radius = (
        max(
            m.get("radius_m", m.get("ring_m", 0) + m.get("width_m", 0))
            for m in fcfg["access"].values()
        )
        + 500
    )
    _, graph, ends = load_graph(s, venue_xy, radius, site)
    ids, tree = fc.node_index(ends)
    plan = plan_from_spec(
        spec, dt.date.fromisoformat(args.today), site_cfg["timezone"], locate, ids, tree
    )
    transit = access_transit(site, crs, fcfg, venue_xy)

    background = None
    if args.model_uri:
        from src.api import model as model_mod
        from src.api.features import SiteTables

        tables = SiteTables.load(site)
        model = model_mod.load(args.variant, args.model_uri)
        cap = float(tables.fcfg["events"].get("max_distance_m", 3000))
        background = model_background(
            model, tables, weather_for(tables, plan.start.date()), args.variant, cap
        )
    out = fc.forecast(plan, graph, transit, venue_xy, fcfg, ends, background=background)

    dest = Path(
        args.out or REPO_ROOT / s["output_dir"] / "forecast" / Path(args.spec).stem
    )
    dest.mkdir(parents=True, exist_ok=True)
    out.blocks.to_parquet(dest / "blocks.parquet", index=False)
    out.hourly.to_parquet(dest / "hourly.parquet", index=False)
    out.routes.drop(columns=["nodes", "gate_node", "starts"]).to_parquet(
        dest / "routes.parquet", index=False
    )
    out.access.to_csv(dest / "access.csv", index=False)
    meta = {
        "spec": json.loads(spec.model_dump_json(exclude={"text"})),
        "model_uri": args.model_uri,
        "assumptions": out.assumptions,
        "caveat": "Planning guidance, not a crowd-safety assessment (core rule 7).",
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log.info(
        "forecast for %d walkers on %d segments -> %s",
        int(plan.crowd),
        out.blocks["segment_id"].nunique(),
        dest,
    )


if __name__ == "__main__":
    main()

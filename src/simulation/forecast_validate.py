"""Check the forecast mode against past AFL games (docs/simulation/forecast.md, "Validation").

    python -m src.simulation.forecast_validate --model-uri <published variant folder or models:/...>
        [--venue marvel|mcg] [--sensor-radius 1000]
        [--shares measured|fit_split|frozen --train-counts data/raw/train_counts]
        [--train-access measured|distance|by_line] [--sensor-rule screen|corridor]

A venue is a profile in `forecast_validation.venues` (configs/simulation.yaml): its AFL name,
gates, sensor radius, game length and, optionally, the stations whose train counts measure
its train riders. The shared settings apply to every venue.

For every game at the venue in the configured seasons, the forecast mode simulates the crowd
from the game's published attendance and start time, and the sensors within walking distance
are scored in the hours around the game. Per sensor-hour:

- `model`: the flow model as it is, with its event features on (its learned event-day bump);
- `background`: the flow model with the event features off;
- `forecast`: the background plus k x the forecast mode's event walkers past the sensor.

A sensor sees the walkers on its own segment and on parallel segments next to it, each route
counted once: with `sensor_rule: screen`, the segments crossing a line through the sensor's
surveyed position; with `corridor`, the segments near its matched segment's middle. The
settings in `tuning` (how strongly nearer stations are preferred, when gates open, how strongly
routes favour busy streets) and the factor k are chosen on the games before `split_date`; only
the games after it are reported as the test.
k absorbs, for example, a sensor counting one footpath while walkers fill the corridor.

Caveat: the flow model was trained on these sensors and these game days, so `model` is scored
in-sample and is an optimistic bar.

With `--shares measured`, the guessed arrival scenarios give way to each game's measured
train share and station split (src/simulation/train_shares.py, from Transport Victoria's train
passenger counts), at the setting in `chosen`, without tuning again; outputs go to
<venue>/measured/ (scores.csv, game_shares.csv, by_sensor.csv, hours.parquet, summary.json).

With `--shares fit_split`, the measured train shares stay and the rest of the crowd's split
between tram and walk is fitted on the games before the split, over the route seeds in
`split_fit`, and scored once per seed on the games after; outputs go to <venue>/split/
(trials.csv, held_out.csv, by_sensor_all.csv, by_sensor_after.csv, hours.parquet,
summary.json).

With `--shares frozen`, the settings chosen at Marvel are run as they are at any venue, over
the route seeds in `frozen`; only the scale is fitted, and the pass rule in `pass_rule` is
applied to the means over the seeds. Outputs go to <venue>/frozen_<train access>_<radius>m/
(seeds.csv, by_sensor_all.csv, by_sensor_after.csv, hours.parquet, summary.json).

Writes data/simulation/forecast_validation/<venue>/: tuning.csv (every setting on the games
before the split), scores.csv (the chosen setting per arrival scenario, before and after),
hours.parquet (the chosen setting's sensor-hours) and summary.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.common import REPO_ROOT
from src.simulation import forecast as fc
from src.simulation import forecast_run as fr
from src.simulation import walkers

log = logging.getLogger("stoa.simulation.forecast_validate")


def venue_settings(vcfg: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The shared validation settings with one venue's profile on top.

    `name` is a key in `vcfg["venues"]` (default `vcfg["venue"]`). Profile keys replace the
    shared ones, except dictionaries, which are merged one level deep (so a profile's
    `measured_shares.stations` joins the shared `measured_shares`). Settings without
    `venues` are returned as they are.
    """
    venues = vcfg.get("venues")
    if not venues:
        return dict(vcfg)
    name = name or vcfg["venue"]
    if name not in venues:
        raise ValueError(f"no venue profile {name!r}: one of {sorted(venues)}")
    out = {k: v for k, v in vcfg.items() if k != "venues"}
    for k, v in venues[name].items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    out["profile"] = name
    return out


def games(path, afl_venue: str, seasons: list[int], tz: str) -> pd.DataFrame:
    """The venue's games: local start time and attendance."""
    g = pd.read_csv(path)
    g = g[
        (g["venue"] == afl_venue) & g["season"].isin(seasons) & g["attendance"].notna()
    ]
    start = pd.to_datetime(
        g["date"] + " " + g["melbourne_time"], format="%Y-%m-%d %I:%M %p"
    )
    return pd.DataFrame(
        {
            "start": start.dt.tz_localize(tz).to_numpy(),
            "crowd": g["attendance"].to_numpy(),
        }
    ).reset_index(drop=True)


def bearing_deg(geoms) -> np.ndarray:
    """Each line's direction from its first to its last point, 0-180 (undirected)."""
    first = np.array([g.coords[0] for g in geoms])
    last = np.array([g.coords[-1] for g in geoms])
    d = last - first
    return np.degrees(np.arctan2(d[:, 0], d[:, 1])) % 180


def corridors(
    edges, sensors: pd.DataFrame, radius_m: float, bearing_tol: float
) -> dict[Any, set[str]]:
    """Per sensor: its segment plus segments within radius_m running the same way."""
    geom = edges.set_index("segment_id").geometry
    bear = pd.Series(bearing_deg(edges.geometry), index=edges["segment_id"].to_numpy())
    out = {}
    for loc, seg in zip(sensors["location_id"], sensors["segment_id"]):
        members = {seg}
        if seg in geom.index:
            mid = geom[seg].interpolate(0.5, normalized=True)
            near = edges.iloc[edges.sindex.query(mid.buffer(radius_m))]
            diff = np.abs(
                (bear[near["segment_id"]].to_numpy() - bear[seg] + 90) % 180 - 90
            )
            members |= set(near["segment_id"][diff <= bearing_tol])
        out[loc] = members
    return out


def screen_lines(
    edges,
    sensors: pd.DataFrame,
    points: dict[Any, tuple[float, float]],
    half_width_m: float,
    bearing_tol: float,
) -> dict[Any, set[str]]:
    """Per sensor: segments crossing its screen line and running the same way.

    A counter counts people crossing a line across its footpath. The screen line runs through
    the sensor's surveyed position, at right angles to its segment, `half_width_m` either
    side; a segment counts if it crosses that line within `bearing_tol` degrees of the
    sensor segment's direction. Unlike `corridors`, a short piece of footpath that ends
    near the sensor without reaching it doesn't count, so a route that turns off at a
    corner just short of the sensor isn't counted there. The sensor's own segment always
    counts. Sensors with no surveyed position fall back to their segment's middle.
    """
    from shapely.geometry import LineString

    geom = edges.set_index("segment_id").geometry
    bear = pd.Series(bearing_deg(edges.geometry), index=edges["segment_id"].to_numpy())
    out = {}
    for loc, seg in zip(sensors["location_id"], sensors["segment_id"]):
        members = {seg}
        if seg in geom.index:
            if loc in points:
                px, py = points[loc]
            else:
                mid = geom[seg].interpolate(0.5, normalized=True)
                px, py = mid.x, mid.y
            b = np.radians(bear[seg])
            dx, dy = np.cos(b) * half_width_m, -np.sin(b) * half_width_m
            line = LineString([(px - dx, py - dy), (px + dx, py + dy)])
            near = edges.iloc[edges.sindex.query(line, predicate="intersects")]
            diff = np.abs(
                (bear[near["segment_id"]].to_numpy() - bear[seg] + 90) % 180 - 90
            )
            members |= set(near["segment_id"][diff <= bearing_tol])
        out[loc] = members
    return out


def sensor_points(crs) -> dict[Any, tuple[float, float]]:
    """Each sensor's surveyed position in the site CRS (the City of Melbourne's table)."""
    from src.features.sensor_match import load_sensor_locations
    from src.ingest.common import load_config

    loc = load_sensor_locations(load_config()).to_crs(crs)
    return dict(zip(loc["location_id"], zip(loc.geometry.x, loc.geometry.y)))


def sensor_members(edges, sensors: pd.DataFrame, vcfg: dict[str, Any], crs):
    """The segments each sensor sees, by the rule in `sensor_rule`."""
    rule = vcfg.get("sensor_rule", "corridor")
    if rule == "screen":
        return screen_lines(
            edges,
            sensors,
            sensor_points(crs),
            vcfg["screen_half_width_m"],
            vcfg["corridor_bearing_deg"],
        )
    if rule == "corridor":
        return corridors(
            edges, sensors, vcfg["corridor_m"], vcfg["corridor_bearing_deg"]
        )
    raise ValueError(f"unknown sensor_rule {rule!r}: screen or corridor")


def sensor_routes(
    routes: list[walkers.Route], corridor: dict[Any, set[str]]
) -> list[walkers.Route]:
    """Each route cut down to the sensors it passes: one pseudo-segment per sensor, at the
    offset where the route first enters the sensor's corridor."""
    out = []
    for r in routes:
        segs, offs = [], []
        for loc, members in corridor.items():
            for s, o in zip(r.segments, r.offsets_m):
                if s in members:
                    segs.append(f"sensor:{loc}")
                    offs.append(o)
                    break
        out.append(walkers.Route(r.destination, segs, offs, r.length_m))
    return out


def unit_routes(
    plan: fc.EventPlan,
    graph,
    transit: pd.DataFrame,
    venue_xy: tuple[float, float],
    cfg: dict[str, Any],
    ends,
    corridor: dict[Any, set[str]],
    cost_factor: dict[str, float] | None = None,
) -> tuple[list[walkers.Route], np.ndarray]:
    """Routes cut down to the sensors, and each route's share of a crowd of 1.

    Routes and shares depend on the gates, the arrival shares and the route settings, not on
    the crowd or the time, so they're computed once per setting and scaled per game.
    """
    ids, tree = fc.node_index(ends)
    points = fc.access_points(plan, graph, transit, venue_xy, cfg, ids, tree)
    routes = fc.sample_routes(
        graph,
        plan.gate_nodes,
        {p.name: p.node for p in points},
        cfg["route_draws"],
        cfg["route_noise"],
        cfg["seed"],
        cost_factor,
    )
    unit = fc.route_walkers(routes, points, 1.0, cfg["length_beta"])
    return sensor_routes(routes, corridor), unit


def event_walkers(
    routes: list[walkers.Route],
    unit: np.ndarray,
    plan: fc.EventPlan,
    cfg: dict[str, Any],
    hours: pd.DatetimeIndex,
    unit_out: np.ndarray | None = None,
) -> pd.DataFrame:
    """Event walkers per (pseudo-)segment and clock hour, in and out.

    `unit` is each route's share of a crowd of 1 on the way in; `unit_out`, if given, on the
    way out (measured arrival and departure shares differ), else the same as `unit`.
    """
    n = unit * plan.crowd
    n_out = n if unit_out is None else unit_out * plan.crowd
    speed = cfg["speed_mps"]
    arrive = fc.flows(
        routes,
        n,
        fc.arrival_cdf(plan, cfg["arrival"]),
        plan.gates_open,
        hours,
        60,
        speed,
        -1,
    )
    leave = fc.flows(
        routes,
        n_out,
        fc.departure_cdf(cfg["departure"]),
        plan.end,
        hours,
        60,
        speed,
        +1,
    )
    both = pd.concat([arrive, leave])
    return both.groupby(["segment_id", "block"], as_index=False)["walkers"].sum()


def station_points(
    transit: pd.DataFrame,
    stems: list[str],
    modes: list[str],
    venue_xy: tuple[float, float],
    ids: np.ndarray,
    tree,
) -> list[fc.AccessPoint]:
    """One train access point per named station: its point nearest the venue (after
    forecast_run.access_transit has moved stations to their exit facing the venue)."""
    t = transit[transit["mode"].isin(modes) & transit["name"].notna()]
    t = t.assign(
        stem=t["name"].map(fc.name_stem),
        d=np.hypot(t["x"] - venue_xy[0], t["y"] - venue_xy[1]),
    )
    out = []
    for stem in stems:
        row = t[t["stem"] == stem].sort_values("d").head(1)
        if row.empty:
            raise ValueError(f"no {modes} named {stem!r} in the transit layer")
        node = fc.snap(row[["x", "y"]].to_numpy(), ids, tree)[0]
        out.append(fc.AccessPoint(stem, "train", node, 1.0))
    return out


def within_destination(routes: list[walkers.Route], beta: float) -> np.ndarray:
    """Each route's share of its own access point's walkers (shorter routes favoured)."""
    names = {r.destination for r in routes}
    return walkers.route_prior(routes, dict.fromkeys(names, 1.0), len(names), beta)


def all_afl(path, venues: list[str], tz: str) -> pd.DataFrame:
    """Every AFL game at the listed venues: venue, local start (no attendance needed)."""
    g = pd.read_csv(path)
    g = g[g["venue"].isin(venues)]
    start = pd.to_datetime(
        g["date"] + " " + g["melbourne_time"], format="%Y-%m-%d %I:%M %p"
    )
    return pd.DataFrame(
        {"venue": g["venue"].to_numpy(), "start": start.dt.tz_localize(tz).to_numpy()}
    )


def clock_frame(starts: pd.Series, game_hours: float) -> pd.DataFrame:
    """Business day (naive midnight) and start and end in minutes after it."""
    local = pd.to_datetime(starts).dt.tz_localize(None)
    start_min = local.dt.hour * 60 + local.dt.minute
    return pd.DataFrame(
        {
            "day": local.dt.normalize(),
            "start_min": start_min,
            "end_min": start_min + game_hours * 60,
        }
    )


def measured_game_shares(
    g: pd.DataFrame, vcfg: dict[str, Any], tz: str, counts_dir
) -> pd.DataFrame:
    """Per game: measured train shares and station splits, in and out, or NaN.

    A game overlapping another listed venue's game (start within overlap_hours) is left
    unmeasured, because the other crowd uses the same stations.
    """
    from src.simulation import train_shares as ts

    mcfg = vcfg["measured_shares"]
    names = list(mcfg["stations"])
    counts = ts.load(counts_dir, names, mcfg["include_vline"])
    others = all_afl(REPO_ROOT / vcfg["afl_attendance"], mcfg["afl_venues"], tz)
    busy = clock_frame(others["start"], vcfg["game_hours"])
    events = clock_frame(g["start"], vcfg["game_hours"]).set_index(g.index)
    extra = ts.extra_riders(counts, events, busy[["day", "end_min"]], mcfg)
    sh = ts.shares(extra, g["crowd"].astype(float), names)
    other = others[others["venue"] != vcfg["afl_venue"]]["start"]
    overlap = g["start"].map(
        lambda s: bool(
            (abs(other - s) < pd.Timedelta(hours=mcfg["overlap_hours"])).any()
        )
    )
    sh["n_usual"] = extra["n_usual"]
    sh["overlap"] = overlap.to_numpy()
    sh["measured"] = sh[["train_in", "train_out"]].notna().all(axis=1) & ~sh["overlap"]
    return sh


def log_mae(obs, pred) -> float:
    obs, pred = np.asarray(obs, float), np.clip(np.asarray(pred, float), 0, None)
    return float(np.mean(np.abs(np.log1p(obs) - np.log1p(pred))))


def fit_scale(obs: np.ndarray, background: np.ndarray, walk: np.ndarray) -> float:
    """The factor k minimising log error of background + k * walkers (grid search)."""
    # Log-spaced: the walkers can need scaling down by orders of magnitude.
    grid = np.concatenate([[0.0], np.geomspace(1e-4, 2.0, 120)])
    err = [log_mae(obs, background + k * walk) for k in grid]
    return float(grid[int(np.argmin(err))])


def busy_factor(pred: pd.Series, alpha: float) -> dict[str, float]:
    """Cost multipliers that favour busy segments: (median / prediction) ^ alpha, 0.25-4."""
    if alpha == 0:
        return {}
    p = pred.clip(lower=1.0)
    return (np.clip((p.median() / p) ** alpha, 0.25, 4.0)).to_dict()


def split_modes(vcfg: dict[str, Any]) -> list[str]:
    """The modes that share the crowd not on trains (the rest_scenario's other modes)."""
    sc = vcfg["share_scenarios"][vcfg["measured_shares"]["rest_scenario"]]
    return [m for m in sc if m != "train"]


def rest_ratio(vcfg: dict[str, Any]) -> dict[str, float]:
    """The rest_scenario's split of the crowd not on trains."""
    sc = vcfg["share_scenarios"][vcfg["measured_shares"]["rest_scenario"]]
    rest = {m: v for m, v in sc.items() if m != "train"}
    return {m: v / sum(rest.values()) for m, v in rest.items()}


def filled_shares(
    g: pd.DataFrame, vcfg: dict[str, Any], tz: str, split, counts_dir
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Measured shares per game, with the median of the measured games before the split
    filled in where a game has none. Returns (measured, filled, median, measured-before)."""
    mcfg = vcfg["measured_shares"]
    d = Path(counts_dir or REPO_ROOT / mcfg["train_counts"])
    sh = measured_game_shares(g, vcfg, tz, d)
    cols = [c for c in sh.columns if c.startswith(("train_", "split_"))]
    pre = sh["measured"] & (g["start"] < split).to_numpy()
    med = sh.loc[pre, cols].median()
    filled = sh.copy()
    filled.loc[~sh["measured"], cols] = med.to_numpy()
    log.info(
        "%d of %d games measured (%d before the split); median shares %s",
        int(sh["measured"].sum()),
        len(sh),
        int(pre.sum()),
        med.round(3).to_dict(),
    )
    return sh, filled, med, pre


def run(
    model_uri: str,
    variant: str = "rich",
    shares_mode: str = "scenarios",
    counts_dir=None,
    sensor_rule: str | None = None,
    venue: str | None = None,
    sensor_radius_m: float | None = None,
    train_access: str | None = None,
) -> dict[str, Any]:
    from src.api import model as model_mod
    from src.api.features import SiteTables, build_features
    from src.features import counts_hourly as ch
    from src.features.common import site_settings
    from src.ingest.common import load_config

    s = fr.settings()
    fcfg = base_fcfg = s["forecast"]
    vcfg = venue_settings(s["forecast_validation"], venue)
    if sensor_rule:
        vcfg["sensor_rule"] = sensor_rule
    if sensor_radius_m:
        vcfg["sensor_radius_m"] = float(sensor_radius_m)
    if train_access:
        vcfg["train_access"] = train_access
    access_rule = vcfg.get("train_access", "measured")
    if access_rule not in ("measured", "distance", "by_line"):
        raise ValueError(f"unknown train_access {access_rule!r}")
    if shares_mode in ("measured", "fit_split") and access_rule != "measured":
        raise ValueError(f"--shares {shares_mode} needs train_access: measured")
    if access_rule == "measured" and not vcfg["measured_shares"].get("stations"):
        raise ValueError(
            f"{vcfg['venue']} has no measured_shares stations: use --train-access "
            "distance or by_line"
        )
    if access_rule == "by_line":
        # Each rail line's riders get off at its station nearest the venue, as for trams.
        train = {**fcfg["access"]["train"], "by_line": True, "route": "train"}
        fcfg = {**fcfg, "access": {**fcfg["access"], "train": train}}
    tables = SiteTables.load(None)  # the training site
    site = tables.site
    tz = load_config()["sites"][site]["timezone"]
    crs = site_settings(site).crs

    known = fr.osm_points(
        [
            REPO_ROOT / f"data/interim/osm/{site}/entrances.parquet",
            REPO_ROOT / fcfg["transit_layer"].format(site=site),
        ],
        crs,
    )
    gate_xy = np.array([known[g] for g in vcfg["gates"]])
    venue_xy = tuple(gate_xy.mean(axis=0))
    radius = (
        max(
            m.get("radius_m", m.get("ring_m", 0) + m.get("width_m", 0))
            for m in fcfg["access"].values()
        )
        + 500
    )
    edges, graph, ends = fr.load_graph(s, venue_xy, radius)
    ids, tree = fc.node_index(ends)
    gate_nodes = list(dict.fromkeys(fc.snap(gate_xy, ids, tree)))
    transit = fr.access_transit(site, crs, base_fcfg, venue_xy)
    if access_rule == "by_line":
        transit = fr.with_station_lines(
            transit, site, crs, vcfg["frozen"]["station_match_m"]
        )

    vd = pd.read_parquet(REPO_ROOT / s["venue_dist"])
    near = vd[
        (vd["venue"] == vcfg["venue"]) & (vd["dist_m"] <= vcfg["sensor_radius_m"])
    ]
    sm = pd.read_parquet(REPO_ROOT / s["sensor_segment_map"])
    sensors = sm[sm["segment_id"].isin(near["segment_id"])][
        ["location_id", "segment_id"]
    ]
    corridor = sensor_members(edges, sensors, vcfg, crs)
    log.info("%d sensors within %d m", len(sensors), vcfg["sensor_radius_m"])

    g = games(
        REPO_ROOT / vcfg["afl_attendance"], vcfg["afl_venue"], vcfg["seasons"], tz
    )
    split = pd.Timestamp(vcfg["split_date"], tz=tz)
    log.info(
        "%d games, %d before %s", len(g), int((g["start"] < split).sum()), split.date()
    )

    rows = []
    for gi, start in enumerate(g["start"]):
        first = start.floor("h") - pd.Timedelta(hours=vcfg["hours_before"])
        last = start + pd.Timedelta(hours=vcfg["game_hours"] + vcfg["hours_after"])
        rows += [(gi, h) for h in pd.date_range(first, last.floor("h"), freq="h")]
    slots = pd.DataFrame(rows, columns=["game", "hour"])

    obs = pd.read_parquet(
        REPO_ROOT / s["counts_hourly"],
        columns=["location_id", "ts_local", "pedestriancount"],
    )
    obs = obs[obs["location_id"].isin(sensors["location_id"])]
    obs["hour"] = pd.to_datetime(obs["ts_local"]).dt.tz_convert(tz)
    table = slots.merge(sensors, how="cross").merge(
        obs[["location_id", "hour", "pedestriancount"]], on=["location_id", "hour"]
    )
    log.info("%d observed sensor-hours", len(table))

    # The flow model at every scored sensor-hour, with and without its event features, and at
    # one reference hour on every segment of the area (for busy-street route choice).
    model = model_mod.load(variant, model_uri)
    weather = ch.read_weather(REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", site)
    cap = float(tables.fcfg["events"].get("max_distance_m", 3000))
    hours = sorted(table["hour"].unique())
    naive = [pd.Timestamp(h).tz_localize(None) for h in hours]
    segs = sorted(set(sensors["segment_id"]) & set(tables.segments.index))
    feat_rows, feats, _ = build_features(tables, segs, naive, weather, variant)
    preds = pd.DataFrame(
        {
            "segment_id": feat_rows["segment_id"].to_numpy(),
            "hour": pd.to_datetime(feat_rows["ts_local"]).dt.tz_convert(tz).to_numpy(),
            "model": model.predict(feats)["predicted"].to_numpy(),
            "background": model.predict(fc.without_events(feats, cap))[
                "predicted"
            ].to_numpy(),
        }
    )
    preds["hour"] = pd.to_datetime(preds["hour"]).dt.tz_convert(tz)
    table = table.merge(preds, on=["segment_id", "hour"])
    area = sorted(set(edges["segment_id"]) & set(tables.segments.index))
    ref = [pd.Timestamp(vcfg["route_reference_hour"])]
    r_rows, r_feats, _ = build_features(tables, area, ref, weather, variant)
    ref_pred = pd.Series(
        model.predict(fc.without_events(r_feats, cap))["predicted"].to_numpy(),
        index=r_rows["segment_id"].to_numpy(),
    )

    def evaluate(routes, unit_in, unit_out, gates_open, cfg):
        """Walkers per sensor-hour for every game (unit_in/unit_out: game -> route
        shares of a crowd of 1), the scale fitted before the split, and the forecast."""
        parts = []
        for gi, (start, crowd) in enumerate(zip(g["start"], g["crowd"])):
            plan = fc.EventPlan(
                crowd=float(crowd),
                gate_nodes=gate_nodes,
                shares={
                    "walk": 1.0
                },  # unused here: the route shares come in unit_in/out
                gates_open=start - pd.Timedelta(minutes=gates_open),
                start=start,
                end=start + pd.Timedelta(hours=vcfg["game_hours"]),
            )
            hrs = pd.DatetimeIndex(slots.loc[slots["game"] == gi, "hour"])
            parts.append(
                event_walkers(routes, unit_in(gi), plan, cfg, hrs, unit_out(gi)).assign(
                    game=gi
                )
            )
        walk = pd.concat(parts).rename(columns={"block": "hour"})
        walk["location_id"] = (
            walk["segment_id"]
            .str.removeprefix("sensor:")
            .astype(table["location_id"].dtype)
        )
        t = table.merge(
            walk[["game", "location_id", "hour", "walkers"]],
            on=["game", "location_id", "hour"],
            how="left",
        ).fillna({"walkers": 0.0})
        before = (t["hour"] < split).to_numpy()
        k = fit_scale(
            t.loc[before, "pedestriancount"].to_numpy(),
            t.loc[before, "background"].to_numpy(),
            t.loc[before, "walkers"].to_numpy(),
        )
        t["forecast"] = t["background"] + k * t["walkers"]
        return t, k, before

    def score(shares, decay, gates_open, alpha):
        cfg = {**fcfg, "distance_decay_m": decay}
        t0 = g["start"].iloc[0]
        template = fc.EventPlan(
            crowd=1.0,
            gate_nodes=gate_nodes,
            shares=shares,
            gates_open=t0 - pd.Timedelta(minutes=gates_open),
            start=t0,
            end=t0 + pd.Timedelta(hours=vcfg["game_hours"]),
        )
        routes, unit = unit_routes(
            template,
            graph,
            transit,
            venue_xy,
            cfg,
            ends,
            corridor,
            busy_factor(ref_pred, alpha),
        )
        return evaluate(routes, lambda gi: unit, lambda gi: unit, gates_open, cfg)

    def measured_parts(decay, gates_open, alpha, seed=None):
        """Routes from the measured stations and the tram and walk access points, with each
        route's within-mode weight, computed once per setting and route seed."""
        mcfg = vcfg["measured_shares"]
        cfg = {**fcfg, "distance_decay_m": decay}
        if seed is not None:
            cfg["seed"] = int(seed)
        modes = split_modes(vcfg)
        # Train riders by rule (not measured) are one more mode in the template.
        if access_rule != "measured":
            modes = [*modes, "train"]
        t0 = g["start"].iloc[0]
        template = fc.EventPlan(
            crowd=1.0,
            gate_nodes=gate_nodes,
            shares=dict.fromkeys(modes, 1 / len(modes)),
            gates_open=t0 - pd.Timedelta(minutes=gates_open),
            start=t0,
            end=t0 + pd.Timedelta(hours=vcfg["game_hours"]),
        )
        ids_, tree_ = fc.node_index(ends)
        others = [
            # A station and a tram stop can share a name; their routes mustn't merge.
            fc.AccessPoint(f"train: {p.name}", p.mode, p.node, p.weight)
            if p.mode == "train"
            else p
            for p in fc.access_points(
                template, graph, transit, venue_xy, cfg, ids_, tree_
            )
        ]
        stems = mcfg.get("stations", {}) if access_rule == "measured" else {}
        trains = (
            station_points(
                transit,
                list(dict.fromkeys(stems.values())),
                fcfg["access"]["train"]["transit_modes"],
                venue_xy,
                ids_,
                tree_,
            )
            if stems
            else []
        )
        routes = fc.sample_routes(
            graph,
            gate_nodes,
            {p.name: p.node for p in others + trains},
            cfg["route_draws"],
            cfg["route_noise"],
            cfg["seed"],
            busy_factor(ref_pred, alpha),
        )
        f = within_destination(routes, cfg["length_beta"])
        dest = np.array([r.destination for r in routes])
        # Each access point's share of its own mode (the template gave every mode 1 / n).
        within = {p.name: (p.mode, p.weight * len(modes)) for p in others}
        by_mode = {
            m: np.array(
                [
                    within[d][1] if d in within and within[d][0] == m else 0.0
                    for d in dest
                ]
            )
            * f
            for m in modes
        }
        return {
            "routes": sensor_routes(routes, corridor),
            "full_routes": routes,
            "cfg": cfg,
            "by_mode": by_mode,
            "at": {name: f * (dest == stem) for name, stem in stems.items()},
            "gates_open": gates_open,
            "access": pd.DataFrame(
                [{"name": p.name, "mode": p.mode, "weight": p.weight} for p in others]
            ),
        }

    def unit_shares(row, way, base_rest, parts, stems):
        """Each route's share of a crowd of 1 for one game's train shares (`row`)."""
        u = (1 - row[f"train_{way}"]) * base_rest
        if "train" in parts["by_mode"]:
            # Train riders by rule: the share at the access points the rule picked.
            u = u + row[f"train_{way}"] * parts["by_mode"]["train"]
        for name in stems:
            u = u + row[f"train_{way}"] * row[f"split_{way}:{name}"] * parts["at"][name]
        return u

    def unit_profile(row, rest, parts, crowd=1e4, before_min=240, after_min=480):
        """Walkers per sensor and minute relative to the start, for a crowd of `crowd`
        with the train shares in `row`: the forecast mode as a prior for other models.
        Flows are linear in the crowd and move with the start, so one profile serves
        every game with the same shares."""
        cfg = parts["cfg"]
        rest_units = sum(rest[m] * parts["by_mode"][m] for m in rest)
        stems = vcfg["measured_shares"].get("stations", {})
        stems = stems if access_rule == "measured" else {}
        start = pd.Timestamp("2024-05-04 19:00", tz=tz)
        plan = fc.EventPlan(
            crowd=crowd,
            gate_nodes=gate_nodes,
            shares={"walk": 1.0},
            gates_open=start - pd.Timedelta(minutes=parts["gates_open"]),
            start=start,
            end=start + pd.Timedelta(hours=vcfg["game_hours"]),
        )
        blocks = pd.date_range(
            start - pd.Timedelta(minutes=before_min),
            start + pd.Timedelta(minutes=after_min),
            freq="1min",
            inclusive="left",
        )
        parts_out = []
        for way, cdf, t0, sign in (
            ("in", fc.arrival_cdf(plan, cfg["arrival"]), plan.gates_open, -1),
            ("out", fc.departure_cdf(cfg["departure"]), plan.end, +1),
        ):
            n = unit_shares(row, way, rest_units, parts, stems) * crowd
            f = fc.flows(parts["routes"], n, cdf, t0, blocks, 1, cfg["speed_mps"], sign)
            parts_out.append(f.assign(way=way))
        out = pd.concat(parts_out)
        out["location_id"] = (
            out["segment_id"]
            .str.removeprefix("sensor:")
            .astype(sensors["location_id"].dtype)
        )
        out["minute"] = ((out["block"] - start).dt.total_seconds() // 60).astype(int)
        return out[["location_id", "way", "minute", "walkers"]]

    def score_measured(sh, decay, gates_open, alpha, rest=None, parts=None):
        """Train walkers per game from its measured train share and station split; the
        rest of the crowd by tram and on foot in the ratio `rest` (mode -> share of the
        rest), by default the rest_scenario's."""
        mcfg = vcfg["measured_shares"]
        parts = parts or measured_parts(decay, gates_open, alpha)
        rest = rest or rest_ratio(vcfg)
        base_rest = sum(rest[m] * parts["by_mode"][m] for m in rest)
        stems = mcfg.get("stations", {}) if access_rule == "measured" else {}

        def unit(gi, way):
            return unit_shares(sh.iloc[gi], way, base_rest, parts, stems)

        return evaluate(
            parts["routes"],
            lambda gi: unit(gi, "in"),
            lambda gi: unit(gi, "out"),
            parts["gates_open"],
            parts["cfg"],
        )

    def metrics(t, before, part, games_mask=None):
        m = before if part == "before" else ~before
        if games_mask is not None:
            m = m & t["game"].map(games_mask).to_numpy()
        sub = t[m]
        y = sub["pedestriancount"].to_numpy()
        uplift = y - sub["background"].to_numpy()
        return {
            f"{part}_log_mae_model": log_mae(y, sub["model"]),
            f"{part}_log_mae_background": log_mae(y, sub["background"]),
            f"{part}_log_mae_forecast": log_mae(y, sub["forecast"]),
            f"{part}_log_mae_forecast_unscaled": log_mae(
                y, sub["background"] + sub["walkers"]
            ),
            f"{part}_corr_uplift_walkers": float(
                np.corrcoef(uplift, sub["walkers"])[0, 1]
            ),
            f"{part}_corr_uplift_model": float(
                np.corrcoef(uplift, sub["model"] - sub["background"])[0, 1]
            ),
            f"{part}_sensor_hours": int(m.sum()),
        }

    if shares_mode == "frozen":
        return frozen_run(
            g,
            vcfg,
            tz,
            split,
            counts_dir,
            measured_parts,
            score_measured,
            metrics,
            model.label,
            len(sensors),
            s,
            unit_profile,
        )
    if shares_mode == "fit_split":
        return split_run(
            g,
            vcfg,
            tz,
            split,
            counts_dir,
            measured_parts,
            score_measured,
            metrics,
            model.label,
            len(sensors),
            s,
        )
    if shares_mode == "measured":
        return measured_run(
            g,
            vcfg,
            tz,
            split,
            counts_dir,
            score,
            score_measured,
            metrics,
            model.label,
            len(sensors),
            s,
        )

    # 1. Tune on the games before the split.
    tune = vcfg["tuning"]
    shares = vcfg["share_scenarios"][vcfg["tuning_scenario"]]
    trials = []
    for decay, gates_open, alpha in itertools.product(
        tune["distance_decay_m"], tune["gates_open_minutes"], tune["route_alpha"]
    ):
        t, k, before = score(shares, decay, gates_open, alpha)
        row = {
            "distance_decay_m": decay,
            "gates_open_minutes": gates_open,
            "route_alpha": alpha,
            "scale": k,
            **metrics(t, before, "before"),
        }
        trials.append(row)
        log.info(
            "%s",
            {a: round(b, 4) if isinstance(b, float) else b for a, b in row.items()},
        )
    tuning = pd.DataFrame(trials).sort_values("before_log_mae_forecast")
    best = tuning.iloc[0]

    # 2. The chosen setting, per arrival scenario, before and after the split.
    out_scores, chosen_hours = [], None
    for name, sh in vcfg["share_scenarios"].items():
        t, k, before = score(
            sh,
            best["distance_decay_m"],
            best["gates_open_minutes"],
            best["route_alpha"],
        )
        out_scores.append(
            {
                "scenario": name,
                "scale": k,
                **metrics(t, before, "before"),
                **metrics(t, before, "after"),
            }
        )
        if name == vcfg["tuning_scenario"]:
            chosen_hours = t
    scores = pd.DataFrame(out_scores)

    dest = REPO_ROOT / s["output_dir"] / "forecast_validation" / vcfg["venue"]
    dest.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(dest / "tuning.csv", index=False)
    scores.to_csv(dest / "scores.csv", index=False)
    chosen_hours.to_parquet(dest / "hours.parquet", index=False)
    by_sensor = (
        chosen_hours.assign(uplift=lambda d: d["pedestriancount"] - d["background"])
        .groupby("location_id")[
            ["pedestriancount", "background", "model", "walkers", "uplift"]
        ]
        .mean()
        .round(1)
    )
    summary = {
        "model": model.label,
        "sensors": len(sensors),
        "games": len(g),
        "chosen": {
            "distance_decay_m": float(best["distance_decay_m"]),
            "gates_open_minutes": float(best["gates_open_minutes"]),
            "route_alpha": float(best["route_alpha"]),
        },
        "scores": scores.round(4).to_dict("records"),
        "by_sensor_tuning_scenario": by_sensor.reset_index().to_dict("records"),
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


def measured_run(
    g, vcfg, tz, split, counts_dir, score, score_measured, metrics, label, n_sensors, s
) -> dict[str, Any]:
    """The tuned setting with each game's measured train share against the old scenario.

    Runs, all at the setting in `chosen`:
    - balanced: the old guessed shares, train access by distance;
    - balanced_split: the balanced train share, the measured station split (its median);
    - measured_median: every game at the median measured share and split;
    - measured: each game's own measured shares, the median where it has none.
    The medians are over measured games before the split.
    """
    sh, filled, med, pre = filled_shares(g, vcfg, tz, split, counts_dir)
    cols = [c for c in sh.columns if c.startswith(("train_", "split_"))]
    balanced = vcfg["share_scenarios"][vcfg["tuning_scenario"]]
    split_only = filled.copy()
    for way in ("in", "out"):
        split_only[f"train_{way}"] = balanced["train"]
        for c in [c for c in cols if c.startswith(f"split_{way}:")]:
            split_only[c] = med[c]
    median_all = filled.copy()
    median_all[cols] = med.to_numpy()

    ch = vcfg["chosen"]
    setting = (ch["distance_decay_m"], ch["gates_open_minutes"], ch["route_alpha"])
    measured_games = sh["measured"].to_dict()
    imputed_games = (~sh["measured"]).to_dict()
    runs, hours = [], {}
    for name, job in (
        ("balanced", lambda: score(balanced, *setting)),
        ("balanced_split", lambda: score_measured(split_only, *setting)),
        ("measured_median", lambda: score_measured(median_all, *setting)),
        ("measured", lambda: score_measured(filled, *setting)),
    ):
        t, k, before = job()
        hours[name] = t
        row = {
            "run": name,
            "scale": k,
            **metrics(t, before, "before"),
            **metrics(t, before, "after"),
        }
        for part, mask in (("measured", measured_games), ("imputed", imputed_games)):
            m = metrics(t, before, "after", mask)
            row.update(
                {k2.replace("after_", f"after_{part}_"): v for k2, v in m.items()}
            )
        runs.append(row)
        log.info("%s: scale %.4f, after %.4f", name, k, row["after_log_mae_forecast"])
    scores = pd.DataFrame(runs)

    by_sensor = pd.concat(
        {
            name: t.assign(uplift=lambda x: x["pedestriancount"] - x["background"])
            .groupby("location_id")[["uplift", "walkers"]]
            .mean()
            for name, t in hours.items()
        },
        axis=1,
    ).round(1)

    dest = (
        REPO_ROOT / s["output_dir"] / "forecast_validation" / vcfg["venue"] / "measured"
    )
    dest.mkdir(parents=True, exist_ok=True)
    scores.to_csv(dest / "scores.csv", index=False)
    sh.assign(start=g["start"].to_numpy(), crowd=g["crowd"].to_numpy()).to_csv(
        dest / "game_shares.csv", index=False
    )
    hours["measured"].to_parquet(dest / "hours.parquet", index=False)
    by_sensor.to_csv(dest / "by_sensor.csv")
    summary = {
        "model": label,
        "sensors": n_sensors,
        "games": len(g),
        "games_measured": int(sh["measured"].sum()),
        "games_measured_before_split": int(pre.sum()),
        "games_overlapping": int(sh["overlap"].sum()),
        "chosen": ch,
        "median_shares_before_split": med.round(4).to_dict(),
        "share_spread_measured": sh.loc[sh["measured"], ["train_in", "train_out"]]
        .describe()
        .round(3)
        .to_dict(),
        "scores": scores.round(4).to_dict("records"),
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


def by_sensor_table(hours: dict[Any, pd.DataFrame], mask=None) -> pd.DataFrame:
    """Per sensor: observed extra traffic over the background and walkers (unscaled), means
    over sensor-hours, averaged over the runs in `hours`; `mask` picks rows (e.g. after
    the split)."""
    parts = []
    for t in hours.values():
        sub = t if mask is None else t[mask(t)]
        parts.append(
            sub.assign(uplift=sub["pedestriancount"] - sub["background"])
            .groupby("location_id")[["uplift", "walkers"]]
            .mean()
        )
    out = pd.concat(parts).groupby(level=0).mean()
    out["ratio"] = out["walkers"] / out["uplift"].clip(lower=1.0)
    return out.round(2)


def split_run(
    g,
    vcfg,
    tz,
    split,
    counts_dir,
    measured_parts,
    score_measured,
    metrics,
    label,
    n_sensors,
    s,
) -> dict[str, Any]:
    """Fit the split of the crowd not on trains between tram and walk, per route seed.

    Every game gets its measured train shares (the median where unmeasured), at the setting
    in `chosen`. For each seed in `split_fit.seeds` and each tram share in
    `split_fit.tram_shares`, the games before the split are scored; the share with the
    lowest mean error over the seeds (`split_fit.objective`) is chosen, and only then are
    the games after the split scored, once per seed at that share.
    """
    fit = vcfg["split_fit"]
    first, second = fit.get("modes", ["tram", "walk"])
    modes = split_modes(vcfg)
    if sorted(modes) != sorted([first, second]):
        raise ValueError(
            f"split_fit.modes {[first, second]} must be the rest scenario's modes {modes}"
        )
    _, filled, med, _ = filled_shares(g, vcfg, tz, split, counts_dir)
    ch = vcfg["chosen"]
    setting = (ch["distance_decay_m"], ch["gates_open_minutes"], ch["route_alpha"])
    objective = {
        "unscaled": "before_log_mae_forecast_unscaled",
        "scaled": "before_log_mae_forecast",
    }[fit["objective"]]

    trials, parts_by_seed = [], {}
    for seed in fit["seeds"]:
        parts = parts_by_seed[seed] = measured_parts(*setting, seed=seed)
        for p in fit["tram_shares"]:
            t, k, before = score_measured(
                filled, *setting, rest={first: p, second: 1 - p}, parts=parts
            )
            row = {"seed": seed, "tram_share": p, "scale": k}
            row.update(metrics(t, before, "before"))
            trials.append(row)
            log.info(
                "seed %s tram %.2f: scale %.4f, before %.4f scaled, %.4f unscaled",
                seed,
                p,
                k,
                row["before_log_mae_forecast"],
                row["before_log_mae_forecast_unscaled"],
            )
    trials = pd.DataFrame(trials)
    curve = trials.groupby("tram_share")[objective].mean()
    chosen = float(curve.idxmin())
    per_seed = trials.loc[trials.groupby("seed")[objective].idxmin()][
        ["seed", "tram_share", "scale", objective]
    ]
    log.info("chosen tram share %.2f; per seed %s", chosen, per_seed.to_dict("records"))

    # The games after the split, scored once per seed at the chosen share.
    held, hours = [], {}
    for seed, parts in parts_by_seed.items():
        t, k, before = score_measured(
            filled, *setting, rest={first: chosen, second: 1 - chosen}, parts=parts
        )
        hours[seed] = t
        held.append(
            {
                "seed": seed,
                "tram_share": chosen,
                "scale": k,
                **metrics(t, before, "before"),
                **metrics(t, before, "after"),
            }
        )
    held = pd.DataFrame(held)
    sensors_all = by_sensor_table(hours)
    sensors_after = by_sensor_table(hours, lambda t: t["hour"] >= split)

    dest = REPO_ROOT / s["output_dir"] / "forecast_validation" / vcfg["venue"] / "split"
    dest.mkdir(parents=True, exist_ok=True)
    trials.to_csv(dest / "trials.csv", index=False)
    held.to_csv(dest / "held_out.csv", index=False)
    sensors_all.to_csv(dest / "by_sensor_all.csv")
    sensors_after.to_csv(dest / "by_sensor_after.csv")
    hours[fit["seeds"][0]].to_parquet(dest / "hours.parquet", index=False)
    cols = [
        "scale",
        "after_log_mae_model",
        "after_log_mae_background",
        "after_log_mae_forecast",
        "after_log_mae_forecast_unscaled",
        "after_corr_uplift_walkers",
    ]
    summary = {
        "model": label,
        "sensors": n_sensors,
        "games": len(g),
        "sensor_rule": vcfg.get("sensor_rule", "corridor"),
        "chosen_setting": ch,
        "median_shares_before_split": med.round(4).to_dict(),
        "objective": objective,
        "tram_share_chosen": chosen,
        "tram_share_per_seed": per_seed.round(4).to_dict("records"),
        "held_out_mean": held[cols].mean().round(4).to_dict(),
        "held_out_min": held[cols].min().round(4).to_dict(),
        "held_out_max": held[cols].max().round(4).to_dict(),
        "max_sensor_ratio_all": float(sensors_all["ratio"].max()),
        "max_sensor_ratio_after": float(sensors_after["ratio"].max()),
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


def pass_verdict(
    mean: pd.Series,
    sensors_all: pd.DataFrame,
    sensors_after: pd.DataFrame,
    rule: dict[str, Any],
) -> dict[str, Any]:
    """The pass rule (`forecast_validation.pass_rule`) on the means over the route seeds.

    `mean` holds the seed means of the metrics; the sensor tables come from by_sensor_table
    over the same seeds. Every criterion must hold.
    """
    lo, hi = rule["scale_range"]
    worst_all = float(sensors_all["ratio"].max()) if len(sensors_all) else 0.0
    worst_after = float(sensors_after["ratio"].max()) if len(sensors_after) else 0.0
    checks = {
        "beats_background": bool(
            mean["after_log_mae_forecast_unscaled"] < mean["after_log_mae_background"]
        ),
        "scale_in_range": bool(lo <= mean["scale"] <= hi),
        "no_sensor_overloaded": bool(
            max(worst_all, worst_after) <= rule["max_sensor_ratio"]
        ),
    }
    return {
        **checks,
        "passed": all(checks.values()),
        "unscaled_after": round(float(mean["after_log_mae_forecast_unscaled"]), 4),
        "background_after": round(float(mean["after_log_mae_background"]), 4),
        "scale": round(float(mean["scale"]), 4),
        "max_sensor_ratio_all": round(worst_all, 2),
        "max_sensor_ratio_after": round(worst_after, 2),
    }


def frozen_run(
    g,
    vcfg,
    tz,
    split,
    counts_dir,
    measured_parts,
    score_measured,
    metrics,
    label,
    n_sensors,
    s,
    unit_profile=None,
) -> dict[str, Any]:
    """Marvel's chosen settings, unchanged, at the venue in `vcfg`, once per route seed.

    The setting in `chosen`, the rest of the crowd split as `frozen.rest`, train riders by
    the venue's `train_access`: with `measured`, each game's measured share and station split
    (the median where it has none); otherwise `frozen.train_share` for every game, at the
    stations the rule picks. Only the scale is fitted (on the games before the split), and
    the pass rule is applied to the means over the seeds. With `unit_profile`, also writes
    unit_profile.parquet: walkers per 10,000 attendees per sensor and minute from the start,
    at the median of the games' train shares, per seed (src/simulation/event_excess.py uses
    it as a prior).
    """
    fz = vcfg["frozen"]
    access = vcfg.get("train_access", "measured")
    if access == "measured":
        _, sh, _, _ = filled_shares(g, vcfg, tz, split, counts_dir)
    else:
        sh = pd.DataFrame(
            {
                "train_in": float(fz["train_share"]["in"]),
                "train_out": float(fz["train_share"]["out"]),
            },
            index=g.index,
        )
    ch = vcfg["chosen"]
    setting = (ch["distance_decay_m"], ch["gates_open_minutes"], ch["route_alpha"])
    rows, hours, access_rows, profiles = [], {}, [], []
    typical = sh.median(numeric_only=True)
    for seed in fz["seeds"]:
        parts = measured_parts(*setting, seed=seed)
        t, k, before = score_measured(sh, *setting, rest=fz["rest"], parts=parts)
        hours[seed] = t
        access_rows.append(parts["access"].assign(seed=seed))
        if unit_profile is not None:
            profiles.append(unit_profile(typical, fz["rest"], parts).assign(seed=seed))
        rows.append(
            {
                "seed": seed,
                "scale": k,
                **metrics(t, before, "before"),
                **metrics(t, before, "after"),
            }
        )
        log.info(
            "seed %s: scale %.3f, after %.4f unscaled, %.4f background",
            seed,
            k,
            rows[-1]["after_log_mae_forecast_unscaled"],
            rows[-1]["after_log_mae_background"],
        )
    seeds = pd.DataFrame(rows)
    sensors_all = by_sensor_table(hours)
    sensors_after = by_sensor_table(hours, lambda t: t["hour"] >= split)
    mean = seeds.mean(numeric_only=True)
    verdict = pass_verdict(mean, sensors_all, sensors_after, vcfg["pass_rule"])

    radius = int(vcfg["sensor_radius_m"])
    dest = (
        REPO_ROOT
        / s["output_dir"]
        / "forecast_validation"
        / vcfg["venue"]
        / f"frozen_{access}_{radius}m"
    )
    dest.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(dest / "seeds.csv", index=False)
    sensors_all.to_csv(dest / "by_sensor_all.csv")
    sensors_after.to_csv(dest / "by_sensor_after.csv")
    pd.concat(access_rows).to_csv(dest / "access.csv", index=False)
    if profiles:
        pd.concat(profiles).to_parquet(dest / "unit_profile.parquet", index=False)
    pd.concat(h.assign(seed=k) for k, h in hours.items()).to_parquet(
        dest / "hours.parquet", index=False
    )
    summary = {
        "model": label,
        "venue": vcfg["venue"],
        "afl_venue": vcfg["afl_venue"],
        "sensors": n_sensors,
        "sensor_radius_m": radius,
        "games": len(g),
        "games_before_split": int((g["start"] < split).sum()),
        "sensor_rule": vcfg.get("sensor_rule", "corridor"),
        "train_access": access,
        "chosen_setting": ch,
        "rest": fz["rest"],
        "train_share": None if access == "measured" else fz["train_share"],
        "seeds": fz["seeds"],
        "mean": mean.drop("seed").round(4).to_dict(),
        "min": seeds.drop(columns="seed").min().round(4).to_dict(),
        "max": seeds.drop(columns="seed").max().round(4).to_dict(),
        "verdict": verdict,
    }
    (dest / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    log.info("verdict %s -> %s", verdict, dest)
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--variant", default="rich")
    ap.add_argument(
        "--shares",
        choices=["scenarios", "measured", "fit_split", "frozen"],
        default="scenarios",
        help="tune over the guessed scenarios, use measured train shares at `chosen`, "
        "fit the tram and walk split on top of them (split_fit), or run the frozen "
        "settings over the seeds (frozen)",
    )
    ap.add_argument(
        "--venue", default=None, help="a profile in forecast_validation.venues"
    )
    ap.add_argument(
        "--sensor-radius", type=float, default=None, help="override sensor_radius_m"
    )
    ap.add_argument(
        "--train-access",
        choices=["measured", "distance", "by_line"],
        default=None,
        help="override the venue's train_access (--shares frozen)",
    )
    ap.add_argument(
        "--train-counts", default=None, help="folder of train counts (Parquet)"
    )
    ap.add_argument(
        "--sensor-rule",
        choices=["screen", "corridor"],
        default=None,
        help="override forecast_validation.sensor_rule",
    )
    args = ap.parse_args()
    summary = run(
        args.model_uri,
        args.variant,
        args.shares,
        args.train_counts,
        args.sensor_rule,
        args.venue,
        args.sensor_radius,
        args.train_access,
    )
    keys = ("chosen", "scores") if "scores" in summary else tuple(summary)
    print(json.dumps({k: summary[k] for k in keys}, indent=2, default=str))


if __name__ == "__main__":
    main()

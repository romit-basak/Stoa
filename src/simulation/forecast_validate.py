"""Check the forecast mode against past AFL games (docs/simulation/forecast.md, "Validation").

    python -m src.simulation.forecast_validate --model-uri <published variant folder or models:/...>
        [--shares measured --train-counts data/raw/train_counts]

For every game at the venue in the configured seasons, the forecast mode simulates the crowd
from the game's published attendance and start time, and the sensors within walking distance
are scored in the hours around the game. Per sensor-hour:

- `model`: the flow model as it is, with its event features on (its learned event-day bump);
- `background`: the flow model with the event features off;
- `forecast`: the background plus k x the forecast mode's event walkers past the sensor.

A sensor sees the walkers on its own segment and on parallel segments next to it (its
corridor), each route counted once. The settings in `tuning` (how strongly nearer stations
are preferred, when gates open, how strongly routes favour busy streets) and the factor k are
chosen on the games before `split_date`; only the games after it are reported as the test.
k absorbs, for example, a sensor counting one footpath while walkers fill the corridor.

Caveat: the flow model was trained on these sensors and these game days, so `model` is scored
in-sample and is an optimistic bar.

With `--shares measured`, the guessed arrival scenarios give way to each game's measured
train share and station split (src/simulation/train_shares.py, from Transport Victoria's train
passenger counts), at the setting in `chosen`, without tuning again; outputs go to
<venue>/measured/ (scores.csv, game_shares.csv, by_sensor.csv, hours.parquet, summary.json).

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
    others = all_afl(
        REPO_ROOT / "data/raw/events/afl_attendance.csv", mcfg["afl_venues"], tz
    )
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


def run(
    model_uri: str,
    variant: str = "rich",
    shares_mode: str = "scenarios",
    counts_dir=None,
) -> dict[str, Any]:
    from src.api import model as model_mod
    from src.api.features import SiteTables, build_features
    from src.features import counts_hourly as ch
    from src.features.common import site_settings
    from src.ingest.common import load_config

    s = fr.settings()
    fcfg, vcfg = s["forecast"], s["forecast_validation"]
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
    transit = fr.access_transit(site, crs, fcfg, venue_xy)

    vd = pd.read_parquet(REPO_ROOT / s["venue_dist"])
    near = vd[
        (vd["venue"] == vcfg["venue"]) & (vd["dist_m"] <= vcfg["sensor_radius_m"])
    ]
    sm = pd.read_parquet(REPO_ROOT / s["sensor_segment_map"])
    sensors = sm[sm["segment_id"].isin(near["segment_id"])][
        ["location_id", "segment_id"]
    ]
    corridor = corridors(
        edges, sensors, vcfg["corridor_m"], vcfg["corridor_bearing_deg"]
    )
    log.info("%d sensors within %d m", len(sensors), vcfg["sensor_radius_m"])

    g = games(
        REPO_ROOT / "data/raw/events/afl_attendance.csv",
        vcfg["afl_venue"],
        vcfg["seasons"],
        tz,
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

    def score_measured(sh, decay, gates_open, alpha):
        """Train walkers per game from its measured train share and station split; the
        rest of the crowd by tram and on foot in the rest_scenario's ratio."""
        mcfg = vcfg["measured_shares"]
        cfg = {**fcfg, "distance_decay_m": decay}
        rest = {
            m: v
            for m, v in vcfg["share_scenarios"][mcfg["rest_scenario"]].items()
            if m != "train"
        }
        rest = {m: v / sum(rest.values()) for m, v in rest.items()}
        t0 = g["start"].iloc[0]
        template = fc.EventPlan(
            crowd=1.0,
            gate_nodes=gate_nodes,
            shares=rest,
            gates_open=t0 - pd.Timedelta(minutes=gates_open),
            start=t0,
            end=t0 + pd.Timedelta(hours=vcfg["game_hours"]),
        )
        ids_, tree_ = fc.node_index(ends)
        others = fc.access_points(template, graph, transit, venue_xy, cfg, ids_, tree_)
        stems = mcfg["stations"]
        trains = station_points(
            transit,
            list(dict.fromkeys(stems.values())),
            fcfg["access"]["train"]["transit_modes"],
            venue_xy,
            ids_,
            tree_,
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
        rest_w = {p.name: p.weight for p in others}
        base_rest = np.array([rest_w.get(d, 0.0) for d in dest]) * f
        at = {name: f * (dest == stem) for name, stem in stems.items()}

        def unit(gi, way):
            row = sh.iloc[gi]
            u = (1 - row[f"train_{way}"]) * base_rest
            for name in stems:
                u = u + row[f"train_{way}"] * row[f"split_{way}:{name}"] * at[name]
            return u

        return evaluate(
            sensor_routes(routes, corridor),
            lambda gi: unit(gi, "in"),
            lambda gi: unit(gi, "out"),
            gates_open,
            cfg,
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
    balanced = vcfg["share_scenarios"]["balanced"]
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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--variant", default="rich")
    ap.add_argument(
        "--shares",
        choices=["scenarios", "measured"],
        default="scenarios",
        help="tune over the guessed scenarios, or use measured train shares at `chosen`",
    )
    ap.add_argument(
        "--train-counts", default=None, help="folder of train counts (Parquet)"
    )
    args = ap.parse_args()
    summary = run(args.model_uri, args.variant, args.shares, args.train_counts)
    print(json.dumps({k: summary[k] for k in ("chosen", "scores")}, indent=2))


if __name__ == "__main__":
    main()

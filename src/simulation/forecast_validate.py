"""Check the forecast mode against past AFL games (docs/simulation/forecast.md, "Validation").

    python -m src.simulation.forecast_validate --model-uri <published variant folder or models:/...>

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

Writes data/simulation/forecast_validation/<venue>/: tuning.csv (every setting on the games
before the split), scores.csv (the chosen setting per arrival scenario, before and after),
hours.parquet (the chosen setting's sensor-hours) and summary.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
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
) -> pd.DataFrame:
    """Event walkers per (pseudo-)segment and clock hour, in and out."""
    n = unit * plan.crowd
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
        routes, n, fc.departure_cdf(cfg["departure"]), plan.end, hours, 60, speed, +1
    )
    both = pd.concat([arrive, leave])
    return both.groupby(["segment_id", "block"], as_index=False)["walkers"].sum()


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


def run(model_uri: str, variant: str = "rich") -> dict[str, Any]:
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
        parts = []
        for gi, (start, crowd) in enumerate(zip(g["start"], g["crowd"])):
            plan = fc.EventPlan(
                crowd=float(crowd),
                gate_nodes=gate_nodes,
                shares=shares,
                gates_open=start - pd.Timedelta(minutes=gates_open),
                start=start,
                end=start + pd.Timedelta(hours=vcfg["game_hours"]),
            )
            hrs = pd.DatetimeIndex(slots.loc[slots["game"] == gi, "hour"])
            parts.append(event_walkers(routes, unit, plan, cfg, hrs).assign(game=gi))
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

    def metrics(t, before, part):
        m = before if part == "before" else ~before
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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--variant", default="rich")
    args = ap.parse_args()
    summary = run(args.model_uri, args.variant)
    print(json.dumps({k: summary[k] for k in ("chosen", "scores")}, indent=2))


if __name__ == "__main__":
    main()

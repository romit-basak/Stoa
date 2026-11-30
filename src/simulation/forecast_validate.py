"""Check the forecast mode against past AFL games (docs/simulation/forecast.md, "Validation").

    python -m src.simulation.forecast_validate --model-uri <published variant folder or models:/...>

For every game at the venue in the configured seasons, the forecast mode simulates the crowd
from the game's published attendance and start time, and the sensors within walking distance
are scored in the hours around the game. Three predictions are compared per sensor-hour:

- `model`: the flow model as it is, with its event features on (its learned event-day bump);
- `background`: the flow model with the event features off;
- `forecast`: the background plus the forecast mode's event walkers on the sensor's segment.

`forecast_scaled` multiplies the event walkers by one factor fitted on games before
`split_date` and is scored only on the games after it. The factor absorbs, for example, a
sensor counting one footpath while the walkers fill the whole segment.

Caveat: the flow model was trained on these sensors and these game days, so `model` is scored
in-sample and is an optimistic bar. The forecast's background comes from the same model with
the event features off.

Writes data/simulation/forecast_validation/<venue>/: hours.parquet (every sensor-hour with
the three predictions and the observed count), scores.csv and summary.json.
"""

from __future__ import annotations

import argparse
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


def unit_routes(
    plan: fc.EventPlan,
    graph,
    transit: pd.DataFrame,
    venue_xy: tuple[float, float],
    cfg: dict[str, Any],
    ends,
    keep: set[str],
) -> tuple[list[walkers.Route], np.ndarray]:
    """Routes cut down to the segments in `keep`, and each route's share of a crowd of 1.

    Routes and shares depend on the gates and arrival shares, not on the crowd or the time,
    so they're computed once per scenario and scaled per game.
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
    )
    unit = fc.route_walkers(routes, points, 1.0, cfg["length_beta"])
    cut = []
    for r in routes:
        pairs = [(s, o) for s, o in zip(r.segments, r.offsets_m) if s in keep]
        cut.append(
            walkers.Route(
                r.destination, [s for s, _ in pairs], [o for _, o in pairs], r.length_m
            )
        )
    return cut, unit


def event_walkers(
    routes: list[walkers.Route],
    unit: np.ndarray,
    plan: fc.EventPlan,
    cfg: dict[str, Any],
    hours: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Event walkers per kept segment and clock hour, in and out."""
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


def log_mae(obs: pd.Series, pred: pd.Series) -> float:
    return float(np.mean(np.abs(np.log1p(obs) - np.log1p(pred.clip(lower=0)))))


def fit_scale(obs: np.ndarray, background: np.ndarray, walk: np.ndarray) -> float:
    """The factor k minimising log error of background + k * walkers (grid search)."""
    grid = np.linspace(0.0, 2.0, 81)
    err = [
        np.mean(np.abs(np.log1p(obs) - np.log1p(background + k * walk))) for k in grid
    ]
    return float(grid[int(np.argmin(err))])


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
    _, graph, ends = fr.load_graph(s, venue_xy, radius)
    ids, tree = fc.node_index(ends)
    gate_nodes = list(dict.fromkeys(fc.snap(gate_xy, ids, tree)))
    transit = fr.transit_table(REPO_ROOT / fcfg["transit_layer"].format(site=site), crs)

    vd = pd.read_parquet(REPO_ROOT / s["venue_dist"])
    near = vd[
        (vd["venue"] == vcfg["venue"]) & (vd["dist_m"] <= vcfg["sensor_radius_m"])
    ]
    sm = pd.read_parquet(REPO_ROOT / s["sensor_segment_map"])
    sensors = sm[sm["segment_id"].isin(near["segment_id"])][
        ["location_id", "segment_id"]
    ]
    keep = set(sensors["segment_id"])
    log.info("%d sensors within %d m", len(sensors), vcfg["sensor_radius_m"])

    g = games(
        REPO_ROOT / "data/raw/events/afl_attendance.csv",
        vcfg["afl_venue"],
        vcfg["seasons"],
        tz,
    )
    log.info("%d games", len(g))

    # The hours scored, per game.
    rows = []
    for gi, (start, crowd) in enumerate(zip(g["start"], g["crowd"])):
        first = start.floor("h") - pd.Timedelta(hours=vcfg["hours_before"])
        last = start + pd.Timedelta(hours=vcfg["game_hours"] + vcfg["hours_after"])
        for h in pd.date_range(first, last.floor("h"), freq="h"):
            rows.append((gi, h))
    slots = pd.DataFrame(rows, columns=["game", "hour"])

    # Observed counts at those sensor-hours.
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

    # The flow model, with and without its event features, at every scored segment-hour.
    model = model_mod.load(variant, model_uri)
    weather = ch.read_weather(REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", site)
    cap = float(tables.fcfg["events"].get("max_distance_m", 3000))
    hours = sorted(table["hour"].unique())
    naive = [pd.Timestamp(h).tz_localize(None) for h in hours]
    segs = sorted(keep & set(tables.segments.index))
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

    # Event walkers per scenario.
    out_scores, summary = [], {"sensors": len(sensors), "games": len(g)}
    split = pd.Timestamp(vcfg["split_date"], tz=tz)
    for name, shares in vcfg["share_scenarios"].items():
        t0 = g["start"].iloc[0]
        template = fc.EventPlan(
            crowd=1.0,
            gate_nodes=gate_nodes,
            shares=shares,
            gates_open=t0 - pd.Timedelta(minutes=vcfg["gates_open_minutes"]),
            start=t0,
            end=t0 + pd.Timedelta(hours=vcfg["game_hours"]),
        )
        routes, unit = unit_routes(template, graph, transit, venue_xy, fcfg, ends, keep)
        parts = []
        for gi, (start, crowd) in enumerate(zip(g["start"], g["crowd"])):
            plan = fc.EventPlan(
                crowd=float(crowd),
                gate_nodes=gate_nodes,
                shares=shares,
                gates_open=start - pd.Timedelta(minutes=vcfg["gates_open_minutes"]),
                start=start,
                end=start + pd.Timedelta(hours=vcfg["game_hours"]),
            )
            hrs = pd.DatetimeIndex(slots.loc[slots["game"] == gi, "hour"])
            w = event_walkers(routes, unit, plan, fcfg, hrs)
            parts.append(w.assign(game=gi))
        walk = pd.concat(parts).rename(columns={"block": "hour"})
        t = table.merge(walk, on=["game", "segment_id", "hour"], how="left").fillna(
            {"walkers": 0.0}
        )
        t["forecast"] = t["background"] + t["walkers"]
        before = t["hour"] < split
        k = fit_scale(
            t.loc[before, "pedestriancount"].to_numpy(),
            t.loc[before, "background"].to_numpy(),
            t.loc[before, "walkers"].to_numpy(),
        )
        t["forecast_scaled"] = t["background"] + k * t["walkers"]
        after = ~before
        y = t["pedestriancount"]
        uplift_obs = y - t["background"]
        row = {
            "scenario": name,
            "scale_fitted_before_split": k,
            "log_mae_model": log_mae(y, t["model"]),
            "log_mae_background": log_mae(y, t["background"]),
            "log_mae_forecast": log_mae(y, t["forecast"]),
            "after_split_log_mae_model": log_mae(y[after], t.loc[after, "model"]),
            "after_split_log_mae_forecast": log_mae(y[after], t.loc[after, "forecast"]),
            "after_split_log_mae_forecast_scaled": log_mae(
                y[after], t.loc[after, "forecast_scaled"]
            ),
            "corr_uplift_walkers": float(np.corrcoef(uplift_obs, t["walkers"])[0, 1]),
            "corr_uplift_model": float(
                np.corrcoef(uplift_obs, t["model"] - t["background"])[0, 1]
            ),
            "sensor_hours": len(t),
            "sensor_hours_after_split": int(after.sum()),
        }
        out_scores.append(row)
        if name == "balanced":
            t["rel_hour"] = (
                (t["hour"] - g["start"].iloc[t["game"]].dt.floor("h").to_numpy())
                / pd.Timedelta(hours=1)
            ).astype(int)
            summary["by_hour_balanced"] = (
                t.groupby("rel_hour")[
                    ["pedestriancount", "model", "background", "forecast", "walkers"]
                ]
                .mean()
                .round(1)
                .reset_index()
                .to_dict("records")
            )
            hours_out = t
    scores = pd.DataFrame(out_scores)
    dest = REPO_ROOT / s["output_dir"] / "forecast_validation" / vcfg["venue"]
    dest.mkdir(parents=True, exist_ok=True)
    hours_out.to_parquet(dest / "hours.parquet", index=False)
    scores.to_csv(dest / "scores.csv", index=False)
    summary["model"] = model.label
    summary["scores"] = scores.round(4).to_dict("records")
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
    print(json.dumps(summary["scores"], indent=2))


if __name__ == "__main__":
    main()

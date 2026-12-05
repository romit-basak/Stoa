"""A learned forecast of an event crowd's extra traffic at nearby sensors.

    python -m src.simulation.event_excess hourly --model-uri <published variant folder>
    python -m src.simulation.event_excess minute

Docs: docs/simulation/learned_forecast.md. Settings: configs/simulation.yaml, `event_excess`.

The forecast mode (forecast.py) spreads a crowd over routes by assumed rules. This module
learns the same thing from Melbourne's counts instead, for AFL games at the venues in
`event_excess.venues`, so it can be tested on a venue it never saw.

Hourly layer (`hourly`). One row per sensor-hour, for the sensors within `radius_m` walking
distance of the venue, from `hours_before` before the start to `hours_after` after the end, on
every AFL game day with a published attendance. The usual count for a row is the median of
the same sensor and local hour on the nearest `baseline.dates` same-weekday dates within
`baseline.weeks` weeks with no AFL game at any listed venue and no event in
configs/events.yaml (not the flow model, which was trained on these days). The target is the
extra traffic, observed less usual, per 10,000 attendees. A LightGBM model predicts it from
features any venue has: walking distance to the nearest gate, hours from the start and to
the end, the attendance, the start hour, weekend, rain and temperature, the segment's
network metrics and distance to rail and tram, the usual count, and (in the hybrid) the
forecast mode's own walkers at the sensor for that hour (unit_profile.parquet from
`forecast_validate --shares frozen`). No sensor IDs, venue IDs, coordinates or calendar
dates (CLAUDE.md core rule 9). It is monotone: more attendance or more walkers never lowers
the prediction, and a sensor further from a gate never gets more.

The main test holds out a whole venue: train on one, score the other. Compared on the same
rows: the usual count alone, the forecast mode unscaled (the flow model with its event
features off, plus the walkers), the two learned variants and the flow model as it is (scored
in-sample: it was trained on these sensors and days).

Minute layer (`minute`). From the per-minute archive (25 October to 30 November 2026), the
share of each event night's extra traffic in each 5-minute block, against minutes from the
start (arrivals) and from the end (departures), at the lead sensors of each venue; learned
leaving each event out and compared with the forecast mode's beta curves, the walkers and
JuPedSim. Concerts publish no headcount, so shapes are compared as shares of the night's
total.

Planning guidance only, never a crowd-safety assessment (core rule 7).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.ingest.common import REPO_ROOT

log = logging.getLogger("stoa.simulation.event_excess")

TZ = "Australia/Melbourne"
# Business days run to 04:00: a game ending after midnight belongs to the day it started.
DAY_BREAK_H = 4


def settings() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        return yaml.safe_load(f)


# --- Games and rows -----------------------------------------------------------------------


def load_games(
    path: Path, venues: dict[str, str], first_season: int, game_hours: float
) -> pd.DataFrame:
    """AFL games at the venues with an attendance: game, venue (our key), start, end, crowd.

    `venues`: our key -> the venue's name in the attendance table. Times are naive local.
    """
    g = pd.read_csv(path)
    names = {v: k for k, v in venues.items()}
    g = g[
        g["venue"].isin(names) & g["attendance"].notna() & (g["season"] >= first_season)
    ]
    start = pd.to_datetime(
        g["date"] + " " + g["melbourne_time"], format="%Y-%m-%d %I:%M %p"
    )
    out = pd.DataFrame(
        {
            "venue": g["venue"].map(names).to_numpy(),
            "start": start.to_numpy(),
            "crowd": g["attendance"].astype(float).to_numpy(),
            "season": g["season"].to_numpy(),
        }
    )
    out["end"] = out["start"] + pd.Timedelta(hours=game_hours)
    out = out.sort_values("start").reset_index(drop=True)
    out.insert(0, "game", np.arange(len(out)))
    return out


def all_afl_days(path: Path, names: list[str]) -> set[pd.Timestamp]:
    """Business days with an AFL game at any of these venues (attendance or not)."""
    g = pd.read_csv(path)
    g = g[g["venue"].isin(names)]
    return set(pd.to_datetime(g["date"]).dt.normalize())


def listed_event_days(events_yaml: Path) -> set[pd.Timestamp]:
    """Days with any event in configs/events.yaml."""
    from src.simulation.observed import event_table

    ev = event_table(yaml.safe_load(events_yaml.read_text()))
    return set(ev["start"].dt.tz_localize(None).dt.normalize())


def clashes(games: pd.DataFrame, before_h: float, after_h: float) -> pd.Series:
    """True for a game whose window (start - before_h to end + after_h) overlaps a game at
    another venue: the two crowds share streets and stations."""
    lo = games["start"] - pd.Timedelta(hours=before_h)
    hi = games["end"] + pd.Timedelta(hours=after_h)
    out = np.zeros(len(games), dtype=bool)
    for i in range(len(games)):
        other = games["venue"] != games["venue"].iloc[i]
        overlap = (lo < hi.iloc[i]) & (hi > lo.iloc[i]) & other
        out[i] = bool(overlap.any())
    return pd.Series(out, index=games.index)


def game_rows(
    games: pd.DataFrame,
    sensors: dict[str, pd.DataFrame],
    before_h: float,
    after_h: float,
) -> pd.DataFrame:
    """One row per game, sensor near its venue, and clock hour in the window.

    `sensors`: venue -> location_id, segment_id, venue_dist_m. Hours run from the start's hour
    less `before_h` to the hour holding the end plus `after_h`.
    """
    parts = []
    for row in games.itertuples(index=False):
        first = row.start.floor("h") - pd.Timedelta(hours=before_h)
        last = (row.end + pd.Timedelta(hours=after_h)).floor("h")
        hours = pd.date_range(first, last, freq="h")
        s = sensors[row.venue]
        parts.append(
            pd.DataFrame(
                {
                    "game": row.game,
                    "hour": np.repeat(hours.to_numpy(), len(s)),
                    "location_id": np.tile(s["location_id"].to_numpy(), len(hours)),
                }
            )
        )
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.merge(games[["game", "venue", "start", "end", "crowd", "season"]])
    return rows


def scoring_window(rows: pd.DataFrame, before_h: float, after_h: float) -> np.ndarray:
    """The hours forecast_validate scores: from the start's hour less `before_h` to the
    hour holding the end plus `after_h`."""
    first = rows["start"].dt.floor("h") - pd.Timedelta(hours=before_h)
    last = (rows["end"] + pd.Timedelta(hours=after_h)).dt.floor("h")
    return ((rows["hour"] >= first) & (rows["hour"] <= last)).to_numpy()


def business_day(ts: pd.Series) -> pd.Series:
    return (ts - pd.Timedelta(hours=DAY_BREAK_H)).dt.normalize()


def usual_counts(
    rows: pd.DataFrame,
    counts: pd.Series,
    busy: set[pd.Timestamp],
    weeks: int,
    n_dates: int,
    min_dates: int,
) -> pd.DataFrame:
    """The usual count for each row: the median of the same sensor and clock hour on the
    nearest `n_dates` same-weekday dates within `weeks` weeks (nearest first, earlier before
    later), skipping business days in `busy`. NaN with fewer than `min_dates`.

    `counts`: pedestriancount indexed by (location_id, naive local hour).
    Returns usual and n_usual, aligned with `rows`.
    """
    order = [k for w in range(1, weeks + 1) for k in (-w, w)]
    busy_idx = pd.DatetimeIndex(sorted(busy))
    vals = np.full((len(rows), len(order)), np.nan)
    for j, k in enumerate(order):
        ts = rows["hour"] + pd.Timedelta(days=7 * k)
        key = pd.MultiIndex.from_arrays([rows["location_id"], ts])
        v = counts.reindex(key).to_numpy(dtype=float, copy=True)
        v[business_day(ts).isin(busy_idx).to_numpy()] = np.nan
        vals[:, j] = v
    ok = ~np.isnan(vals)
    keep = ok & (np.cumsum(ok, axis=1) <= n_dates)
    picked = np.where(keep, vals, np.nan)
    n = keep.sum(axis=1)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            usual = np.nanmedian(picked, axis=1)
    usual[n < min_dates] = np.nan
    return pd.DataFrame({"usual": usual, "n_usual": n}, index=rows.index)


def prior_per_10k(rows: pd.DataFrame, profiles: dict[str, pd.DataFrame]) -> np.ndarray:
    """The forecast mode's walkers per 10,000 attendees at each row's sensor and hour.

    `profiles`: venue -> walkers per sensor and minute from the start (in and out, summed,
    mean over route seeds). A row's hour [h, h + 60 min) collects the minutes from
    h - start to h - start + 59. Sensors no route passes get 0.
    """
    out = np.zeros(len(rows))
    for venue, prof in profiles.items():
        p = prof.groupby(["location_id", "minute"])["walkers"].sum()
        lo, hi = (
            int(p.index.get_level_values(1).min()),
            int(p.index.get_level_values(1).max()),
        )
        cum = {}
        for loc, s in p.groupby(level=0):
            arr = np.zeros(hi - lo + 2)
            arr[s.index.get_level_values(1) - lo + 1] = s.to_numpy()
            cum[loc] = np.cumsum(arr)
        m = (rows["venue"] == venue).to_numpy()
        sub = rows[m]
        m0 = ((sub["hour"] - sub["start"]).dt.total_seconds() // 60).astype(int)
        a = np.clip(m0.to_numpy() - lo, 0, hi - lo + 1)
        b = np.clip(m0.to_numpy() + 60 - lo, 0, hi - lo + 1)
        vals = np.zeros(len(sub))
        for loc in np.unique(sub["location_id"]):
            if loc not in cum:
                continue
            sel = (sub["location_id"] == loc).to_numpy()
            vals[sel] = cum[loc][b[sel]] - cum[loc][a[sel]]
        out[np.flatnonzero(m)] = vals
    return out


# --- Features -----------------------------------------------------------------------------

BASE_FEATURES = [
    "gate_dist_m",
    "hrs_from_start",
    "hrs_to_end",
    "log_crowd",
    "start_hour",
    "is_weekend",
    "rain_mm",
    "temperature_c",
    "log_usual",
]
PRIOR = "walkers_per_10k"


def feature_frame(rows: pd.DataFrame, segment_cols: list[str]) -> pd.DataFrame:
    """The model's inputs for each row (no IDs, coordinates or calendar dates)."""
    mid = rows["hour"] + pd.Timedelta(minutes=30)
    f = pd.DataFrame(
        {
            "gate_dist_m": rows["gate_dist_m"],
            "hrs_from_start": (mid - rows["start"]).dt.total_seconds() / 3600,
            "hrs_to_end": (rows["end"] - mid).dt.total_seconds() / 3600,
            "log_crowd": np.log(rows["crowd"]),
            "start_hour": rows["start"].dt.hour + rows["start"].dt.minute / 60,
            "is_weekend": (rows["start"].dt.dayofweek >= 5).astype(float),
            "rain_mm": rows["rain_mm"],
            "temperature_c": rows["temperature_c"],
            "log_usual": np.log1p(rows["usual"]),
        },
        index=rows.index,
    )
    for c in segment_cols:
        f[c] = rows[c]
    f[PRIOR] = rows[PRIOR]
    return f


def monotone(columns: list[str]) -> list[int]:
    """+1: more attendance or more walkers never lowers the prediction; -1: further from a
    gate never raises it."""
    sign = {"log_crowd": 1, PRIOR: 1, "gate_dist_m": -1}
    return [sign.get(c, 0) for c in columns]


def log_mae(obs, pred) -> float:
    obs, pred = np.asarray(obs, float), np.clip(np.asarray(pred, float), 0, None)
    return float(np.mean(np.abs(np.log1p(obs) - np.log1p(pred))))


def fit_model(feats: pd.DataFrame, y: np.ndarray, params: dict[str, Any], seed: int):
    import lightgbm as lgb

    p = {
        **params,
        "monotone_constraints": monotone(list(feats.columns)),
        "random_state": seed,
        "verbose": -1,
        "n_jobs": params.get("n_jobs", 2),
    }
    return lgb.LGBMRegressor(**p).fit(feats, y)


def predict_counts(
    model, feats: pd.DataFrame, rows: pd.DataFrame, per: float
) -> np.ndarray:
    """Usual count plus the predicted extra (per `per` attendees x the crowd), floored at 0."""
    extra = model.predict(feats) * rows["crowd"].to_numpy() / per
    return np.clip(rows["usual"].to_numpy() + extra, 0, None)


def variant_columns(variant: str, segment_cols: list[str]) -> list[str]:
    cols = BASE_FEATURES + segment_cols
    return cols + [PRIOR] if variant == "hybrid" else cols


def cv_score(
    rows: pd.DataFrame,
    feats: pd.DataFrame,
    y: np.ndarray,
    window: np.ndarray,
    cols: list[str],
    params: dict[str, Any],
    seed: int,
    folds: int,
    per: float,
) -> float:
    """Log MAE over the scoring window, out of fold, folds grouped by season."""
    seasons = np.array(sorted(rows["season"].unique()))
    fold_of = {s: i % folds for i, s in enumerate(seasons)}
    fold = rows["season"].map(fold_of).to_numpy()
    pred = np.full(len(rows), np.nan)
    for k in range(folds):
        test = fold == k
        if not test.any():
            continue
        m = fit_model(feats.loc[~test, cols], y[~test], params, seed)
        pred[test] = predict_counts(m, feats.loc[test, cols], rows[test], per)
    return log_mae(rows["count"].to_numpy()[window], pred[window])


# --- Hourly run ---------------------------------------------------------------------------


def training_site() -> str:
    """The site the counts come from (counts_hourly.site in configs/features.yaml)."""
    from src.features.common import load_features_config

    return load_features_config()["counts_hourly"]["site"]


def gate_distances(
    s: dict[str, Any], gates: list[str], crs, segments: list[str], site: str
) -> pd.Series:
    """Walking distance from each segment to the nearest gate, along the routing graph."""
    import networkx as nx

    from src.features.common import site_settings
    from src.simulation import forecast as fc
    from src.simulation import forecast_run as fr

    known = fr.osm_points(
        [
            site_settings(site).interim / "entrances.parquet",
            REPO_ROOT / s["forecast"]["transit_layer"].format(site=site),
        ],
        crs,
    )
    gate_xy = np.array([known[g] for g in gates])
    edges, graph, ends = fr.load_graph(s, tuple(gate_xy.mean(axis=0)), 3000)
    ids, tree = fc.node_index(ends)
    nodes = set(fc.snap(gate_xy, ids, tree))
    dist = nx.multi_source_dijkstra_path_length(
        graph, nodes, cutoff=5000, weight="length_m"
    )
    e = edges.set_index("segment_id")
    out = {}
    for seg in segments:
        if seg in e.index:
            u, v = e.at[seg, "u"], e.at[seg, "v"]
            out[seg] = min(dist.get(u, np.inf), dist.get(v, np.inf))
    return pd.Series(out, dtype=float)


def flow_predictions(model_uri: str, variant: str, rows: pd.DataFrame) -> pd.DataFrame:
    """The flow model at each row's segment and hour, as it is and with event features off."""
    from src.api import model as model_mod
    from src.api.features import SiteTables, build_features
    from src.features import counts_hourly as ch
    from src.simulation import forecast as fc

    tables = SiteTables.load(None)
    model = model_mod.load(variant, model_uri)
    weather = ch.read_weather(
        REPO_ROOT / tables.data_cfg["raw_dir"] / "weather", tables.site
    )
    cap = float(tables.fcfg["events"].get("max_distance_m", 3000))
    out = []
    for venue, sub in rows.groupby("venue"):
        segs = sorted(set(sub["segment_id"]) & set(tables.segments.index))
        hours = sorted(sub["hour"].unique())
        for i in range(0, len(hours), 2000):
            chunk = [pd.Timestamp(h) for h in hours[i : i + 2000]]
            fr_rows, feats, _ = build_features(tables, segs, chunk, weather, variant)
            out.append(
                pd.DataFrame(
                    {
                        "segment_id": fr_rows["segment_id"].to_numpy(),
                        "hour": pd.to_datetime(fr_rows["ts_local"])
                        .dt.tz_convert(TZ)
                        .dt.tz_localize(None)
                        .to_numpy(),
                        "flow_model": model.predict(feats)["predicted"].to_numpy(),
                        "flow_background": model.predict(fc.without_events(feats, cap))[
                            "predicted"
                        ].to_numpy(),
                    }
                )
            )
        log.info("flow model: %s, %d segments x %d hours", venue, len(segs), len(hours))
    return pd.concat(out).drop_duplicates(["segment_id", "hour"]), model.label


def build_rows(s: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """Every row with its observed count, usual count, prior and features (no model yet)."""
    from src.features.common import site_settings

    vcfg = s["forecast_validation"]
    afl = REPO_ROOT / vcfg["afl_attendance"]
    venues = {name: vcfg["venues"][v["profile"]] for name, v in cfg["venues"].items()}
    games = load_games(
        afl,
        {k: p["afl_venue"] for k, p in venues.items()},
        cfg["first_season"],
        cfg["game_hours"],
    )
    games["clash"] = clashes(games, cfg["hours_before"], cfg["hours_after"]).to_numpy()
    log.info(
        "%d games (%s), %d overlapping a game at the other venue",
        len(games),
        games["venue"].value_counts().to_dict(),
        int(games["clash"].sum()),
    )

    vd = pd.read_parquet(REPO_ROOT / s["venue_dist"])
    sm = pd.read_parquet(REPO_ROOT / s["sensor_segment_map"])[
        ["location_id", "segment_id"]
    ]
    site = training_site()
    crs = site_settings(site).crs
    sensors, gate_d = {}, {}
    for name, p in venues.items():
        near = vd[(vd["venue"] == p["venue"]) & (vd["dist_m"] <= cfg["radius_m"])]
        sensors[name] = sm.merge(near[["segment_id", "dist_m"]], on="segment_id")
        gate_d[name] = gate_distances(
            s, p["gates"], crs, list(sensors[name]["segment_id"]), site
        )
    rows = game_rows(games, sensors, cfg["hours_before"], cfg["hours_after"])
    rows = rows.merge(games[["game", "clash"]], on="game")
    seg = pd.concat([v.assign(venue=k) for k, v in sensors.items()], ignore_index=True)[
        ["venue", "location_id", "segment_id"]
    ]
    rows = rows.merge(seg, on=["venue", "location_id"])
    rows["gate_dist_m"] = [
        gate_d[v].get(sg, np.nan) for v, sg in zip(rows["venue"], rows["segment_id"])
    ]

    ch = pd.read_parquet(
        REPO_ROOT / s["counts_hourly"],
        columns=[
            "location_id",
            "ts_local",
            "pedestriancount",
            "wx_rain",
            "wx_temperature_2m",
        ],
        filters=[("location_id", "in", sorted(set(rows["location_id"])))],
    )
    ch["hour"] = ch["ts_local"].dt.tz_convert(TZ).dt.tz_localize(None)
    ch = ch.drop_duplicates(["location_id", "hour"])
    counts = ch.set_index(["location_id", "hour"])["pedestriancount"]
    rows = rows.merge(
        ch[["location_id", "hour", "pedestriancount", "wx_rain", "wx_temperature_2m"]],
        on=["location_id", "hour"],
    ).rename(
        columns={
            "pedestriancount": "count",
            "wx_rain": "rain_mm",
            "wx_temperature_2m": "temperature_c",
        }
    )
    busy = all_afl_days(afl, sorted(set(vcfg["measured_shares"]["afl_venues"])))
    busy |= listed_event_days(REPO_ROOT / s["events_config"])
    b = cfg["baseline"]
    usual = usual_counts(rows, counts, busy, b["weeks"], b["dates"], b["min_dates"])
    rows = pd.concat([rows, usual], axis=1)
    rows = rows[rows["usual"].notna()].reset_index(drop=True)

    seg_cols = cfg["segment_features"]
    osm = pd.read_parquet(
        site_settings(site).processed / "osm_segment_features.parquet",
        columns=["segment_id", *seg_cols],
    )
    rows = rows.merge(osm, on="segment_id", how="left")
    profiles = {
        name: mean_profile(pd.read_parquet(REPO_ROOT / v["prior"]))
        for name, v in cfg["venues"].items()
    }
    rows[PRIOR] = prior_per_10k(rows, profiles)
    per = cfg["per_attendees"]
    rows["extra"] = rows["count"] - rows["usual"]
    rows["target"] = rows["extra"] / (rows["crowd"] / per)
    rows["window"] = scoring_window(
        rows, cfg["score_hours_before"], cfg["score_hours_after"]
    )
    return rows


def mean_profile(prof: pd.DataFrame) -> pd.DataFrame:
    """Walkers per sensor and minute, in and out summed, mean over the route seeds."""
    n = prof["seed"].nunique() if "seed" in prof else 1
    out = prof.groupby(["location_id", "minute"], as_index=False)["walkers"].sum()
    out["walkers"] /= n
    return out


def compare(
    rows: pd.DataFrame, preds: dict[str, np.ndarray], mask: np.ndarray
) -> pd.DataFrame:
    """Log MAE on the hourly counts and correlation of predicted with observed extra."""
    y = rows["count"].to_numpy()[mask]
    extra = rows["extra"].to_numpy()[mask]
    usual = rows["usual"].to_numpy()[mask]
    out = []
    for name, p in preds.items():
        p = np.clip(np.asarray(p)[mask], 0, None)
        out.append(
            {
                "method": name,
                "log_mae": log_mae(y, p),
                "corr_extra": float(np.corrcoef(extra, p - usual)[0, 1]),
                "rows": int(mask.sum()),
            }
        )
    return pd.DataFrame(out)


def per_sensor(
    rows: pd.DataFrame, preds: dict[str, np.ndarray], mask: np.ndarray
) -> pd.DataFrame:
    """Per sensor: observed extra and each method's predicted extra, means per row."""
    sub = rows[mask]
    t = pd.DataFrame(
        {"location_id": sub["location_id"], "observed_extra": sub["extra"]}
    )
    for name, p in preds.items():
        t[name] = np.asarray(p)[mask] - sub["usual"].to_numpy()
    out = t.groupby("location_id").mean()
    out.insert(0, "rows", t.groupby("location_id").size())
    return out.round(1)


def run_hourly(
    model_uri: str, variant: str = "rich", keep_clashes: bool = False
) -> dict[str, Any]:
    """The hourly layer and its tests. `keep_clashes` keeps the games that overlap a game
    at the other venue (a check after the test, written to event_excess/with_clashes/)."""
    s = settings()
    cfg = s["event_excess"]
    if keep_clashes:
        cfg = {**cfg, "exclude_clashes": False}
    out_dir = REPO_ROOT / s["output_dir"] / "event_excess"
    if keep_clashes:
        out_dir = out_dir / "with_clashes"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(s, cfg)
    flow, flow_label = flow_predictions(model_uri, variant, rows)
    rows = rows.merge(flow, on=["segment_id", "hour"], how="left")
    rows = rows[rows["flow_model"].notna() & rows["gate_dist_m"].notna()]
    if cfg.get("exclude_clashes", True):
        rows = rows[~rows["clash"]]
    rows = rows.reset_index(drop=True)
    rows.to_parquet(out_dir / "rows.parquet", index=False)
    log.info(
        "%d rows (%s); %d in the scoring window",
        len(rows),
        rows["venue"].value_counts().to_dict(),
        int(rows["window"].sum()),
    )

    seg_cols = cfg["segment_features"]
    feats = feature_frame(rows, seg_cols)
    y = rows["target"].to_numpy()
    per = cfg["per_attendees"]
    params = cfg["lightgbm"]
    seeds = cfg["seeds"]
    walkers = rows[PRIOR].to_numpy() * rows["crowd"].to_numpy() / per
    fixed = {
        "usual": rows["usual"].to_numpy(),
        "forecast_mode_unscaled": rows["flow_background"].to_numpy() + walkers,
        "usual_plus_walkers": rows["usual"].to_numpy() + walkers,
        "flow_model_in_sample": rows["flow_model"].to_numpy(),
    }

    results, sensors_tables, cv_rows = [], [], []
    venues = list(cfg["venues"])
    # (a) Venue holdout: train on one venue, score the other.
    for train_v in venues:
        for test_v in venues:
            if test_v == train_v:
                continue
            tr = (rows["venue"] == train_v).to_numpy()
            te = (rows["venue"] == test_v).to_numpy()
            # Choose the variant on the training venue's own seasons, out of fold.
            cv = {}
            for v in ("learned", "hybrid"):
                cols = variant_columns(v, seg_cols)
                errs = [
                    cv_score(
                        rows[tr].reset_index(drop=True),
                        feats[tr].reset_index(drop=True),
                        y[tr],
                        rows["window"].to_numpy()[tr],
                        cols,
                        params,
                        seed,
                        cfg["cv_folds"],
                        per,
                    )
                    for seed in seeds
                ]
                cv[v] = float(np.mean(errs))
                cv_rows.append(
                    {"train": train_v, "variant": v, "cv_log_mae": cv[v], "seeds": errs}
                )
            best = min(cv, key=cv.get)
            log.info("train %s: CV %s, chosen %s", train_v, cv, best)
            preds = dict(fixed)
            seed_scores = {v: [] for v in ("learned", "hybrid")}
            for v in ("learned", "hybrid"):
                cols = variant_columns(v, seg_cols)
                ps = []
                for seed in seeds:
                    m = fit_model(feats.loc[tr, cols], y[tr], params, seed)
                    p = np.zeros(len(rows))
                    p[te] = predict_counts(m, feats.loc[te, cols], rows[te], per)
                    ps.append(p)
                    seed_scores[v].append(
                        log_mae(
                            rows["count"].to_numpy()[te & rows["window"].to_numpy()],
                            p[te & rows["window"].to_numpy()],
                        )
                    )
                preds[v] = np.mean(ps, axis=0)
            mask = te & rows["window"].to_numpy()
            table = compare(rows, preds, mask)
            for v in ("learned", "hybrid"):
                sel = table["method"] == v
                table.loc[sel, "log_mae"] = float(np.mean(seed_scores[v]))
                table.loc[sel, "seed_log_mae"] = json.dumps(
                    [round(x, 4) for x in seed_scores[v]]
                )
            table["split"] = "venue_holdout"
            table["train"], table["test"] = train_v, test_v
            table["chosen"] = table["method"] == best
            results.append(table)
            sensors_tables.append(
                per_sensor(rows, preds, mask).assign(train=train_v, test=test_v)
            )
            log.info("\n%s", table[["method", "log_mae", "corr_extra"]].to_string())

    # (b) Within venue: games before split_date train, the rest are scored once.
    split = pd.Timestamp(cfg["split_date"])
    for v_name in venues:
        at = (rows["venue"] == v_name).to_numpy()
        tr = at & (rows["start"] < split).to_numpy()
        te = at & (rows["start"] >= split).to_numpy()
        preds = dict(fixed)
        seed_scores = {}
        mask = te & rows["window"].to_numpy()
        for v in ("learned", "hybrid"):
            cols = variant_columns(v, seg_cols)
            ps, sc = [], []
            for seed in seeds:
                m = fit_model(feats.loc[tr, cols], y[tr], params, seed)
                p = np.zeros(len(rows))
                p[te] = predict_counts(m, feats.loc[te, cols], rows[te], per)
                ps.append(p)
                sc.append(log_mae(rows["count"].to_numpy()[mask], p[mask]))
            preds[v] = np.mean(ps, axis=0)
            seed_scores[v] = sc
        table = compare(rows, preds, mask)
        for v in ("learned", "hybrid"):
            sel = table["method"] == v
            table.loc[sel, "log_mae"] = float(np.mean(seed_scores[v]))
            table.loc[sel, "seed_log_mae"] = json.dumps(
                [round(x, 4) for x in seed_scores[v]]
            )
        table["split"] = "within_venue"
        table["train"] = table["test"] = v_name
        results.append(table)
        sensors_tables.append(
            per_sensor(rows, preds, mask).assign(train=v_name, test=v_name + "_2025on")
        )

    res = pd.concat(results, ignore_index=True)
    res.to_csv(out_dir / "scores.csv", index=False)
    pd.concat(sensors_tables).to_csv(out_dir / "by_sensor.csv")
    pd.DataFrame(cv_rows).to_csv(out_dir / "cv.csv", index=False)
    verdict = hourly_verdict(res, cfg["pass_rule"])
    summary = {
        "flow_model": flow_label,
        "rows": len(rows),
        "rows_by_venue": rows["venue"].value_counts().to_dict(),
        "games_by_venue": rows.groupby("venue")["game"].nunique().to_dict(),
        "sensors_by_venue": rows.groupby("venue")["location_id"]
        .apply(lambda x: sorted({int(i) for i in x}))
        .to_dict(),
        "scores": res.round(4).to_dict("records"),
        "verdict": verdict,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n"
    )
    return summary


def hourly_verdict(res: pd.DataFrame, rule: dict[str, Any]) -> dict[str, Any]:
    """The pass rule: in every venue-holdout direction, the learned variant chosen on the
    training venue's own CV beats the forecast mode unscaled (3-seed mean log MAE)."""
    out = {}
    hold = res[res["split"] == "venue_holdout"]
    for (tr, te), t in hold.groupby(["train", "test"]):
        chosen = t[t["chosen"]].iloc[0]
        rule_based = t[t["method"] == rule["against"]].iloc[0]
        out[f"{tr}->{te}"] = {
            "chosen": chosen["method"],
            "chosen_log_mae": round(float(chosen["log_mae"]), 4),
            "against_log_mae": round(float(rule_based["log_mae"]), 4),
            "passed": bool(chosen["log_mae"] < rule_based["log_mae"]),
        }
    out["passed"] = all(v["passed"] for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hourly", help="the hourly layer and its venue-holdout test")
    h.add_argument("--model-uri", required=True, help="the flow model, for comparison")
    h.add_argument("--variant", default="rich")
    h.add_argument(
        "--keep-clashes",
        action="store_true",
        help="keep games overlapping a game at the other venue (a sensitivity check)",
    )
    sub.add_parser(
        "minute", help="arrival and departure shapes from the minute archive"
    )
    args = ap.parse_args()
    if args.cmd == "hourly":
        summary = run_hourly(args.model_uri, args.variant, args.keep_clashes)
        print(json.dumps(summary["verdict"], indent=2))
    else:
        from src.simulation import event_shape

        print(event_shape.run().to_string(index=False))


if __name__ == "__main__":
    main()

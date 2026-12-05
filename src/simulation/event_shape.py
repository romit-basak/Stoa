"""When an event crowd passes a sensor, within the hour: arrival and departure shapes.

    python -m src.simulation.event_excess minute

The minute layer of the learned forecast (src/simulation/event_excess.py,
docs/simulation/learned_forecast.md). Settings: configs/simulation.yaml, `event_excess.minute`.

For each event night listed there, the per-minute archive is summed into 5-minute blocks at
the venue's lead sensors. The usual count of each block is a quantile of the same sensor and
clock block on the archive's other same-weekday dates with no listed event at the area's
venues. The extra (observed less usual, floored at 0) in each block is divided by the night's
extra over the window, so a night's shape adds up to 1: arrivals in minutes from the start,
departures in minutes from the end. Concerts publish no headcount, so only shapes (shares of
the night's total) are compared, never volumes.

The learned shape for a night is the mean of the other nights' shapes (leave one event out),
pooled over every other night or over other venues' nights only. It is compared with the
forecast mode's beta curves (configs/simulation.yaml, `forecast.arrival` and
`forecast.departure`, shifted by the walk from the venue at 1.3 m/s) and, for departures, with
the walkers and JuPedSim saved by src/simulation/walkers.py and microsim.py.

The 5-minute archive has known quirks (src/features/minute_profiles.py): 57 sensors publish one
row per 5 minutes labelled by the block's start, and a few per-minute sensors never publish
minutes :00 to :04. Blocks of 5 minutes are the finest resolution every sensor supports, and
the lead sensors here are none of those that skip minutes.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.ingest.common import REPO_ROOT
from src.simulation import observed as obs

log = logging.getLogger("stoa.simulation.event_shape")
TZ = "Australia/Melbourne"


def settings() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        return yaml.safe_load(f)


def event_nights(cfg: dict[str, Any], events_yaml: dict[str, Any]) -> pd.DataFrame:
    """The configured nights with start, end and where the end comes from.

    End: the listed end; else the venue's curfew; else the listed duration; else the start
    plus `assumed_hours` for the event's kind (an assumption, labelled `assumed`).
    """
    rows = []
    for value in events_yaml.values():
        if isinstance(value, list):
            rows += [e for e in value if isinstance(e, dict) and "venue" in e]
    ev = pd.DataFrame(rows)
    ev["start"] = pd.to_datetime(ev["start"])
    out = []
    for venue, v in cfg["venues"].items():
        for night in v["nights"]:
            day = pd.Timestamp(night)
            e = ev[(ev["venue"] == venue) & (ev["start"].dt.normalize() == day)]
            if e.empty:
                raise ValueError(f"no event at {venue} on {night} in events.yaml")
            e = e.iloc[0]
            start = e["start"]
            if isinstance(e.get("end"), str):
                end, source = pd.Timestamp(e["end"]), "listed"
            elif v.get("curfew"):
                end, source = day + pd.Timedelta(v["curfew"] + ":00"), "curfew"
            elif pd.notna(e.get("duration_h")):
                end, source = start + pd.Timedelta(hours=e["duration_h"]), "duration"
            else:
                hours = cfg["assumed_hours"][e["kind"]]
                end, source = start + pd.Timedelta(hours=hours), "assumed"
            out.append(
                {
                    "venue": venue,
                    "night": day,
                    "event": e["name"],
                    "kind": e["kind"],
                    "start": start,
                    "end": end,
                    "end_source": source,
                }
            )
    return pd.DataFrame(out)


def block_counts(feed: pd.DataFrame, sensors: list[int], minutes: int) -> pd.DataFrame:
    """Counts per sensor and block, naive local time, with each sensor's days present."""
    c = obs.blocks(obs.minute_counts(feed, sensors), minutes)
    c["block"] = c["block"].dt.tz_localize(None)
    return c[["location_id", "block", "total"]]


def usual_blocks(
    counts: pd.DataFrame,
    night: pd.Timestamp,
    sensors: list[int],
    skip_days: set[pd.Timestamp],
    quantile: float,
    min_days: int,
) -> pd.DataFrame:
    """Usual count per sensor and clock block (minutes after midnight) on `night`: the
    `quantile` of the same block on the archive's same-weekday dates, skipping `skip_days`
    and dates where the sensor has no rows. Falls back to the same day type (weekday or
    weekend) with fewer than `min_days` dates. Blocks after midnight belong to the night
    before (business days end at 04:00)."""
    c = counts[counts["location_id"].isin(sensors)].copy()
    shifted = c["block"] - pd.Timedelta(hours=4)
    c["day"] = shifted.dt.normalize()
    c["minute"] = ((c["block"] - c["day"]).dt.total_seconds() // 60).astype(int)
    present = c.groupby(["location_id", "day"]).size()
    out = []
    for s in sensors:
        days = present.loc[s].index if s in present.index.get_level_values(0) else []
        days = [d for d in days if d != night and d not in skip_days]
        same = [d for d in days if d.dayofweek == night.dayofweek]
        if len(same) < min_days:
            weekend = night.dayofweek >= 5
            same = [d for d in days if (d.dayofweek >= 5) == weekend]
        sub = c[(c["location_id"] == s) & c["day"].isin(same)]
        # Missing blocks on a present day were zeros (the feed leaves out empty minutes).
        grid = sub.pivot_table(
            index="minute", columns="day", values="total", aggfunc="sum"
        ).fillna(0)
        q = grid.quantile(quantile, axis=1)
        out.append(
            pd.DataFrame(
                {
                    "location_id": s,
                    "block": night + pd.to_timedelta(q.index, unit="min"),
                    "usual": q.to_numpy(),
                    "n_days": len(same),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def shapes(
    counts: pd.DataFrame,
    nights: pd.DataFrame,
    cfg: dict[str, Any],
    skip: dict[str, set[pd.Timestamp]],
) -> pd.DataFrame:
    """Per night, sensor and phase: each block's observed, usual, extra and share.

    `rel_min` is the block's start in minutes from the start (arrive) or end (depart).
    """
    bm = cfg["block_minutes"]
    parts = []
    for n in nights.itertuples(index=False):
        v = cfg["venues"][n.venue]
        sensors = v["sensors"]
        usual = usual_blocks(
            counts,
            n.night,
            sensors,
            skip[n.venue],
            v["baseline_quantile"],
            cfg["min_baseline_days"],
        )
        for phase, anchor, (lo, hi) in (
            ("arrive", n.start, cfg["arrive_window_min"]),
            ("depart", n.end, cfg["depart_window_min"]),
        ):
            first = (anchor + pd.Timedelta(minutes=lo)).floor(f"{bm}min")
            blocks = pd.date_range(
                first,
                anchor + pd.Timedelta(minutes=hi),
                freq=f"{bm}min",
                inclusive="left",
            )
            grid = pd.MultiIndex.from_product(
                [sensors, blocks], names=["location_id", "block"]
            ).to_frame(index=False)
            t = grid.merge(counts, on=["location_id", "block"], how="left").fillna(
                {"total": 0}
            )
            t = t.merge(usual, on=["location_id", "block"], how="left")
            t["extra"] = (t["total"] - t["usual"]).clip(lower=0)
            tot = t.groupby("location_id")["extra"].transform("sum")
            t["share"] = np.where(tot > 0, t["extra"] / tot, np.nan)
            t["rel_min"] = ((t["block"] - anchor).dt.total_seconds() / 60).round()
            parts.append(
                t.assign(venue=n.venue, night=n.night, event=n.event, phase=phase)
            )
    return pd.concat(parts, ignore_index=True)


def beta_shares(
    rel_min: np.ndarray,
    phase: str,
    lag_min: float,
    fcfg: dict[str, Any],
    gates_open_min: float,
    block: int,
) -> np.ndarray:
    """The forecast mode's curve as shares of blocks starting at `rel_min` (minutes from the
    start or end), at a sensor `lag_min` minutes' walk from the venue."""
    from scipy.stats import beta as beta_dist

    edges = np.append(rel_min, rel_min[-1] + block).astype(float)
    if phase == "arrive":
        a, b = fcfg["arrival"]["shape"]
        late, late_min = fcfg["arrival"]["late_share"], fcfg["arrival"]["late_minutes"]
        # Minutes since gates open at the gate; the sensor is passed lag_min earlier.
        t = edges + lag_min + gates_open_min
        on = beta_dist.cdf(np.clip(t / gates_open_min, 0, 1), a, b)
        after = np.clip((t - gates_open_min) / late_min, 0, 1)
        cdf = (1 - late) * on + late * after
    else:
        a, b = fcfg["departure"]["shape"]
        t = edges - lag_min
        cdf = beta_dist.cdf(np.clip(t / fcfg["departure"]["minutes"], 0, 1), a, b)
    s = np.diff(cdf)
    return s / s.sum() if s.sum() > 0 else s


def shape_metrics(obs_share: np.ndarray, pred_share: np.ndarray, block: int) -> dict:
    """Half the L1 distance between two shapes (0 same, 1 disjoint), correlation, and the
    predicted peak's offset from the observed one in minutes."""
    p = np.nan_to_num(pred_share)
    p = p / p.sum() if p.sum() > 0 else p
    o = obs_share
    return {
        "distance": float(0.5 * np.abs(o - p).sum()),
        "corr": float(np.corrcoef(o, p)[0, 1]) if p.std() > 0 else np.nan,
        "peak_offset_min": float((np.argmax(p) - np.argmax(o)) * block),
    }


def learned_shapes(sh: pd.DataFrame) -> dict[str, pd.Series]:
    """Mean share by phase and rel_min over (night, sensor) curves, keyed by night."""
    curves = sh.dropna(subset=["share"])
    return curves.groupby(["phase", "rel_min"])["share"].mean()


def compare_shapes(
    sh: pd.DataFrame, cfg: dict[str, Any], fcfg: dict[str, Any], lags: dict
) -> pd.DataFrame:
    """Leave one event out: each night and sensor against the mean shape of the other
    nights (any venue), of other venues' nights only, and of the same venue's other nights,
    and against the forecast mode's curve."""
    bm = cfg["block_minutes"]
    out = []
    curves = sh.dropna(subset=["share"])
    for (venue, night, sensor, phase), t in curves.groupby(
        ["venue", "night", "location_id", "phase"]
    ):
        t = t.sort_values("rel_min")
        o = t["share"].to_numpy()
        rel = t["rel_min"].to_numpy()
        pools = {
            "learned_other_nights": curves[
                (curves["night"] != night) & (curves["phase"] == phase)
            ],
            "learned_other_venues": curves[
                (curves["venue"] != venue) & (curves["phase"] == phase)
            ],
            "learned_same_venue": curves[
                (curves["venue"] == venue)
                & (curves["night"] != night)
                & (curves["phase"] == phase)
            ],
        }
        row = {
            "venue": venue,
            "night": night.date(),
            "location_id": sensor,
            "phase": phase,
            "extra_total": float(t["extra"].sum()),
        }
        for name, pool in pools.items():
            if pool.empty:
                continue
            mean = pool.groupby("rel_min")["share"].mean().reindex(rel).fillna(0)
            for k, v in shape_metrics(o, mean.to_numpy(), bm).items():
                row[f"{name}_{k}"] = v
        lag = lags.get((venue, sensor), 0.0)
        rb = beta_shares(rel, phase, lag, fcfg, cfg["gates_open_minutes"], bm)
        for k, v in shape_metrics(o, rb, bm).items():
            row[f"forecast_mode_{k}"] = v
        out.append(row)
    return pd.DataFrame(out)


def summarise(comp: pd.DataFrame) -> pd.DataFrame:
    """Mean shape distance, correlation and absolute peak offset per venue, phase and
    method, over the venue's nights and lead sensors (curves weighted equally)."""
    methods = [
        "learned_other_nights",
        "learned_other_venues",
        "learned_same_venue",
        "forecast_mode",
    ]
    rows = []
    for (venue, phase), t in comp.groupby(["venue", "phase"]):
        for m in methods:
            if f"{m}_distance" not in t or t[f"{m}_distance"].isna().all():
                continue
            rows.append(
                {
                    "venue": venue,
                    "phase": phase,
                    "method": m,
                    "curves": int(t[f"{m}_distance"].notna().sum()),
                    "distance": t[f"{m}_distance"].mean(),
                    "corr": t[f"{m}_corr"].mean(),
                    "abs_peak_offset_min": t[f"{m}_peak_offset_min"].abs().mean(),
                }
            )
    return pd.DataFrame(rows).round(3)


def spread(shape: np.ndarray, extra: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Spread the observed extra of each group of blocks (a clock hour, or one group for
    the window) over its blocks in proportion to `shape`; evenly where the shape is 0."""
    out = np.zeros(len(shape))
    for g in np.unique(groups):
        m = groups == g
        w = shape[m]
        w = w / w.sum() if w.sum() > 0 else np.full(m.sum(), 1 / m.sum())
        out[m] = extra[m].sum() * w
    return out


def simulated_egress(
    sh: pd.DataFrame, cfg: dict[str, Any], fcfg: dict[str, Any], lags: dict
) -> pd.DataFrame:
    """Departures at the lead sensors against the saved walkers and JuPedSim runs.

    For each night and lead sensor with a saved run, on the blocks both cover: the observed
    extra's shape against the learned shapes (other nights; the same venue's other nights),
    the forecast mode's curve, the walkers' and JuPedSim's; then 5-minute counts, usual plus
    the observed extra spread by each shape, scored by mean absolute error and correlation
    against the observed counts. The extra is given, so this tests timing only: over the
    whole window (`window`), or per clock hour (`hour`), which is how an hourly forecast
    and a within-hour shape combine. The walkers were fitted to the night's hourly counts
    (src/simulation/walkers.py), so `hour` is the fair comparison for the learned shapes.
    """
    rows = []
    dep = sh[sh["phase"] == "depart"].dropna(subset=["usual"])
    for sim in cfg["simulated"]:
        night = pd.Timestamp(sim["night"])
        sensor = sim["sensor"]
        t = dep[(dep["night"] == night) & (dep["location_id"] == sensor)].sort_values(
            "block"
        )
        if t.empty:
            continue
        base = REPO_ROOT / sim["dir"]
        day = night.date()
        series = {}
        w = pd.read_parquet(base / f"walkers_{day}.parquet")
        w = w[w["location_id"] == sensor]
        series["walkers"] = pd.Series(
            w["total"].to_numpy(float), index=w["block"].dt.tz_localize(None)
        )
        mpath = base / f"microsim_{day}.parquet"
        if mpath.exists():
            m = pd.read_parquet(mpath)
            series["jupedsim"] = pd.Series(
                m["jupedsim"].to_numpy(float), index=m.index.tz_localize(None)
            )
        lo = max(s.index.min() for s in series.values())
        hi = max(s.index.max() for s in series.values())
        t = t[(t["block"] >= lo) & (t["block"] <= hi)]
        other = dep[(dep["night"] != night)].dropna(subset=["share"])
        venue = sim["venue"]
        same = other[other["venue"] == venue]

        def mean_shape(pool, rel=t["rel_min"]):
            return (
                pool.groupby("rel_min")["share"]
                .mean()
                .reindex(rel)
                .fillna(0)
                .to_numpy()
            )

        lag = lags.get((venue, sensor), 0.0)
        shapes_ = {
            "learned_other_nights": mean_shape(other),
            **({"learned_same_venue": mean_shape(same)} if not same.empty else {}),
            "forecast_mode": beta_shares(
                t["rel_min"].to_numpy(),
                "depart",
                lag,
                fcfg,
                cfg["gates_open_minutes"],
                cfg["block_minutes"],
            ),
            **{
                k: s.reindex(t["block"]).fillna(0).to_numpy() for k, s in series.items()
            },
        }
        extra = t["extra"].to_numpy()
        o_share = extra / extra.sum()
        total = extra.sum()
        y = t["total"].to_numpy()
        hours = t["block"].dt.floor("h").to_numpy()
        for name, shape in shapes_.items():
            m = shape_metrics(o_share, shape, cfg["block_minutes"])
            for given, groups in (("window", np.zeros(len(t))), ("hour", hours)):
                if name in series:
                    # The simulations' own counts, not respread.
                    pred = t["usual"].to_numpy() + shape
                    if given == "hour":
                        continue
                    given = "own"
                else:
                    pred = t["usual"].to_numpy() + spread(shape, extra, groups)
                rows.append(
                    {
                        "night": day,
                        "location_id": sensor,
                        "method": name,
                        "extra_given": given,
                        "blocks": len(t),
                        "observed_extra": round(float(total)),
                        **{f"shape_{k}": v for k, v in m.items()},
                        "count_mae": float(np.mean(np.abs(y - pred))),
                        "count_corr": float(np.corrcoef(y, pred)[0, 1]),
                    }
                )
    return pd.DataFrame(rows)


def run() -> pd.DataFrame:
    s = settings()
    cfg = s["event_excess"]["minute"]
    events_yaml = yaml.safe_load((REPO_ROOT / s["events_config"]).read_text())
    nights = event_nights(cfg, events_yaml)
    sensors = sorted({x for v in cfg["venues"].values() for x in v["sensors"]})
    feed = obs.read_feed(REPO_ROOT / s["minute_feed_dir"])
    counts = block_counts(feed, sensors, cfg["block_minutes"])
    all_ev = obs.event_table(events_yaml)
    skip = {}
    for venue, v in cfg["venues"].items():
        near = all_ev[all_ev["venue"].isin(v["skip_venues"])]
        skip[venue] = set(near["start"].dt.tz_localize(None).dt.normalize())
    sh = shapes(counts, nights, cfg, skip)

    vd = pd.read_parquet(REPO_ROOT / s["venue_dist"])
    sm = pd.read_parquet(REPO_ROOT / s["sensor_segment_map"])
    lags = {}
    for venue, v in cfg["venues"].items():
        d = sm.merge(vd[vd["venue"] == venue], on="segment_id")
        for loc, dist in zip(d["location_id"], d["dist_m"]):
            if loc in v["sensors"]:
                lags[(venue, loc)] = dist / s["forecast"]["speed_mps"] / 60
    comp = compare_shapes(sh, cfg, s["forecast"], lags)
    sim = simulated_egress(sh, cfg, s["forecast"], lags)

    out = REPO_ROOT / s["output_dir"] / "event_excess"
    out.mkdir(parents=True, exist_ok=True)
    nights.to_csv(out / "minute_nights.csv", index=False)
    sh.to_parquet(out / "minute_shapes.parquet", index=False)
    comp.to_csv(out / "minute_compare.csv", index=False)
    summarise(comp).to_csv(out / "minute_summary.csv", index=False)
    sim.to_csv(out / "minute_simulated.csv", index=False)
    log.info("%d nights, %d curves -> %s", len(nights), len(comp), out)
    return comp

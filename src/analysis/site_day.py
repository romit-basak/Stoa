"""Normal-day predictions for a served site: every segment, every hour, with checks.

    python -m src.analysis.site_day --site neu_boston --model-uri <release>/portable
        [--out data/simulation/site_day/<site>] [--figures docs/case_studies/<site>]

For each day in `configs/site_days.yaml` this predicts every segment of the site for the 24
hours of the day with the flow model, from the site's built tables and the archive weather
(src/api/features.py builds the features exactly as the API does). It writes:
- `hourly.parquet`: segment_id, day, hour, predicted, lower, upper;
- `top_segments.csv`: the busiest segments by daily total, with their street name (a
  sidewalk takes the name of the nearest named road within 25 m), and the 80% interval of
  each segment's peak hour;
- `hourly_totals.csv`: the site's summed prediction by hour, and the night-to-peak ratio;
- `gated_ranks.csv`: for each gated station, the Spearman rank correlation between the
  predicted flow on segments near its entrance and MBTA gated entries, hour by hour, on the
  typical day of the same type. Entries are people entering a station, not passersby, so
  only the shape is compared, never the level;
- maps of chosen hours (PNG) for the write-up.

Numbers come from the model (CLAUDE.md core rule 1). At a site with no counts they are an
unvalidated transfer, and the model has never seen class-change surges.

Intervals are reported per hour only. Summing hourly 10% and 90% bounds over a day, or over
segments, doesn't give an 80% interval for the sum: it assumes every hour misses on the same
side at once. So the daily and site totals carry the prediction alone, and a top segment
shows its peak hour's bounds.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from src.api import model as model_mod
from src.api.features import SiteTables, build_features
from src.features import counts_hourly as ch
from src.features.common import site_settings
from src.ingest.common import REPO_ROOT

log = logging.getLogger("stoa.analysis.site_day")
ROADS = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "residential",
    "unclassified",
    "primary_link",
    "secondary_link",
    "tertiary_link",
    "trunk_link",
    "living_street",
    "busway",
}


def site_day_config(site: str) -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "site_days.yaml") as f:
        return yaml.safe_load(f)[site]


def predict_day(
    tables: SiteTables,
    model: model_mod.LoadedModel,
    weather: pd.DataFrame,
    day: str,
    variant: str,
    segments: list[str] | None = None,
    hours: list[int] | None = None,
    chunk: int = 1500,
) -> pd.DataFrame:
    """The model's prediction for `segments` (default all) at `hours` (default 0-23)."""
    segments = list(tables.segments.index) if segments is None else segments
    stamps = [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in (hours or range(24))]
    parts = []
    for i in range(0, len(segments), chunk):
        rows, x, _ = build_features(
            tables, segments[i : i + chunk], stamps, weather, variant
        )
        p = model.predict(x)
        parts.append(
            pd.DataFrame(
                {
                    "segment_id": rows["segment_id"].to_numpy(),
                    "day": day,
                    "hour": rows["ts_local"].dt.hour.to_numpy(),
                    "predicted": p["predicted"].to_numpy(),
                    "lower": p["lower"].to_numpy(),
                    "upper": p["upper"].to_numpy(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def street_names(edges: gpd.GeoDataFrame, max_m: float = 25.0) -> pd.Series:
    """Each segment's name, or for an unnamed one the nearest named road within max_m."""
    named = edges[edges["name"].notna() & edges["highway"].isin(ROADS)]
    out = edges.set_index("segment_id")["name"].copy()
    missing = edges[edges["name"].isna()]
    if len(missing) and len(named):
        mids = missing.geometry.interpolate(0.5, normalized=True)
        near = gpd.sjoin_nearest(
            gpd.GeoDataFrame({"segment_id": missing["segment_id"]}, geometry=mids),
            named[["name", "geometry"]],
            how="left",
            max_distance=max_m,
        )
        near = near[~near.index.duplicated()]
        guess = near.set_index("segment_id")["name"]
        out.loc[guess.index] = guess.map(lambda n: f"by {n}" if pd.notna(n) else None)
    return out


def rankable(edges: gpd.GeoDataFrame, min_length_m: float) -> pd.Index:
    """Segments a top list may show: outdoors and at least min_length_m long."""
    indoor = edges["is_indoor"].fillna(False).astype(bool) | edges["highway"].eq(
        "corridor"
    )
    keep = ~indoor & (edges["length_m"] >= min_length_m)
    return pd.Index(edges.loc[keep, "segment_id"])


def in_box(edges: gpd.GeoDataFrame, box: list[float]) -> pd.Index:
    mid = edges.geometry.to_crs(4326).interpolate(0.5, normalized=True)
    inside = (
        (mid.x >= box[0]) & (mid.x <= box[2]) & (mid.y >= box[1]) & (mid.y <= box[3])
    )
    return pd.Index(edges.loc[inside.to_numpy(), "segment_id"])


def top_segments(
    hourly: pd.DataFrame,
    edges: gpd.GeoDataFrame,
    n: int,
    keep: pd.Index | None = None,
) -> pd.DataFrame:
    names = street_names(edges)
    info = edges.set_index("segment_id")[["highway", "footway", "length_m"]]
    if keep is not None:
        hourly = hourly[hourly["segment_id"].isin(keep)]
    rows = []
    for day, g in hourly.groupby("day"):
        tot = g.groupby("segment_id")[["predicted"]].sum()
        peak = g.loc[g.groupby("segment_id")["predicted"].idxmax()].set_index(
            "segment_id"
        )
        top = tot.sort_values("predicted", ascending=False).head(n)
        for rank, (seg, r) in enumerate(top.iterrows(), 1):
            rows.append(
                {
                    "day": day,
                    "rank": rank,
                    "segment_id": seg,
                    "street": names.get(seg),
                    "highway": info.at[seg, "highway"],
                    "footway": info.at[seg, "footway"],
                    "length_m": round(float(info.at[seg, "length_m"]), 1),
                    "daily_predicted": round(float(r["predicted"])),
                    "peak_hour": int(peak.at[seg, "hour"]),
                    "peak_predicted": round(float(peak.at[seg, "predicted"])),
                    "peak_lower": round(float(peak.at[seg, "lower"])),
                    "peak_upper": round(float(peak.at[seg, "upper"])),
                }
            )
    return pd.DataFrame(rows)


def place_segments(
    edges: gpd.GeoDataFrame, site: str, spec: dict[str, Any]
) -> pd.Index:
    """Segments of a plausibility place: a street by name (sidewalks included, optionally
    near an OSM object), or the segments in an OSM polygon."""
    if "polygon" in spec:
        geom = osm_geometry(site, spec["polygon"], edges.crs).buffer(spec["buffer_m"])
        return pd.Index(edges.loc[edges.intersects(geom), "segment_id"])
    names = street_names(edges)
    want = {spec["street"], f"by {spec['street']}"}
    segs = names[names.isin(want)].index
    if "near" in spec:
        pt = osm_geometry(site, spec["near"], edges.crs)
        close = edges[edges.distance(pt) <= spec["radius_m"]]["segment_id"]
        segs = segs.intersection(pd.Index(close))
    return pd.Index(segs)


def osm_geometry(site: str, osm: str, crs: Any):
    """An OSM object's geometry from the site's extract layers (site CRS)."""
    kind, oid = osm.split("/")
    interim = REPO_ROOT / "data" / "interim" / "osm" / site
    for layer in ("green", "transit", "buildings", "pois", "plazas", "ped_areas"):
        path = interim / f"{layer}.parquet"
        if not path.exists():
            continue
        g = gpd.read_parquet(path)
        hit = g[(g["osm_type"] == kind) & (g["osm_id"] == int(oid))]
        if len(hit):
            return hit.to_crs(crs).geometry.union_all()
    raise ValueError(f"{osm} isn't in the {site} extract layers")


def plausibility(
    hourly: pd.DataFrame,
    edges: gpd.GeoDataFrame,
    site: str,
    places: dict[str, Any],
    keep: pd.Index,
) -> pd.DataFrame:
    """Where each place's segments fall in the ranking of daily totals (percentiles)."""
    rows = []
    for day, g in hourly[hourly["segment_id"].isin(keep)].groupby("day"):
        tot = g.groupby("segment_id")["predicted"].sum()
        pct = tot.rank(pct=True) * 100
        for name, spec in places.items():
            segs = place_segments(edges, site, spec).intersection(tot.index)
            if segs.empty:
                continue
            rows.append(
                {
                    "day": day,
                    "place": name,
                    "segments": len(segs),
                    "median_daily_predicted": round(float(tot[segs].median())),
                    "max_daily_predicted": round(float(tot[segs].max())),
                    "median_percentile": round(float(pct[segs].median()), 1),
                    "max_percentile": round(float(pct[segs].max()), 1),
                }
            )
    return pd.DataFrame(rows)


def hourly_totals(hourly: pd.DataFrame, night_hours: list[int]) -> pd.DataFrame:
    """The site's summed prediction by hour. Bounds aren't summed (see the module notes)."""
    tot = hourly.groupby(["day", "hour"])[["predicted"]].sum().reset_index()
    peak = tot.groupby("day")["predicted"].transform("max")
    tot["share_of_peak"] = tot["predicted"] / peak
    tot["is_night"] = tot["hour"].isin(night_hours)
    return tot


def entrance_point(site: str, osm: str, crs: Any, radius_m: float = 150.0):
    """The station's mapped entrance nearest its own point (within radius_m), else the point."""
    interim = REPO_ROOT / "data" / "interim" / "osm" / site
    kind, oid = osm.split("/")
    t = gpd.read_parquet(interim / "transit.parquet").to_crs(crs)
    st = t[(t["osm_type"] == kind) & (t["osm_id"] == int(oid))]
    if st.empty:
        raise ValueError(f"{osm} isn't in the transit layer")
    pt = st.geometry.iloc[0].representative_point()
    e = gpd.read_parquet(interim / "entrances.parquet").to_crs(crs)
    e = e[e["kind"] == "station"]
    d = e.distance(pt)
    return e.geometry[d.idxmin()] if len(e) and d.min() <= radius_m else pt


def gated_profile(entries: pd.DataFrame, station: str, days: list[str]) -> pd.DataFrame:
    """Median gated entries per clock hour, for weekdays and Saturdays in the date range."""
    e = entries[entries["station_name"] == station].copy()
    t = pd.to_datetime(e["period_start_local"])
    e["date"] = t.dt.normalize()
    e["hour"] = t.dt.hour
    e = e[(e["date"] >= days[0]) & (e["date"] <= days[1])]
    per = e.groupby(["date", "hour"])["gated_entries"].sum().reset_index()
    wd = per["date"].dt.dayofweek
    per["day_type"] = np.where(wd < 5, "weekday", np.where(wd == 5, "saturday", "x"))
    per = per[per["day_type"] != "x"]
    return per.groupby(["day_type", "hour"])["gated_entries"].median().reset_index()


def gated_ranks(
    hourly: pd.DataFrame,
    edges: gpd.GeoDataFrame,
    site: str,
    cfg: dict[str, Any],
    day_types: dict[str, str],
) -> pd.DataFrame:
    path = REPO_ROOT / "data" / "raw" / "mbta_gated" / "gated_entries.parquet"
    if not path.exists():
        log.warning("no MBTA gated entries (run src.ingest.mbta_gated); skipped")
        return pd.DataFrame()
    entries = pd.read_parquet(path)
    rows = []
    for station, osm in cfg["gated_stations"].items():
        pt = entrance_point(site, osm, edges.crs)
        near = edges[edges.distance(pt) <= cfg["station_radius_m"]]["segment_id"]
        prof = gated_profile(entries, station, cfg["mbta_days"])
        for day, g in hourly[hourly["segment_id"].isin(near)].groupby("day"):
            pred = g.groupby("hour")["predicted"].sum()
            obs = prof[prof["day_type"] == day_types[day]].set_index("hour")[
                "gated_entries"
            ]
            both = pd.concat([pred, obs], axis=1, keys=["pred", "obs"]).dropna()
            rho = spearmanr(both["pred"], both["obs"]).statistic
            rows.append(
                {
                    "station": station,
                    "day": day,
                    "day_type": day_types[day],
                    "segments_within_m": cfg["station_radius_m"],
                    "segments": int(near.size),
                    "hours_compared": len(both),
                    "spearman_hourly": round(float(rho), 3),
                    "pred_peak_hour": int(pred.idxmax()),
                    "entries_peak_hour": int(obs.idxmax()),
                }
            )
    return pd.DataFrame(rows)


def draw_maps(
    hourly: pd.DataFrame,
    edges: gpd.GeoDataFrame,
    days: dict[str, str],
    hours: list[int],
    dest: Path,
    site: str,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    dest.mkdir(parents=True, exist_ok=True)
    out = []
    vmax = float(hourly["predicted"].max())
    norm = LogNorm(vmin=5, vmax=max(vmax, 10))
    cols = 2
    rows = int(np.ceil(len(hours) / cols))
    for label, day in days.items():
        fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.2 * rows))
        for ax in np.ravel(axes)[len(hours) :]:
            ax.set_axis_off()
        for ax, h in zip(np.ravel(axes), hours):
            v = hourly[(hourly["day"] == day) & (hourly["hour"] == h)]
            g = edges.merge(v, on="segment_id").sort_values("predicted")
            g.plot(
                ax=ax,
                column="predicted",
                cmap="viridis",
                norm=norm,
                linewidth=0.3 + 2.2 * norm(g["predicted"].clip(5)) ** 2,
            )
            ax.set_title(f"{h:02d}:00", fontsize=10)
            ax.set_axis_off()
        sm = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
        fig.colorbar(
            sm, ax=axes, shrink=0.7, label="predicted pedestrians per hour (log scale)"
        )
        fig.suptitle(
            f"{site}: {label.replace('_', ' ')} {day}, portable model "
            "(unvalidated transfer; planning guidance)",
            fontsize=11,
        )
        path = dest / f"normal_day_{label}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        out.append(path)
    return out


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", default=None, help="folder for the PNG maps")
    args = ap.parse_args()

    cfg = site_day_config(args.site)
    variant = cfg["variant"]
    tables = SiteTables.load(args.site)
    model = model_mod.load(variant, args.model_uri)
    weather = ch.read_weather(REPO_ROOT / "data" / "raw" / "weather", args.site)
    crs = site_settings(args.site).crs
    edges = gpd.read_parquet(
        REPO_ROOT / "data" / "interim" / "osm" / args.site / "graph" / "edges.parquet"
    ).to_crs(crs)

    days = cfg["days"]
    hourly = pd.concat(
        [predict_day(tables, model, weather, d, variant) for d in days.values()],
        ignore_index=True,
    )
    day_types = {
        d: ("saturday" if pd.Timestamp(d).dayofweek == 5 else "weekday")
        for d in days.values()
    }
    dest = Path(args.out or REPO_ROOT / "data" / "simulation" / "site_day" / args.site)
    dest.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(dest / "hourly.parquet", index=False)
    keep = rankable(edges, cfg.get("min_length_m", 0))
    top = top_segments(hourly, edges, cfg["top_n"], keep)
    top.to_csv(dest / "top_segments.csv", index=False)
    if "campus_box" in cfg:
        campus = keep.intersection(in_box(edges, cfg["campus_box"]))
        top_segments(hourly, edges, cfg["top_n"], campus).to_csv(
            dest / "top_segments_campus.csv", index=False
        )
    plaus = plausibility(hourly, edges, args.site, cfg.get("plausibility", {}), keep)
    plaus.to_csv(dest / "plausibility.csv", index=False)
    tot = hourly_totals(hourly, cfg["night_hours"])
    tot.to_csv(dest / "hourly_totals.csv", index=False)
    ranks = gated_ranks(hourly, edges, args.site, cfg, day_types)
    ranks.to_csv(dest / "gated_ranks.csv", index=False)
    figs = []
    if args.figures:
        figs = draw_maps(
            hourly, edges, days, cfg["map_hours"], Path(args.figures), args.site
        )
    summary = {
        "site": args.site,
        "model": model.label,
        "variant": variant,
        "days": days,
        "segments": int(hourly["segment_id"].nunique()),
        "night_to_peak": {
            d: round(
                float(g.loc[g["is_night"], "predicted"].mean() / g["predicted"].max()),
                3,
            )
            for d, g in tot.groupby("day")
        },
        "peak_hour": {
            d: int(g.loc[g["predicted"].idxmax(), "hour"])
            for d, g in tot.groupby("day")
        },
        "figures": [str(p) for p in figs],
        "caveat": (
            "Unvalidated transfer: no pedestrian counts exist at this site. "
            "Class-change surges are not captured."
        ),
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log.info("wrote %s", dest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

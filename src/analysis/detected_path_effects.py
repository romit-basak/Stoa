"""Before and after one detected path: the flow model's prediction near each candidate, alone.

    python -m src.analysis.detected_path_effects --site neu_boston \
        --model-uri <release>/portable --candidates seg-... seg-... seg-... \
        [--day 2026-09-15] [--radius-m 200] [--out docs/models/segmentation]

Each candidate is a path that segmentation found in aerial imagery and OSM doesn't have
(src/models/segmentation vectorize, `<processed>/detected_paths.parquet`). This applies one
candidate at a time as an `add_path` scenario edit (src/scenarios/closures.py), exactly as the
agent would after a planner confirmed it, and predicts the 24 hours of `day` on the new path
and on every stored segment within `radius_m` of it, before and after. Predictions come from
the agent's runtime (src/agents/runtime.py FlowRuntime): the API's features, the archive
weather, and trips conserved around the edit (configs/agents.yaml `closures`); the model's
own edited prediction, before that scaling, is reported beside it.

Writes, in `out`:
- `detected_path_effects.csv`: one row per candidate: how its ends join, the new path's
  daily total and peak hour, and the neighbours' daily total before and after;
- `detected_path_neighbours.csv`: per candidate, the neighbours whose daily total moved
  most (a segment the path's end split is compared through its pieces' length-weighted
  mean);
- `detected_path_effects.png`: maps of the change around each candidate.

Numbers come from the model (CLAUDE.md core rule 1). At a site with no counts they are an
unvalidated transfer: the model was trained in Melbourne, never saw a detected path, and
doesn't capture class-change surges on a campus. The candidates themselves were checked only
by eye on the imagery (docs/models/segmentation.md, "Candidates and the visual audit").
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

from src.ingest.common import REPO_ROOT

log = logging.getLogger("stoa.analysis.detected_path_effects")
REF = "path-1"
CAVEAT = (
    "Unvalidated transfer: the portable model was trained at another site and there are "
    "no pedestrian counts at this one. The model never saw a detected path in training, "
    "class-change surges are not captured, and each candidate was checked only by eye on "
    "the imagery. Planning guidance, not a measured effect."
)


def neighbours(
    edges: gpd.GeoDataFrame, line: Any, radius_m: float, served: pd.Index
) -> list[str]:
    """Stored, served segments within radius_m (straight line) of the path."""
    near = edges[edges.distance(line) <= radius_m]
    return [s for s in near["segment_id"] if s in served]


def daily(pred: pd.DataFrame) -> pd.Series:
    return pred.groupby("segment_id")["predicted"].sum()


def compare(
    before: pd.DataFrame,
    after: pd.DataFrame,
    ids: list[str],
    leaves: dict[str, list[str]],
    lengths: pd.Series,
) -> pd.DataFrame:
    """Daily totals per neighbour, before and after. A segment the path split is compared
    through its open pieces' mean, weighted by length (each piece carries the people walking
    that stretch, so their sum would count a walker twice)."""
    b, a = daily(before), daily(after)
    rows = []
    for s in ids:
        parts = [p for p in leaves.get(s, [s]) if p in a.index]
        if not parts:
            continue
        w = lengths.reindex(parts).fillna(1.0).to_numpy()
        rows.append(
            {
                "segment_id": s,
                "split": s in leaves,
                "before": float(b.get(s, np.nan)),
                "after": float(np.average(a.loc[parts].to_numpy(), weights=w)),
            }
        )
    out = pd.DataFrame(rows)
    out["change"] = out["after"] - out["before"]
    out["change_pct"] = 100.0 * out["change"] / out["before"]
    return out


def peak(pred: pd.DataFrame, ids: list[str] | None = None) -> tuple[int, float]:
    """The busiest hour of the summed prediction over `ids` (default all), and its total."""
    p = pred if ids is None else pred[pred["segment_id"].isin(ids)]
    h = p.groupby(pd.to_datetime(p["hour"]).dt.hour)["predicted"].sum()
    return int(h.idxmax()), float(h.max())


def end_text(e: dict[str, Any]) -> str:
    if e["joins"] is None:
        return "dead end"
    return f"{e['joins_label']}{' (split)' if e['split'] else ''}, {e['gap_m']:.0f} m"


def run_candidate(
    rt: Any,
    edges: gpd.GeoDataFrame,
    candidate_id: str,
    hours: list[pd.Timestamp],
    radius_m: float,
) -> tuple[dict[str, Any], pd.DataFrame, gpd.GeoDataFrame]:
    """One candidate applied alone: its summary row, its neighbours' changes, and the
    geometries to map (neighbours and new segments, site CRS)."""
    from src.agents.runtime import new_in_graph, with_new_segments
    from src.agents.scenario import NetworkEdit

    line = rt.detected_line(candidate_id)
    edit = NetworkEdit(
        kind="add_path",
        line=tuple(line),
        ref=REF,
        label=f"detected path {candidate_id}",
        candidate_id=candidate_id,
    )
    prev = rt.path_preview([], line, REF)
    state = rt.network_state([edit])
    path_geom = state.added.set_index("segment_id").geometry[REF]
    ids = neighbours(edges, path_geom, radius_m, rt.tables.segments.index)
    edited = rt.edited_tables([edit])
    after_ids = with_new_segments(edited, ids)
    before = rt.predict([], ids, hours)
    after = rt.predict([edit], ids, hours)  # trips conserved, as the agent shows it
    model_after = rt._predict(edited, after_ids, hours)  # the model's own, unscaled
    leaves = {s: state.leaves(s) for s in ids if s in state.split}
    lengths = pd.concat(
        [
            edges.set_index("segment_id")["length_m"],
            state.added.set_index("segment_id")["length_m"],
        ]
    )
    cmp = compare(before, after, ids, leaves, lengths)
    cmp_model = compare(before, model_after, ids, leaves, lengths)
    cmp["change_pct_model"] = (
        cmp_model.set_index("segment_id")
        .loc[cmp["segment_id"], "change_pct"]
        .to_numpy()
    )
    cmp["label"] = [rt.segment_label(s) for s in cmp["segment_id"]]
    path_pred = after[after["segment_id"] == REF]
    path_model = model_after[model_after["segment_id"] == REF]
    ph, pv = peak(path_pred)
    nb_before, nb_after = cmp["before"].sum(), cmp["after"].sum()
    nb_model = (cmp["before"] * (1 + cmp["change_pct_model"] / 100)).sum()
    hb, _ = peak(before)
    gainer = cmp.loc[cmp["change_pct"].idxmax()]
    loser = cmp.loc[cmp["change_pct"].idxmin()]
    a, b = prev["ends"]
    row = {
        "candidate_id": candidate_id,
        "length_m": round(prev["length_m"], 1),
        "first_end": end_text(a),
        "last_end": end_text(b),
        "path_daily": round(float(path_pred["predicted"].sum()), 1),
        "path_daily_model": round(float(path_model["predicted"].sum()), 1),
        "path_peak_hour": ph,
        "path_peak": round(pv, 1),
        "neighbours": len(cmp),
        "neighbours_daily_before": round(nb_before, 0),
        "neighbours_daily_after": round(nb_after, 0),
        "neighbours_change_pct": round(100 * (nb_after / nb_before - 1), 2),
        "neighbours_change_pct_model": round(100 * (nb_model / nb_before - 1), 2),
        "neighbours_peak_hour_before": hb,
        "neighbours_peak_hour_after": peak(after, [s for s in after_ids if s != REF])[
            0
        ],
        "median_abs_change_pct": round(float(cmp["change_pct"].abs().median()), 2),
        "most_gained": f"{gainer['label']} ({gainer['change_pct']:+.1f}%)",
        "most_lost": f"{loser['label']} ({loser['change_pct']:+.1f}%)",
        "new_segments": len(new_in_graph(edited)),
        "features_changed": int(edited.changed["segment_id"].nunique()),
    }
    geo = gpd.GeoDataFrame(
        cmp.merge(edges[["segment_id", "geometry"]], on="segment_id"),
        geometry="geometry",
        crs=edges.crs,
    )
    geo = pd.concat(
        [
            geo,
            gpd.GeoDataFrame(
                {"segment_id": [REF], "change_pct": [np.nan], "new": [True]},
                geometry=[path_geom],
                crs=edges.crs,
            ),
        ],
        ignore_index=True,
    )
    cmp.insert(0, "candidate_id", candidate_id)
    log.info("%s: %s", candidate_id, json.dumps(row))
    return row, cmp, geo


def draw(geos: dict[str, gpd.GeoDataFrame], day: str, dest: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    n = len(geos)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    lim = max(
        5.0,
        float(
            np.nanpercentile(
                np.abs(pd.concat([g["change_pct"] for g in geos.values()])), 98
            )
        ),
    )
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    for ax, (cid, g) in zip(axes, geos.items()):
        old = g[g["new"] != True]  # noqa: E712 (NaN for stored segments)
        old.plot(
            ax=ax,
            column="change_pct",
            cmap="RdBu_r",
            norm=norm,
            linewidth=1.6,
        )
        g[g["new"] == True].plot(  # noqa: E712
            ax=ax, color="black", linewidth=2.6, linestyle="--"
        )
        ax.set_title(cid, fontsize=10)
        ax.set_axis_off()
        ax.set_aspect("equal")
    for ax in axes[n:]:
        ax.set_axis_off()
    sm = plt.cm.ScalarMappable(norm=norm, cmap="RdBu_r")
    fig.colorbar(
        sm,
        ax=axes.tolist(),
        shrink=0.6,
        label="change in predicted daily passersby (%), trips conserved",
    )
    fig.suptitle(
        f"One detected path added at a time (dashed), {day}: portable model, "
        "unvalidated transfer; planning guidance",
        fontsize=11,
    )
    path = dest / "detected_path_effects.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument(
        "--day", default=None, help="default: the site's teaching_tuesday (site_days)"
    )
    ap.add_argument("--radius-m", type=float, default=200.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from src.agents.runtime import FlowRuntime
    from src.analysis.site_day import site_day_config
    from src.api import model as model_mod
    from src.api.features import SiteTables

    cfg = site_day_config(args.site)
    variant = cfg["variant"]
    day = args.day or cfg["days"]["teaching_tuesday"]
    tables = SiteTables.load(args.site)
    rt = FlowRuntime(tables, model_mod.load(variant, args.model_uri), variant)
    edges = rt._graph_edges()
    hours = [pd.Timestamp(day) + pd.Timedelta(hours=h) for h in range(24)]
    dest = Path(args.out or REPO_ROOT / "data" / "analysis" / "detected_path_effects")
    dest.mkdir(parents=True, exist_ok=True)

    rows, tops, geos = [], [], {}
    for cid in args.candidates:
        row, cmp, geo = run_candidate(rt, edges, cid, hours, args.radius_m)
        rows.append(row)
        geos[cid] = geo
        cmp = cmp.reindex(cmp["change_pct"].abs().sort_values(ascending=False).index)
        tops.append(cmp.head(8))
    summary = pd.DataFrame(rows)
    summary.to_csv(dest / "detected_path_effects.csv", index=False)
    top = pd.concat(tops, ignore_index=True)
    for c in ("before", "after", "change"):
        top[c] = top[c].round(1)
    for c in ("change_pct", "change_pct_model"):
        top[c] = top[c].round(2)
    top[
        [
            "candidate_id",
            "segment_id",
            "label",
            "split",
            "before",
            "after",
            "change",
            "change_pct",
            "change_pct_model",
        ]
    ].to_csv(dest / "detected_path_neighbours.csv", index=False)
    fig = draw(geos, day, dest)
    meta = {
        "site": args.site,
        "model": rt.model_label,
        "variant": variant,
        "day": day,
        "radius_m": args.radius_m,
        "candidates": args.candidates,
        "figure": fig.name,
        "caveat": CAVEAT,
    }
    (dest / "detected_path_effects.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

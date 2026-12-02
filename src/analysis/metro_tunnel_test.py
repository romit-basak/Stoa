"""The Metro Tunnel test: does a planner's statement about the opening improve predictions?

Usage: python -m src.analysis.metro_tunnel_test --release DIR [--oof-dirs DIR ...]

CLAUDE.md, Evaluation: "enter the Metro Tunnel opening as a planner statement and check
whether post-opening predictions improve". The tunnel opened on 2025-11-30 with stations at
State Library and Town Hall on Swanston Street, and at Parkville near the University of
Melbourne edge (sensors 42-44 on Swanston St).

The statement goes through the real objects: an `AdjustmentExtraction` validated against the
statement's text (as the intake model's output would be), an `AdjustmentSpec` with its places
confirmed on the segments of the test's sensors, then each strength, applied by the runtime's
own code (src/agents/adjust.py apply).

Sensors (configs/analysis.yaml metro_tunnel_test; src/analysis/adjustment_effects.py
tunnel_sensors): those within `adjusted_radius_m` walk of a Metro Tunnel station and the
UniMelb-edge holdout precinct are adjusted; the others within `control_radius_m` are controls
and must come out unchanged. The effect table was derived without any of them and without any
hour from the opening on.

Base predictions never saw the scored sensors' counts:
- station and control sensors: the flow model's out-of-fold predictions (location-held-out
  folds), one set per training seed;
- UniMelb edge: the champion models of a published release. The holdout precincts are in no
  fold, so the champion never trained on them.

Each is scored on the hours from the opening, uncalibrated and calibrated (each sensor scaled
to its counts over the `calibration_days` before the opening, so only what changed at the
opening is left to explain). A placebo repeats the calibrated test a year earlier, when nothing
opened, to show what the same adjustment does where the statement isn't true.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.adjustment_effects import (
    load_analysis_config,
    load_oof,
    opening,
    sensor_table,
    site_paths,
    tunnel_sensors,
)
from src.ingest.common import REPO_ROOT, setup_logging

log = logging.getLogger(__name__)

STRENGTHS = ("none", "slight", "moderate", "strong")


def site() -> str:
    """The training site, from configs/analysis.yaml (adjustment_effects.site)."""
    return load_analysis_config()["adjustment_effects"]["site"]


# --------------------------------------------------------------------------------------------
# The statement, through the real objects
# --------------------------------------------------------------------------------------------


def statement_spec(tcfg: dict[str, Any], segments: list[list[str]]):
    """The validated extraction and the spec with its places confirmed (no strength yet).

    `segments` lists, per place in `tcfg["places"]`, the segments the user confirms.
    """
    from src.agents.adjustment_spec import AdjustmentExtraction, AdjustmentSpec
    from src.agents.places import ConfirmedPlace

    text = tcfg["statement"]

    def u(value: Any, evidence: str) -> dict[str, Any]:
        return {"value": value, "source": "user_text", "evidence": evidence}

    raw = {
        "statement": text,
        "places": [
            u({"mention": p["mention"], "kind": p["kind"]}, p["mention"])
            for p in tcfg["places"]
        ],
        "direction": u("more", tcfg["direction_evidence"]),
    }
    ex = AdjustmentExtraction.model_validate(raw, context={"text": text})
    spec = AdjustmentSpec.from_extraction(ex, site(), text)
    for i, (p, segs) in enumerate(zip(tcfg["places"], segments)):
        spec = spec.confirm(
            i, ConfirmedPlace(label=p["mention"], segment_ids=tuple(segs))
        )
    return ex, spec


# --------------------------------------------------------------------------------------------
# Scoring (pure functions)
# --------------------------------------------------------------------------------------------


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """log MAE (log1p counts), WAPE and bias (predicted total over counted, minus one)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "log_mae": float(np.mean(np.abs(np.log1p(y) - np.log1p(p)))),
        "wape": float(np.abs(y - p).sum() / y.sum()),
        "bias": float(p.sum() / y.sum() - 1),
        "hours": len(y),
    }


def calibration_scales(
    rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, min_hours: int
) -> pd.Series:
    """Per sensor: counted over predicted total in [start, end); sensors with fewer than
    min_hours there are left out."""
    w = rows[(rows["ts_utc"] >= start) & (rows["ts_utc"] < end)]
    g = w.groupby("location_id").agg(y=("y", "sum"), p=("pred", "sum"), n=("y", "size"))
    g = g[(g["n"] >= min_hours) & (g["p"] > 0)]
    return g["y"] / g["p"]


def adjusted_rows(
    rows: pd.DataFrame, ctx: pd.DataFrame, spec, strength: str, table: dict[str, Any]
) -> pd.DataFrame:
    """The base and adjusted predictions per row, applied with the runtime's code."""
    from src.agents.adjust import apply

    pred = pd.DataFrame(
        {
            "segment_id": rows["segment_id"].to_numpy(),
            "hour": rows["hour"].to_numpy(),
            "predicted": rows["base"].to_numpy(),
            "lower": rows["base"].to_numpy(),
            "upper": rows["base"].to_numpy(),
        }
    )
    if strength == "none":
        return pred.assign(adjusted=pred["predicted"])
    return apply(pred, ctx, [spec.with_strength(strength)], table=table)


def score_window(
    rows: pd.DataFrame,
    ctx: pd.DataFrame,
    spec,
    table: dict[str, Any],
    anchor: pd.Timestamp,
    tcfg: dict[str, Any],
    calibrated: bool,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Scores per group and strength on [anchor, anchor + test_days), and per sensor."""
    cal = pd.Timedelta(days=tcfg["calibration_days"])
    test = rows[
        (rows["ts_utc"] >= anchor)
        & (rows["ts_utc"] < anchor + pd.Timedelta(days=tcfg["test_days"]))
    ].copy()
    if calibrated:
        scale = calibration_scales(rows, anchor - cal, anchor, tcfg["min_cal_hours"])
        test = test[test["location_id"].isin(scale.index)]
        test["base"] = test["pred"] * test["location_id"].map(scale).to_numpy()
    else:
        test["base"] = test["pred"]
    out, per_sensor = [], []
    for strength in STRENGTHS:
        adj = adjusted_rows(test, ctx, spec, strength, table)
        test["adjusted"] = adj["adjusted"].to_numpy()
        for group, g in test.groupby("group"):
            changed = float(np.abs(g["adjusted"] - g["base"]).max())
            out.append(
                {"group": group, "strength": strength, "max_change": changed}
                | scores(g["y"], g["adjusted"])
                | {"sensors": int(g["location_id"].nunique())}
            )
        for (group, lid), g in test.groupby(["group", "location_id"]):
            per_sensor.append(
                {"group": group, "location_id": lid, "strength": strength}
                | scores(g["y"], g["adjusted"])
            )
    return out, pd.DataFrame(per_sensor)


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------


def hourly_info(sensors: list[int]) -> pd.DataFrame:
    """ts_local, segment and the hour context columns for the sensors' rows."""
    return pd.read_parquet(
        site_paths(site())["features"] / "counts_hourly.parquet",
        columns=[
            "location_id",
            "ts_utc",
            "ts_local",
            "segment_id",
            "sun_elevation_deg",
            "wx_precipitation",
            "wx_temperature_2m",
        ],
        filters=[("location_id", "in", sensors)],
    )


def hour_context(info: pd.DataFrame) -> pd.DataFrame:
    """The adjust module's hour context, indexed by naive local hour."""
    h = info.assign(hour=info["ts_local"].dt.tz_localize(None))
    ctx = h.groupby("hour")[
        ["sun_elevation_deg", "wx_precipitation", "wx_temperature_2m"]
    ].first()
    return ctx.rename(
        columns={
            "wx_precipitation": "precipitation_mm",
            "wx_temperature_2m": "temperature_c",
        }
    )


def champion_predictions(
    release: Path, variant: str, sensors: list[int]
) -> tuple[pd.DataFrame, str]:
    """A published release's model on the given sensors' eligible rows (built as the training
    frame builds them), and the model's label."""
    from src.api import model as model_mod
    from src.features import training_frame as tf
    from src.features.counts_hourly import load_features_config
    from src.ingest.common import load_config

    m = model_mod.load(variant, str(release / variant))
    data_cfg, fcfg = load_config(), load_features_config()
    row_cols = tf.row_features(variant)
    keep = [
        "location_id",
        "ts_utc",
        "ts_local",
        "date_local",
        "pedestriancount",
        "has_location",
        "location_type",
        "suspect_outage_zero",
        "needs_review",
        "post_metro_tunnel",
        "sun_elevation_deg",
        "sun_azimuth_deg",
    ]
    hourly = pd.read_parquet(
        site_paths(site())["features"] / "counts_hourly.parquet",
        columns=list(dict.fromkeys(keep + row_cols)),
        filters=[("location_id", "in", sensors)],
    )
    hourly = hourly.iloc[tf.eligible(hourly)].reset_index(drop=True)
    hourly = tf.add_derived(hourly, site(), data_cfg, fcfg)
    osm = tf.sensor_features(
        pd.read_parquet(site_paths(site())["features"] / "sensor_osm_features.parquet"),
        variant,
    )
    frame = tf.Frame(
        hourly,
        osm,
        row_cols + tf.derived_features(variant),
        fcfg["built_form"]["max_distance_m"],
    )
    x = pd.DataFrame(frame.matrix(), columns=frame.columns)
    pred = m.predict(x)["predicted"].to_numpy()
    out = pd.DataFrame(
        {
            "location_id": hourly["location_id"].to_numpy(),
            "ts_utc": hourly["ts_utc"].to_numpy(),
            "y": hourly["pedestriancount"].to_numpy(dtype=float),
            "pred": pred,
        }
    )
    return out, m.label


# --------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------


def run(
    oof_dirs: list[Path],
    release: Path,
    tcfg: dict[str, Any],
    variants: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    from src.agents.adjust import effects_table

    table = effects_table()
    if table is None:
        raise SystemExit(
            "configs/agents.yaml has no effect table: run "
            "python -m src.analysis.adjustment_effects --write-config first"
        )
    sensors = sensor_table(site())
    test = tunnel_sensors(sensors, tcfg)
    holdout = [
        x for x in test["adjusted"] if str(sensors.loc[x, "holdout"]) not in ("", "nan")
    ]
    stations = [x for x in test["adjusted"] if x not in holdout]
    group = {x: "stations" for x in stations} | {x: "unimelb_edge" for x in holdout}
    group |= {x: "control" for x in test["control"]}
    seg = sensors["segment_id"]
    ex, spec = statement_spec(
        tcfg,
        [
            sorted({seg[x] for x in stations}),
            sorted({seg[x] for x in holdout}),
        ],
    )
    info = hourly_info(sorted(group))
    ctx = hour_context(info)
    keys = info[["location_id", "ts_utc", "ts_local", "segment_id"]]
    opened = opening(site())
    anchors = {
        "opening": opened,
        "placebo_year_before": opened - pd.Timedelta(days=tcfg["test_days"]),
    }
    results, per_sensor, models = [], [], {}
    for variant in variants:
        hold, label = champion_predictions(release, variant, holdout)
        models[variant] = {"unimelb_edge": label, "stations_and_controls": []}
        for d in oof_dirs:
            oof, meta = load_oof(d, variant)
            models[variant]["stations_and_controls"].append(
                f"{meta['model']} out-of-fold, run {meta['run_id']} ({meta['plan']})"
            )
            near = oof[oof["location_id"].isin(stations + test["control"])]
            end = oof["ts_utc"].max()
            rows = pd.concat([near, hold[hold["ts_utc"] <= end]], ignore_index=True)
            rows = rows.merge(keys, on=["location_id", "ts_utc"], how="inner")
            rows["hour"] = rows["ts_local"].dt.tz_localize(None)
            rows["group"] = rows["location_id"].map(group)
            for window, anchor in anchors.items():
                for calibrated in (False, True):
                    res, ps = score_window(
                        rows, ctx, spec, table, anchor, tcfg, calibrated
                    )
                    tag = {
                        "variant": variant,
                        "run": meta["run_id"],
                        "window": window,
                        "calibrated": calibrated,
                    }
                    results += [tag | r for r in res]
                    per_sensor.append(ps.assign(**tag))
            log.info("%s %s done", variant, meta["run_id"])
    res = pd.DataFrame(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "results.csv", index=False)
    pd.concat(per_sensor).to_csv(out_dir / "per_sensor.csv", index=False)
    keys_ = ["variant", "window", "calibrated", "group", "strength"]
    mean = (
        res.groupby(keys_, sort=False)[["log_mae", "wape", "bias", "max_change"]]
        .agg(["mean", "min", "max"])
        .round(4)
    )
    mean.columns = ["_".join(c) for c in mean.columns]
    mean = mean.reset_index()
    mean.to_csv(out_dir / "summary.csv", index=False)
    base = mean[mean["strength"] == "none"]
    # What a statement would have had to multiply by to remove each group's bias.
    needed = [
        {
            "variant": r.variant,
            "window": r.window,
            "calibrated": bool(r.calibrated),
            "group": r.group,
            "multiplier": round(1 / (1 + r.bias_mean), 3),
        }
        for r in base.itertuples()
    ]
    summary = {
        "statement": spec.statement,
        "needed_multiplier": needed,
        "extraction": ex.model_dump(mode="json"),
        "places": [
            {
                "mention": p.value.query.mention,
                "segments": p.value.confirmed.segment_ids,
            }
            for p in spec.places
        ],
        "sensors": {
            "stations": stations,
            "unimelb_edge": holdout,
            "control": test["control"],
        },
        "effects": table,
        "models": models,
        "anchors": {k: str(v) for k, v in anchors.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", help="published release folder (rich/, portable/)")
    ap.add_argument(
        "--oof-dirs", nargs="+", help="training output folders, one per seed"
    )
    ap.add_argument("--variants", nargs="+", default=["rich", "portable"])
    args = ap.parse_args()
    setup_logging()
    acfg = load_analysis_config()
    tcfg = acfg["metro_tunnel_test"]
    dirs = [
        p if p.is_absolute() else REPO_ROOT / p
        for p in map(Path, args.oof_dirs or acfg["adjustment_effects"]["oof_dirs"])
    ]
    release = Path(args.release or tcfg["release"])
    release = release if release.is_absolute() else REPO_ROOT / release
    run(dirs, release, tcfg, args.variants, REPO_ROOT / tcfg["output_dir"])


if __name__ == "__main__":
    main()

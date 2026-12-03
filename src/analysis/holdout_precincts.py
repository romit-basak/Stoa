"""Break down the champions' scores on the holdout precincts (docs/models/holdout_precincts.md).

Usage: python -m src.analysis.holdout_precincts [--release DIR] [--variant rich|portable|both]
       [--out DIR]

`select` scores the holdout precincts once per training run and logs the averages
(`selection/holdout_precincts.csv`). This script reruns that scoring on the local training
frame for a registered model and adds what the averages hide:
- the score for every choice of calibration sensor, so the spread over that choice shows;
- each sensor's uncalibrated error and the share of its predictions over or under its counts;
- the 80% interval coverage per precinct;
- the UniMelb edge sensors before and after the Metro Tunnel opening;
- the Space Syntax baseline, fitted on the same rows as the final model, on the same hours.

The scoring is the repo's own: `select.holdout_scores` and `select.holdout_coverage` give the
tables `select` logs, and `per_choice` repeats the loop in `holdout_scores` while keeping each
choice. One rule differs: `per_choice` calibrates each part on the chosen sensors' first
calibration days within that part, so the UniMelb edge after the Metro Tunnel opening is
calibrated on its first post-opening days. `holdout_scores` takes each sensor's first days
overall, which for that part are all before the opening, so it leaves the part uncalibrated
(scale 1). The same change to `select.holdout_scores` is held on its own branch
(romit/holdout-calibration-select) because editing select.py starts a retrain. Until it
merges, `run` checks that the means of `per_choice` equal `holdout_scores` on the parts where
the two rules agree, and writes the table from `per_choice`.

The model comes from a release folder (`<DIR>/<variant>/model`, an MLflow pyfunc model as the
API downloads it) or, without --release, from `models:/stoa-flow-<variant>@champion`.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingest.common import REPO_ROOT, setup_logging
from src.models.flow import baselines, candidates, select
from src.models.flow import data as flow_data
from src.models.flow.bundle import FlowBundle, widen
from src.models.flow.data import Data, calibration_window
from src.models.flow.evaluate import coverage, score, scored_mask

DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "analysis" / "holdout_precincts"


class Fixed:
    """Stands in for a model whose predictions are already known.

    `candidates.predict` calls `predict` on consecutive chunks of rows, so handing the
    predictions back in order lets `select.holdout_scores` score a baseline or a cached run.
    """

    def __init__(self, pred: np.ndarray):
        self.pred = np.asarray(pred)
        self.at = 0

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = self.pred[self.at : self.at + len(x)]
        self.at += len(x)
        return out


def named_rows(data: Data) -> np.ndarray:
    """Rows of the holdout precincts' own sensors (not the folds' buffer neighbours)."""
    return np.flatnonzero((data.holdout != "") & (data.holdout != "neighbour"))


def parts(name: str, in_p: np.ndarray, post: np.ndarray) -> dict[str, np.ndarray]:
    """The periods each precinct is scored on, as in `select.holdout_scores`."""
    if name == "unimelb_edge":
        return {"pre_metro_tunnel": in_p & ~post, "post_metro_tunnel": in_p & post}
    return {"all": in_p}


def part_window(
    sensors: np.ndarray, ts: pd.Series, mask: np.ndarray, calibration_days: float
) -> np.ndarray:
    """True for each sensor's first `calibration_days` of rows within `mask` (one part)."""
    out = np.zeros(len(mask), dtype=bool)
    out[mask] = calibration_window(sensors[mask], ts[mask], calibration_days)
    return out


def agreeing_parts(data: Data, calibration_days: float) -> set[tuple[str, str]]:
    """The (precinct, period) parts where `per_choice` and `select.holdout_scores` calibrate
    on the same rows: those whose sensors' first days within the part are their first days
    overall. The UniMelb edge after the opening is the part where they differ."""
    idx = named_rows(data)
    sensors, precinct, ts = data.sensors[idx], data.holdout[idx], data.ts.iloc[idx]
    window = calibration_window(sensors, ts, calibration_days)
    post = data.frame.hourly["post_metro_tunnel"].to_numpy(dtype=bool)[idx]
    same = set()
    for name in sorted(set(precinct)):
        for part, mask in parts(name, precinct == name, post).items():
            cal = part_window(sensors, ts, mask, calibration_days)
            if np.array_equal(cal, mask & window):
                same.add((name, part))
    return same


def per_choice(data: Data, pred: np.ndarray, calibration_days: float) -> pd.DataFrame:
    """The loop of `select.holdout_scores`, keeping every choice of calibration sensors.

    `pred` holds the predictions for `named_rows(data)`, in that order. `scale` is the factor
    applied to the other sensors, from the chosen sensors' first `calibration_days` of rows
    within the part. For the UniMelb edge after the Metro Tunnel opening, that is their first
    post-opening days. The other sensors are scored on the part's rows after their own first
    `calibration_days` overall, the rows `holdout_scores` scores.
    """
    idx = named_rows(data)
    rows = data.frame.hourly.iloc[idx][["location_id"]].reset_index(drop=True)
    y, sensors, precinct = data.y[idx], data.sensors[idx], data.holdout[idx]
    ts = data.ts.iloc[idx]
    window = calibration_window(sensors, ts, calibration_days)
    post = data.frame.hourly["post_metro_tunnel"].to_numpy(dtype=bool)[idx]
    out = []
    for name in sorted(set(precinct)):
        for part, mask in parts(name, precinct == name, post).items():
            ids = np.unique(sensors[mask])
            cal = part_window(sensors, ts, mask, calibration_days)
            for k in (0, 1, 2):
                for chosen in itertools.combinations(ids, k):
                    fit = mask & np.isin(sensors, chosen) & cal
                    p_sum = float(pred[fit].sum())
                    scale = float(y[fit].sum()) / p_sum if k and p_sum > 0 else 1.0
                    m = mask & ~np.isin(sensors, chosen) & ~window
                    if not m.any():
                        continue
                    s = score(rows[m], y[m], scale * pred[m])
                    out.append(
                        {
                            "precinct": name,
                            "period": part,
                            "calibrated_on": k,
                            "sensors": len(ids),
                            "chosen": " ".join(str(int(c)) for c in chosen),
                            "scale": scale,
                            "hours": int(m.sum()),
                            "log_mae": s["log_mae"],
                            "wape": s["wape"],
                        }
                    )
    return pd.DataFrame(out)


def choice_table(choices: pd.DataFrame) -> pd.DataFrame:
    """The precinct table in the form `select.holdout_scores` logs: the mean over choices."""
    keys = ["precinct", "period", "calibrated_on"]
    return (
        choices.groupby(keys, sort=False)
        .agg(
            sensors=("sensors", "first"),
            log_mae=("log_mae", "mean"),
            wape=("wape", "mean"),
        )
        .reset_index()
    )


def spread(choices: pd.DataFrame) -> pd.DataFrame:
    """Mean (as `holdout_scores` reports), median, minimum and maximum over the choices."""
    keys = ["precinct", "period", "calibrated_on"]
    return (
        choices.groupby(keys)[["log_mae", "wape"]]
        .agg(["mean", "median", "min", "max", "size"])
        .pipe(lambda t: t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1))
        .rename(columns={"log_mae_size": "choices"})
        .drop(columns="wape_size")
        .reset_index()
    )


def scored_frame(
    data: Data,
    pred: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    calibration_days: float,
) -> pd.DataFrame:
    """The holdout rows after each sensor's calibration window, with predictions."""
    idx = named_rows(data)
    keep = scored_mask(data.sensors[idx], data.ts.iloc[idx], calibration_days)
    frame = pd.DataFrame(
        {
            "precinct": data.holdout[idx],
            "location_id": data.sensors[idx],
            "post_metro_tunnel": data.frame.hourly["post_metro_tunnel"].to_numpy(
                dtype=bool
            )[idx],
            "ts_utc": data.ts.iloc[idx].to_numpy(),
            "y": data.y[idx].astype(float),
            "pred": pred,
            "low": low,
            "high": high,
        }
    )
    return frame[keep].reset_index(drop=True)


def summarise(g: pd.DataFrame) -> dict[str, Any]:
    s = score(g[["location_id"]], g["y"].to_numpy(), g["pred"].to_numpy())
    return {
        "hours": len(g),
        "mean_count": float(g["y"].mean()),
        "mean_pred": float(g["pred"].mean()),
        "pred_over_count": float(g["pred"].sum() / g["y"].sum()),
        "log_mae": s["log_mae"],
        "wape": s["wape"],
        "coverage80": coverage(
            g["y"].to_numpy(), g["low"].to_numpy(), g["high"].to_numpy()
        ),
    }


def per_sensor(frame: pd.DataFrame) -> pd.DataFrame:
    """Each holdout sensor's uncalibrated error, split at the Metro Tunnel opening for the
    UniMelb edge."""
    out = []
    for (name, sensor), g in frame.groupby(["precinct", "location_id"]):
        post = g["post_metro_tunnel"].to_numpy()
        for part, mask in parts(name, np.ones(len(g), bool), post).items():
            if mask.any():
                h = g[mask]
                out.append(
                    {
                        "precinct": name,
                        "period": part,
                        "location_id": int(sensor),
                        "first_utc": str(h["ts_utc"].min())[:10],
                        "last_utc": str(h["ts_utc"].max())[:10],
                        **summarise(h),
                    }
                )
    return pd.DataFrame(out)


def per_precinct(frame: pd.DataFrame) -> pd.DataFrame:
    """Each precinct's uncalibrated error and 80% interval coverage."""
    out = []
    for name, g in frame.groupby("precinct"):
        post = g["post_metro_tunnel"].to_numpy()
        for part, mask in parts(name, np.ones(len(g), bool), post).items():
            if mask.any():
                out.append({"precinct": name, "period": part, **summarise(g[mask])})
    return pd.DataFrame(out)


def space_syntax(data: Data, rows: np.ndarray) -> np.ndarray:
    """The Space Syntax rung fitted on `rows`, predicting `named_rows(data)`."""
    hourly, osm = data.frame.hourly, data.frame.osm
    model = baselines.NetworkBaseline(baselines.network_columns("space_syntax", osm))
    model.fit(hourly, osm, rows, data.y)
    return model.predict(hourly, osm, named_rows(data))


def load_bundle(variant: str, release: Path | None) -> FlowBundle:
    """The registered bundle: from a release folder if given, else the champion."""
    if release is not None:
        import cloudpickle

        path = release / variant / "model" / "python_model.pkl"
        with open(path, "rb") as f:
            return cloudpickle.load(f)
    import mlflow.pyfunc

    uri = f"models:/stoa-flow-{variant}@champion"
    return mlflow.pyfunc.load_model(uri).unwrap_python_model()


def parity_gap(
    table: pd.DataFrame, logged: pd.DataFrame, same: set[tuple[str, str]]
) -> float:
    """Largest difference between `table` and `select.holdout_scores`'s table on the parts
    in `same`, where the two calibrate on the same rows (infinite if their rows differ)."""
    keys = ["precinct", "period", "calibrated_on"]
    cols = ["sensors", "log_mae", "wape"]

    def pick(t: pd.DataFrame) -> pd.DataFrame:
        keep = [(p, q) in same for p, q in zip(t["precinct"], t["period"])]
        return t[keep].set_index(keys)[cols].astype(float)

    a, b = pick(table), pick(logged)
    if not a.index.equals(b.index):
        return float("inf")
    return float((a - b).abs().to_numpy().max()) if len(a) else 0.0


def run(
    data: Data,
    bundle: FlowBundle,
    out: Path,
    calibration_days: float,
    final_rows: np.ndarray,
) -> dict[str, Any]:
    """Score `bundle` and the Space Syntax baseline on the holdout precincts; write the tables
    to `out` with the variant as prefix, and return the overall scores."""
    if list(bundle.columns) != list(data.frame.columns):
        raise ValueError(f"{data.variant}: feature columns differ from the model's")
    out.mkdir(parents=True, exist_ok=True)
    v = data.variant
    idx = named_rows(data)
    x = data.frame.matrix(idx)
    pred = candidates.predict(bundle.mean, x)
    low, high = widen(
        candidates.predict(bundle.low, x),
        candidates.predict(bundle.high, x),
        bundle.margins,
    )

    logged, summary = select.holdout_scores(data, Fixed(pred), calibration_days)
    summary |= select.holdout_coverage(
        data,
        {"model_q10": bundle.low, "model_q90": bundle.high},
        [0.1, 0.9],
        bundle.margins,
        calibration_days,
    )
    choices = per_choice(data, pred, calibration_days)
    table = choice_table(choices)
    same = agreeing_parts(data, calibration_days)
    gap = parity_gap(table, logged, same)
    if gap > 1e-9:
        raise RuntimeError(f"{v}: per-choice means differ from holdout_scores by {gap}")
    frame = scored_frame(data, pred, low, high, calibration_days)

    base = space_syntax(data, final_rows)
    _, base_summary = select.holdout_scores(data, Fixed(base), calibration_days)
    base_choices = per_choice(data, base, calibration_days)
    base_table = choice_table(base_choices)
    base_frame = scored_frame(data, base, base, base, calibration_days)

    table.to_csv(out / f"{v}_holdout_precincts.csv", index=False)
    choices.to_csv(out / f"{v}_per_choice.csv", index=False)
    spread(choices).to_csv(out / f"{v}_spread.csv", index=False)
    per_sensor(frame).to_csv(out / f"{v}_per_sensor.csv", index=False)
    per_precinct(frame).to_csv(out / f"{v}_per_precinct.csv", index=False)
    base_table.to_csv(out / f"{v}_space_syntax_holdout_precincts.csv", index=False)
    base_choices.to_csv(out / f"{v}_space_syntax_per_choice.csv", index=False)
    spread(base_choices).to_csv(out / f"{v}_space_syntax_spread.csv", index=False)
    per_sensor(base_frame).drop(columns="coverage80").to_csv(
        out / f"{v}_space_syntax_per_sensor.csv", index=False
    )

    ts = data.ts.iloc[idx]
    result = {
        "variant": v,
        "holdout_rows": len(idx),
        "first_hour_utc": str(ts.min()),
        "last_hour_utc": str(ts.max()),
        "interval_margins": list(bundle.margins),
        **summary,
        **{f"space_syntax_{k}": val for k, val in base_summary.items()},
    }
    (out / f"{v}_summary.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--release", type=Path, help="a release folder with rich/ and portable/"
    )
    ap.add_argument("--variant", choices=["rich", "portable", "both"], default="both")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    fcfg = flow_data.flow_config()
    variants = fcfg["variants"] if args.variant == "both" else [args.variant]
    for v in variants:
        data = flow_data.load(v)
        rows = flow_data.final_rows(data.fold, fcfg["final_train_rows"], fcfg["seed"])
        result = run(
            data, load_bundle(v, args.release), args.out, fcfg["calibration_days"], rows
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

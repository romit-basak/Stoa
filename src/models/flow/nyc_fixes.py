"""Candidate fixes for the NYC transfer test, each scored on Melbourne and on NYC's selection half.

Usage: python -m src.models.flow.nyc_fixes run NAME [NAME ...]
       python -m src.models.flow.nyc_fixes final NAME [NAME ...] --final

Each candidate (configs/nyc_fixes.yaml) is the portable LightGBM model with some changes:
within-city percentiles of network and amenity features, dropped features, extra segment
features, monotone constraints or row weights. `run` scores each one three ways and appends a
row to the ledger (configs/transfer.yaml, fixes.ledger):

- Melbourne CV: buffered location folds, as in src.models.flow.train (log_mae_cv);
- Melbourne precincts: the final fit on every fold sensor, scored on the held-out precincts
  (log_mae_holdout), as in src.models.flow.select;
- NYC selection half: rank correlation and log MAE of the final fit's window totals, and the log
  MAE after one city-wide scale fitted on k random selection locations (transfer_nyc).

NYC's counts never train anything here: they only score the final fit and, in protocol B,
choose between candidates and fit calibration scales. `final` scores the chosen candidates on
the report half and on every location; it needs --final and is run once, at the end.

Models are logged to the MLflow tracking store MLFLOW_TRACKING_URI points at (a local file
store for this study), experiment stoa-flow-nyc-fixes; nothing is registered.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.features import schema
from src.features.common import load_features_config, log
from src.ingest.common import REPO_ROOT, load_config, setup_logging
from src.models.flow import candidates
from src.models.flow import data as flow_data
from src.models.flow import transfer_nyc as tn
from src.models.flow.select import holdout_scores
from src.models.flow.train import family_params, fold_scores

EXPERIMENT = "stoa-flow-nyc-fixes"
FAMILY = "lgbm"
VARIANT = "portable"
CONFIG = REPO_ROOT / "configs" / "nyc_fixes.yaml"

# Feature groups a candidate can turn into within-city percentiles.
NETWORK = tuple(schema.METRIC + schema.ANGULAR)


def network_columns(columns: list[str]) -> list[str]:
    """Network metrics (Space Syntax-style, every radius) and node degree."""
    return [
        c
        for c in columns
        if c.rsplit("_", 1)[0] in NETWORK or c in ("degree_min", "degree_max")
    ]


def amenity_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if c.startswith("poi_")]


GROUPS = {"network": network_columns, "amenity": amenity_columns}


def load_specs(path: Path = CONFIG) -> dict[str, dict[str, Any]]:
    return yaml.safe_load(path.read_text())["candidates"]


def train_site() -> str:
    """The site the model is trained on (configs/features.yaml, counts_hourly.site)."""
    return load_features_config()["counts_hourly"]["site"]


def test_site() -> str:
    """The site the transfer test scores (configs/transfer.yaml, site)."""
    return tn.load_transfer_config()["site"]


@dataclass
class Spec:
    """One candidate: what changes against the portable model."""

    name: str
    parent: str | None = None
    description: str = ""
    relative: list[str] = field(
        default_factory=list
    )  # groups as within-city percentiles
    drop: list[str] = field(default_factory=list)  # features left out
    extras: list[str] = field(default_factory=list)  # extra segment feature sets
    monotone: dict[str, int] = field(default_factory=dict)  # feature prefix -> +1 / -1
    weights: str | None = None  # row weights: None or "shift:<spec>" (nyc_shift)
    protocols: list[str] = field(default_factory=lambda: ["A", "B"])  # chains it's in
    # For protocol A's rule: "restrict" (percentiles, reworks, drops, constraints: kept if
    # no worse than the tolerance) or "add" (features, weights: must also gain).
    kind: str = "restrict"
    seed: int | None = None  # model and sample seed (default flow.seed): noise checks

    @classmethod
    def from_config(cls, name: str, specs: dict[str, dict[str, Any]]) -> Spec:
        if name not in specs:
            raise KeyError(f"no candidate {name!r} in {CONFIG.name}")
        return cls(name=name, **specs[name])


# --------------------------------------------------------------------------------------------
# Within-city percentiles
# --------------------------------------------------------------------------------------------


def percentile_of(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Each value's mid-rank percentile in `reference` (0 to 1); NaN stays NaN.

    (number of reference values below v + half the number equal to v) / n, so a monotone
    transform within a city: tree models fitted on one city see the same splits.
    """
    ref = np.sort(reference[np.isfinite(reference)])
    v = np.asarray(values, dtype="float64")
    out = np.full(v.shape, np.nan)
    if not len(ref):
        return out
    ok = np.isfinite(v)
    lo = np.searchsorted(ref, v[ok], side="left")
    hi = np.searchsorted(ref, v[ok], side="right")
    out[ok] = (lo + 0.5 * (hi - lo)) / len(ref)
    return out


def reference_segments(seg: pd.DataFrame) -> pd.DataFrame:
    """The segments a city's percentiles are taken over: every segment of its graph except
    crossings, which are short, numerous and mapped far more densely in some cities."""
    return seg[~seg["is_crossing"].astype(bool)]


def relative_table(
    seg: pd.DataFrame, columns: list[str], wanted: pd.Index
) -> pd.DataFrame:
    """Within-city percentiles of `columns` for the segments in `wanted` (segment ids)."""
    ref = reference_segments(seg)
    rows = seg.set_index("segment_id").reindex(wanted)
    out = pd.DataFrame(index=wanted)
    for c in columns:
        out[c] = percentile_of(
            rows[c].to_numpy(dtype="float64"), ref[c].to_numpy(dtype="float64")
        ).astype("float32")
    return out


# --------------------------------------------------------------------------------------------
# Per-site segment tables
# --------------------------------------------------------------------------------------------


def features_dir(site: str) -> Path:
    return REPO_ROOT / load_features_config()["processed_dir"] / "features" / site


def site_segments(site: str, columns: list[str]) -> pd.DataFrame:
    """A site's segment features (every segment of its graph) for `columns`."""
    want = ["segment_id", "is_crossing", *columns]
    cols = list(dict.fromkeys(want))
    return pd.read_parquet(
        features_dir(site) / "osm_segment_features.parquet", columns=cols
    )


def extra_table(site: str, name: str, segment_ids: pd.Index) -> pd.DataFrame:
    """Extra segment features `name` for the given segments, from src.models.flow.nyc_extras."""
    from src.models.flow import nyc_extras

    return nyc_extras.load(site, name, segment_ids)


def segment_table(
    site: str,
    spec: Spec,
    base_cols: list[str],
    segment_ids: pd.Index,
) -> pd.DataFrame:
    """The candidate's segment features for `segment_ids` (index), in column order."""
    cols = [c for c in base_cols if c not in spec.drop]
    seg = site_segments(site, cols)
    out = seg.set_index("segment_id").reindex(segment_ids)[cols].astype("float32")
    rel = [c for g in spec.relative for c in GROUPS[g](cols)]
    if rel:
        out[rel] = relative_table(seg, rel, segment_ids)[rel]
    for name in spec.extras:
        ex = extra_table(site, name, segment_ids)
        for c in ex.columns:
            if c not in spec.drop:
                out[c] = ex[c].astype("float32")
    return out


# --------------------------------------------------------------------------------------------
# Melbourne frame
# --------------------------------------------------------------------------------------------


def sensor_segments(site: str) -> pd.Series:
    """location_id -> matched segment_id."""
    s = pd.read_parquet(
        features_dir(site) / "sensor_osm_features.parquet",
        columns=["location_id", "segment_id"],
    )
    return s.set_index("location_id")["segment_id"]


def changed_columns(spec: Spec, columns: list[str]) -> set[str]:
    """Columns whose values the spec changes: within-city percentiles and extra sets (an
    extra set may also replace a base column, as onstreet_stop does)."""
    from src.models.flow import nyc_extras

    out = {c for g in spec.relative for c in GROUPS[g](columns)}
    for name in spec.extras:
        out |= set(nyc_extras.columns(name))
    return out


def apply_spec(data: flow_data.Data, spec: Spec, base_osm: pd.DataFrame) -> None:
    """Replace the frame's per-sensor segment features with the candidate's (in place).

    Row features listed in spec.drop are also left out.
    """
    seg_of = sensor_segments(data.site).reindex(base_osm.index)
    if seg_of.isna().any():
        raise ValueError(
            f"sensors without a segment: {list(seg_of.index[seg_of.isna()])}"
        )
    table = segment_table(
        data.site, spec, list(base_osm.columns), pd.Index(seg_of.unique())
    )
    osm = table.reindex(seg_of.to_numpy())
    osm.index = base_osm.index
    # Untouched columns keep the sensor table's values exactly.
    changed = changed_columns(spec, list(osm.columns))
    same = [c for c in osm.columns if c in base_osm.columns and c not in changed]
    osm[same] = base_osm[same]
    data.frame.osm = osm


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------


def monotone_vector(columns: list[str], monotone: dict[str, int]) -> list[int]:
    """LightGBM's monotone_constraints: +1/-1 for features starting with a listed prefix."""
    out = []
    for c in columns:
        sign = 0
        for prefix, s in monotone.items():
            if c.startswith(prefix):
                sign = int(s)
        out.append(sign)
    return out


def model_params(
    spec: Spec, columns: list[str], fcfg: dict[str, Any]
) -> dict[str, Any]:
    params = dict(family_params(fcfg, FAMILY, VARIANT))
    if spec.monotone:
        params["monotone_constraints"] = monotone_vector(columns, spec.monotone)
        params["monotone_constraints_method"] = "advanced"
    return params


def row_weights(
    data: flow_data.Data, spec: Spec, rows: np.ndarray
) -> np.ndarray | None:
    if not spec.weights:
        return None
    if spec.weights.startswith("shift:"):
        from src.models.flow import nyc_shift

        source = spec.weights.split(":", 1)[1]
        w = nyc_shift.sensor_weights(data.site, source).reindex(data.sensors[rows])
        return w.fillna(1.0).to_numpy(dtype="float64")
    raise ValueError(f"unknown weights {spec.weights!r}")


def oof_predictions(
    data: flow_data.Data,
    spec: Spec,
    params: dict[str, Any],
    plan: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> np.ndarray:
    pred = np.full(len(data.y), np.nan, dtype="float32")
    for k, (train, test) in enumerate(plan):
        t = time.perf_counter()
        model = candidates.fit(
            candidates.make(FAMILY, params, seed),
            data.frame.matrix(train),
            data.y[train],
            row_weights(data, spec, train),
        )
        pred[test] = candidates.predict(model, data.frame.matrix(test))
        log.info("%s fold %d: %.0f s", spec.name, k, time.perf_counter() - t)
    return pred


# --------------------------------------------------------------------------------------------
# NYC
# --------------------------------------------------------------------------------------------


def nyc_totals(
    model: Any,
    prep: tn.Prepared,
    spec: Spec,
    columns: list[str],
    base_cols: list[str],
) -> pd.DataFrame:
    """Window totals of the model's predictions on the prepared NYC rows."""
    seg_ids = pd.Index(prep.units["segment_id"].unique())
    seg_tab = segment_table(prep.site, spec, base_cols, seg_ids)
    x = tn.prepared_design(prep, columns, seg_tab)
    x["predicted"] = candidates.predict(model, x[columns].to_numpy(dtype="float32"))
    return tn.totals_for(x, prep, ["predicted"])


def nyc_scores(totals: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    """Street locations' rank correlation, log MAE and the calibrated log MAE at
    protocol_b.calibration_k (median over the configured draws)."""
    t = totals[totals["kind"].eq("both_sidewalks")]
    s = tn.scores(t, "predicted")
    k = cfg["fixes"]["protocol_b"]["calibration_k"]
    rng = np.random.default_rng(cfg["calibration"]["seed"])
    cal = tn.calibrated(t, "predicted", k, cfg["calibration"]["draws"], rng)
    return {
        "nyc_locations": s["n_locations"],
        "nyc_spearman": s["spearman_mean"],
        "nyc_log_mae": s["log_mae"],
        "nyc_median_log_ratio": s["median_log_ratio"],
        f"nyc_log_mae_cal{k}": cal["median"],
        "nyc_log_sd_ratio": float(
            np.log1p(t.groupby("loc")["predicted"].mean()).std()
            / np.log1p(t.groupby("loc")["observed"].mean()).std()
        ),
    }


# --------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------


@dataclass
class Context:
    data: flow_data.Data
    base_osm: pd.DataFrame
    base_row_cols: list[str]
    plan: list[tuple[np.ndarray, np.ndarray]]
    fcfg: dict[str, Any]
    tcfg: dict[str, Any]
    preps: dict[str, tn.Prepared]


def output_root(fcfg: dict[str, Any]) -> Path:
    return flow_data.output_dir(fcfg) / "nyc_fixes"


def load_context(
    splits: list[str], final: bool = False, quick: bool = False
) -> Context:
    """The Melbourne frame, its fold plan and NYC's prepared rows. `quick` (smoke tests) uses
    one fold and small samples, and its results are never written to the ledger."""
    fcfg = flow_data.flow_config()
    if quick:
        fcfg.update(train_rows_per_fold=100_000, final_train_rows=200_000, quick=True)
    tcfg = tn.load_transfer_config()
    for s in splits:
        tn.locations_in(tcfg, s, final)
    data = flow_data.load(VARIANT)
    plan = flow_data.fold_plan(
        data.fold,
        fcfg["train_rows_per_fold"],
        fcfg["seed"],
        1 if quick else None,
        flow_data.trainable(data, fcfg.get("train_start")),
        data.sensors,
        data.near,
    )
    weather = REPO_ROOT / load_config()["raw_dir"] / "weather"
    preps = {s: tn.prepare(weather, cfg=tcfg, split=s, final=final) for s in splits}
    return Context(
        data,
        data.frame.osm.copy(),
        list(data.frame.row_cols),
        plan,
        fcfg,
        tcfg,
        preps,
    )


def fit_candidate(ctx: Context, spec: Spec) -> tuple[Any, dict[str, Any]]:
    """Fold scores and the final fit for one candidate; returns the final model."""
    data, fcfg = ctx.data, dict(ctx.fcfg)
    if spec.seed is not None:
        fcfg["seed"] = spec.seed
    apply_spec(data, spec, ctx.base_osm)
    data.frame.row_cols = [c for c in ctx.base_row_cols if c not in spec.drop]
    columns = data.frame.columns
    params = model_params(spec, columns, fcfg)
    t = time.perf_counter()
    plan = ctx.plan
    if spec.seed is not None:
        plan = flow_data.fold_plan(
            data.fold,
            fcfg["train_rows_per_fold"],
            fcfg["seed"],
            1 if fcfg.get("quick") else None,
            flow_data.trainable(data, fcfg.get("train_start")),
            data.sensors,
            data.near,
        )
    pred = oof_predictions(data, spec, params, plan, fcfg["seed"])
    cv = fold_scores(data, pred, plan, fcfg["calibration_days"])
    rows = flow_data.final_rows(
        data.fold,
        fcfg["final_train_rows"],
        fcfg["seed"],
        flow_data.trainable(data, fcfg.get("train_start")),
    )
    model = candidates.fit(
        candidates.make(FAMILY, params, fcfg["seed"]),
        data.frame.matrix(rows),
        data.y[rows],
        row_weights(data, spec, rows),
    )
    precincts, held = holdout_scores(data, model, fcfg["calibration_days"])
    metrics = {
        "log_mae_cv": cv["log_mae_cv"],
        "wape_cv": cv["wape_cv"],
        "sensor_rank_corr_cv": cv["sensor_rank_corr_cv"],
        "log_mae_holdout": held["log_mae_holdout"],
        "wape_holdout": held["wape_holdout"],
        "n_features": len(columns),
        "fit_s": time.perf_counter() - t,
    }
    return model, {"metrics": metrics, "precincts": precincts, "params": params}


def ledger_path(tcfg: dict[str, Any]) -> Path:
    return REPO_ROOT / tcfg["fixes"]["ledger"]


def append_ledger(tcfg: dict[str, Any], row: dict[str, Any]) -> None:
    path = ledger_path(tcfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old) and "candidate" in old:
        old = old[old["candidate"] != row["candidate"]]
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.4f")


def log_mlflow(
    spec: Spec, params: dict[str, Any], metrics: dict[str, Any]
) -> str | None:
    """Log the candidate to a local tracking store (MLFLOW_TRACKING_URI must be a sqlite: or
    file: URI), so no shared server is ever written to by this study."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri.startswith(("file:", "sqlite:")):
        log.warning("MLFLOW_TRACKING_URI is not a local store; not logging to MLflow")
        return None
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=spec.name) as run:
        flat = {
            k: json.dumps(v) if isinstance(v, list | dict) else v
            for k, v in {**params, **spec.__dict__}.items()
        }
        mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})
        mlflow.log_metrics(
            {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}
        )
        return run.info.run_id


def run_candidate(ctx: Context, spec: Spec, split: str = "selection") -> dict[str, Any]:
    model, res = fit_candidate(ctx, spec)
    columns = ctx.data.frame.columns
    base_cols = list(ctx.base_osm.columns)
    out = output_root(ctx.fcfg) / ("quick" if ctx.fcfg.get("quick") else "") / spec.name
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "model.txt"))
    (out / "columns.json").write_text(json.dumps(columns))
    res["precincts"].to_csv(out / "holdout_precincts.csv", index=False)
    totals = nyc_totals(model, ctx.preps[split], spec, columns, base_cols)
    totals.to_csv(out / f"totals_{split}.csv", index=False)
    nyc = nyc_scores(totals, ctx.tcfg)
    metrics = {**res["metrics"], **nyc}
    run_id = None
    if not ctx.fcfg.get("quick"):
        try:
            run_id = log_mlflow(spec, res["params"], metrics)
        except Exception as e:  # noqa: BLE001 - tracking must never lose a scored candidate
            log.warning("MLflow logging failed for %s: %s", spec.name, e)
    row = {
        "candidate": spec.name,
        "parent": spec.parent or "",
        "description": spec.description,
        "split": split,
        **metrics,
        "mlflow_run": run_id or "",
        "scored_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    }
    if split == "selection" and not ctx.fcfg.get("quick"):
        append_ledger(ctx.tcfg, row)
    (out / f"metrics_{split}.json").write_text(json.dumps(row, indent=2, default=str))
    log.info("%s: %s", spec.name, json.dumps(metrics, default=str))
    return {"model": model, "totals": totals, "row": row}


def decide(
    row: pd.Series, parent: pd.Series, kind: str, protocol: str, rules: dict
) -> dict:
    """Keep or drop one candidate against its parent under a protocol's fixed rules
    (configs/transfer.yaml, fixes)."""
    d_cv = row["log_mae_cv"] - parent["log_mae_cv"]
    d_ho = row["log_mae_holdout"] - parent["log_mae_holdout"]
    k = rules["protocol_b"]["calibration_k"]
    d_rank = row["nyc_spearman"] - parent["nyc_spearman"]
    d_cal = row[f"nyc_log_mae_cal{k}"] - parent[f"nyc_log_mae_cal{k}"]
    if protocol == "A":
        a = rules["protocol_a"]
        ok = d_cv <= a["tolerance"] and d_ho <= a["tolerance"]
        if kind == "add":
            ok = ok and (d_cv + d_ho) / 2 <= -a["min_gain"]
    else:
        b = rules["protocol_b"]
        ok = (
            (d_rank >= b["min_rank_gain"] and d_cal <= b["tolerance"])
            or (d_cal <= -b["min_error_gain"] and d_rank >= -b["tolerance"])
        ) and d_cv <= b["melbourne_guard"]
    return {
        "d_log_mae_cv": d_cv,
        "d_log_mae_holdout": d_ho,
        "d_nyc_spearman": d_rank,
        f"d_nyc_log_mae_cal{k}": d_cal,
        "keep": bool(ok),
    }


def decisions(tcfg: dict[str, Any], specs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Every candidate's decision under each protocol it belongs to, against its parent."""
    ledger = pd.read_csv(ledger_path(tcfg)).set_index("candidate")
    rows = []
    for name in ledger.index:
        if name not in specs:
            continue
        spec = Spec.from_config(name, specs)
        if not spec.parent or spec.parent not in ledger.index:
            continue
        for proto in spec.protocols:
            d = decide(
                ledger.loc[name],
                ledger.loc[spec.parent],
                spec.kind,
                proto,
                tcfg["fixes"],
            )
            rows.append(
                {"candidate": name, "parent": spec.parent, "protocol": proto, **d}
            )
    out = pd.DataFrame(rows)
    path = ledger_path(tcfg).with_name("decisions.csv")
    out.to_csv(path, index=False, float_format="%.4f")
    return out


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["run", "decide"])
    ap.add_argument("names", nargs="*")
    ap.add_argument(
        "--quick", action="store_true", help="smoke test: one fold, small samples"
    )
    args = ap.parse_args()
    specs = load_specs()
    if args.command == "decide":
        print(decisions(tn.load_transfer_config(), specs).to_string())
        return
    todo = [Spec.from_config(n, specs) for n in args.names]
    ctx = load_context(["selection"], quick=args.quick)
    for spec in todo:
        run_candidate(ctx, spec)


if __name__ == "__main__":
    main()

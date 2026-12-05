"""Feature shift between Melbourne and NYC: which segment features tell the two cities apart.

Usage: python -m src.models.flow.nyc_shift diagnose --spec NAME [--importance-from NAME]

Uses features only, never NYC's counts. The two samples are defined the same way in both
cities: every segment (crossings aside) within `radius_m` of a count location, so Melbourne's
sensors against NYC DOT's count points. For each segment feature of the candidate `--spec`
(configs/nyc_fixes.yaml), with its within-city percentiles if it has them:

- shift: |2 AUC - 1| of the feature alone at telling the cities apart (0: same distribution,
  1: no overlap), with each city's median and missing share;
- a LightGBM classifier on all the features together, its spatially grouped cross-validated
  AUC, and each feature's share of its gain;
- importance for prediction: each feature's share of mean |SHAP| in the `--importance-from`
  candidate's final model on a sample of Melbourne training rows.

Writes docs/models/nyc_fixes/shift_<spec>.csv, and for importance weighting,
<output_dir>/nyc_fixes/shift/sensor_weights_<spec>.csv: each Melbourne sensor's density ratio
p(NYC | x) / p(Melbourne | x) at its segment, from the classifier, clipped and scaled to mean 1.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.features import training_frame as tf
from src.features.common import load_features_config, log
from src.ingest.common import REPO_ROOT, load_config, setup_logging
from src.models.flow import data as flow_data
from src.models.flow import nyc_fixes as nf
from src.models.flow import transfer_nyc as tn

RADIUS_M = 200.0
GROUP_CELL_M = 500.0  # spatial groups for the classifier's folds
WEIGHT_CLIP = (0.1, 10.0)
SEED = 7


def segments_near(site: str, points: gpd.GeoSeries, radius_m: float) -> pd.Index:
    """Segment ids (crossings aside) within radius_m of any of the points."""
    path = nf.features_dir(site) / "osm_segment_features.parquet"
    seg = gpd.read_parquet(path, columns=["segment_id", "is_crossing", "geometry"])
    seg = seg[~seg["is_crossing"].astype(bool)]
    pts = points.to_crs(seg.crs)
    idx = seg.sindex.query(pts.buffer(radius_m).union_all(), predicate="intersects")
    return pd.Index(seg.iloc[np.unique(idx)]["segment_id"].to_numpy())


def count_points(site: str) -> gpd.GeoSeries:
    data_cfg, fcfg = load_config(), load_features_config()
    if site == nf.test_site():
        cfg = tn.load_transfer_config()
        g = gpd.read_file(REPO_ROOT / data_cfg["raw_dir"] / cfg["counts"])
        return g.geometry
    sensors = pd.read_parquet(
        nf.features_dir(site) / "sensor_osm_features.parquet", columns=["location_id"]
    )["location_id"].to_numpy()
    crs = fcfg["sites"][site]["crs"]
    xy = tf.sensor_xy(sensors, data_cfg, crs)
    return gpd.GeoSeries(gpd.points_from_xy(xy["x"], xy["y"]), crs=crs)


def samples(
    spec: nf.Spec, base_cols: list[str]
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Both cities' segment features for the spec, a city label (1 = NYC) and spatial groups."""
    parts, labels, groups = [], [], []
    for label, site in [(0, nf.train_site()), (1, nf.test_site())]:
        ids = segments_near(site, count_points(site), RADIUS_M)
        x = nf.segment_table(site, spec, base_cols, ids)
        mid = (
            gpd.read_parquet(
                nf.features_dir(site) / "osm_segment_features.parquet",
                columns=["segment_id", "geometry"],
            )
            .set_index("segment_id")
            .reindex(ids)
            .geometry.interpolate(0.5, normalized=True)
        )
        cell = np.floor(mid.x.to_numpy() / GROUP_CELL_M).astype(
            int
        ) * 100_000 + np.floor(mid.y.to_numpy() / GROUP_CELL_M).astype(int)
        parts.append(x.reset_index(drop=True))
        labels.append(np.full(len(x), label))
        groups.append(cell * 2 + label)
        log.info("%s: %d segments near count locations", site, len(x))
    return (
        pd.concat(parts, ignore_index=True),
        np.concatenate(labels),
        np.concatenate(groups),
    )


def univariate_shift(x: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for c in x.columns:
        v = x[c].to_numpy(dtype="float64")
        ok = np.isfinite(v)
        auc = (
            roc_auc_score(y[ok], v[ok])
            if ok.any() and len(np.unique(y[ok])) == 2 and np.nanstd(v) > 0
            else 0.5
        )
        rows.append(
            {
                "feature": c,
                "shift": abs(2 * auc - 1),
                "median_melbourne": float(np.nanmedian(v[y == 0]))
                if np.isfinite(v[y == 0]).any()
                else np.nan,
                "median_nyc": float(np.nanmedian(v[y == 1]))
                if np.isfinite(v[y == 1]).any()
                else np.nan,
                "missing_melbourne": float(np.mean(~np.isfinite(v[y == 0]))),
                "missing_nyc": float(np.mean(~np.isfinite(v[y == 1]))),
            }
        )
    return pd.DataFrame(rows)


def classifier(
    x: pd.DataFrame, y: np.ndarray, groups: np.ndarray
) -> tuple[Any, float, pd.Series]:
    """A city classifier, its grouped CV AUC, and the final fit's gain shares."""
    from lightgbm import LGBMClassifier

    def make() -> Any:
        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=SEED,
            verbose=-1,
            is_unbalance=True,
        )

    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(x, y, groups):
        p[te] = make().fit(x.iloc[tr], y[tr]).predict_proba(x.iloc[te])[:, 1]
    model = make().fit(x, y)
    gain = pd.Series(
        model.booster_.feature_importance("gain"), index=x.columns, dtype=float
    )
    return model, float(roc_auc_score(y, p)), gain / gain.sum()


def prediction_importance(name: str, n_rows: int = 50_000) -> pd.Series:
    """Share of mean |SHAP| per feature in candidate `name`'s final model, on a sample of
    Melbourne fold rows built with that candidate's features."""
    import lightgbm as lgb

    out = nf.output_root(flow_data.flow_config()) / name
    booster = lgb.Booster(model_file=str(out / "model.txt"))
    columns = json.loads((out / "columns.json").read_text())
    spec = nf.Spec.from_config(name, nf.load_specs())
    data = flow_data.load(nf.VARIANT)
    base_osm = data.frame.osm.copy()
    base_rows = list(data.frame.row_cols)
    nf.apply_spec(data, spec, base_osm)
    data.frame.row_cols = [c for c in base_rows if c not in spec.drop]
    if data.frame.columns != columns:
        raise ValueError(f"{name}: the frame's columns differ from the saved model's")
    rows = np.flatnonzero(data.fold >= 0)
    rows = np.sort(np.random.default_rng(SEED).choice(rows, n_rows, replace=False))
    contrib = booster.predict(data.frame.matrix(rows), pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=columns)
    return imp / imp.sum()


def sensor_weights_from(
    model: Any, spec: nf.Spec, base_cols: list[str]
) -> pd.DataFrame:
    """Each Melbourne sensor's p(NYC|x)/p(Melbourne|x) at its segment, clipped, mean 1 over
    sensors (row weights then follow each sensor's hours)."""
    seg_of = nf.sensor_segments(nf.train_site())
    x = nf.segment_table(nf.train_site(), spec, base_cols, pd.Index(seg_of.unique()))
    p = model.predict_proba(x.reindex(seg_of.to_numpy()))[:, 1]
    prior = model.booster_.params.get("is_unbalance", True)
    ratio = np.clip(p / np.maximum(1 - p, 1e-6), *WEIGHT_CLIP)
    w = ratio / ratio.mean()
    log.info(
        "sensor weights (is_unbalance=%s): %s", prior, pd.Series(w).describe().to_dict()
    )
    return pd.DataFrame({"location_id": seg_of.index, "weight": w})


def sensor_weights(site: str, spec_name: str) -> pd.Series:
    """The density-ratio weights `diagnose --spec spec_name` wrote, per Melbourne sensor."""
    if site != nf.train_site():
        raise ValueError("row weights are for the training site only")
    path = weights_path(spec_name)
    w = pd.read_csv(path)
    return w.set_index("location_id")["weight"]


def weights_path(spec_name: str):
    out = nf.output_root(flow_data.flow_config()) / "shift"
    return out / f"sensor_weights_{spec_name}.csv"


def diagnose(spec_name: str, importance_from: str | None) -> pd.DataFrame:
    spec = nf.Spec.from_config(spec_name, nf.load_specs())
    data_osm = tf.sensor_features(
        pd.read_parquet(
            nf.features_dir(nf.train_site()) / "sensor_osm_features.parquet"
        ),
        nf.VARIANT,
    )
    base_cols = list(data_osm.columns)
    x, y, groups = samples(spec, base_cols)
    table = univariate_shift(x, y)
    model, auc, gain = classifier(x, y, groups)
    table["classifier_gain_share"] = table["feature"].map(gain).fillna(0.0)
    if importance_from:
        imp = prediction_importance(importance_from)
        table["prediction_importance_share"] = table["feature"].map(imp).fillna(0.0)
    table = table.sort_values("shift", ascending=False).reset_index(drop=True)
    table.attrs["classifier_auc"] = auc
    dest = REPO_ROOT / "docs" / "models" / "nyc_fixes" / f"shift_{spec_name}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest, index=False, float_format="%.4f")
    (dest.with_suffix(".json")).write_text(
        json.dumps(
            {
                "spec": spec_name,
                "importance_from": importance_from,
                "classifier_auc_grouped_cv": auc,
                "segments": {
                    nf.train_site(): int((y == 0).sum()),
                    nf.test_site(): int((y == 1).sum()),
                },
                "radius_m": RADIUS_M,
            },
            indent=2,
        )
        + "\n"
    )
    wpath = weights_path(spec_name)
    wpath.parent.mkdir(parents=True, exist_ok=True)
    sensor_weights_from(model, spec, base_cols).to_csv(wpath, index=False)
    log.info("classifier AUC %.3f; wrote %s", auc, dest)
    return table


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["diagnose"])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--importance-from")
    args = ap.parse_args()
    t = diagnose(args.spec, args.importance_from)
    print(t.head(40).to_string())


if __name__ == "__main__":
    main()

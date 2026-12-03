"""The baseline to beat: a per-pixel LightGBM classifier on band values, NDVI and texture.

Usage: python -m src.models.segmentation.baseline [--site neu_boston] [--image mosaic|naip]
       python -m src.models.segmentation.baseline --site S --predict-with M.txt --name N
                                                  [--region R]

Trains on class-balanced pixels sampled from the training blocks (early stopping on val
pixels), then predicts every pixel of the val and test blocks. Writes
predictions/lgbm_<image>.tif (band 1 path probability, band 2 road probability, both x255) and
the model text to data/models/segmentation/<site>/. Runs in its own process: LightGBM and torch
deadlock on OpenMP when loaded together on macOS.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from src.ingest.common import setup_logging
from src.models.segmentation import data
from src.models.segmentation.config import (
    TEST,
    TRAIN,
    VAL,
    load_config,
    site_cfg,
    site_paths,
)
from src.models.segmentation.imagery import write_raster

log = logging.getLogger("stoa.segmentation")


def train_lgbm(
    x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, bcfg: dict[str, Any]
) -> lgb.Booster:
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "learning_rate": bcfg["learning_rate"],
        "num_leaves": bcfg["num_leaves"],
        "min_child_samples": bcfg["min_child_samples"],
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "num_threads": bcfg["n_jobs"],
        "verbose": -1,
        "seed": 0,
    }
    dtrain = lgb.Dataset(x, y)
    dval = lgb.Dataset(xv, yv, reference=dtrain)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=bcfg["n_estimators"],
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(50)],
    )


def predict_dense(
    booster: lgb.Booster,
    r: data.Rasters,
    codes: tuple[int, ...],
    windows: list[int],
    chunk_px: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """(2, h, w) uint8 path and road probabilities x255 over the pixels in the given splits."""
    out = np.zeros((2, *r.grid.shape), dtype=np.uint8)
    where = np.isin(r.split, codes) & r.valid
    pad = max(windows)
    done, total, t0 = 0, int(where.sum()), time.time()
    for padded, (dr, dc), core in data.chunks(r.grid.shape, chunk_px, pad):
        m = where[core]
        if not m.any():
            continue
        done += int(m.sum())
        f = data.pixel_features(r.image[(slice(None), *padded)], windows)
        h, w = m.shape
        f = f[:, dr : dr + h, dc : dc + w]
        p = booster.predict(f[:, m].T, num_threads=booster.params.get("num_threads", 4))
        block = np.zeros((2, h, w), dtype=np.uint8)
        block[0][m] = np.round(p[:, 1] * 255).astype(np.uint8)
        block[1][m] = np.round(p[:, 2] * 255).astype(np.uint8)
        out[(slice(None), *core)] = block
        log.info("predicted %.1f%% (%.0f s)", 100 * done / total, time.time() - t0)
    return out, where


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--image", default="mosaic", choices=["mosaic", "naip"])
    ap.add_argument(
        "--predict-with", type=Path, help="only predict, with this saved model"
    )
    ap.add_argument("--region", help="with --predict-with: limit to this eval region")
    ap.add_argument("--name")
    args = ap.parse_args()
    cfg = load_config()
    bcfg = cfg["baseline"]
    paths = site_paths(cfg, args.site)
    image_path = paths.mosaic if args.image == "mosaic" else paths.naip
    r = data.load_rasters(paths, image_path)
    if args.image == "naip":
        r.split[~r.valid] = 0
    windows = bcfg["texture_windows_px"]
    if args.predict_with:
        # Score a model trained on another grid (e.g. the NEU-only baseline on the wider grid).
        from src.models.segmentation.evaluate import region_masks

        if args.region:
            mask = region_masks(site_cfg(cfg, args.site), r.grid, paths)[args.region]
            r.split[~mask] = 0
        booster = lgb.Booster(model_file=str(args.predict_with))
        booster.params["num_threads"] = bcfg["n_jobs"]
        probs, where = predict_dense(booster, r, (VAL, TEST), windows)
        write_raster(paths.predictions / f"{args.name}.tif", probs, r.grid, mask=where)
        (paths.predictions / f"{args.name}.json").write_text(
            json.dumps(
                {"model": args.name, "weights": str(args.predict_with)}, indent=2
            )
        )
        return
    rng = np.random.default_rng(0)
    t0 = time.time()
    x, y = data.sample_pixels(r, TRAIN, bcfg["sample_per_class"], windows, rng)
    xv, yv = data.sample_pixels(r, VAL, bcfg["sample_per_class"] // 4, windows, rng)
    log.info(
        "sampled %d train / %d val pixels in %.0f s", len(y), len(yv), time.time() - t0
    )
    t1 = time.time()
    booster = train_lgbm(x, y, xv, yv, bcfg)
    train_s = time.time() - t1
    log.info("trained %d trees in %.0f s", booster.current_iteration(), train_s)
    name = f"lgbm_{args.image}"
    paths.models.mkdir(parents=True, exist_ok=True)
    model_path = paths.models / f"{name}.txt"
    booster.save_model(str(model_path))
    t2 = time.time()
    probs, where = predict_dense(booster, r, (VAL, TEST), windows)
    predict_s = time.time() - t2
    write_raster(paths.predictions / f"{name}.tif", probs, r.grid, mask=where)
    importance = dict(
        zip(
            data.feature_names(windows),
            booster.feature_importance("gain").round(1).tolist(),
        )
    )
    meta = {
        "model": name,
        "image": args.image,
        "trees": booster.current_iteration(),
        "train_pixels": len(y),
        "train_s": round(train_s, 1),
        "predict_s": round(predict_s, 1),
        "model_bytes": model_path.stat().st_size,
        "feature_gain": importance,
    }
    (paths.predictions / f"{name}.json").write_text(json.dumps(meta, indent=2))
    log.info("predicted val+test in %.0f s; %s", predict_s, json.dumps(meta)[:300])


if __name__ == "__main__":
    main()

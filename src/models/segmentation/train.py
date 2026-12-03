"""Train the path-segmentation U-Net from scratch and predict the whole grid.

Usage: python -m src.models.segmentation.train [--site neu_boston] [--seed 0] [--image mosaic|naip]
                                               [--epochs N] [--name NAME]
       python -m src.models.segmentation.train --site S --predict-with WEIGHTS.pt --name NAME

Trains on random patches lying wholly inside the training blocks, keeps the epoch with the best
path F1 on fixed validation patches, then predicts every pixel of the grid with that state.
Writes the weights to data/models/segmentation/<site>/<name>.pt and the probabilities to
data/interim/segmentation/<site>/predictions/<name>.tif (band 1 path, band 2 road, x255).

Runs are logged to MLflow in a local SQLite store (data/models/segmentation/mlruns/mlflow.db,
gitignored); without MLflow the metrics are still written as JSON next to the predictions.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import torch

from src.ingest.common import REPO_ROOT, setup_logging
from src.models.segmentation import data
from src.models.segmentation.config import (
    IGNORE,
    PATH,
    TRAIN,
    VAL,
    load_config,
    site_cfg,
    site_paths,
)
from src.models.segmentation.imagery import write_raster
from src.models.segmentation.model import UNet, n_parameters, segmentation_loss
from src.models.segmentation.tracking import Tracker

log = logging.getLogger("stoa.segmentation")


def pick_device(name: str) -> torch.device:
    if name == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def batch_from(
    r: data.Rasters,
    origins: np.ndarray,
    size: int,
    stats: dict[str, Any],
    rng: np.random.Generator | None,
    brightness: float,
    code: int = TRAIN,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for o in origins:
        img, lab = data.sample_patch(r, o, size, code)
        x = data.as_float(img, stats)
        if rng is not None:
            x, lab = data.augment(x, lab, rng, brightness)
        xs.append(x)
        ys.append(lab.astype(np.int64))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def path_f1_counts(logits: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    """(tp, fp, fn) for the path class at argmax, ignoring IGNORE pixels."""
    pred = logits.argmax(1)
    keep = target != IGNORE
    p = (pred == PATH) & keep
    t = (target == PATH) & keep
    return np.array(
        [int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())], dtype=np.int64
    )


def f1(c: np.ndarray) -> float:
    tp, fp, fn = c
    return float(2 * tp / max(2 * tp + fp + fn, 1))


@torch.no_grad()
def predict_grid(
    model: torch.nn.Module,
    r: data.Rasters,
    stats: dict[str, Any],
    device: torch.device,
    tile: int,
    overlap: int,
    multiple: int,
) -> np.ndarray:
    """(2, h, w) uint8 path and road probabilities x255 over every valid pixel."""
    model.eval()
    h, w = r.grid.shape
    out = np.zeros((2, h, w), dtype=np.uint8)
    win = tile + 2 * overlap
    win += (-win) % multiple
    for r0 in range(0, h, tile):
        for c0 in range(0, w, tile):
            r1, c1 = min(r0 + tile, h), min(c0 + tile, w)
            if not r.valid[r0:r1, c0:c1].any():
                continue
            pr0, pc0 = r0 - overlap, c0 - overlap
            img = np.zeros((4, win, win), dtype=np.uint8)
            sr0, sc0 = max(pr0, 0), max(pc0, 0)
            sr1, sc1 = min(pr0 + win, h), min(pc0 + win, w)
            img[:, sr0 - pr0 : sr1 - pr0, sc0 - pc0 : sc1 - pc0] = r.image[
                :, sr0:sr1, sc0:sc1
            ]
            x = torch.from_numpy(data.as_float(img, stats))[None].to(device)
            p = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            core = p[1:3, overlap : overlap + (r1 - r0), overlap : overlap + (c1 - c0)]
            out[:, r0:r1, c0:c1] = np.round(core * 255).astype(np.uint8)
    out[:, ~r.valid] = 0
    return out


def train(
    cfg: dict[str, Any],
    site: str | None,
    seed: int,
    image: str,
    epochs: int | None,
    name: str | None,
) -> Path:
    ucfg, pcfg = cfg["unet"], cfg["patches"]
    paths = site_paths(cfg, site)
    scfg = site_cfg(cfg, site)
    image_path = paths.mosaic if image == "mosaic" else paths.naip
    r = data.load_rasters(paths, image_path)
    if image == "naip":
        r.split[~r.valid] = 0
    name = name or f"unet_{image}_s{seed}"
    epochs = epochs or ucfg["epochs"]
    size = pcfg["size_px"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(ucfg["device"])

    stats = data.band_stats(r.image, r.split == TRAIN)
    train_o = data.patch_origins(r.split, TRAIN, size)
    off_o = train_o[:0]
    if pcfg["offstreet_share"] > 0:
        ways = gpd.read_parquet(paths.ways)
        sel = (ways.label_class == "path") & (ways.geom_kind == "line")
        sel &= ways.ptype.isin(pcfg["offstreet_types"]) | ways.is_informal
        off_o = train_o[
            data.origins_touching(ways[sel].geometry, r.grid, train_o, size)
        ]
        log.info("%d of the train patch origins contain an off-street path", len(off_o))
    val_o = data.patch_origins(r.split, VAL, size)
    vrng = np.random.default_rng(1000)
    val_o = val_o[vrng.choice(len(val_o), min(240, len(val_o)), replace=False)]
    log.info("%d train / %d val patch origins on %s", len(train_o), len(val_o), device)

    model = UNet(4, 3, ucfg["base_channels"], ucfg["depth"]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=ucfg["lr"], weight_decay=ucfg["weight_decay"]
    )
    steps_per_epoch = pcfg["per_epoch"] // ucfg["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=ucfg["lr"], total_steps=epochs * steps_per_epoch, pct_start=0.15
    )
    weights = torch.tensor(ucfg["class_weights"], dtype=torch.float32, device=device)
    params = {
        "site": paths.site,
        "image": image,
        "seed": seed,
        "epochs": epochs,
        "res_m": cfg["res_m"],
        "patch_px": size,
        "params": n_parameters(model),
        **{
            k: ucfg[k]
            for k in ("base_channels", "depth", "batch_size", "lr", "dice_weight")
        },
    }
    tracker = Tracker(REPO_ROOT / cfg["models_dir"] / "mlruns", name, params)
    best, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        n = steps_per_epoch * ucfg["batch_size"]
        n_off = round(pcfg["offstreet_share"] * n) if len(off_o) else 0
        pick = np.concatenate(
            [
                off_o[rng.choice(len(off_o), n_off)] if n_off else off_o[:0],
                train_o[rng.choice(len(train_o), n - n_off)],
            ]
        )
        rng.shuffle(pick)
        losses = []
        for b in range(steps_per_epoch):
            o = pick[b * ucfg["batch_size"] : (b + 1) * ucfg["batch_size"]]
            x, y = batch_from(r, o, size, stats, rng, ucfg["brightness_jitter"])
            x, y = x.to(device), y.to(device)
            loss = segmentation_loss(model(x), y, weights, ucfg["dice_weight"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        model.eval()
        counts, vloss = np.zeros(3, dtype=np.int64), []
        with torch.no_grad():
            for b in range(0, len(val_o), ucfg["batch_size"]):
                o = val_o[b : b + ucfg["batch_size"]]
                x, y = batch_from(r, o, size, stats, None, 0, code=VAL)
                logits = model(x.to(device)).cpu()
                vloss.append(
                    float(
                        segmentation_loss(logits, y, weights.cpu(), ucfg["dice_weight"])
                    )
                )
                counts += path_f1_counts(logits, y)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": float(np.mean(vloss)),
            "val_path_f1": f1(counts),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        tracker.metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        log.info(json.dumps(row))
        if row["val_path_f1"] > best:
            best = row["val_path_f1"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
    train_s = time.time() - t0

    model.load_state_dict(best_state)
    paths.models.mkdir(parents=True, exist_ok=True)
    weights_path = paths.models / f"{name}.pt"
    torch.save(
        {
            "state_dict": best_state,
            "arch": {
                "in_channels": 4,
                "n_classes": 3,
                "base": ucfg["base_channels"],
                "depth": ucfg["depth"],
            },
            "band_stats": stats,
            "res_m": cfg["res_m"],
            "image": image,
            "imagery_date": scfg["imagery_date"]
            if image == "mosaic"
            else scfg.get("naip_date"),
            "seed": seed,
            "best_val_path_f1": best,
        },
        weights_path,
    )
    t1 = time.time()
    probs = predict_grid(
        model,
        r,
        stats,
        device,
        ucfg["infer_tile_px"],
        ucfg["infer_overlap_px"],
        2 ** ucfg["depth"],
    )
    predict_s = time.time() - t1
    write_raster(paths.predictions / f"{name}.tif", probs, r.grid, mask=r.valid)
    meta = {
        "model": name,
        "image": image,
        "seed": seed,
        "epochs": epochs,
        "best_val_path_f1_argmax": best,
        "train_s": round(train_s, 1),
        "predict_s": round(predict_s, 1),
        "weights": str(weights_path.relative_to(REPO_ROOT)),
        "weights_bytes": weights_path.stat().st_size,
        "params": n_parameters(model),
        "device": str(device),
        "history": history,
    }
    meta_path = paths.predictions / f"{name}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    tracker.metrics(
        {"best_val_path_f1": best, "train_s": train_s, "predict_s": predict_s}
    )
    tracker.artifact(meta_path)
    tracker.end()
    log.info(
        "done: %s, best val F1 %.3f, train %.0f s, predict %.0f s",
        name,
        best,
        train_s,
        predict_s,
    )
    return weights_path


def predict_only(
    cfg: dict[str, Any], site: str | None, weights: Path, name: str
) -> Path:
    """Predict a site's grid with saved weights (e.g. a model trained on another area)."""
    ucfg = cfg["unet"]
    paths = site_paths(cfg, site)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    image_path = paths.mosaic if ckpt["image"] == "mosaic" else paths.naip
    r = data.load_rasters(paths, image_path)
    device = pick_device(ucfg["device"])
    model = UNet(**ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    probs = predict_grid(
        model,
        r,
        ckpt["band_stats"],
        device,
        ucfg["infer_tile_px"],
        ucfg["infer_overlap_px"],
        2 ** ckpt["arch"]["depth"],
    )
    dest = paths.predictions / f"{name}.tif"
    write_raster(dest, probs, r.grid, mask=r.valid)
    (paths.predictions / f"{name}.json").write_text(
        json.dumps(
            {"model": name, "weights": str(weights.relative_to(REPO_ROOT))}, indent=2
        )
    )
    return dest


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image", default="mosaic", choices=["mosaic", "naip"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument(
        "--predict-with", type=Path, help="only predict, with these weights"
    )
    ap.add_argument(
        "--offstreet-share", type=float, help="override patches.offstreet_share"
    )
    args = ap.parse_args()
    cfg = load_config()
    if args.offstreet_share is not None:
        cfg["patches"]["offstreet_share"] = args.offstreet_share
    if args.predict_with:
        predict_only(cfg, args.site, args.predict_with.resolve(), args.name)
        return
    train(cfg, args.site, args.seed, args.image, args.epochs, args.name)


if __name__ == "__main__":
    main()

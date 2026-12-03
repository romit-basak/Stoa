"""Evaluate path-probability maps on held-out blocks.

Usage: python -m src.models.segmentation.evaluate [--site neu_boston] [--models a b ...]
                                                  [--split test]

For each model in predictions/ (or the ones named):

- the probability threshold is the one with the best path F1 on the val blocks;
- pixel precision, recall, F1 and IoU for the path class against the OSM labels on the
  test blocks (ignored pixels left out), and a relaxed version that counts a pixel as matched
  within `tolerance_m` (OSM lines are often a metre or two off the imagery);
- recall of known paths: the share of OSM path length, by type, within `tolerance_m` of a
  predicted path pixel, and the same for known informal paths (the >= 0.7 criterion);
- reliability of the probabilities (binned), and error by land cover (ESA WorldCover).

All of these treat OSM as the reference, and OSM misses paths: a correct detection of an
unmapped path counts as a false positive here. The visual audit (audit.py) looks at those.
Writes results/<model>.json and results/summary.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

from src.ingest.common import REPO_ROOT, setup_logging
from src.models.segmentation import imagery
from src.models.segmentation.config import (
    IGNORE,
    PATH,
    SPLIT_CODES,
    Grid,
    load_config,
    resolve,
    site_cfg,
    site_paths,
)
from src.models.segmentation.splits import block_layout
from src.models.segmentation.tracking import Tracker

log = logging.getLogger("stoa.segmentation")


def disk(radius_px: int) -> np.ndarray:
    y, x = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    return x * x + y * y <= radius_px * radius_px


def confusion(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(tp, fp, fn) of two boolean arrays."""
    return np.array(
        [(pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()],
        dtype=np.int64,
    )


def scores(c: np.ndarray) -> dict[str, float]:
    tp, fp, fn = (float(v) for v in c)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
    }


def block_windows(grid: Grid, blocks: gpd.GeoDataFrame, split: str, block_m: float):
    bpx, _, _ = block_layout(grid, block_m)
    for b in blocks[blocks.split == split].itertuples():
        r0, c0 = b.brow * bpx, b.bcol * bpx
        yield b, (r0, min(r0 + bpx, grid.height), c0, min(c0 + bpx, grid.width))


def land_cover_on_grid(path: Path, grid: Grid) -> np.ndarray:
    out = np.zeros(grid.shape, dtype=np.uint8)
    if not path.exists():
        return out
    with rasterio.open(path) as src:
        reproject(
            rasterio.band(src, 1),
            out,
            dst_transform=grid.transform,
            dst_crs=f"EPSG:{grid.crs}",
            resampling=Resampling.nearest,
            dst_nodata=0,
        )
    return out


def line_samples(ways: gpd.GeoDataFrame, step: float) -> gpd.GeoDataFrame:
    """Points every `step` m along each labelled path line, each carrying step m of length."""
    lines = ways[(ways.label_class == "path") & (ways.geom_kind == "line")]
    rows = []
    for w in lines.itertuples():
        g = w.geometry
        n = max(int(g.length // step), 1)
        d = (np.arange(n) + 0.5) * (g.length / n)
        pts = [g.interpolate(x) for x in d]
        for p in pts:
            rows.append(
                (w.way_id, w.ptype, bool(w.is_informal), g.length / n, p.x, p.y)
            )
    out = gpd.pd.DataFrame(
        rows, columns=["way_id", "ptype", "is_informal", "length_m", "x", "y"]
    )
    return out


def hits_at(
    binary: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: int
) -> np.ndarray:
    """True where any True pixel of `binary` lies within `radius` px of (row, col)."""
    h, w = binary.shape
    hit = np.zeros(len(rows), dtype=bool)
    dy, dx = np.nonzero(disk(radius))
    for oy, ox in zip(dy - radius, dx - radius):
        rr, cc = rows + oy, cols + ox
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        hit[ok] |= binary[rr[ok], cc[ok]]
    return hit


def max_near(
    prob: np.ndarray, rows: np.ndarray, cols: np.ndarray, radius: int
) -> np.ndarray:
    """The highest value of `prob` within `radius` px of each (row, col)."""
    h, w = prob.shape
    out = np.zeros(len(rows), dtype=prob.dtype)
    dy, dx = np.nonzero(disk(radius))
    for oy, ox in zip(dy - radius, dx - radius):
        rr, cc = rows + oy, cols + ox
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        out[ok] = np.maximum(out[ok], prob[rr[ok], cc[ok]])
    return out


def path_recall(
    samples,
    binary: np.ndarray,
    split: np.ndarray,
    code: int,
    grid: Grid,
    radius: int,
    region: np.ndarray | None = None,
    prob: np.ndarray | None = None,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Length-weighted recall of OSM paths in one split, overall, by type and for informal ones.

    `region` limits the samples to a mask (the model's predicted area, and any eval region)."""
    rows, cols = grid.rowcol(samples.x.to_numpy(), samples.y.to_numpy())
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    s = samples[inside].copy()
    rows, cols = rows[inside], cols[inside]
    keep = split[rows, cols] == code
    if region is not None:
        keep &= region[rows, cols]
    s, rows, cols = s[keep], rows[keep], cols[keep]
    s["hit"] = hits_at(binary, rows, cols, radius)
    out: dict[str, Any] = {}
    if prob is not None and thresholds:
        # Recall at every threshold, to show how the criterion moves with the operating point.
        near = max_near(prob, rows, cols, radius)
        w = s.length_m.to_numpy()
        inf = s.is_informal.to_numpy()
        out["by_threshold"] = {
            str(t): {
                "all": float((w * (near >= round(t * 255))).sum() / max(w.sum(), 1e-9)),
                "informal": float(
                    (w[inf] * (near[inf] >= round(t * 255))).sum()
                    / max(w[inf].sum(), 1e-9)
                ),
            }
            for t in thresholds
        }

    def summary(d) -> dict[str, Any]:
        if d.empty:
            return {"length_m": 0.0, "recall": None, "ways": 0}
        per_way = d.groupby("way_id").apply(
            lambda g: (g.hit * g.length_m).sum() / g.length_m.sum(),
            include_groups=False,
        )
        return {
            "length_m": float(d.length_m.sum()),
            "recall": float((d.hit * d.length_m).sum() / d.length_m.sum()),
            "ways": int(d.way_id.nunique()),
            "ways_half_found": int((per_way >= 0.5).sum()),
        }

    out["all"] = summary(s)
    out["by_type"] = {t: summary(g) for t, g in s.groupby("ptype")}
    out["informal"] = summary(s[s.is_informal])
    return out


def region_masks(scfg: dict[str, Any], grid: Grid, paths=None) -> dict[str, np.ndarray]:
    """Boolean masks of the evaluation regions: the grid covered by a list of tile globs,
    "naip" for the footprint of the NAIP clip put on the grid by prepare --naip, or "core" for
    the campus-core blocks."""
    out = {}
    for name, spec in (scfg.get("eval_regions") or {}).items():
        if spec == "core":
            blocks = gpd.read_parquet(paths.blocks)
            side_m = blocks.geometry.iloc[0].length / 4  # blocks are squares
            bpx = round(side_m / grid.res)
            m = np.zeros(grid.shape, dtype=bool)
            for b in blocks[blocks.in_core].itertuples():
                m[
                    b.brow * bpx : (b.brow + 1) * bpx, b.bcol * bpx : (b.bcol + 1) * bpx
                ] = True
            out[name] = m
            continue
        if spec == "naip":
            if paths is not None and paths.naip.exists():
                out[name] = imagery.read_raster(paths.naip)[1]
            continue
        m = np.zeros(grid.shape, dtype=bool)
        for t in imagery_tiles(spec):
            with rasterio.open(t) as src:
                b = src.bounds
            r0, c0 = grid.rowcol(b.left, b.top)
            r1, c1 = grid.rowcol(b.right, b.bottom)
            m[max(r0, 0) : max(r1, 0), max(c0, 0) : max(c1, 0)] = True
        out[name] = m
    return out


def imagery_tiles(globs: list[str]) -> list[str]:
    from src.models.segmentation.config import imagery_zips

    return [imagery.jp2_path(z) for z in imagery_zips({"imagery_globs": globs})]


def evaluate_model(
    name: str,
    cfg: dict[str, Any],
    ctx: dict[str, Any],
    eval_split: str = "test",
) -> dict[str, Any]:
    ecfg = cfg["evaluate"]
    grid: Grid = ctx["grid"]
    labels, split, blocks = ctx["labels"], ctx["split"], ctx["blocks"]
    probs, pmask = imagery.read_raster(ctx["paths"].predictions / f"{name}.tif")
    p_path = probs[0]
    radius = max(1, round(ecfg["tolerance_m"] / grid.res))
    tol = disk(radius)

    # Threshold on val.
    thresholds = ecfg["thresholds"]
    val_counts = np.zeros((len(thresholds), 3), dtype=np.int64)
    for _, (r0, r1, c0, c1) in block_windows(
        grid, blocks, "val", cfg["split"]["block_m"]
    ):
        lab = labels[r0:r1, c0:c1]
        m = (
            (split[r0:r1, c0:c1] == SPLIT_CODES["val"])
            & (lab != IGNORE)
            & pmask[r0:r1, c0:c1]
        )
        truth = lab[m] == PATH
        pv = p_path[r0:r1, c0:c1][m]
        for k, t in enumerate(thresholds):
            val_counts[k] += confusion(pv >= round(t * 255), truth)
    val_f1 = [scores(c)["f1"] for c in val_counts]
    best_t = float(thresholds[int(np.argmax(val_f1))])
    t255 = round(best_t * 255)
    binary = (p_path >= t255) & pmask

    code = SPLIT_CODES[eval_split]
    nb = ecfg["reliability_bins"]
    rel = np.zeros((nb, 2), dtype=np.float64)  # count, positives
    rel_p = np.zeros(nb, dtype=np.float64)
    strict = np.zeros(3, dtype=np.int64)
    relaxed_p = np.zeros(2, dtype=np.int64)  # matched predicted, all predicted
    relaxed_r = np.zeros(2, dtype=np.int64)  # matched truth, all truth
    lc_groups = ecfg["land_cover"]
    lc = ctx["land_cover"]
    by_lc = {g: np.zeros(3, dtype=np.int64) for g in lc_groups}
    per_block = []
    m_reg = ctx.get("region")
    for b, (r0, r1, c0, c1) in block_windows(
        grid, blocks, eval_split, cfg["split"]["block_m"]
    ):
        lab = labels[r0:r1, c0:c1]
        inside = (split[r0:r1, c0:c1] == code) & pmask[r0:r1, c0:c1]
        if m_reg is not None:
            inside &= m_reg[r0:r1, c0:c1]
        m = inside & (lab != IGNORE)
        if not m.any():
            continue
        pred = binary[r0:r1, c0:c1]
        truth = lab == PATH
        c = confusion(pred[m], truth[m])
        strict += c
        per_block.append(
            {"block_id": b.block_id, **scores(c), "path_px": int(truth[m].sum())}
        )
        near_truth = ndimage.binary_dilation(truth, tol)
        near_pred = ndimage.binary_dilation(pred, tol)
        relaxed_p += [int((pred & m & near_truth).sum()), int((pred & m).sum())]
        relaxed_r += [int((truth & m & near_pred).sum()), int((truth & m).sum())]
        pv = p_path[r0:r1, c0:c1][m].astype(np.float64) / 255
        idx = np.minimum((pv * nb).astype(int), nb - 1)
        rel[:, 0] += np.bincount(idx, minlength=nb)
        rel[:, 1] += np.bincount(idx, weights=truth[m].astype(float), minlength=nb)
        rel_p += np.bincount(idx, weights=pv, minlength=nb)
        lcw = lc[r0:r1, c0:c1]
        for g, classes in lc_groups.items():
            mg = m & np.isin(lcw, classes)
            by_lc[g] += confusion(pred[mg], truth[mg])

    reliability = [
        {
            "bin": f"{k / nb:.1f}-{(k + 1) / nb:.1f}",
            "pixels": int(rel[k, 0]),
            "mean_predicted": float(rel_p[k] / rel[k, 0]) if rel[k, 0] else None,
            "observed_path_share": float(rel[k, 1] / rel[k, 0]) if rel[k, 0] else None,
        }
        for k in range(nb)
    ]
    total = rel[:, 0].sum()
    ece = float(
        sum(
            rel[k, 0] / total * abs(rel_p[k] / rel[k, 0] - rel[k, 1] / rel[k, 0])
            for k in range(nb)
            if rel[k, 0]
        )
    )
    rp = relaxed_p[0] / max(relaxed_p[1], 1)
    rr = relaxed_r[0] / max(relaxed_r[1], 1)
    area = pmask if m_reg is None else pmask & m_reg
    recall = path_recall(
        ctx["samples"],
        binary,
        split,
        code,
        grid,
        radius,
        area,
        prob=np.where(pmask, p_path, 0).astype(np.uint8),
        thresholds=thresholds,
    )
    lc_scores = {
        g: {**scores(c), "path_px": int(c[0] + c[2])} for g, c in by_lc.items()
    }
    for g, c in by_lc.items():
        lc_scores[g]["path_px"] = int(c[0] + c[2])
    f1s = [b["f1"] for b in per_block if b["path_px"] > 500]
    return {
        "model": name,
        "split": eval_split,
        "threshold": best_t,
        "val_f1_by_threshold": dict(zip(map(str, thresholds), val_f1)),
        "pixel": scores(strict),
        "pixel_relaxed": {
            "precision": float(rp),
            "recall": float(rr),
            "f1": float(2 * rp * rr / (rp + rr)) if rp + rr else 0.0,
            "tolerance_m": ecfg["tolerance_m"],
        },
        "known_path_recall": recall,
        "reliability": reliability,
        "ece": ece,
        "land_cover": lc_scores,
        "blocks": len(per_block),
        "block_f1_quartiles": np.percentile(f1s, [25, 50, 75]).tolist()
        if f1s
        else None,
        "per_block": per_block,
    }


def context(cfg: dict[str, Any], site: str | None) -> dict[str, Any]:
    paths = site_paths(cfg, site)
    scfg = site_cfg(cfg, site)
    grid = paths.grid()
    ways = gpd.read_parquet(paths.ways)
    return {
        "paths": paths,
        "grid": grid,
        "labels": imagery.read_raster(paths.labels)[0][0],
        "split": imagery.read_raster(paths.split)[0][0],
        "blocks": gpd.read_parquet(paths.blocks),
        "samples": line_samples(ways, cfg["evaluate"]["sample_step_m"]),
        "land_cover": land_cover_on_grid(resolve(scfg["worldcover"]), grid),
        "regions": region_masks(scfg, grid, paths),
    }


def headline(res: dict[str, Any]) -> dict[str, Any]:
    kr = res["known_path_recall"]
    return {
        "threshold": res["threshold"],
        "pixel_f1": res["pixel"]["f1"],
        "pixel_iou": res["pixel"]["iou"],
        "pixel_precision": res["pixel"]["precision"],
        "pixel_recall": res["pixel"]["recall"],
        "relaxed_f1": res["pixel_relaxed"]["f1"],
        "known_path_recall": kr["all"]["recall"],
        "informal_recall": kr["informal"]["recall"],
        "informal_ways": kr["informal"]["ways"],
        "informal_length_m": kr["informal"]["length_m"],
        "ece": res["ece"],
    }


def ensemble(paths, names: list[str], dest_name: str) -> str:
    """Average the probability maps of several models (e.g. seeds) into one prediction."""
    acc, mask = None, None
    for n in names:
        probs, m = imagery.read_raster(paths.predictions / f"{n}.tif")
        acc = probs.astype(np.uint16) if acc is None else acc + probs
        mask = m if mask is None else mask & m
        del probs
    mean = np.round(acc / len(names)).astype(np.uint8)
    imagery.write_raster(
        paths.predictions / f"{dest_name}.tif", mean, paths.grid(), mask=mask
    )
    # Each member's metadata (and so its weights path) goes in, so the ensemble's version hash
    # (vectorize.model_version_of) changes when any member changes.
    members = {}
    for n in names:
        meta = paths.predictions / f"{n}.json"
        members[n] = json.loads(meta.read_text()) if meta.exists() else {}
        weights = members[n].get("weights")
        if weights and (REPO_ROOT / weights).exists():
            members[n]["weights_sha256"] = hashlib.sha256(
                (REPO_ROOT / weights).read_bytes()
            ).hexdigest()
        members[n].pop("history", None)
    (paths.predictions / f"{dest_name}.json").write_text(
        json.dumps({"model": dest_name, "members": members}, indent=2)
    )
    return dest_name


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ensemble", nargs="*", help="average these predictions first")
    ap.add_argument("--as", dest="as_name", help="name of the averaged prediction")
    args = ap.parse_args()
    cfg = load_config()
    paths = site_paths(cfg, args.site)
    if args.ensemble:
        ensemble(paths, args.ensemble, args.as_name)
    ctx = context(cfg, args.site)
    names = args.models or sorted(p.stem for p in paths.predictions.glob("*.tif"))
    paths.results.mkdir(parents=True, exist_ok=True)
    summary_path = paths.results / f"summary_{args.split}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in names:
        res = evaluate_model(name, cfg, ctx, args.split)
        regions = {}
        for region, mask in ctx["regions"].items():
            sub = evaluate_model(name, cfg, {**ctx, "region": mask}, args.split)
            regions[region] = headline(sub)
            res[f"region_{region}"] = sub
        (paths.results / f"{name}_{args.split}.json").write_text(
            json.dumps(res, indent=2)
        )
        summary[name] = {**headline(res), "regions": regions}
        tracker = Tracker(
            REPO_ROOT / cfg["models_dir"] / "mlruns",
            f"eval_{name}_{args.split}",
            {"model": name, "site": paths.site, "split": args.split},
        )
        tracker.metrics({k: v for k, v in headline(res).items() if v is not None})
        tracker.artifact(paths.results / f"{name}_{args.split}.json")
        tracker.end()
        log.info("%s: %s", name, json.dumps(summary[name]))
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("wrote %s", summary_path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()

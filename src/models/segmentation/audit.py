"""Render image crops of the top candidate paths for a visual precision audit.

Usage: python -m src.models.segmentation.audit [--site neu_boston] [--splits test val] [--n 40]

Takes the candidates in detected_paths.parquet that lie in held-out blocks, ranks them by mean
probability, and writes contact sheets of crops (the imagery alone, then with the candidate
drawn in red and mapped OSM ways in thin cyan) to data/interim/segmentation/<site>/audit/.
A person (or the agent) then sorts each candidate into: visible path, unmapped sidewalk or
plaza, road or parking, or false positive. That sorting is a visual judgement, not ground
truth. The crops are scratch output and stay out of git.
"""

from __future__ import annotations

import argparse
import json
import logging

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window

from src.ingest.common import setup_logging
from src.models.segmentation.config import load_config, site_paths

log = logging.getLogger("stoa.segmentation")


def stretch(rgb: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(rgb, [1, 99])
    return np.clip((rgb.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--splits", nargs="*", default=["test", "val"])
    ap.add_argument("--n", type=int)
    ap.add_argument("--per-sheet", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    acfg = cfg["audit"]
    paths = site_paths(cfg, args.site)
    grid = paths.grid()
    cands = gpd.read_parquet(paths.detected).to_crs(grid.crs)
    cands = cands[cands.split.isin(args.splits)]
    cands = cands.sort_values("mean_probability", ascending=False).head(
        args.n or acfg["top_n"]
    )
    ways = gpd.read_parquet(paths.ways)
    ways = ways[ways.geom_kind == "line"]
    out = paths.interim / "audit"
    out.mkdir(parents=True, exist_ok=True)
    half = acfg["crop_m"] / 2
    index = []
    with rasterio.open(paths.mosaic) as src:
        per = args.per_sheet
        for s in range(0, len(cands), per):
            chunk = cands.iloc[s : s + per]
            fig, axes = plt.subplots(
                len(chunk), 2, figsize=(8, 4 * len(chunk)), squeeze=False
            )
            for k, c in enumerate(chunk.itertuples()):
                cx, cy = c.geometry.centroid.x, c.geometry.centroid.y
                span = max(half, c.length_m / 2 + 8)
                col = (cx - span - grid.x0) / grid.res
                row = (grid.y0 - (cy + span)) / grid.res
                size = 2 * span / grid.res
                rgb = src.read(
                    [1, 2, 3], window=Window(col, row, size, size), boundless=True
                )
                img = stretch(rgb.transpose(1, 2, 0))
                ext = (cx - span, cx + span, cy - span, cy + span)
                for j, ax in enumerate(axes[k]):
                    ax.imshow(img, extent=ext)
                    if j == 1:
                        near = ways.cx[ext[0] : ext[1], ext[2] : ext[3]]
                        for g in near.geometry:
                            ax.plot(*g.xy, color="cyan", lw=0.6, alpha=0.8)
                        ax.plot(*c.geometry.xy, color="red", lw=1.6)
                    ax.set_xlim(ext[0], ext[1])
                    ax.set_ylim(ext[2], ext[3])
                    ax.set_xticks([])
                    ax.set_yticks([])
                n = s + k + 1
                axes[k][0].set_title(
                    f"#{n} {c.candidate_id}  p={c.mean_probability:.2f}  {c.length_m:.0f} m",
                    fontsize=8,
                    loc="left",
                )
                index.append(
                    {
                        "n": n,
                        "candidate_id": c.candidate_id,
                        "mean_probability": c.mean_probability,
                        "length_m": c.length_m,
                        "split": c.split,
                        "sheet": f"sheet_{s // per + 1:02d}.png",
                    }
                )
            fig.tight_layout()
            fig.savefig(out / f"sheet_{s // per + 1:02d}.png", dpi=80)
            plt.close(fig)
    (out / "index.json").write_text(json.dumps(index, indent=2))
    log.info("%d crops in %d sheets -> %s", len(index), -(-len(index) // per), out)


if __name__ == "__main__":
    main()

"""Figures and tables for docs/models/segmentation.md.

Usage: python -m src.models.segmentation.report [--site neu_boston] [--models a b ...]

Writes docs/models/figures/segmentation_blocks_<site>.png (the block split map, with mapped
paths and the known informal ones), segmentation_reliability_<site>.png, and prints a Markdown
results table from results/summary_test.json. Neither figure shows imagery.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import geopandas as gpd
import numpy as np

from src.ingest.common import REPO_ROOT
from src.models.segmentation.config import load_config, site_paths

FIGURES = REPO_ROOT / "docs" / "models" / "figures"
SPLIT_COLOURS = {
    "train": "#d9d9d9",
    "val": "#f2c14e",
    "test": "#5b8fd9",
    "dropped": "white",
}


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def block_map(cfg: dict[str, Any], site: str | None) -> str:
    plt = pyplot()
    paths = site_paths(cfg, site)
    blocks = gpd.read_parquet(paths.blocks)
    ways = gpd.read_parquet(paths.ways)
    lines = ways[(ways.geom_kind == "line") & (ways.label_class == "path")]
    lines = lines.clip(blocks[blocks.split != "dropped"].union_all())
    b = blocks.total_bounds
    fig, ax = plt.subplots(figsize=(8, 8 * (b[3] - b[1]) / (b[2] - b[0])))
    for name, colour in SPLIT_COLOURS.items():
        sub = blocks[blocks.split == name]
        if len(sub):
            sub.plot(ax=ax, color=colour, edgecolor="white", linewidth=0.4, label=name)
    lines.plot(ax=ax, color="#333333", linewidth=0.15)
    lines[lines.is_informal].plot(ax=ax, color="#d95f02", linewidth=1.2)
    core = blocks[blocks.in_core]
    if len(core):
        core.dissolve().boundary.plot(ax=ax, color="#08306b", linewidth=1.5)
    ax.set_title(
        f"{paths.site}: {(blocks.split == 'train').sum()} train, {(blocks.split == 'val').sum()}"
        f" val, {(blocks.split == 'test').sum()} test blocks of {cfg['split']['block_m']} m; "
        "campus core outlined; known informal paths in orange",
        fontsize=8,
    )
    ax.set_axis_off()
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color=c, label=n) for n, c in SPLIT_COLOURS.items() if n != "dropped"
        ],
        loc="lower left",
        fontsize=8,
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    dest = FIGURES / f"segmentation_blocks_{paths.site}.png"
    fig.savefig(dest, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(dest.relative_to(REPO_ROOT))


def reliability(
    cfg: dict[str, Any], site: str | None, models: list[str], region: str | None = None
) -> str:
    plt = pyplot()
    paths = site_paths(cfg, site)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--")
    for m in models:
        f = paths.results / f"{m}_test.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        if region:
            res = res[f"region_{region}"]
        pts = [
            (b["mean_predicted"], b["observed_path_share"])
            for b in res["reliability"]
            if b["pixels"] > 1000
        ]
        x, y = zip(*pts)
        ax.plot(x, y, marker="o", ms=3, lw=1.2, label=f"{m} (ECE {res['ece']:.3f})")
    ax.set_xlabel("predicted path probability")
    ax.set_ylabel("share of pixels labelled path (OSM)")
    ax.legend(fontsize=7)
    dest = FIGURES / f"segmentation_reliability_{paths.site}.png"
    fig.savefig(dest, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(dest.relative_to(REPO_ROOT))


def table(
    cfg: dict[str, Any],
    site: str | None,
    models: list[str] | None,
    region: str | None = None,
) -> str:
    paths = site_paths(cfg, site)
    summary = json.loads((paths.results / "summary_test.json").read_text())
    models = models or list(summary)
    if region:
        summary = {m: summary[m]["regions"][region] for m in models}
    head = (
        "| Model | Threshold | Pixel F1 | Pixel IoU | Relaxed F1 | Known-path recall | "
        "Informal recall (ways) | ECE |\n|---|---|---|---|---|---|---|---|"
    )
    rows = []
    for m in models:
        s = summary[m]
        inf = s["informal_recall"]
        rows.append(
            f"| {m} | {s['threshold']:.2f} | {s['pixel_f1']:.3f} | {s['pixel_iou']:.3f} | "
            f"{s['relaxed_f1']:.3f} | {s['known_path_recall']:.3f} | "
            f"{'n/a' if inf is None else f'{inf:.3f}'} ({s['informal_ways']}) | {s['ece']:.3f} |"
        )
    return "\n".join([head, *rows])


def seed_summary(
    cfg: dict[str, Any], site: str | None, prefix: str, region: str | None = None
) -> dict[str, Any]:
    """Mean, min and max over seeds for every headline metric of models named <prefix>_s<k>."""
    paths = site_paths(cfg, site)
    summary = json.loads((paths.results / "summary_test.json").read_text())
    seeds = {k: v for k, v in summary.items() if k.startswith(f"{prefix}_s")}
    if region:
        seeds = {k: v["regions"][region] for k, v in seeds.items()}
    out = {"seeds": sorted(seeds)}
    keys = [
        k for k, v in next(iter(seeds.values())).items() if isinstance(v, (int, float))
    ]
    for k in keys:
        vals = np.array([v[k] for v in seeds.values() if v[k] is not None], dtype=float)
        if len(vals):
            out[k] = {"mean": vals.mean(), "min": vals.min(), "max": vals.max()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--seeds-prefix", nargs="*", default=[])
    ap.add_argument("--region", help="report this evaluation region only")
    args = ap.parse_args()
    cfg = load_config()
    print(block_map(cfg, args.site))
    if args.models:
        print(reliability(cfg, args.site, args.models, args.region))
    print(table(cfg, args.site, args.models, args.region))
    for p in args.seeds_prefix:
        print(p, json.dumps(seed_summary(cfg, args.site, p, args.region), indent=1))


if __name__ == "__main__":
    main()

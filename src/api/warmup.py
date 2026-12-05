"""Compile the scenario engine's numba kernels while the API image is built.

    python -m src.api.warmup     # in ops/gcp/api.Dockerfile, as the user the API runs as

The engine's network metrics are numba functions compiled on first use (`cache=True`). In a
fresh container the first closure would pay that compile (about 13 s on a laptop) on top of
the recompute itself. Running one closure and one added entrance here, through the same
runtime the API uses, writes the compiled kernels to NUMBA_CACHE_DIR inside the image, so
every new instance starts with them. NUMBA_CPU_NAME=generic must be set both here and at run
time, or the cache built on the runner's CPU isn't used on Cloud Run's.

It also checks the image: the release must carry every table the agent routes read (the
graph, the OSM layers, the venue outlines), so a release that can't serve them fails the
build instead of answering 500 later. Exits non-zero on any failure.
"""

from __future__ import annotations

import logging
import os
import sys
import time

from src.ingest.common import setup_logging

log = logging.getLogger("stoa.api.warmup")


def entrance_point(
    runtime, segment_id: str, offset_m: float = 5.0
) -> tuple[float, float]:
    """[lon, lat] a few metres from the middle of a segment, for a test entrance."""
    import geopandas as gpd

    from src.features.common import site_settings

    site = site_settings(runtime.site)
    edges = gpd.read_parquet(
        site.graph_dir / "edges.parquet", columns=["segment_id", "geometry"]
    )
    line = edges.loc[edges["segment_id"] == segment_id, "geometry"].iloc[0]
    mid = line.interpolate(0.5, normalized=True)
    pt = gpd.GeoSeries.from_xy([mid.x], [mid.y + offset_m], crs=edges.crs).to_crs(4326)
    return float(pt.x.iloc[0]), float(pt.y.iloc[0])


def warm(runtime, segment_id: str) -> dict[str, float]:
    """Run one closure and one entrance; return their times in seconds."""
    from src.agents.scenario import NetworkEdit

    times = {}
    t = time.perf_counter()
    runtime.edited_tables([NetworkEdit(kind="close", segment_ids=(segment_id,))])
    times["closure_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    point = entrance_point(runtime, segment_id)
    runtime.edited_tables(
        [
            NetworkEdit(
                kind="add_entrance", point=point, label="warm-up", ref="entrance-1"
            )
        ]
    )
    times["entrance_s"] = round(time.perf_counter() - t, 1)
    return times


def served_variant(site: str | None) -> str:
    """The variant the API serves the agent with: the site's first served variant (rich for
    the training site, portable for a site served portable only)."""
    from src.features.common import load_features_config
    from src.ingest.common import load_config

    site = site or load_features_config()["counts_hourly"]["site"]
    return next(iter(load_config()["sites"][site].get("serve_variants", ("rich",))))


def main() -> int:
    from src.agents.runtime import FlowRuntime
    from src.api.app import example_segment

    setup_logging()
    site = os.environ.get("STOA_SITE") or None
    variant = served_variant(site)
    uri = os.environ.get(f"STOA_MODEL_URI_{variant.upper()}", f"/app/serving/{variant}")
    runtime = FlowRuntime.load(uri, site, variant)
    # A site with no count sensors has no sensor segment to name: any served one will do.
    segment = example_segment(runtime.tables) or next(
        iter(runtime.tables.segments.index), None
    )
    if segment is None:
        log.error("the served tables name no segment to warm up on")
        return 1
    log.info("warming up on %s (cache: %s)", segment, os.environ.get("NUMBA_CACHE_DIR"))
    log.info("done: %s", warm(runtime, segment))
    return 0


if __name__ == "__main__":
    sys.exit(main())

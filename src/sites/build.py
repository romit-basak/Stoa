"""Build a Stoa site from a drawn box, in-process, in the order stoa_site_build runs.

    python -m src.sites.build --bbox minLon,minLat,maxLon,maxLat [--force]

`build_site(bbox, progress=callback)` derives the site record (src/sites/derive.py), writes
it as site.yaml so every config reader sees the site, then runs the stages:

    osm, dem, landcover, weather, calendars,      pull the public layers for the box
    extract, graph, features, shade,              the OSM feature stages
    tables, venues, gazetteer, checks             serving tables, venue proposals, places,
                                                  and the segment checks

Each stage's seconds are recorded. The DEM, land cover and weather are optional: when one
fails, the stage is marked skipped and the build goes on (slope or land cover is then
missing, which the portable model takes as missing). Any other failure stops the build with
a message for a person, in BuildFailed and in build.json.

`progress` is called with the build's status whenever a stage starts and when the build
ends, in the shape GET /sites/{site_id} answers (docs/api/explore_api.md).

Outputs: <site_dir>/<site_id>/site.yaml (the record, with its metering: area, segments,
build seconds) and build.json (stages, seconds, segments, area); the layers go where any
site's go (data/raw, data/interim/osm/<site_id>, data/processed/features/<site_id>).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.ingest.common import load_config, setup_logging, site_dir
from src.sites.derive import BoxRejected, SiteRecord, derive, reverse_geocode

log = logging.getLogger("stoa.sites")

STAGES = [
    "osm",
    "dem",
    "landcover",
    "weather",
    "calendars",
    "extract",
    "graph",
    "features",
    "shade",
    "tables",
    "venues",
    "gazetteer",
    "checks",
]
# A failure here leaves a column missing rather than the site unusable.
OPTIONAL = {"dem", "landcover", "weather"}
# Pulls that start with the OSM fetch, in threads.
PARALLEL = ["dem", "landcover", "weather", "calendars"]


class BuildFailed(RuntimeError):
    """A build that stopped; the message is for the person who drew the box."""

    def __init__(self, message: str, stage: str | None = None):
        super().__init__(message)
        self.stage = stage


# --------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------


def _site(record: SiteRecord):
    from src.features.common import load_features_config, site_settings

    data_cfg, fcfg = load_config(), load_features_config()
    return site_settings(record.site_id, data_cfg, fcfg), data_cfg, fcfg


def _stamp(record: SiteRecord, stage: str) -> None:
    """The stage's fingerprint, so a later `src.features.osm --if-stale` run skips it."""
    from src.features.osm import fingerprints, write_stamp

    site, data_cfg, fcfg = _site(record)
    write_stamp(site, stage, fingerprints(site, fcfg, data_cfg)[stage])


def stage_osm(record: SiteRecord) -> dict[str, Any]:
    from src.ingest import osm

    path = osm.run(record.site_id, refresh=True)
    source = osm.box_source(load_config(), record.site_id)
    return {"source": source, "mb": round(path.stat().st_size / 1e6, 2)}


def stage_dem(record: SiteRecord) -> dict[str, Any]:
    from src.ingest import dem

    if record.dem_source == "none":
        return {"skipped": "no DEM covers this latitude"}
    dem.run(record.site_id)
    return {"source": record.dem_source}


def stage_landcover(record: SiteRecord) -> dict[str, Any]:
    from src.ingest import worldcover

    worldcover.run(record.site_id)
    return {"tiles": record.worldcover_tiles}


def stage_weather(record: SiteRecord) -> dict[str, Any]:
    from src.ingest import weather

    days = load_config()["box_sites"]["weather_recent_days"]
    weather.run(record.site_id, recent_days=days)
    return {"days": days}


def stage_calendars(record: SiteRecord) -> dict[str, Any]:
    from src.ingest import calendars

    calendars.run(record.site_id)
    return {"holidays": record.holidays.get("country") or "none"}


def stage_extract(record: SiteRecord) -> dict[str, Any]:
    import geopandas as gpd
    import shapely

    from src.features.osm_extract import extract

    site, _, fcfg = _site(record)
    counts = extract(site, fcfg)
    ways = gpd.read_parquet(site.interim / "ways.parquet", columns=["geometry"])
    box = gpd.GeoSeries([shapely.box(*record.bbox)], crs=4326).to_crs(site.crs)[0]
    if not ways.intersects(box).any():
        raise BuildFailed("OpenStreetMap has no walkable ways in this box.", "extract")
    _stamp(record, "extract")
    return counts


def stage_graph(record: SiteRecord) -> dict[str, Any]:
    from src.features.graph import graph

    site, _, fcfg = _site(record)
    out = graph(site, fcfg)
    _stamp(record, "graph")
    return {"segments": out.get("segments")} if isinstance(out, dict) else {}


def stage_features(record: SiteRecord) -> dict[str, Any]:
    import pandas as pd

    from src.features.segment_features import segment_features

    site, _, fcfg = _site(record)
    out = segment_features(site, fcfg)
    _stamp(record, "features")
    mask = pd.read_parquet(
        site.processed / "osm_segment_features.parquet", columns=["in_feature_mask"]
    )["in_feature_mask"]
    return {"segments": out["segments"], "segments_in_box": int(mask.sum())}


def stage_shade(record: SiteRecord) -> dict[str, Any]:
    from src.features.shade import shade

    site, data_cfg, fcfg = _site(record)
    shade(site, fcfg, data_cfg)
    _stamp(record, "shade")
    return {}


def stage_tables(record: SiteRecord) -> dict[str, Any]:
    from src.features import osm_tables

    site, _, _ = _site(record)
    osm_tables.build(site)
    return {}


def stage_venues(record: SiteRecord) -> dict[str, Any]:
    """Venue proposals from OSM outlines, when src.features.osm_tables has detect_venues."""
    from src.features import osm_tables

    detect = getattr(osm_tables, "detect_venues", None)
    if detect is None:
        return {"skipped": "no venue detection yet"}
    site, _, _ = _site(record)
    out = detect(site)
    return {"venues": len(out)} if hasattr(out, "__len__") else {}


def stage_gazetteer(record: SiteRecord) -> dict[str, Any]:
    from src.agents import gazetteer

    site, _, _ = _site(record)
    places = gazetteer.build(record.site_id)
    site.processed.mkdir(parents=True, exist_ok=True)
    places.to_parquet(site.processed / "gazetteer.parquet", index=False)
    return {"places": len(places)}


def stage_checks(record: SiteRecord) -> dict[str, Any]:
    from src.pipeline import validate_segments
    from src.pipeline.validate import ValidationError

    try:
        report = validate_segments.run(record.site_id)
    except ValidationError as e:
        raise BuildFailed(f"The segment checks failed ({e}).", "checks") from e
    warnings = [c["name"] for c in report["checks"] if not c["passed"]]
    return {"passed": True, "warnings": warnings}


STEPS: dict[str, Callable[[SiteRecord], dict[str, Any] | None]] = {
    name: globals()[f"stage_{name}"] for name in STAGES
}


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


def build_json_path(site_id: str) -> Path:
    return site_dir() / site_id / "build.json"


def read_build(site_id: str) -> dict[str, Any] | None:
    path = build_json_path(site_id)
    return json.loads(path.read_text()) if path.exists() else None


def list_sites() -> list[dict[str, Any]]:
    """Boxes built or building, most recent first (GET /sites): site_id, status, bbox, label."""
    rows = []
    for path in site_dir().glob("*/build.json"):
        doc = json.loads(path.read_text())
        rows.append((path.stat().st_mtime, doc))
    rows.sort(key=lambda r: r[0], reverse=True)
    return [
        {k: doc.get(k) for k in ("site_id", "status", "bbox", "label")}
        for _, doc in rows
    ]


def status(
    record: SiteRecord,
    state: str,
    stage: str | None,
    stages: list[dict[str, Any]],
    elapsed: float,
    error: str | None = None,
) -> dict[str, Any]:
    """The build's status, in the shape of GET /sites/{site_id}."""
    return {
        "site_id": record.site_id,
        "status": state,
        "stage": stage,
        "stages": [dict(s) for s in stages],
        "elapsed_s": round(elapsed, 1),
        "bbox": record.bbox,
        "area_km2": record.area_km2,
        "label": record.label,
        "error": error,
        "metering": record.metering(),
    }


def _failure_message(stage: str, e: Exception) -> str:
    if isinstance(e, BuildFailed):
        return str(e)
    from src.ingest.osm import NO_SOURCE, NoMapSource, OverpassFailed

    if isinstance(e, (NoMapSource, OverpassFailed)):
        return NO_SOURCE
    return f"The {stage} step failed ({type(e).__name__}: {e})."


def build_site(
    bbox,
    progress: Callable[[dict[str, Any]], None] | None = None,
    force: bool = False,
    lookup=reverse_geocode,
    steps: dict[str, Callable[[SiteRecord], Any]] | None = None,
) -> SiteRecord:
    """Build the site for bbox (or return it at once when it's built and not `force`).

    Raises BoxRejected for a box that can't be built and BuildFailed when a stage fails.
    """
    record = derive(bbox, lookup=lookup)
    done = read_build(record.site_id)
    if done and done.get("status") == "ready" and not force:
        record = SiteRecord.read(record.site_id)
        if progress:
            progress(status(record, "ready", None, done["stages"], done["build_s"]))
        return record

    steps = {**STEPS, **(steps or {})}
    record.status = "building"
    record.segments = record.segments_total = record.build_s = None
    record.write()
    _write_build(record, "building", [], None)
    stages: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    # The other pulls don't depend on OSM, so they run while it downloads; each stage still
    # reports its own seconds, and the build waits for it at its place in the order.
    pool = ThreadPoolExecutor(max_workers=len(PARALLEL))
    pending = {name: pool.submit(_timed, steps[name], record) for name in PARALLEL}
    try:
        for name in STAGES:
            if progress:
                elapsed = time.perf_counter() - t0
                progress(status(record, "building", name, stages, elapsed))
            future = pending.get(name)
            seconds, info, error = (
                future.result() if future else _timed(steps[name], record)
            )
            if error is None:
                stages.append({"name": name, "seconds": seconds, **(info or {})})
                log.info("%s: %s done in %.1f s", record.site_id, name, seconds)
                if name == "features":
                    record.segments = (info or {}).get("segments_in_box")
                    record.segments_total = (info or {}).get("segments")
            elif name in OPTIONAL and not isinstance(error, BuildFailed):
                log.warning("%s failed, going on without it: %s", name, error)
                skipped = type(error).__name__
                stages.append({"name": name, "seconds": seconds, "skipped": skipped})
            else:
                stages.append({"name": name, "seconds": seconds, "failed": True})
                message = _failure_message(name, error)
                elapsed = time.perf_counter() - t0
                _finish(record, "failed", stages, elapsed, message, progress)
                raise BuildFailed(message, name) from error
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    _finish(record, "ready", stages, time.perf_counter() - t0, None, progress)
    return record


def _timed(step, record) -> tuple[float, Any, Exception | None]:
    """Run a stage; (seconds, its result, the exception it raised or None)."""
    t = time.perf_counter()
    try:
        info, error = step(record), None
    except Exception as e:  # noqa: BLE001 (handed back; the build decides what it means)
        info, error = None, e
    return round(time.perf_counter() - t, 1), info, error


def _finish(record, state, stages, elapsed, error, progress) -> None:
    record.status = state
    record.build_s = round(elapsed, 1)
    record.write()
    _write_build(record, state, stages, error)
    if progress:
        progress(status(record, state, None, stages, elapsed, error))


def _write_build(record: SiteRecord, state: str, stages, error) -> None:
    doc = {
        "site_id": record.site_id,
        "status": state,
        "label": record.label,
        "bbox": record.bbox,
        "build_bbox": record.build_bbox,
        "area_km2": record.area_km2,
        "segments": record.segments,
        "segments_total": record.segments_total,
        "build_s": record.build_s,
        "stages": stages,
        "error": error,
    }
    path = build_json_path(record.site_id)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.replace(path)


def parse_bbox(text: str) -> list[float]:
    parts = text.split(",")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--bbox needs minLon,minLat,maxLon,maxLat")
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise argparse.ArgumentTypeError("--bbox values must be numbers") from None


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bbox", type=parse_bbox, required=True)
    ap.add_argument("--force", action="store_true", help="rebuild a site already built")
    args = ap.parse_args()
    try:
        record = build_site(args.bbox, force=args.force)
    except (BoxRejected, BuildFailed) as e:
        raise SystemExit(str(e)) from None
    done = read_build(record.site_id)
    for s in done["stages"]:
        extra = {k: v for k, v in s.items() if k not in ("name", "seconds")}
        print(f"{s['name']:<10} {s['seconds']:>6.1f} s  {extra if extra else ''}")
    print(
        f"{record.site_id} ({record.label}): {record.segments} segments in the box, "
        f"{record.segments_total} in the build, {record.area_km2} km², "
        f"{record.build_s} s"
    )


if __name__ == "__main__":
    main()

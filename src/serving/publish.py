"""Publish the registry's champions as a serving release (stoa_train's `publish_champion`).

    python -m src.serving.publish             # publish if the champions changed
    python -m src.serving.publish --dry-run   # build the release locally, upload nothing

The prediction API on Cloud Run can't reach the team's MLflow (it runs on the VM, which is
off most of the day), so the serving image carries the model itself. This builds that
release from the registry and the feature tables, and puts it in the bucket:

    gs://stoa-dvc-data/serving/<site>/releases/<release>/
        rich/model/          the MLflow model of stoa-flow-rich@champion (a bundle)
        rich/model.json      its name, version, run id and training metrics
        portable/...         the same for stoa-flow-portable
        files/<repo path>    the tables the API reads (osm_segment_features.parquet, ...)
        release.json         what is in the release, from which commit and data version
        COMPLETE             written last: a release without it didn't finish
    gs://stoa-dvc-data/serving/<site>/CURRENT   the release to serve (its name)

The release name is the champion versions plus a hash of the tables
(`rich-v3_portable-v3_t1a2b3c4d`), so publishing twice is a no-op, and a new champion or a
refreshed table makes a new release. The past weather is published but left out of the hash:
the weather ingest re-downloads the current year on every run, so hashing it would make a new
release, and a redeploy, after every retrain even when nothing the model reads had changed.
The API uses the forecast for the last 92 days (src/api/weather.py, `covering`), so the
archive only serves older days, which a refresh doesn't change. A release carries the archive
as it was when the release was first built, and release.json records where it ends.

Each model is loaded and checked against the columns the API builds before anything is
uploaded (src/api/model.py), so a model the API can't serve is never published. After CURRENT
moves, .github/workflows/deploy-api.yml builds the image and deploys it: straight away when
STOA_GITHUB_DISPATCH_TOKEN is set (a workflow_dispatch of deploy-api.yml naming the release),
else at its next scheduled check.

Needs MLFLOW_TRACKING_URI and the bucket key (GOOGLE_APPLICATION_CREDENTIALS), as stoa_train's
other tasks do.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.ingest.common import REPO_ROOT, load_config, setup_logging

log = logging.getLogger("stoa.serving.publish")

VARIANTS = ("rich", "portable")
BUCKET = os.environ.get("STOA_SERVING_BUCKET", "stoa-dvc-data")
PREFIX = os.environ.get("STOA_SERVING_PREFIX", "serving").strip("/")
REPO = os.environ.get("STOA_GITHUB_REPO", "romit-basak/Stoa")
WORKFLOW = "deploy-api.yml"
BRANCH = "main"
MARKER = "COMPLETE"


def viewshed_paths(site: str) -> tuple[list[Path], list[Path]]:
    """(area files, the site's direction splits) for POST /storefronts/compare.

    The area is `serving.<site>` in configs/viewshed.yaml; a site without one has none.
    The API reads only these: the eye points and eye links stay out of the release.
    """
    from src.viewshed.surface import viewshed_config

    cfg = viewshed_config()
    area = cfg.get("serving", {}).get(site)
    if area is None:
        return [], []
    base = Path(cfg["links"]["out_dir"])
    files = ["face_points.parquet", "visibility_links.parquet", "links_meta.json"]
    return [base / area / f for f in files], [base / site / "direction_splits.parquet"]


def served_variants(site: str) -> tuple[str, ...]:
    """The variants a site is served with (`sites.<site>.serve_variants`, else both)."""
    return tuple(load_config()["sites"][site].get("serve_variants", VARIANTS))


def table_paths(site: str) -> list[Path]:
    """The data files the API reads, relative to the repo.

    Configs (calendars, events log, agent settings) are code and travel with the image's
    source; these are the data files. Required:
    - the tables src/api/features.py reads at startup;
    - the graph and the OSM layers the agent routes read (src/agents/runtime.py, the
      scenario engine in src/scenarios/closures.py, the gazetteer and the walker forecast),
      including the build's venue outlines and transit lines (src/features/osm_tables.py),
      so the image needs no OSM extract.

    The footpath steepness table is required only for a site served with the rich model.

    Optional, published when present:
    - shade, venue distances and AFL attendance;
    - the venues detected from OSM tags (src/features/osm_tables.py detect_venues);
    - the building footprints, which the chokepoint microsimulation cuts out of the
      walkable area;
    - the steepness table of a site served portable only;
    - the gazetteer (the agent builds it from the layers above when it's missing);
    - the CLUE jobs and business points (`surroundings.sites.<site>`). Without them a
      closure leaves the rich model's job and business counts as they were;
    - the past weather, for agent runs on days the forecast doesn't cover;
    - the storefront visibility tables (`viewshed_paths`), which aren't DVC-tracked:
      `sync_viewshed` fetches them from the bucket first.
    """
    from src.features.common import load_features_config

    data_cfg, fcfg = load_config(), load_features_config()
    feats = Path(fcfg["processed_dir"]) / "features" / site
    osm = Path(fcfg["interim_dir"]) / "osm" / site
    raw = Path(data_cfg["raw_dir"])
    # The footpath steepness survey is Melbourne's own and only the rich model reads it, so
    # a site served portable only (sites.<site>.serve_variants) doesn't need it.
    steepness = feats / "segment_steepness.parquet"
    rich = "rich" in served_variants(site)
    required = [
        feats / "osm_segment_features.parquet",
        *([steepness] if rich else []),
        raw / "calendars" / f"{site}_public_holidays.csv",
        osm / "graph" / "edges.parquet",
        osm / "graph" / "nodes.parquet",
        osm / "graph" / "routing_edges.parquet",
        osm / "pois.parquet",
        osm / "transit.parquet",
        osm / "entrances.parquet",
        osm / "plazas.parquet",
        osm / "venues.parquet",
        osm / "transit_lines.parquet",
    ]
    surroundings = fcfg.get("surroundings", {}).get("sites", {}).get(site, {})
    area_files, splits = viewshed_paths(site)
    optional = [
        feats / "osm_segment_shade.parquet",
        feats / "shade_meta.json",
        feats / "osm_segment_venue_dist.parquet",
        raw / "events" / "afl_attendance.csv",
        osm / "graph" / "segment_lineage.parquet",
        feats / "gazetteer.parquet",
        osm / "detected_venues.parquet",
        osm / "buildings.parquet",
        *([] if rich else [steepness]),
        *(
            raw / surroundings[k]
            for k in ("clue_blocks", "clue_jobs", "businesses")
            if k in surroundings
        ),
        *sorted(
            p.relative_to(REPO_ROOT)
            for p in (REPO_ROOT / raw / "weather").glob(f"{site}_openmeteo_*.json")
        ),
        *splits,
    ]
    missing = [str(p) for p in required if not (REPO_ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(
            f"the API needs {missing}; run the pipeline or dvc pull"
        )
    present = [p for p in optional if (REPO_ROOT / p).exists()]
    # The storefront tables go together or not at all: the API refuses a partial set.
    if area_files and all((REPO_ROOT / p).exists() for p in area_files):
        present += area_files
    elif area_files:
        log.warning(
            "no storefront tables for %s (%s): /storefronts/compare will answer 503",
            site,
            area_files[0].parent,
        )
    return required + present


def sync_viewshed(site: str, bucket: Any) -> list[Path]:
    """Download the site's storefront tables from gs://<bucket>/viewshed/ where missing.

    They're built on a laptop with the `viewshed` extra and uploaded by hand to the same
    paths under `viewshed/` that they have under data/viewshed/ (configs/viewshed.yaml
    `links.out_dir`). A file already on disk is kept. Returns the files downloaded.
    """
    area_files, splits = viewshed_paths(site)
    got = []
    for p in [*area_files, *splits]:
        dest = REPO_ROOT / p
        if dest.exists():
            continue
        # data/viewshed/<area>/x.parquet is viewshed/<area>/x.parquet in the bucket.
        blob = bucket.blob("/".join(p.parts[1:]))
        if not blob.exists():
            log.info("%s isn't in the bucket", blob.name)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dest), timeout=600)
        got.append(p)
    if got:
        log.info("downloaded %d storefront table(s) from the bucket", len(got))
    return got


def is_weather(p: Path) -> bool:
    """A past-weather file: published, but not part of the release name (module docstring)."""
    return p.parent == Path(load_config()["raw_dir"]) / "weather"


def weather_ends(paths: list[Path], site: str) -> str | None:
    """The last hour of past weather the release holds (UTC), or None without any."""
    from src.api.features import BadHours
    from src.api.weather import read_archive

    if not any(is_weather(p) for p in paths):
        return None
    try:
        archive = read_archive(
            REPO_ROOT / Path(load_config()["raw_dir"]) / "weather", site
        )
    except BadHours:
        return None
    return f"{archive.index.max():%Y-%m-%dT%H:%MZ}"


def tables_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p).encode())
        with open(REPO_ROOT / p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:8]


def champion(variant: str) -> tuple[str, str, dict[str, float], str | None]:
    """(registered name, version, training metrics, run id) of the variant's champion."""
    from src.api.model import resolve

    _, name, version, metrics, run_id = resolve(f"models:/stoa-flow-{variant}@champion")
    if name is None or version is None:
        raise LookupError(f"stoa-flow-{variant} has no champion")
    return name, version, metrics, run_id


def build(site: str, out: Path) -> dict[str, Any]:
    """Assemble the release in `out` (models, tables, release.json); return release.json."""
    import mlflow.artifacts

    from src.api.model import load
    from src.models.tracking import dvc_versions, git_state

    models: dict[str, Any] = {}
    for v in VARIANTS:
        name, version, metrics, run_id = champion(v)
        folder = out / v
        mlflow.artifacts.download_artifacts(
            f"models:/{name}/{version}", dst_path=str(folder / "model")
        )
        meta = {
            "name": name,
            "version": version,
            "alias": "champion",
            "run_id": run_id,
            "metrics": metrics,
        }
        (folder / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
        # The check the API makes at startup, made now: a model it can't serve stops here.
        loaded = load(v, str(folder))
        log.info("%s: %s, %d features", v, loaded.label, len(loaded.columns))
        models[v] = meta

    paths = table_paths(site)
    for p in paths:
        dest = out / "files" / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / p, dest)
    name = "_".join(f"{v}-v{models[v]['version']}" for v in VARIANTS)
    release = {
        "release": f"{name}_t{tables_hash([p for p in paths if not is_weather(p)])}",
        "site": site,
        "models": models,
        "files": [str(p) for p in paths],
        "weather_archive_ends": weather_ends(paths, site),
        "published_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_state(),
        "data": dvc_versions(),
    }
    (out / "release.json").write_text(json.dumps(release, indent=2) + "\n")
    return release


class Store:
    """The serving prefix in the bucket."""

    def __init__(self, site: str, bucket: Any = None) -> None:
        if bucket is None:
            from google.cloud import storage

            bucket = storage.Client().bucket(BUCKET)
        self.bucket = bucket
        self.root = f"{PREFIX}/{site}"

    def current(self) -> str | None:
        blob = self.bucket.blob(f"{self.root}/CURRENT")
        return blob.download_as_text().strip() if blob.exists() else None

    def is_complete(self, release: str) -> bool:
        return self.bucket.blob(f"{self.root}/releases/{release}/{MARKER}").exists()

    def upload(self, release: str, folder: Path) -> int:
        base = f"{self.root}/releases/{release}"
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        for p in files:
            self.bucket.blob(
                f"{base}/{p.relative_to(folder).as_posix()}"
            ).upload_from_filename(str(p), timeout=600)
        self.bucket.blob(f"{base}/{MARKER}").upload_from_string(release)
        return len(files)

    def set_current(self, release: str) -> None:
        self.bucket.blob(f"{self.root}/CURRENT").upload_from_string(release + "\n")


def dispatch(release: str, site: str) -> bool:
    """Ask GitHub to run deploy-api.yml now. Without a token, its schedule picks it up.

    A workflow_dispatch rather than a repository_dispatch, so the token needs only
    `Actions: read and write` on the repo: it can start workflows but can't push code.
    """
    token = os.environ.get("STOA_GITHUB_DISPATCH_TOKEN")
    if not token:
        log.info(
            "STOA_GITHUB_DISPATCH_TOKEN isn't set: deploy-api.yml deploys at its next check"
        )
        return False
    import requests

    try:
        r = requests.post(
            f"https://api.github.com/repos/{REPO}/actions/workflows/{WORKFLOW}/dispatches",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": BRANCH, "inputs": {"release": release, "site": site}},
            timeout=30,
        )
        r.raise_for_status()
    except Exception as e:  # noqa: BLE001 (the release is published; the schedule deploys it)
        log.warning(
            "couldn't trigger deploy-api.yml (%s); its schedule will deploy it", e
        )
        return False
    log.info("triggered deploy-api.yml for %s (%s)", release, site)
    return True


def publish(
    site: str, dry_run: bool = False, store: Store | None = None
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="stoa-release-") as tmp:
        out = Path(tmp)
        release = build(site, out)
        name = release["release"]
        if dry_run:
            keep = REPO_ROOT / "data" / "serving" / name
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(out, keep)
            log.info("dry run: release %s built in %s, nothing uploaded", name, keep)
            return {"release": name, "published": False, "path": str(keep)}
        store = store or Store(site)
        if store.current() == name and store.is_complete(name):
            log.info("%s is already the current release: nothing to publish", name)
            return {"release": name, "published": False}
        if not store.is_complete(name):
            n = store.upload(name, out)
            log.info("uploaded %d files to %s/releases/%s", n, store.root, name)
        store.set_current(name)
        log.info("CURRENT is now %s", name)
    return {"release": name, "published": True, "dispatched": dispatch(name, site)}


def main(argv: list[str] | None = None) -> int:
    import mlflow

    from src.models.tracking import check_server, tracking_uri, training_site

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", default=None, help="default: the training site")
    ap.add_argument(
        "--dry-run", action="store_true", help="build in data/serving/, upload nothing"
    )
    args = ap.parse_args(argv)
    setup_logging()
    if not args.dry_run:
        from src.pipeline.dvc_push import (
            MissingCredentials,
            check_credentials,
            require_push,
        )

        try:
            check_credentials()
        except MissingCredentials as err:
            if require_push():
                raise
            # A clone outside the team trains without the bucket, as dvc_push skips: there
            # is nothing to publish to, and the rest of stoa_train should still run.
            log.warning("not publishing (no access to the team bucket): %s", err)
            return 0
    uri = tracking_uri()
    check_server(uri)
    mlflow.set_tracking_uri(uri)
    site = args.site or training_site()
    try:
        from google.cloud import storage

        sync_viewshed(site, storage.Client().bucket(BUCKET))
    except Exception as e:  # noqa: BLE001 (storefronts are optional; the rest publishes)
        log.warning("couldn't fetch the storefront tables (%s)", e)
    result = publish(site, dry_run=args.dry_run)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

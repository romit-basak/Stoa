"""Sandbox mode (STOA_SANDBOX=1): build sites from drawn boxes and serve each one.

Routes of the sandbox app (docs/api/explore_api.md, "Drawn boxes (sandbox only)"):
- POST /sites {bbox}: 202 with the site id, its status and area. The box is checked at once
  with no network call (422 when it can't be built). A box built before answers `ready`
  at once; otherwise its build starts in a background pool, and a third build while two run
  answers 409.
- GET /sites/{site_id}: the build's status, stage, stages with their seconds and details
  (the OSM source, for one), elapsed seconds, box, area, error and metering.
- GET /sites: the boxes built, building or cached, most recent first.
- /sites/{site_id}/...: every route of a site's API (src/api/app.py), for a box that is
  ready. Each box gets its own app, built by create_app with the box's tables, the shared
  model and the box's weather, so its sessions belong to it. The apps are made on first use
  and the last `loaded_sites` used are kept (configs/sandbox.yaml).
- GET /health and GET /model: whether the model is loaded, as on a site's API.

A box's build covers the box plus 1.7 km, so the network measures of the paths in the box
are complete; the margin's own paths are cut off at its edge. Only segments whose
`in_feature_mask` is true are served, so predictions, runs, animations and the map cover
the drawn box only, and GET /site says so.

Progress lives in memory and in the site's build.json, so a restarted instance still
reports finished boxes (a build cut short by a restart reports failed). With
STOA_SANDBOX_BUCKET set, a finished box's tables are uploaded to
gs://<bucket>/sandbox/<site_id>/ and downloaded on demand when it isn't on local disk.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.api import timing
from src.ingest import common
from src.sites import build as site_build
from src.sites.derive import (
    ID_PREFIX,
    BoxRejected,
    SiteRecord,
    check_bbox,
    validate_box,
)

log = logging.getLogger("stoa.api.sandbox")

BUCKET_ENV = "STOA_SANDBOX_BUCKET"
RUNNING = ("queued", "building")
SITE_ID = re.compile(re.escape(ID_PREFIX) + r"[0-9a-f]{8}")

# Swapped in tests; the build itself is src.sites.build.build_site.
build_site = site_build.build_site


def unwritable() -> list[str]:
    """The folders a box build writes to (data/ and the site records) that this process
    can't write. A folder not made yet counts as its nearest existing parent."""
    out = []
    for folder in (common.REPO_ROOT / "data", common.site_dir()):
        probe = next((p for p in (folder, *folder.parents) if p.exists()), folder)
        if not os.access(probe, os.W_OK | os.X_OK):
            out.append(str(folder))
    return out


def settings() -> dict[str, Any]:
    return yaml.safe_load((common.REPO_ROOT / "configs" / "sandbox.yaml").read_text())


# --------------------------------------------------------------------------------------------
# The files of a built box
# --------------------------------------------------------------------------------------------


def site_files(site_id: str) -> list[Path]:
    """The data files a box's API reads, relative to the repo (src/serving/publish.py), and
    its OSM extract when the build kept one. Raises FileNotFoundError when one is missing."""
    from src.serving import publish

    files = list(publish.table_paths(site_id))
    pbf = Path(common.load_config()["raw_dir"]) / "osm" / f"{site_id}.osm.pbf"
    if (common.REPO_ROOT / pbf).exists():
        files.append(pbf)
    return files


def built_here(site_id: str) -> bool:
    """True when the box's build finished and its tables are on local disk."""
    doc = site_build.read_build(site_id)
    if not doc or doc.get("status") != "ready":
        return False
    try:
        site_files(site_id)
    except (FileNotFoundError, KeyError, ValueError):
        return False
    return True


class GcsStore:
    """Built boxes in gs://<bucket>/<prefix>/<site_id>/: the record and build.json under
    site/, the data files under data/ at their paths in the repo. build.json goes last on
    upload and comes last on download, so its presence means the rest is there."""

    def __init__(self, bucket: str, prefix: str = "sandbox", client: Any = None):
        if client is None:
            from google.cloud import storage

            client = storage.Client()
        self.bucket = client.bucket(bucket)
        self.prefix = prefix.strip("/")

    def _name(self, site_id: str, *parts: str) -> str:
        return "/".join([self.prefix, site_id, *parts])

    def has(self, site_id: str) -> bool:
        return self.bucket.blob(self._name(site_id, "site", "build.json")).exists()

    def upload(self, site_id: str) -> int:
        files = site_files(site_id)
        for rel in files:
            blob = self.bucket.blob(self._name(site_id, "data", rel.as_posix()))
            blob.upload_from_filename(str(common.REPO_ROOT / rel), timeout=600)
        folder = common.site_dir() / site_id
        for name in ("site.yaml", "build.json"):
            blob = self.bucket.blob(self._name(site_id, "site", name))
            blob.upload_from_filename(str(folder / name))
        return len(files) + 2

    def download(self, site_id: str) -> bool:
        """Fetch the box's files to local disk; False when the bucket doesn't hold it."""
        if not self.has(site_id):
            return False
        data = self._name(site_id, "data") + "/"
        for blob in self.bucket.list_blobs(prefix=data):
            rel = Path(blob.name[len(data) :])
            if not rel.parts or ".." in rel.parts or rel.is_absolute():
                continue
            dest = common.REPO_ROOT / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(dest), timeout=600)
        folder = common.site_dir() / site_id
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("site.yaml", "build.json"):
            blob = self.bucket.blob(self._name(site_id, "site", name))
            blob.download_to_filename(str(folder / name))
        return True

    def listed(self, limit: int) -> list[dict[str, Any]]:
        """The boxes the bucket holds, most recent first, from their build.json."""
        blobs = [
            b
            for b in self.bucket.list_blobs(prefix=self.prefix + "/")
            if b.name.endswith("/site/build.json")
        ]
        blobs.sort(key=lambda b: b.updated or 0, reverse=True)
        out = []
        for b in blobs[:limit]:
            doc = json.loads(b.download_as_text())
            out.append({k: doc.get(k) for k in ("site_id", "status", "bbox", "label")})
        return out


def store_from_env(prefix: str) -> GcsStore | None:
    bucket = os.environ.get(BUCKET_ENV)
    return GcsStore(bucket, prefix) if bucket else None


# --------------------------------------------------------------------------------------------
# Builds
# --------------------------------------------------------------------------------------------


class Busy(RuntimeError):
    """As many builds as allowed are running."""


class Builds:
    """The builds of this instance: started in a pool, their progress kept in memory and in
    each site's build.json."""

    def __init__(
        self,
        cfg: dict[str, Any],
        store: GcsStore | None = None,
        build: Callable[..., Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.max = int(cfg["max_builds"])
        self.store = store
        self.build = build
        self.pool = ThreadPoolExecutor(max_workers=self.max, thread_name_prefix="box")
        self._lock = threading.Lock()
        self._status: dict[str, dict[str, Any]] = {}
        self._started: dict[str, float] = {}
        self._fetch_locks: dict[str, threading.Lock] = {}

    # ---------------------------------------------------------------- status

    def running(self) -> list[str]:
        return [s for s, st in self._status.items() if st["status"] in RUNNING]

    def status(self, site_id: str) -> dict[str, Any] | None:
        """GET /sites/{site_id}, or None for a box this instance has never heard of."""
        if not SITE_ID.fullmatch(site_id):
            return None
        with self._lock:
            st = self._status.get(site_id)
            if st is not None:
                out = json.loads(json.dumps(st))
                if out["status"] in RUNNING:
                    out["elapsed_s"] = round(time.time() - self._started[site_id], 1)
                return out
        doc = site_build.read_build(site_id)
        if doc is None and self.fetch(site_id):
            doc = site_build.read_build(site_id)
        if doc is None:
            return None
        return self._from_disk(doc)

    def _from_disk(self, doc: dict[str, Any]) -> dict[str, Any]:
        site_id = doc["site_id"]
        state, error = doc.get("status"), doc.get("error")
        if state in RUNNING:
            # Not running here, so the instance that ran it stopped.
            state, error = "failed", self.cfg["restart_message"]
        try:
            record = SiteRecord.read(site_id)
        except (FileNotFoundError, OSError, TypeError, KeyError):
            record = None
        if record is not None:
            out = site_build.status(
                record, state, None, doc.get("stages") or [], doc.get("build_s") or 0
            )
            out["error"] = error
            return out
        return {
            "site_id": site_id,
            "status": state,
            "stage": None,
            "stages": doc.get("stages") or [],
            "elapsed_s": doc.get("build_s") or 0,
            "bbox": doc.get("bbox"),
            "area_km2": doc.get("area_km2"),
            "label": doc.get("label"),
            "error": error,
            "metering": {
                "area_km2": doc.get("area_km2"),
                "segments": doc.get("segments"),
                "build_s": doc.get("build_s"),
            },
        }

    def listed(self) -> list[dict[str, Any]]:
        """GET /sites: in memory, on disk and in the bucket, most recent first."""
        limit = int(self.cfg["list_limit"])
        keys = ("site_id", "status", "bbox", "label")
        with self._lock:
            live = sorted(
                self._status.values(),
                key=lambda st: self._started.get(st["site_id"], 0),
                reverse=True,
            )
            rows = [{k: st.get(k) for k in keys} for st in live]
        seen = {r["site_id"] for r in rows}
        for r in site_build.list_sites():
            if r["site_id"] not in seen:
                if r.get("status") in RUNNING:
                    r = {**r, "status": "failed"}
                rows.append(r)
                seen.add(r["site_id"])
        if self.store is not None:
            try:
                for r in self.store.listed(limit):
                    if r["site_id"] not in seen:
                        rows.append(r)
                        seen.add(r["site_id"])
            except Exception as e:  # noqa: BLE001 (the bucket is a cache; list what's here)
                log.warning("couldn't list the sandbox bucket: %s", e)
        return rows[:limit]

    # ---------------------------------------------------------------- ready boxes

    def fetch(self, site_id: str) -> bool:
        """Download a box from the bucket when it isn't on local disk. True when it's there."""
        if self.store is None or not SITE_ID.fullmatch(site_id):
            return False
        with self._lock:
            lock = self._fetch_locks.setdefault(site_id, threading.Lock())
        with lock:
            if built_here(site_id):
                return True
            t = time.perf_counter()
            try:
                got = self.store.download(site_id)
            except Exception as e:  # noqa: BLE001 (a cache miss, not an error for the user)
                log.warning("couldn't download %s from the bucket: %s", site_id, e)
                return False
            if got:
                log.info("downloaded %s in %.1f s", site_id, time.perf_counter() - t)
            return got and built_here(site_id)

    def ready(self, site_id: str) -> bool:
        if not SITE_ID.fullmatch(site_id):
            return False
        st = self._status.get(site_id)
        if st is not None and st["status"] in RUNNING:
            return False
        return built_here(site_id) or self.fetch(site_id)

    # ---------------------------------------------------------------- starting a build

    def submit(self, bbox: list[float]) -> dict[str, Any]:
        """POST /sites. Raises BoxRejected (422) or Busy (409)."""
        site_id, area = validate_box(bbox)
        bbox = [round(v, 6) for v in check_bbox(bbox)]
        with self._lock:
            st = self._status.get(site_id)
            if st is not None and st["status"] in RUNNING:
                return self._reply(st)
        if self.ready(site_id):
            return {"site_id": site_id, "status": "ready", "area_km2": area}
        with self._lock:
            st = self._status.get(site_id)
            if st is not None and st["status"] in RUNNING:
                return self._reply(st)
            if len(self.running()) >= self.max:
                raise Busy(self.cfg["busy_message"])
            self._started[site_id] = time.time()
            self._status[site_id] = {
                "site_id": site_id,
                "status": "queued",
                "stage": None,
                "stages": [],
                "elapsed_s": 0.0,
                "bbox": bbox,
                "area_km2": area,
                "label": None,
                "error": None,
                "metering": {"area_km2": area, "segments": None, "build_s": None},
            }
            self.pool.submit(self._run, site_id, bbox)
        return {"site_id": site_id, "status": "queued", "area_km2": area}

    @staticmethod
    def _reply(st: dict[str, Any]) -> dict[str, Any]:
        return {k: st[k] for k in ("site_id", "status", "area_km2")}

    def _progress(self, site_id: str) -> Callable[[dict[str, Any]], None]:
        def progress(st: dict[str, Any]) -> None:
            with self._lock:
                self._status[site_id] = dict(st)
            if st["status"] == "building":
                persist(st)

        return progress

    def _run(self, site_id: str, bbox: list[float]) -> None:
        build = self.build or build_site
        try:
            build(bbox, progress=self._progress(site_id), force=True)
        except Exception as e:  # noqa: BLE001 (any failure ends as a sentence for the user)
            message = (
                str(e)
                if isinstance(e, (BoxRejected, site_build.BuildFailed))
                else f"The build failed ({type(e).__name__}: {e})."
            )
            log.error("%s failed: %s", site_id, message)
            with self._lock:
                st = self._status[site_id]
                st["status"], st["stage"], st["error"] = "failed", None, message
                st["elapsed_s"] = round(time.time() - self._started[site_id], 1)
            return
        with self._lock:
            st = self._status[site_id]
            if st["status"] in RUNNING:  # a build that never reported its end
                st["status"], st["stage"] = "ready", None
        if self.store is not None:
            t = time.perf_counter()
            try:
                n = self.store.upload(site_id)
                log.info(
                    "uploaded %s (%d files) in %.1f s",
                    site_id,
                    n,
                    time.perf_counter() - t,
                )
            except Exception as e:  # noqa: BLE001 (the box is still served from disk)
                log.warning("couldn't upload %s to the bucket: %s", site_id, e)


def persist(st: dict[str, Any]) -> None:
    """The running build's stage and stages, written into its build.json."""
    path = site_build.build_json_path(st["site_id"])
    try:
        doc = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        doc = {}
    doc.update(
        site_id=st["site_id"],
        status=st["status"],
        stage=st.get("stage"),
        stages=st.get("stages") or [],
        bbox=st.get("bbox"),
        area_km2=st.get("area_km2"),
        label=st.get("label"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------------------------
# One app per ready box
# --------------------------------------------------------------------------------------------


def box_tables(site_id: str):
    """The box's SiteTables with only the segments inside the drawn box (in_feature_mask)."""
    from src.api.features import SiteTables

    tables = SiteTables.load(site_id)
    mask = pd.read_parquet(
        tables.feats / "osm_segment_features.parquet",
        columns=["segment_id", "in_feature_mask"],
    )
    inside = mask.loc[mask["in_feature_mask"].astype(bool), "segment_id"]
    segments = tables.segments[tables.segments.index.isin(inside)]
    steepness = tables.steepness[tables.steepness.index.isin(inside)]
    return dataclasses.replace(tables, segments=segments, steepness=steepness)


def box_site_routes(cfg: dict[str, Any]):
    """Routes a box serves in place of a site's own: GET /site with the drawn box (not the
    build extent) and the box caveats, and a walker forecast's animation with segment
    shading inside the box only (its routes may start in the margin, so they're kept)."""

    def make(get_deps) -> APIRouter:
        from src.api import agent_routes

        r = APIRouter()

        @r.get("/site")
        def site() -> dict[str, Any]:
            deps = get_deps()
            body = agent_routes.site_info(deps)
            rec = agent_routes.site_record(deps.site)
            body["bbox"] = rec.get("box") or body["bbox"]
            body["build_bbox"] = rec.get("bbox")
            body["box"] = True
            body["caveats"] = [*body["caveats"], *cfg["caveats"]]
            doc = site_build.read_build(deps.site) or {}
            body["metering"] = {
                "area_km2": doc.get("area_km2"),
                "segments": doc.get("segments"),
                "build_s": doc.get("build_s"),
            }
            return body

        @r.get("/agent/sessions/{sid}/bundles/{bid}/animation")
        def animation(sid: str, bid: str) -> dict[str, Any]:
            from src.scenarios.new_ids import is_new_id

            deps = get_deps()
            a = deps.sessions.get(sid)
            b = a.session.bundles.get(bid)
            if b is None:
                raise HTTPException(404, f"no result {bid}")
            if b.kind not in ("prediction", "forecast"):
                raise HTTPException(422, "only runs and walker forecasts are animated")
            frame = a.session.frames.get(bid)
            if frame is None:
                raise HTTPException(
                    410, "this result's animation data is no longer kept: run it again"
                )
            if b.kind == "prediction":
                return agent_routes.run_animation(b, frame)
            body = agent_routes.forecast_animation(b, frame)
            served = deps.runtime.tables.segments.index
            body["segments"] = [
                s
                for s in body["segments"]
                if s["segment_id"] in served or is_new_id(s["segment_id"])
            ]
            body["caveats"].append(cfg["animation_caveat"])
            return body

        return r

    return make


class SiteApps:
    """Each ready box's app, made on first use; the `size` most recently used are kept."""

    def __init__(self, make: Callable[[str], FastAPI], size: int) -> None:
        self.make = make
        self.size = size
        self._apps: OrderedDict[str, FastAPI] = OrderedDict()
        self._lock = threading.Lock()
        self._making: dict[str, threading.Lock] = {}

    def loaded(self) -> list[str]:
        return list(self._apps)

    def get(self, site_id: str) -> FastAPI:
        with self._lock:
            if site_id in self._apps:
                self._apps.move_to_end(site_id)
                return self._apps[site_id]
            lock = self._making.setdefault(site_id, threading.Lock())
        with lock:
            with self._lock:
                if site_id in self._apps:
                    return self._apps[site_id]
            t = time.perf_counter()
            app = self.make(site_id)
            log.info("loaded %s in %.1f s", site_id, time.perf_counter() - t)
            with self._lock:
                self._apps[site_id] = app
                evicted = []
                while len(self._apps) > self.size:
                    evicted.append(self._apps.popitem(last=False)[0])
        if evicted:
            log.info("dropped %s from memory", ", ".join(evicted))
            free_caches()
        return app


def free_caches() -> None:
    """Clear the per-site caches of the scenario engine and microsimulation, so a dropped
    box's graph goes with it (the boxes still loaded fill them again on use)."""
    from src.api import chokepoint_routes
    from src.scenarios import closures

    for fn in (closures._network, closures._tree, chokepoint_routes.site_geometry):
        fn.cache_clear()
    gc.collect()


class Dispatch:
    """The ASGI app under /sites/{site_id}: hands the request to that box's own app."""

    def __init__(self, builds: Builds, apps: SiteApps) -> None:
        self.builds = builds
        self.apps = apps

    async def __call__(self, scope, receive, send) -> None:
        site_id = scope.get("path_params", {}).get("site_id", "")
        if scope["type"] not in ("http", "websocket"):
            return
        if not await run_in_threadpool(self.builds.ready, site_id):
            st = await run_in_threadpool(self.builds.status, site_id)
            if st is None:
                code, detail = 404, f"no site {site_id}: draw the box first"
            elif st["status"] == "failed":
                code, detail = 409, st.get("error") or f"{site_id} failed to build"
            else:
                code, detail = 409, f"{site_id} is still building ({st['status']})"
            await JSONResponse({"detail": detail}, status_code=code)(
                scope, receive, send
            )
            return
        try:
            app = await run_in_threadpool(self.apps.get, site_id)
        except Exception as e:
            log.exception("couldn't load %s", site_id)
            await JSONResponse(
                {"detail": f"couldn't load {site_id}: {type(e).__name__}: {e}"},
                status_code=503,
            )(scope, receive, send)
            return
        await app(scope, receive, send)


# --------------------------------------------------------------------------------------------
# The sandbox app
# --------------------------------------------------------------------------------------------


class NewBox(BaseModel):
    bbox: list[float] = Field(
        ...,
        description="minLon, minLat, maxLon, maxLat (WGS84)",
        examples=[[-71.0952, 42.3354, -71.0832, 42.3442]],
    )


def create_sandbox_app(
    models: dict[str, Any] | None = None,
    build: Callable[..., Any] | None = None,
    store: GcsStore | None = None,
    cfg: dict[str, Any] | None = None,
) -> FastAPI:
    """The sandbox app. `models` defaults to load_models() at startup; `build` to
    build_site; `store` to the bucket in STOA_SANDBOX_BUCKET, if set."""
    from src.api import app as api
    from src.api import model as model_mod
    from src.api import prediction_log

    cfg = cfg or settings()
    store = store if store is not None else store_from_env(cfg["gcs_prefix"])
    builds = Builds(cfg, store=store, build=build)
    state: dict[str, Any] = {}

    def ready_models() -> dict[str, Any]:
        return {
            k: m
            for k, m in state.get("models", {}).items()
            if isinstance(m, model_mod.LoadedModel)
        }

    def make_site_app(site_id: str) -> FastAPI:
        from src.api.weather import ForecastWeather

        tables = box_tables(site_id)
        weather = ForecastWeather(
            tables.data_cfg,
            tables.site,
            interval_vars=tables.fcfg["counts_hourly"]["weather_interval_vars"],
        )
        return api.create_app(
            tables,
            state.get("models", {}),
            weather,
            mounted=True,
            extra_routes=[box_site_routes(cfg)],
        )

    apps = SiteApps(make_site_app, int(cfg["loaded_sites"]))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        prediction_log.configure()
        state["models"] = models if models is not None else api.load_models()
        yield
        builds.pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(
        title="Stoa sandbox API",
        summary="Sites built from drawn boxes, each served under /sites/{site_id}.",
        lifespan=lifespan,
    )
    app.state.builds = builds
    app.state.site_apps = apps
    default_origins = (
        "https://stoa-dashboard-v7azbc7y7a-ue.a.run.app,"
        "http://localhost:8501,http://127.0.0.1:8501"
    )
    cors_raw = os.environ.get("STOA_CORS_ORIGINS", default_origins).strip()
    # The same middleware as a site's own app (src/api/app.py, create_app).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cors_raw.split(",") if o.strip()],
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Server-Timing"],
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
    app.add_middleware(timing.ServerTiming)

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = ready_models()
        if not loaded:
            raise HTTPException(503, "no model loaded")
        if bad := unwritable():
            raise HTTPException(
                503, f"can't write {', '.join(bad)}, so every box build would fail"
            )
        return {"status": "ok", "variants": sorted(loaded), "sandbox": True}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for v, m in state.get("models", {}).items():
            if isinstance(m, model_mod.LoadedModel):
                out[v] = {"name": m.name, "version": m.version, "uri": m.uri}
            else:
                out[v] = {"error": m}
        return {
            "sandbox": True,
            "release": os.environ.get("STOA_RELEASE") or None,
            "commit": os.environ.get("STOA_COMMIT") or None,
            "sites_loaded": apps.loaded(),
            "builds_running": builds.running(),
            "models": out,
        }

    @app.post("/sites", status_code=202)
    def new_site(body: NewBox) -> dict[str, Any]:
        try:
            return builds.submit(body.bbox)
        except BoxRejected as e:
            raise HTTPException(422, str(e)) from e
        except Busy as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/sites")
    def sites() -> dict[str, Any]:
        return {"sites": builds.listed()}

    @app.get("/sites/{site_id}")
    def site_status(site_id: str) -> dict[str, Any]:
        st = builds.status(site_id)
        if st is None:
            raise HTTPException(404, f"no site {site_id}")
        return st

    app.mount("/sites/{site_id}", Dispatch(builds, apps))
    return app

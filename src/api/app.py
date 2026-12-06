"""The Stoa prediction API.

    uvicorn src.api.app:app --port 8000     # docs at http://localhost:8000/docs

Endpoints:
- GET  /health   200 once at least one model is loaded, 503 before;
- GET  /model    which model version serves each variant, and its training metrics;
- POST /predict  predicted pedestrians per segment and hour, with an 80% range;
- GET  /storefronts  whether the site serves store siting (its visibility area; 503 without);
- POST /storefronts/compare  candidate storefronts side by side: pass-by and exposure (visible
  impressions, not predicted customers) per hour, from the site build's visibility links
  (src/api/storefronts.py, docs/api/storefronts.md);
- /map/... and /agent/...  the map layers and the planning agent's sessions, for the dashboard
  (src/api/agent_routes.py, docs/api/agent_api.md). The agent's messages use Gemini on
  Vertex AI with the service's own credentials; STOA_AGENT_LLM=off turns it off, and then
  /agent/.../messages answers 503 and the rest still works.

Settings (environment):
- STOA_MODEL_URI_RICH, STOA_MODEL_URI_PORTABLE: where to load each variant from (default the
  registry's `champion`, e.g. models:/stoa-flow-rich@champion; needs MLFLOW_TRACKING_URI,
  and the tunnel to the VM during development). A variant set to "" isn't loaded.
- STOA_SITE: the site served (default the training site, counts_hourly.site). A site other
  than the training site serves only the variants in `sites.<site>.serve_variants`
  (configs/data.yaml); NEU Boston is portable only, an unvalidated transfer.
- STOA_RELEASE: the published release the serving image carries (src/serving/publish.py),
  reported by GET /model; unset when running from the registry.
- STOA_COMMIT: the commit the serving image was built from (deploy-api.yml), also reported.
- STOA_SANDBOX=1: sandbox mode (src/api/sandbox.py). The service serves no site of its own;
  visitors draw boxes (POST /sites), each built in the background and then served under
  /sites/{site_id}/ with every route above. STOA_SANDBOX_BUCKET keeps built boxes in GCS.
- STOA_PROFILE=1: `?profile=1` on any request returns a sampling profile instead of its body
  (src/api/timing.py). Off unless set; meant for revisions deployed without traffic.

Every response carries a Server-Timing header with the time each stage took (weather,
features, model, assemble and the rest; src/api/timing.py, docs/api/resource_use.md).

Logs are JSON lines on stdout, and every prediction logs one `prediction_summary` record
(src/api/prediction_log.py, docs/api/deployment.md "Logs and monitoring").

Predictions are planning guidance (CLAUDE.md core rule 7): a forecast of passersby with a
range, not a count anyone measured.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field, model_validator

from src.api import (
    agent_routes,
    chokepoint_routes,
    fair_routes,
    prediction_log,
    storefronts,
    timing,
)
from src.api import model as model_mod
from src.api.features import (
    BadHours,
    SiteTables,
    UnknownSegments,
    VariantNotServed,
    build_features,
)
from src.api.weather import ForecastWeather, WeatherUnavailable
from src.ingest.common import REPO_ROOT

log = logging.getLogger("stoa.api")

MAX_SEGMENTS = 500
MAX_HOURS = 168
MAX_ROWS = 20_000
VARIANTS = ("rich", "portable")


class PredictRequest(BaseModel):
    site: str | None = Field(
        None, description="The site served (GET /model); default that site"
    )
    variant: Literal["rich", "portable"] = Field(
        "rich",
        description="rich: Melbourne's own layers; portable: features any city has",
    )
    segment_ids: list[str] = Field(
        ..., min_length=1, max_length=MAX_SEGMENTS, examples=[["4187260-0"]]
    )
    hours: list[datetime] = Field(
        ...,
        min_length=1,
        max_length=MAX_HOURS,
        description="Local clock times at the site, without a UTC offset",
        examples=[["2026-11-24T08:00"]],
    )

    @model_validator(mode="after")
    def _size(self) -> PredictRequest:
        if len(self.segment_ids) * len(self.hours) > MAX_ROWS:
            raise ValueError(f"segments x hours must be at most {MAX_ROWS}")
        return self


class Prediction(BaseModel):
    segment_id: str
    hour: str
    predicted_count: float
    lower: float
    upper: float
    model_version: str


class PredictResponse(BaseModel):
    site: str
    variant: str
    model_version: str
    predictions: list[Prediction]
    sources: dict[str, Any]
    note: str = (
        "Planning guidance: predicted passersby per hour with an 80% range, "
        "not a measured count."
    )


def _round1(v: float) -> float | None:
    v = float(v)
    return round(v, 1) if math.isfinite(v) else None


def predict_body(
    site: str,
    variant: str,
    label: str,
    rows: pd.DataFrame,
    out: pd.DataFrame,
    sources: dict[str, Any],
) -> bytes:
    """PredictResponse as JSON, written directly.

    The same fields and values as building the PredictResponse and Prediction models (what
    the OpenAPI schema shows), without one pydantic object per row: for 16,800 rows those
    took a fifth of the request. Each hour's string is formatted once, not once per row.
    """
    codes, uniq = pd.factorize(rows["ts_local"])
    hour = uniq.strftime("%Y-%m-%dT%H:%M").to_numpy()[codes]
    preds = [
        {
            "segment_id": s,
            "hour": h,
            "predicted_count": _round1(p),
            "lower": _round1(lo),
            "upper": _round1(hi),
            "model_version": label,
        }
        for s, h, p, lo, hi in zip(
            rows["segment_id"].tolist(),
            hour.tolist(),
            out["predicted"].tolist(),
            out["lower"].tolist(),
            out["upper"].tolist(),
        )
    ]
    body = {
        "site": site,
        "variant": variant,
        "model_version": label,
        "predictions": preds,
        "sources": sources,
        "note": PredictResponse.model_fields["note"].default,
    }
    return json.dumps(
        body, ensure_ascii=False, separators=(",", ":"), default=_plain
    ).encode()


def _plain(o: Any) -> Any:
    """numpy scalars and other non-JSON values in `sources`, as pydantic would write them."""
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def load_models() -> dict[str, model_mod.LoadedModel | str]:
    """Each variant's model, or the reason it didn't load."""
    out: dict[str, model_mod.LoadedModel | str] = {}
    for v in VARIANTS:
        uri = os.environ.get(
            f"STOA_MODEL_URI_{v.upper()}", f"models:/stoa-flow-{v}@champion"
        )
        if not uri:
            continue
        try:
            out[v] = model_mod.load(v, uri)
            log.info("loaded %s from %s", out[v].label, uri)
        except Exception as e:  # noqa: BLE001 (serve the other variant rather than none)
            out[v] = f"{type(e).__name__}: {e}"
            log.error("couldn't load %s from %s: %s", v, uri, e)
    return out


def example_segment(tables: SiteTables) -> str | None:
    """A segment with a count sensor on it, for smoke tests (ops/gcp/smoke_api.sh).

    Read from the served tables rather than fixed, because segment IDs are stable only within
    one OSM extract: a pinned ID would break deploys after an extract refresh.
    """
    st = tables.steepness
    if st is not None and not st.empty:
        sensors = st.index[st["place_source"] == "sensor"]
        return str(min(sensors)) if len(sensors) else str(min(st.index))
    # A site with no count sensors and no steepness survey (any site but the training
    # site): any served segment will do for a smoke test.
    segs = getattr(tables, "segments", None)
    return str(min(segs.index)) if segs is not None and len(segs) else None


def create_app(
    tables: SiteTables | None = None,
    models: dict[str, model_mod.LoadedModel | str] | None = None,
    weather: ForecastWeather | None = None,
    agent: agent_routes.AgentDeps | None = None,
    storefront_tables: storefronts.StorefrontTables | None = None,
    *,
    mounted: bool = False,
    extra_routes: Sequence[
        Callable[[Callable[[], agent_routes.AgentDeps]], APIRouter]
    ] = (),
) -> FastAPI:
    """The API for one site.

    With STOA_SANDBOX=1 (and not `mounted`) this is the sandbox app instead
    (src/api/sandbox.py). The sandbox builds each drawn box's own app with `mounted=True`:
    tables, models and weather are given, there's no lifespan (a mounted app gets none) and
    no middleware (the sandbox app's applies). `extra_routes` are routers that take the
    agent dependencies, matched before the agent routes, so they can replace one.
    """
    if not mounted and os.environ.get("STOA_SANDBOX") == "1":
        from src.api import sandbox

        return sandbox.create_sandbox_app(models=models)

    state: dict[str, Any] = {"agent": agent, "storefronts": storefront_tables}
    if mounted:
        state.update(tables=tables, weather=weather, models=models)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        prediction_log.configure()  # JSON lines on stdout, for Cloud Logging
        site = os.environ.get("STOA_SITE") or None
        state["tables"] = tables or SiteTables.load(site)
        state["weather"] = weather or ForecastWeather(
            state["tables"].data_cfg,
            state["tables"].site,
            interval_vars=state["tables"].fcfg["counts_hourly"][
                "weather_interval_vars"
            ],
        )
        state["models"] = models if models is not None else load_models()
        # Read the event log and column lists now rather than on the first request.
        _ = state["tables"].events, state["tables"].shade_rows(pd.Series([], dtype=str))
        yield

    app = FastAPI(
        title="Stoa prediction API",
        summary="Hourly pedestrian flow per path segment, from the registered flow model.",
        lifespan=None if mounted else lifespan,
    )
    if mounted:
        app.state.stoa = state
        return _routes(app, state, extra_routes)
    default_origins = (
        "https://stoa-dashboard-v7azbc7y7a-ue.a.run.app,"
        "http://localhost:8501,http://127.0.0.1:8501"
    )
    cors_raw = os.environ.get("STOA_CORS_ORIGINS", default_origins).strip()
    allow_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Server-Timing"],
    )
    # A 16,800-row /predict is 2.4 MB of JSON and about 0.25 MB gzipped; level 5 takes
    # tens of milliseconds and saves a few hundred on the wire (docs/api/resource_use.md).
    # The map's animation and chokepoint payloads shrink about ten-fold too. Only for
    # clients that ask for it (Accept-Encoding: gzip).
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
    # Outermost, so its total covers the other middleware too (src/api/timing.py).
    app.add_middleware(timing.ServerTiming)
    return _routes(app, state, extra_routes)


def _routes(app: FastAPI, state: dict[str, Any], extra_routes=()) -> FastAPI:
    """Add a site's routes to app; they read the site's tables and models from state."""

    def ready() -> dict[str, model_mod.LoadedModel]:
        return {
            k: m
            for k, m in state.get("models", {}).items()
            if isinstance(m, model_mod.LoadedModel)
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded = ready()
        if not loaded:
            raise HTTPException(503, "no model loaded")
        return {"status": "ok", "variants": sorted(loaded)}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for v, m in state.get("models", {}).items():
            if isinstance(m, model_mod.LoadedModel):
                out[v] = {
                    "name": m.name,
                    "version": m.version,
                    "uri": m.uri,
                    "features": len(m.columns),
                    "metrics": m.metrics,
                }
            else:
                out[v] = {"error": m}
        return {
            "site": state["tables"].site,
            "timezone": state["tables"].timezone,
            "center": list(state["tables"].center),
            "variants_served": list(state["tables"].variants),
            "release": os.environ.get("STOA_RELEASE") or None,
            "commit": os.environ.get("STOA_COMMIT") or None,
            "example_segment_id": example_segment(state["tables"]),
            "models": out,
        }

    @app.get("/locations")
    def list_locations(
        q: str = Query("", description="Optional substring filter on segment_id"),
        limit: int = Query(200, ge=1, le=500),
    ) -> dict[str, Any]:
        """Discover valid segment IDs served by this site, sensor segments first."""
        tables: SiteTables = state["tables"]
        st = tables.steepness
        query = q.strip().lower()
        sensor_ids = (
            [str(s) for s in st.index[st["place_source"] == "sensor"]]
            if st is not None
            else []
        )
        sensor_set = set(sensor_ids)
        other_ids = [str(s) for s in tables.segments.index if str(s) not in sensor_set]
        ordered = sensor_ids + other_ids
        if query:
            ordered = [s for s in ordered if query in s.lower()]
        items = [
            {
                "segment_id": sid,
                "place_source": (
                    str(st.loc[sid, "place_source"])
                    if st is not None and sid in st.index
                    else "unknown"
                ),
            }
            for sid in ordered[:limit]
        ]
        return {
            "site": tables.site,
            "total_segments": len(tables.segments),
            "returned": len(items),
            "locations": items,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> Response:
        tables: SiteTables = state["tables"]
        if req.site not in (None, tables.site):
            raise HTTPException(422, f"this API serves {tables.site}, not {req.site}")
        if req.variant not in tables.variants:
            raise HTTPException(
                422,
                f"{tables.site} is served with {', '.join(tables.variants)} only",
            )
        m = ready().get(req.variant)
        if m is None:
            raise HTTPException(503, f"the {req.variant} model isn't loaded")
        hours = [pd.Timestamp(h) for h in req.hours]
        try:
            from src.api.features import localize

            times = localize(hours, tables.timezone)
            wx = state["weather"].for_hours(times["ts_utc"])
            rows, x, sources = build_features(
                tables, req.segment_ids, hours, wx, req.variant
            )
        except UnknownSegments as e:
            raise HTTPException(404, {"unknown_segment_ids": e.segments[:50]}) from e
        except (BadHours, VariantNotServed) as e:
            raise HTTPException(422, str(e)) from e
        except WeatherUnavailable as e:
            raise HTTPException(503, str(e)) from e
        out = m.predict(x)
        with timing.stage("log"):
            prediction_log.log_prediction(
                out,
                endpoint="/predict",
                variant=req.variant,
                model_version=m.label,
                site=tables.site,
                segments=int(rows["segment_id"].nunique()),
                hours=len(hours),
            )
        with timing.stage("assemble"):
            body = predict_body(tables.site, req.variant, m.label, rows, out, sources)
        return Response(body, media_type="application/json")

    def storefront_tables_() -> storefronts.StorefrontTables:
        """The site's visibility links, loaded on first use (503 if the build has none)."""
        if state.get("storefronts") is None:
            try:
                state["storefronts"] = storefronts.StorefrontTables.load(
                    state["tables"].site
                )
            except (FileNotFoundError, KeyError) as e:
                raise HTTPException(
                    503, f"no visibility links for {state['tables'].site}: {e}"
                ) from e
        return state["storefronts"]

    def weather_for(hours: list[pd.Timestamp]) -> pd.DataFrame:
        """The forecast when it covers the hours, else the archive (past weeks). Hours
        neither covers are refused, never predicted without weather."""
        from src.api.features import localize
        from src.features import counts_hourly as ch

        tables = state["tables"]
        times = localize(hours, tables.timezone)
        try:
            return state["weather"].for_hours(times["ts_utc"])
        except (BadHours, WeatherUnavailable) as e:
            path = REPO_ROOT / tables.data_cfg["raw_dir"] / "weather"
            try:
                archive = ch.read_weather(path, tables.site)
            except (FileNotFoundError, OSError, ValueError):
                raise BadHours(f"{e}; and no weather archive is held") from e
            got = ch.weather_for_counts(
                times["ts_utc"],
                archive,
                tables.fcfg["counts_hourly"]["weather_interval_vars"],
            )
            if got.isna().any(axis=1).any():
                raise BadHours(
                    f"{e}; the weather archive ends {archive.index.max():%Y-%m-%d %H:%M} "
                    "UTC, so some hours have no weather"
                ) from e
            return archive

    @app.get("/storefronts")
    def storefronts_info() -> dict[str, Any]:
        """Whether this site serves store siting: its visibility area, or 503 without one.
        The Explore page asks this before showing its Store siting section."""
        st = storefront_tables_()
        return {
            "site": st.site,
            "area": st.area,
            "max_candidates": storefronts.MAX_CANDIDATES,
        }

    @app.post("/storefronts/compare")
    def storefronts_compare(req: storefronts.CompareRequest) -> dict[str, Any]:
        m = ready().get(req.variant)
        if m is None:
            raise HTTPException(503, f"the {req.variant} model isn't loaded")
        tables: SiteTables = state["tables"]
        st = storefront_tables_()

        predict = prediction_log.logged(
            storefronts.model_predictor(tables, m, weather_for, req.variant),
            endpoint="/storefronts/compare",
            variant=req.variant,
            model_version=m.label,
            site=tables.site,
        )

        st_ = tables.steepness
        try:
            body = storefronts.compare(
                st,
                req,
                predict,
                segment_label=storefronts.segment_labels(tables.site),
                has_sensor=lambda s: (
                    st_ is not None
                    and s in st_.index
                    and st_.loc[s, "place_source"] == "sensor"
                ),
            )
        except BadHours as e:
            raise HTTPException(422, str(e)) from e
        body["model_version"] = m.label
        return body

    def agent_deps() -> agent_routes.AgentDeps:
        """The agent's runtime and map, built on first use from the loaded tables and model."""
        if state.get("agent") is None:
            # The site's first served variant: rich for Melbourne, portable for a site
            # served with the portable model only (sites.<site>.serve_variants).
            variant = state["tables"].variants[0]
            m = ready().get(variant)
            if m is None:
                raise HTTPException(503, f"the {variant} model isn't loaded")
            from src.agents import knowledge
            from src.agents.runtime import FlowRuntime

            runtime = FlowRuntime(state["tables"], m, variant, state.get("weather"))
            state["agent"] = agent_routes.AgentDeps(
                runtime=runtime,
                map=agent_routes.GraphMapData(runtime),
                site=state["tables"].site,
                generate=gemini_generate(),
                generate_knowledge=knowledge.gemini_generate(),
            )
        return state["agent"]

    for make in extra_routes:
        app.include_router(make(agent_deps))
    app.include_router(agent_routes.router(agent_deps))
    app.include_router(chokepoint_routes.router(agent_deps))
    app.include_router(fair_routes.router(agent_deps))
    return app


def gemini_generate():
    """Gemini on Vertex AI for the agent's messages (src/agents/intake.py), or None when
    STOA_AGENT_LLM=off, or when its SDK or the service's credentials are missing."""
    if os.environ.get("STOA_AGENT_LLM", "on").lower() == "off":
        return None
    try:
        from src.agents.event_spec import agents_config
        from src.agents.intake import ModelUnavailable, gemini

        try:
            return gemini(agents_config()["llm"])
        except ModelUnavailable as e:
            log.error("no Gemini client (credentials): %s", e)
            return None
    except ImportError as e:
        log.error("no Gemini client: %s", e)
        return None


app = create_app()

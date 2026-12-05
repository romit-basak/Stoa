"""POST /agent/sessions/{sid}/bundles/{bid}/chokepoint: a live microsimulation at one point.

The contract is docs/api/explore_api.md, "Chokepoint microsimulation". For a forecast
bundle, the site API builds the walkable area around the point from the bundle's routes and
the busiest stretch of walkers on them (src/simulation/chokepoint.py), sends both to the
stoa-microsim service at STOA_MICROSIM_URL (src/simulation/chokepoint_service.py, JuPedSim
in its own container), and returns the agents' tracks in WGS84 with the caveats.

Register it next to the agent routes in src/api/app.py:

    app.include_router(chokepoint_routes.router(agent_deps))
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.simulation import chokepoint as ck

ENV_URL = "STOA_MICROSIM_URL"

PLANNING = (
    "Planning guidance only: a simulation of walking at this spot, not a crowd-safety "
    "assessment."
)
JULICH = (
    "At these settings the simulator moves dense crowds through narrow gaps about three "
    "times too slowly (checked against Jülich experiments)."
)


def width_caveat(half_width_m: float) -> str:
    return (
        f"Walkway widths are an assumption ({half_width_m:g} m either side of each mapped "
        f"path), and the outdoor approach is simulated, never the venue's interior."
    )


@dataclass
class ForecastRoutes:
    """A forecast bundle's routes, as the chokepoint needs them.

    `routes` has one row per route: `route`, `phase` ("arrival" or "departure"),
    `length_m`, `segments` (segment IDs in walking order: access point to gate for
    arrivals, gate to access point for departures) and `starts` (expected walkers starting
    the route in each block). `blocks` are the blocks' local start times, no offset.
    """

    routes: pd.DataFrame
    blocks: pd.DatetimeIndex
    speed_mps: float


def forecast_routes_for(bundle: Any) -> ForecastRoutes | None:
    """The bundle's routes, or None when it isn't a forecast bundle that has them.

    TODO(workstream B): the forecast bundle doesn't keep its routes yet. Once
    src/simulation/forecast.py keeps `segments` and per-block `starts` on Forecast.routes,
    the bundle (or the session, keyed by bundle_id) should expose them here as a
    ForecastRoutes, with each route's segments in walking order. Until then this reads a
    `forecast_routes` attribute and finds none on today's bundles.
    """
    if getattr(bundle, "kind", None) != "forecast":
        return None
    found = getattr(bundle, "forecast_routes", None)
    return found if isinstance(found, ForecastRoutes) else None


@dataclass
class SiteGeometry:
    """A site's routing edges and building footprints in its projected CRS."""

    crs: Any
    edges: Any
    buildings: Any | None  # None when the site's extract has none here


@lru_cache(maxsize=4)
def site_geometry(site: str) -> SiteGeometry:
    import geopandas as gpd

    from src.features.common import site_settings

    s = site_settings(site)
    edges = gpd.read_parquet(s.interim / "graph" / "routing_edges.parquet")
    edges = edges.to_crs(s.crs)
    path = s.interim / "buildings.parquet"
    buildings = None
    if path.exists():
        buildings = gpd.read_parquet(path, columns=["geometry"]).to_crs(s.crs)
        buildings = buildings[buildings.geometry.notna()].reset_index(drop=True)
    return SiteGeometry(crs=s.crs, edges=edges, buildings=buildings)


class ServiceDown(RuntimeError):
    """The microsimulation service can't be reached or failed."""


def chokepoint_settings() -> dict[str, Any]:
    from src.simulation import observed

    return observed.load_settings()["chokepoint"]


def call_service(payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """POST the run to the service; ServiceDown when it's unset, unreachable or failing."""
    import requests

    url = os.environ.get(ENV_URL)
    if not url:
        raise ServiceDown(f"{ENV_URL} isn't set")
    try:
        r = requests.post(url.rstrip("/") + "/run", json=payload, timeout=timeout_s)
    except requests.RequestException as e:
        raise ServiceDown(str(e)) from e
    if r.status_code == 422:
        raise HTTPException(422, r.json().get("detail", "the run was refused"))
    if r.status_code != 200:
        raise ServiceDown(f"the service answered {r.status_code}")
    return r.json()


class ChokepointBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    point: tuple[float, float] = Field(description="[lon, lat] in WGS84")
    radius_m: float = Field(150, ge=20, le=300)
    minutes: int = Field(15, ge=1, le=15)


def lonlat(transform: Any, xy: np.ndarray) -> list[list[float]]:
    lon, lat = transform.transform(xy[:, 0], xy[:, 1])
    return np.round(np.column_stack([lon, lat]), 6).tolist()


def polygon_lonlat(transform: Any, geom: Any) -> dict[str, Any]:
    rings = [geom.exterior, *geom.interiors]
    return {
        "type": "Polygon",
        "coordinates": [lonlat(transform, np.asarray(r.coords)[:, :2]) for r in rings],
    }


def figure(key: str, value: float, unit: str) -> dict[str, Any]:
    return {"key": key, "value": value, "unit": unit, "text": f"{value:,.0f}"}


def payload(
    area: ck.Area,
    dem: ck.Demand,
    out: dict[str, Any],
    to_wgs84: Any,
    half_width_m: float,
    buildings_known: bool,
) -> dict[str, Any]:
    """The contract's response from the service's answer (site CRS) and the inputs."""
    stats = out.get("stats", {})
    crossing = sum(c["crossing"] for c in out["counts_5min"])
    figures = [
        figure("agents", len(dem.agents), "people"),
        figure("most_at_once", stats.get("most_at_once", 0), "people"),
        figure("crossing", crossing, "people"),
        figure("area_m2", round(area.polygon.area), "m²"),
    ]
    if stats.get("still_in_area"):
        figures.append(figure("still_in_area", stats["still_in_area"], "people"))
    caveats = [PLANNING, JULICH, width_caveat(half_width_m)]
    if dem.left_out:
        figures.append(figure("left_out", dem.left_out, "people"))
        caveats.append(
            f"The run stops at 2,000 people, so the last {dem.left_out:,} expected in this "
            f"stretch are left out."
        )
    if not buildings_known:
        caveats.append(
            "Building footprints weren't available here, so none are cut out."
        )
    return {
        "kind": "microsim",
        "t0": dem.t0.isoformat(),
        "dt_s": out["dt_s"],
        "area": polygon_lonlat(to_wgs84, area.polygon),
        "agents": [
            {
                "id": a["id"],
                "t_start": a["t_start"],
                "track": lonlat(to_wgs84, np.asarray(a["track"], dtype=float)),
            }
            for a in out["agents"]
            if a["track"]
        ],
        "counts_5min": [
            {
                "block": (dem.t0 + pd.Timedelta(seconds=c["block_s"])).isoformat(),
                "crossing": c["crossing"],
            }
            for c in out["counts_5min"]
        ],
        "figures": figures,
        "caveats": caveats,
    }


def router(
    get_deps: Callable[[], Any],
    routes_for: Callable[[Any], ForecastRoutes | None] = forecast_routes_for,
    geometry_for: Callable[[str], SiteGeometry] = site_geometry,
    call: Callable[[dict[str, Any], float], dict[str, Any]] = call_service,
) -> APIRouter:
    """`get_deps` returns the agent routes' AgentDeps (its `sessions` and `site`)."""
    from pyproj import Transformer

    r = APIRouter()

    @r.post("/agent/sessions/{sid}/bundles/{bid}/chokepoint")
    def chokepoint(sid: str, bid: str, body: ChokepointBody) -> dict[str, Any]:
        deps = get_deps()
        a = deps.sessions.get(sid)
        if bid not in a.session.bundles:
            raise HTTPException(404, f"no result {bid}")
        fr = routes_for(a.session.bundles[bid])
        if fr is None:
            raise HTTPException(422, "a chokepoint needs a forecast bundle with routes")
        cfg = chokepoint_settings()
        geo = geometry_for(deps.site)
        to_site = Transformer.from_crs("EPSG:4326", geo.crs, always_xy=True)
        to_wgs84 = Transformer.from_crs(geo.crs, "EPSG:4326", always_xy=True)
        x, y = to_site.transform(*body.point)
        try:
            area = ck.build_area(
                fr.routes,
                geo.edges,
                geo.buildings,
                (x, y),
                radius_m=body.radius_m,
                half_width_m=cfg["half_width_m"],
                passage_half_width_m=cfg["passage_half_width_m"],
                line_half_length_m=cfg["line_half_length_m"],
            )
        except ck.NoRouteNearby as e:
            raise HTTPException(422, str(e)) from e
        routes = fr.routes[["route", "starts"]].merge(
            area.paths[["route", "offset_m", "entry"]], on="route"
        )
        dem = ck.demand(
            routes,
            fr.blocks,
            body.minutes,
            speed_mps=fr.speed_mps,
            cap=cfg["max_agents"],
            seed=cfg["seed"],
        )
        if dem.agents.empty:
            raise HTTPException(422, "no forecast walkers pass this point")
        req = ck.run_request(area, dem, {"speed_mps": fr.speed_mps})
        try:
            out = call(req, cfg["timeout_s"])
        except ServiceDown as e:
            raise HTTPException(
                503, f"the microsimulation service is unavailable ({e})"
            ) from e
        return payload(
            area, dem, out, to_wgs84, cfg["half_width_m"], geo.buildings is not None
        )

    return r

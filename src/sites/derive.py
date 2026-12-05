"""A site record from a drawn box: everything a build needs, with no hand-edited config.

From a bbox (lon_min, lat_min, lon_max, lat_max, WGS84) of at most `box_sites.max_area_km2`
(geodesic area), this works out:
- the site id, box-<8 hex>, a hash of the bbox rounded to 4 decimal places, so the same
  box drawn again gets the same id;
- the build extent: the box plus the largest metric radius and 100 m, so network metrics of
  segments inside the box are exact (src/features/common.py, clip_area);
- the UTM zone (EPSG 326xx north, 327xx south) and the time zone (timezonefinder);
- the country and subdivision from a Nominatim reverse lookup (cached on disk, at most one
  request a second), for public holidays and the DEM. When the lookup fails the site gets
  no holidays and says so, and the DEM falls back to SRTM;
- the WorldCover tiles, and the DEM source: USGS 3DEP at 10 m in the US, the GA 5 m LiDAR
  DEM in Australia, SRTM 1 arc-second elsewhere (none beyond SRTM's 60N to 56S).

The record is written as <site_dir>/<site_id>/site.yaml, which src.ingest.common.load_config
and src.features.common.load_features_config merge into the configs. Such a site is served
with the portable model only: Melbourne's own layers don't exist anywhere else.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests
import yaml
from pyproj import Geod, Transformer

from src.ingest.common import USER_AGENT, load_config, log, site_dir

ID_PREFIX = "box-"
# UTM is defined from 80S to 84N; polar boxes would need another projection.
MAX_ABS_LAT = 80.0
SRTM_LATS = (-56.0, 60.0)


class BoxRejected(ValueError):
    """A box that can't be built, with a message for the person who drew it."""


@dataclass
class SiteRecord:
    site_id: str
    bbox: list[float]  # the drawn box
    build_bbox: list[float]  # the box plus the metric buffer: what OSM is fetched for
    detail_bbox: list[float]  # the box plus osm.overpass.detail_m: buildings and POIs
    center: list[float]
    area_km2: float
    crs: int
    timezone: str
    label: str
    country: str | None
    subdivision: str | None
    place_source: str
    holidays: dict[str, Any]
    worldcover_tiles: list[str]
    dem_source: str
    dem_res_m: float | None = None
    serve_variants: list[str] = field(default_factory=lambda: ["portable"])
    # Metering: what pricing by area and graph density would use.
    segments: int | None = None
    segments_total: int | None = None
    build_s: float | None = None
    status: str = "derived"
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    @property
    def path(self) -> Path:
        return site_dir() / self.site_id / "site.yaml"

    def metering(self) -> dict[str, Any]:
        return {
            "area_km2": self.area_km2,
            "segments": self.segments,
            "build_s": self.build_s,
        }

    def config(self) -> dict[str, Any]:
        """The record's entries for configs/data.yaml ("data") and features.yaml ("features")."""
        sid = self.site_id
        dem: dict[str, Any] = {"source": self.dem_source}
        if self.dem_res_m:
            dem["res_m"] = self.dem_res_m
        site = {
            "bbox": self.build_bbox,
            "center": self.center,
            "timezone": self.timezone,
            "utm_epsg": self.crs,
            "dem": dem,
            "serve_variants": list(self.serve_variants),
            "worldcover_remote": True,
            "box": list(self.bbox),
            "osm_detail_bbox": list(self.detail_bbox),
            "label": self.label,
            "generated": True,
            "segment_sources": segment_sources(self.dem_source),
        }
        surroundings = {"worldcover": f"worldcover/{sid}_worldcover_2021.tif"}
        dem_file = {
            "ga_5m": f"dem/{sid}_ga_lidar_5m.tif",
            "usgs_3dep": f"dem/{sid}_usgs_3dep_{self.dem_res_m or 10:g}m.tif",
            "srtm": f"dem/{sid}_srtm_1arcsec.tif",
        }.get(self.dem_source)
        if dem_file:
            surroundings["dem"] = dem_file
        if self.dem_source == "ga_5m":
            surroundings["dem_nodata"] = 0
        return {
            "data": {
                "sites": {sid: site},
                "osm": {"extracts": {sid: "overpass"}},
                "worldcover": {"tiles": {sid: list(self.worldcover_tiles)}},
                "calendars": {"holidays": {sid: dict(self.holidays)}},
            },
            "features": {
                "sites": {
                    sid: {"crs": self.crs, "feature_mask": {"bbox": list(self.bbox)}}
                },
                "surroundings": {"sites": {sid: surroundings}},
            },
        }

    def write(self) -> Path:
        """Write site.yaml (the record plus its config entries), replacing it atomically."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = {"site_id": self.site_id, "record": asdict(self), **self.config()}
        tmp = self.path.with_suffix(".yaml.part")
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
        tmp.replace(self.path)
        return self.path

    @classmethod
    def read(cls, site_id: str) -> SiteRecord:
        doc = yaml.safe_load((site_dir() / site_id / "site.yaml").read_text())
        return cls(**doc["record"])


def segment_sources(dem_source: str) -> str:
    dem = {
        "usgs_3dep": "USGS 3DEP (public domain)",
        "ga_5m": "Geoscience Australia 5 m DEM (CC BY 4.0)",
        "srtm": "SRTM 1 arc-second (public domain)",
    }.get(dem_source)
    parts = ["OpenStreetMap via Overpass (ODbL)", "ESA WorldCover (CC BY 4.0)"]
    if dem:
        parts.insert(1, dem)
    return ", ".join(parts)


# --------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------


def check_bbox(bbox) -> list[float]:
    """The bbox as four floats, or BoxRejected for one that isn't a box we can build."""
    try:
        lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
    except (TypeError, ValueError):
        raise BoxRejected(
            "Give the box as four numbers: west, south, east and north."
        ) from None
    values = (lon_min, lat_min, lon_max, lat_max)
    if not all(math.isfinite(v) for v in values):
        raise BoxRejected("The box's corners must be real coordinates.")
    if not (-180 <= lon_min <= 180 and -180 <= lon_max <= 180):
        raise BoxRejected("Longitudes must be between -180 and 180.")
    if not (-90 <= lat_min <= 90 and -90 <= lat_max <= 90):
        raise BoxRejected("Latitudes must be between -90 and 90.")
    if lon_min > lon_max:
        raise BoxRejected(
            "This box crosses the antimeridian (180 degrees longitude); draw it on one side."
        )
    if lat_min >= lat_max or lon_min == lon_max:
        raise BoxRejected("The box has no area: its corners must differ.")
    if max(abs(lat_min), abs(lat_max)) > MAX_ABS_LAT:
        raise BoxRejected(
            f"Boxes nearer the poles than {MAX_ABS_LAT:g} degrees can't be built."
        )
    return list(values)


def geodesic_area_km2(bbox) -> float:
    lon_min, lat_min, lon_max, lat_max = bbox
    lons = [lon_min, lon_max, lon_max, lon_min]
    lats = [lat_min, lat_min, lat_max, lat_max]
    area, _ = Geod(ellps="WGS84").polygon_area_perimeter(lons, lats)
    return abs(area) / 1e6


def box_id(bbox) -> str:
    """box-<8 hex>: a hash of the bbox rounded to 4 decimal places (about 11 m)."""
    key = ",".join(f"{round(float(v), 4):.4f}" for v in bbox)
    return ID_PREFIX + hashlib.sha256(key.encode()).hexdigest()[:8]


def utm_epsg(lon: float, lat: float) -> int:
    zone = min(60, int((lon + 180) // 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


def buffered_bbox(bbox, crs: int, buffer_m: float) -> list[float]:
    """The bbox grown by buffer_m on every side (in the UTM zone), back in lon/lat."""
    to_utm = Transformer.from_crs(4326, crs, always_xy=True)
    xmin, ymin, xmax, ymax = to_utm.transform_bounds(*bbox)
    back = Transformer.from_crs(crs, 4326, always_xy=True)
    out = back.transform_bounds(
        xmin - buffer_m, ymin - buffer_m, xmax + buffer_m, ymax + buffer_m
    )
    return [round(v, 6) for v in out]


def worldcover_tiles(bbox) -> list[str]:
    from src.ingest.worldcover import tile_names

    return tile_names(bbox)


def timezone_at(lon: float, lat: float) -> str:
    from timezonefinder import TimezoneFinder

    tz = TimezoneFinder().timezone_at(lng=lon, lat=lat)
    if not tz:
        raise BoxRejected("No time zone is known for this place.")
    return tz


# --------------------------------------------------------------------------------------------
# Place lookup (Nominatim)
# --------------------------------------------------------------------------------------------

_lock = threading.Lock()
_last_call = [0.0]


def reverse_geocode(lon: float, lat: float, spec: dict[str, Any]) -> dict[str, Any]:
    """Nominatim's reverse lookup of a point, cached on disk; at most one request a second.

    Only the box's centre is sent, with the project's generic client name.
    """
    cache = site_dir() / "_cache" / "nominatim" / f"{lat:.4f}_{lon:.4f}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with _lock:
        wait = spec["min_interval_s"] - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(
                spec["reverse_url"],
                params={
                    "format": "jsonv2",
                    "lat": f"{lat:.5f}",
                    "lon": f"{lon:.5f}",
                    "zoom": spec.get("zoom", 14),
                    "addressdetails": 1,
                    "accept-language": "en",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=spec.get("timeout_s", 10),
            )
        finally:
            _last_call[0] = time.monotonic()
    r.raise_for_status()
    payload = r.json()
    if "error" in payload:
        raise ValueError(payload["error"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload))
    return payload


def short_label(payload: dict[str, Any]) -> str:
    """A short name for the box: the district and the city, as Nominatim gives them."""
    a = payload.get("address", {})
    near = next(
        (
            a[k]
            for k in ("neighbourhood", "quarter", "suburb", "city_district")
            if a.get(k)
        ),
        None,
    )
    town = next(
        (a[k] for k in ("city", "town", "village", "county", "state") if a.get(k)),
        None,
    )
    parts = [p for p in dict.fromkeys([near, town]) if p]
    if not parts:
        parts = [p.strip() for p in payload.get("display_name", "").split(",")[:2]]
    return ", ".join(p for p in parts if p)[:80]


def holiday_spec(country: str | None, subdivision: str | None) -> dict[str, Any]:
    """calendars.holidays entry for a country and ISO 3166-2 subdivision code."""
    import holidays

    supported = holidays.list_supported_countries()
    if not country or country not in supported:
        note = (
            f"the holidays package has no calendar for {country}"
            if country
            else "the place lookup failed, so the country isn't known"
        )
        return {"country": None, "note": note + ": no public holidays are used"}
    subdiv = subdivision if subdivision in supported[country] else None
    languages = holidays.list_localized_countries().get(country, [])
    language = (
        "en_US"
        if "en_US" in languages
        else holidays.country_holidays(country).default_language
    )
    return {"country": country, "subdiv": subdiv, "language": language}


def dem_choice(country: str | None, lat: float) -> tuple[str, float | None]:
    if country == "US":
        return "usgs_3dep", 10.0
    if country == "AU":
        return "ga_5m", None
    if SRTM_LATS[0] <= lat <= SRTM_LATS[1]:
        return "srtm", None
    return "none", None


# --------------------------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------------------------


def box_settings(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    return (cfg or load_config())["box_sites"]


def validate_box(bbox, cfg: dict[str, Any] | None = None) -> tuple[str, float]:
    """(site_id, area_km2) for a box that can be built, with no network call, so a route can
    answer at once; BoxRejected otherwise."""
    spec = box_settings(cfg)
    bbox = check_bbox(bbox)
    area = geodesic_area_km2(bbox)
    if area > spec["max_area_km2"]:
        raise BoxRejected(
            f"This box is {area:.2f} km²; the limit is {spec['max_area_km2']:g} km². "
            "Draw a smaller one."
        )
    return box_id(bbox), round(area, 4)


def derive(
    bbox, lookup=reverse_geocode, cfg: dict[str, Any] | None = None
) -> SiteRecord:
    """The site record for a drawn bbox; BoxRejected if it can't be built."""
    from src.features.common import load_features_config

    cfg = cfg or load_config()
    spec = box_settings(cfg)
    bbox = check_bbox(bbox)
    _, area = validate_box(bbox, cfg)
    lon = (bbox[0] + bbox[2]) / 2
    lat = (bbox[1] + bbox[3]) / 2
    crs = utm_epsg(lon, lat)
    radii = load_features_config()["network_metrics"]["radii_m"]
    build_bbox = buffered_bbox(bbox, crs, max(radii) + 100)
    detail_bbox = buffered_bbox(bbox, crs, cfg["osm"]["overpass"]["detail_m"])
    if (
        build_bbox[0] > build_bbox[2]
        or abs(build_bbox[0]) > 180
        or abs(build_bbox[2]) > 180
    ):
        raise BoxRejected("This box is too close to the antimeridian to build.")

    try:
        place = lookup(lon, lat, spec["nominatim"])
        address = place.get("address", {})
        country = (address.get("country_code") or "").upper() or None
        iso = address.get("ISO3166-2-lvl4") or address.get("ISO3166-2-lvl6") or ""
        subdivision = iso.split("-", 1)[1] if "-" in iso else None
        label = short_label(place) or f"Box at {lat:.4f}, {lon:.4f}"
        place_source = "Nominatim (OpenStreetMap, ODbL)"
    except Exception as e:  # noqa: BLE001 (any failure: no country, and the record says so)
        log.warning("place lookup failed for %.4f, %.4f: %s", lat, lon, e)
        country = subdivision = None
        label = f"Box at {lat:.4f}, {lon:.4f}"
        place_source = f"none: the place lookup failed ({type(e).__name__})"
    dem_source, dem_res = dem_choice(country, lat)
    return SiteRecord(
        site_id=box_id(bbox),
        bbox=[round(v, 6) for v in bbox],
        build_bbox=build_bbox,
        detail_bbox=detail_bbox,
        center=[round(lon, 6), round(lat, 6)],
        area_km2=area,
        crs=crs,
        timezone=timezone_at(lon, lat),
        label=label,
        country=country,
        subdivision=subdivision,
        place_source=place_source,
        holidays=holiday_spec(country, subdivision),
        worldcover_tiles=worldcover_tiles(build_bbox),
        dem_source=dem_source,
        dem_res_m=dem_res,
    )

"""Small tables from a site's pinned OSM extract, for code that runs without the extract.

    python -m src.features.osm_tables [--site melbourne]

The serving image doesn't carry the extract (data/raw/osm/<site>.osm.pbf, 85 MB for
Melbourne), so the site build writes what the serving code reads from it into the site's
interim OSM folder (data/interim/osm/<site>/):
- venues.parquet: the outline of each venue in configs/events.yaml, as
  src.features.events.venue_geometries finds it (GeoParquet in the site's CRS: venue,
  geometry). Read by the closure and entrance engine (src/scenarios/closures.py) and the
  gazetteer.
- transit_lines.parquet: each public transport line's stops, from the extract's route
  relations, for every `route` under `forecast.access` in configs/simulation.yaml (route,
  line, osm). Read by the forecast mode (src/simulation/forecast_run.py, with_lines).
- osm_refs.parquet: the lon and lat of every OSM object the walker areas in
  configs/simulation.yaml name, in `destinations` and `other_destinations` (osm, lon, lat).
  Read by src/simulation/walkers.py.
- detected_venues.parquet: venue outlines found by their tags in the site's box
  (`detect_venues`), with the mapped entrances on or near each outline as proposed gates.
  Read by the map's venues, the gazetteer and the event form, as proposals the user
  confirms (CLAUDE.md core rule 4). No capacity is ever attached.

Each table's Parquet metadata (key `stoa`) lists the keys it was built for (venue names,
routes or OSM refs) and the extract's SHA-256. A key found in the extract gets a row; one
asked for but not found gets none, as the extract readers leave it out.

Readers prefer the table. When it is missing they read the extract if it's there (logged
once per table), else raise TableMissing naming this command. Asking a table for a key it
wasn't built for (a venue or destination added to the configs since) also raises
TableMissing, so a stale table is never read as "not in the extract".
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import pyogrio
import yaml

from src.features.common import Site, pbf_sha256, site_settings
from src.ingest.common import REPO_ROOT, setup_logging

log = logging.getLogger("stoa.features.osm_tables")

VENUES = "venues.parquet"
LINES = "transit_lines.parquet"
REFS = "osm_refs.parquet"
DETECTED = "detected_venues.parquet"
# The tags that make an outline a venue, and how near an entrance must be to be its gate.
VENUE_TAGS = {
    "leisure": ("stadium", "sports_centre"),
    "amenity": ("events_venue", "theatre", "arts_centre", "conference_centre"),
    "building": ("stadium",),
}
GATE_REACH_M = 15.0
DETECTED_COLUMNS = ["place_id", "osm", "name", "tag", "gates"]
META_KEY = b"stoa"
_warned: set[Path] = set()


class TableMissing(RuntimeError):
    """A table the code needs isn't built, or wasn't built for what's asked."""


def build_command(site: str) -> str:
    return f"python -m src.features.osm_tables --site {site}"


def simulation_settings() -> dict[str, Any]:
    with open(REPO_ROOT / "configs" / "simulation.yaml") as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------------------------
# What the configs ask for
# --------------------------------------------------------------------------------------------


def config_routes(settings: dict[str, Any]) -> list[str]:
    """Every `route` under forecast.access, whether `by_line` is on or not, so switching it
    on for a mode needs no rebuild."""
    access = settings.get("forecast", {}).get("access", {})
    return sorted({m["route"] for m in access.values() if "route" in m})


def config_refs(settings: dict[str, Any]) -> list[str]:
    """Every OSM ref of the walker areas' destinations, with the non-station ones whether
    `use_other_destinations` is on or not (src.simulation.walkers.area_destinations)."""
    refs: set[str] = set()
    for area in settings.get("areas", {}).values():
        w = area.get("walkers", {})
        for group in ("destinations", "other_destinations"):
            for spec in (w.get(group) or {}).values():
                if "osm" in spec:
                    refs.add(spec["osm"])
    return sorted(refs)


# --------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------


def write_table(
    df: pd.DataFrame, path: Path, keys: Iterable[str], sha256: str | None
) -> Path:
    """The table as (Geo)Parquet, with the keys it was built for in its metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(df, gpd.GeoDataFrame):
        df.to_parquet(path, index=False, schema_version="1.0.0")
    else:
        df.to_parquet(path, index=False)
    t = pq.read_table(path)
    meta = dict(t.schema.metadata or {})
    meta[META_KEY] = json.dumps(
        {"keys": sorted(set(keys)), "pbf_sha256": sha256}
    ).encode()
    pq.write_table(t.replace_schema_metadata(meta), path)
    log.info("wrote %s (%d rows)", path, len(df))
    return path


def table_meta(path: Path) -> dict[str, Any]:
    raw = (pq.read_schema(path).metadata or {}).get(META_KEY)
    return json.loads(raw) if raw else {}


def build(site: Site, settings: dict[str, Any] | None = None) -> dict[str, Path]:
    """Write the three tables for a site from its extract. Returns their paths."""
    from src.features.events import load_log, venue_geometries
    from src.simulation.forecast_run import transit_lines
    from src.simulation.walkers import osm_points

    if not site.pbf.exists():
        raise FileNotFoundError(
            f"{site.pbf} not found: run python -m src.ingest.osm --site {site.name}"
        )
    settings = settings or simulation_settings()
    sha = pbf_sha256(site)
    venues = load_log().get("venues", {}) or {}
    routes = config_routes(settings)
    refs = config_refs(settings)

    outlines = venue_geometries(site.pbf, venues, site.crs)
    lines = (
        transit_lines(site.pbf, routes)
        if routes
        else pd.DataFrame(columns=["line", "osm"])
    )
    lines.insert(0, "route", lines["line"].str.split(":", n=1).str[0])
    points = osm_points(str(site.pbf), tuple(refs)) if refs else {}
    located = pd.DataFrame(
        [(r, *points[r]) for r in refs if r in points], columns=["osm", "lon", "lat"]
    )
    detect_venues(site)
    out = {
        "venues": write_table(outlines, site.interim / VENUES, venues, sha),
        "transit_lines": write_table(
            lines.reset_index(drop=True), site.interim / LINES, routes, sha
        ),
        "osm_refs": write_table(located, site.interim / REFS, refs, sha),
        "detected_venues": site.interim / DETECTED,
    }
    log.info(
        "%s: %d of %d venues, %d lines on %s, %d of %d OSM refs",
        site.name,
        len(outlines),
        len(venues),
        lines["line"].nunique(),
        routes,
        len(located),
        len(refs),
    )
    return out


# --------------------------------------------------------------------------------------------
# Venues detected from tags
# --------------------------------------------------------------------------------------------


def _venue_where() -> str:
    return " OR ".join(
        f"{k} IN ({', '.join(repr(v) for v in vals)})" for k, vals in VENUE_TAGS.items()
    )


def _entrance_points(site: Site) -> gpd.GeoDataFrame:
    """The extract's entrance=* nodes people walk through (as the extract's entrances
    layer keeps them), in the site's CRS."""
    from src.features.common import load_features_config
    from src.features.osm_extract import parse_hstore

    skip = set(load_features_config().get("entrances", {}).get("exclude_values", []))
    pts = pyogrio.read_dataframe(
        site.pbf,
        layer="points",
        bbox=site.bbox,
        where="other_tags LIKE '%\"entrance\"=>%'",
        columns=["osm_id", "name", "other_tags"],
    )
    if pts.empty:
        return gpd.GeoDataFrame(
            columns=["osm", "name"], geometry=gpd.GeoSeries([], crs=site.crs)
        )
    tags = pts["other_tags"].map(parse_hstore)
    keep = tags.map(lambda t: "entrance" in t and t["entrance"] not in skip)
    pts = pts[keep.to_numpy()]
    return gpd.GeoDataFrame(
        {"osm": "node/" + pts["osm_id"].astype(str), "name": pts["name"]},
        geometry=pts.geometry.to_numpy(),
        crs=4326,
    ).to_crs(site.crs)


def _label(name: Any, tag: str) -> str | None:
    """A venue's name, or 'stadium (unnamed)' for an unnamed stadium; None to leave it out
    (unnamed halls and gyms, and names that could carry markup)."""
    if isinstance(name, str) and name.strip():
        bad = len(name) > 100 or any(c in name for c in "<>") or not name.isprintable()
        return None if bad else name.strip()
    return "stadium (unnamed)" if tag.endswith("=stadium") else None


def _without_unnamed_duplicates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop an unnamed outline that mostly lies inside a named one (a stadium's building
    mapped beside the stadium itself)."""
    named = [r["geometry"] for r in rows if not r["name"].endswith("(unnamed)")]
    out = []
    for r in rows:
        g = r["geometry"]
        if r["name"].endswith("(unnamed)") and any(
            g.intersection(n).area > 0.5 * g.area for n in named
        ):
            continue
        out.append(r)
    return out


def detect_venues(site: Site | str) -> gpd.GeoDataFrame:
    """Venue outlines in the site's box from their tags (VENUE_TAGS), each with the
    entrance=* nodes on or within GATE_REACH_M of its outline as proposed gates.

    Writes detected_venues.parquet in the site's interim OSM folder and returns it
    (GeoParquet in the site's CRS: place_id 'venue/way/<id>', osm, name, tag, gates as JSON
    [{osm, point [lon, lat], label}], geometry). These are proposals for the user to
    confirm on the map; no capacity is ever attached.
    """
    s = site if isinstance(site, Site) else site_settings(site)
    if not s.pbf.exists():
        raise FileNotFoundError(f"{s.pbf} not found: the extract is needed")
    polys = pyogrio.read_dataframe(
        s.pbf,
        layer="multipolygons",
        bbox=s.bbox,
        where=_venue_where(),
        columns=["osm_id", "osm_way_id", "name", *VENUE_TAGS],
    )
    rows = []
    if not polys.empty:
        x0, y0, x1, y1 = s.bbox
        inside = polys.geometry.representative_point()
        polys = polys[
            (inside.x >= x0) & (inside.x <= x1) & (inside.y >= y0) & (inside.y <= y1)
        ]
        projected = polys.to_crs(s.crs)
        gates = _entrance_points(s)
        to_wgs = gates.to_crs(4326).geometry if len(gates) else None
        for (_, r), shape in zip(polys.iterrows(), projected.geometry):
            tag = next(
                f"{k}={r[k]}" for k, vals in VENUE_TAGS.items() if r.get(k) in vals
            )
            label = _label(r.get("name"), tag)
            if label is None:
                continue
            way = r.get("osm_way_id")
            osm = f"way/{int(way)}" if pd.notna(way) else f"relation/{int(r['osm_id'])}"
            near = (
                gates.index[gates.distance(shape.boundary) <= GATE_REACH_M]
                if len(gates)
                else []
            )
            found = [
                {
                    "osm": gates.at[i, "osm"],
                    "point": [round(to_wgs[i].x, 6), round(to_wgs[i].y, 6)],
                    "label": gates.at[i, "name"]
                    if isinstance(gates.at[i, "name"], str)
                    else "entrance",
                }
                for i in near
            ]
            rows.append(
                {
                    "place_id": f"venue/{osm}",
                    "osm": osm,
                    "name": label,
                    "tag": tag,
                    "gates": json.dumps(found),
                    "geometry": shape,
                }
            )
    rows = _without_unnamed_duplicates(rows)
    out = (
        gpd.GeoDataFrame(rows, geometry="geometry", crs=s.crs)
        if rows
        else gpd.GeoDataFrame(
            {c: pd.Series(dtype=object) for c in DETECTED_COLUMNS},
            geometry=gpd.GeoSeries([], crs=s.crs),
        )
    )
    write_table(out, s.interim / DETECTED, out["place_id"], pbf_sha256(s))
    log.info("%s: %d venues detected from tags", s.name, len(out))
    return out


def detected_venues(site: Site | str) -> gpd.GeoDataFrame | None:
    """The site's detected venues (detect_venues), or None when the build has none."""
    s = site if isinstance(site, Site) else site_settings(site)
    path = s.interim / DETECTED
    if not path.exists():
        return None
    g = gpd.read_parquet(path)
    return g.to_crs(s.crs) if g.crs is not None else g.set_crs(s.crs)


# --------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------


def _usable(path: Path, keys: Iterable[str], pbf: Path) -> bool:
    """True to read the table, False to read the extract; TableMissing when neither will do.

    Tables live in data/interim/osm/<site>/, so the folder's name is the site.
    """
    site = path.parent.name
    if path.exists():
        built = set(table_meta(path).get("keys", []))
        if unknown := sorted(set(keys) - built):
            raise TableMissing(
                f"{path.name} for {site} wasn't built for {unknown} (added to the configs "
                f"since?): rebuild it with `{build_command(site)}`"
            )
        return True
    if pbf.exists():
        if path not in _warned:
            _warned.add(path)
            log.warning(
                "no %s for %s: reading the OSM extract %s instead (build the table with "
                "`%s`)",
                path.name,
                site,
                pbf.name,
                build_command(site),
            )
        return False
    raise TableMissing(
        f"{path} is missing and there is no OSM extract at {pbf}: build the table with "
        f"`{build_command(site)}` (it needs the extract: python -m src.ingest.osm --site "
        f"{site})"
    )


def venue_outlines(site: Site, venues: dict[str, Any]) -> gpd.GeoDataFrame:
    """venue_geometries for these venues, from venues.parquet or else the extract."""
    path = site.interim / VENUES
    if not _usable(path, venues, site.pbf):
        from src.features.events import venue_geometries

        return venue_geometries(site.pbf, venues, site.crs)
    g = gpd.read_parquet(path)
    g = g[g["venue"].isin(list(venues))].reset_index(drop=True)
    return g.to_crs(site.crs) if g.crs is not None else g.set_crs(site.crs)


def stop_lines(site: Site, routes: list[str]) -> pd.DataFrame:
    """transit_lines for these routes (line, osm), from transit_lines.parquet or else the
    extract."""
    path = site.interim / LINES
    if not _usable(path, routes, site.pbf):
        from src.simulation.forecast_run import transit_lines

        return transit_lines(site.pbf, routes)
    t = pd.read_parquet(path)
    return t.loc[t["route"].isin(routes), ["line", "osm"]].reset_index(drop=True)


def ref_points(
    path: Path, refs: tuple[str, ...], pbf: Path
) -> dict[str, tuple[float, float]]:
    """Lon and lat of OSM objects, from osm_refs.parquet at `path` or else the extract.

    As src.simulation.walkers.osm_points: objects not in the extract are left out.
    """
    if not _usable(path, refs, pbf):
        from src.simulation.walkers import osm_points

        return osm_points(str(pbf), refs)
    t = pd.read_parquet(path)
    t = t[t["osm"].isin(refs)]
    return {o: (float(x), float(y)) for o, x, y in t[["osm", "lon", "lat"]].to_numpy()}


def main() -> None:
    from src.features.common import load_features_config

    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", default=load_features_config()["counts_hourly"]["site"])
    args = ap.parse_args()
    for name, path in build(site_settings(args.site)).items():
        log.info("%s -> %s (%d bytes)", name, path, path.stat().st_size)


if __name__ == "__main__":
    main()

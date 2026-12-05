"""The site gazetteer: every place a planner might name, for src.agents.places.

Built from the pinned OSM extract, so it changes only when the extract does:
- venues: the outlines of the `venues` in configs/events.yaml that lie in the site's box,
  found the way the event features find them (src.features.events.venue_geometries), read
  from the build's venues.parquet when it's there (src/features/osm_tables.py). A site with
  none of them gets the venues detected from OSM tags instead (detected_venues.parquet);
- entrances: named gates and doors, and station entrances (extract layer `entrances`);
- stations and stops: rail stations, and tram and bus stops (layer `transit`);
- plazas: named plazas (layer `plazas`);
- streets: each named street of the walking graph, its segments merged into one row.

Every place also gets the named street it is on (the nearest within `street_match_m`), for
reasons like "Gate 3, on Bourke Street", and a lon/lat to pin it on the map. Nicknames OSM
doesn't carry ("Fed Square", "Mass Ave") come from configs/agents.yaml, keyed by place name.

OSM names are public edits, so they're data, never instructions. A name with "<", ">" or a
line break could close a prompt tag or inject HTML, and a very long one could carry
instructions: those places are left out, and the count is logged.

Usage: python -m src.agents.gazetteer [--site melbourne]
Writes data/processed/features/<site>/gazetteer.parquet (GeoParquet in the site's CRS).
"""

from __future__ import annotations

import argparse

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml

from src.agents.event_spec import agents_config
from src.features.common import Site, load_features_config, log, site_settings
from src.features.osm_tables import detected_venues, venue_outlines
from src.ingest.common import REPO_ROOT, setup_logging

TRANSIT_KIND = {"rail_station": "station", "tram_stop": "stop", "bus_stop": "stop"}
# Paths whose names ("... External Concourse (Level 1)") make poor "on ___" reasons.
NOT_STREETS = {"footway", "path", "steps", "corridor", "cycleway", "service", "track"}
COLUMNS = ["place_id", "kind", "name", "aliases", "geometry"]
MAX_NAME_CHARS = 100  # the longest real name in our three sites is 73
# Tag brackets, line breaks and other control characters.
UNSAFE_NAME = r"[<>\x00-\x1f\x7f]"


def usable_name(names: pd.Series) -> pd.Series:
    """True where a name is present, short, and has no tag brackets or control characters."""
    ok = names.str.len().le(MAX_NAME_CHARS) & ~names.str.contains(UNSAFE_NAME, na=True)
    if left_out := int((names.notna() & ~ok).sum()):
        log.warning("gazetteer: left out %d places with unsafe names", left_out)
    return ok


def osm_rows(layer: gpd.GeoDataFrame, kind: pd.Series | str) -> gpd.GeoDataFrame:
    """Named features of an extract layer as gazetteer rows."""
    named = layer[usable_name(layer["name"])]
    kinds = kind if isinstance(kind, str) else kind.loc[named.index]
    return gpd.GeoDataFrame(
        {
            "place_id": named["osm_type"] + "/" + named["osm_id"].astype(str),
            "kind": kinds,
            "name": named["name"],
            "aliases": [[] for _ in range(len(named))],
        },
        geometry=named.geometry.to_numpy(),
        crs=layer.crs,
    )


def street_rows(edges: pd.DataFrame, crs: int) -> gpd.GeoDataFrame:
    """One row per named street: all its graph segments as one multi-line."""
    named = edges[usable_name(edges["name"])].sort_values("name")
    codes, names = pd.factorize(named["name"], sort=True)
    lines = shapely.from_wkb(named["geometry"].to_numpy())
    merged = shapely.multilinestrings(lines, indices=codes)
    return gpd.GeoDataFrame(
        {
            "place_id": "street/" + pd.Series(names),
            "kind": "street",
            "name": names,
            "aliases": [[] for _ in range(len(names))],
        },
        geometry=merged,
        crs=crs,
    )


def in_bbox(g: gpd.GeoDataFrame, bbox) -> np.ndarray:
    """Whether each feature's representative point lies in the WGS84 box."""
    if g.empty:
        return np.zeros(0, dtype=bool)
    pt = g.geometry.representative_point().to_crs(4326)
    x0, y0, x1, y1 = bbox
    return (pt.x.between(x0, x1) & pt.y.between(y0, y1)).to_numpy()


def venue_rows(venues: dict, site: Site) -> gpd.GeoDataFrame:
    """The listed venues (configs/events.yaml) found in the extract and inside the site's
    box: the list is global, and a regional or buffered extract can reach past the box."""
    geoms = venue_outlines(site, venues)
    geoms = geoms[in_bbox(geoms, site.bbox)]
    keys = geoms["venue"].tolist()
    return gpd.GeoDataFrame(
        {
            "place_id": ["venue/" + k for k in keys],
            "kind": "venue",
            "name": [venues[k]["name"] for k in keys],
            "aliases": [[k.replace("_", " ")] for k in keys],
        },
        geometry=geoms.geometry.to_numpy(),
        crs=site.crs,
    )


def detected_rows(site: Site) -> gpd.GeoDataFrame:
    """Venues detected from OSM tags (src/features/osm_tables.py detect_venues) as rows."""
    d = detected_venues(site)
    if d is None or d.empty:
        return gpd.GeoDataFrame(
            columns=COLUMNS[:-1], geometry=gpd.GeoSeries([], crs=site.crs)
        )
    return gpd.GeoDataFrame(
        {
            "place_id": d["place_id"].to_numpy(),
            "kind": "venue",
            "name": d["name"].to_numpy(),
            "aliases": [[] for _ in range(len(d))],
        },
        geometry=d.geometry.to_numpy(),
        crs=site.crs,
    )


def with_detected(places: gpd.GeoDataFrame, site: str) -> gpd.GeoDataFrame:
    """A built gazetteer plus the site's detected venues when it lists no venue (for
    gazetteers built before venue detection). Detected rows get no street."""
    if places["kind"].eq("venue").any():
        return places
    s = site_settings(site)
    extra = detected_rows(s)
    extra = extra[~extra["place_id"].isin(places["place_id"])]
    if extra.empty:
        return places
    extra = extra.to_crs(places.crs)
    pin = extra.geometry.representative_point().to_crs(4326)
    extra = extra.assign(street=None, lon=pin.x.round(6), lat=pin.y.round(6))
    out = pd.concat([places, extra[places.columns]], ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=places.crs)


def add_aliases(
    places: gpd.GeoDataFrame, nicknames: dict[str, list[str]]
) -> gpd.GeoDataFrame:
    """Each place's nicknames, matched on its name: every place with that name gets them."""
    if unknown := sorted(set(nicknames) - set(places["name"])):
        # A typo, or OSM renamed the place: the nickname would silently do nothing.
        log.warning("gazetteer: nicknames for names not in the table: %s", unknown)
    places = places.copy()
    places["aliases"] = [
        [*a, *nicknames.get(n, [])] for a, n in zip(places["aliases"], places["name"])
    ]
    return places


def add_streets(
    places: gpd.GeoDataFrame, streets: gpd.GeoDataFrame, max_m: float
) -> gpd.GeoDataFrame:
    """The nearest of `streets` to each place within max_m (a street is on itself)."""
    near = gpd.sjoin_nearest(
        places[["geometry"]],
        streets[["name", "geometry"]],
        how="left",
        max_distance=max_m,
    )
    on = near[~near.index.duplicated()]["name"].reindex(places.index)
    places = places.copy()
    places["street"] = np.where(places["kind"].eq("street"), places["name"], on)
    return places


def build(site: str) -> gpd.GeoDataFrame:
    s = site_settings(site)
    cfg = agents_config()
    events = yaml.safe_load((REPO_ROOT / "configs" / "events.yaml").read_text())
    entrances = gpd.read_parquet(s.interim / "entrances.parquet")
    transit = gpd.read_parquet(s.interim / "transit.parquet")
    transit = transit[transit["mode"].isin(TRANSIT_KIND)]
    plazas = gpd.read_parquet(s.interim / "plazas.parquet")
    edges = pd.read_parquet(
        s.graph_dir / "edges.parquet", columns=["name", "highway", "geometry"]
    )

    streets = street_rows(edges, s.crs)
    roads = street_rows(edges[~edges["highway"].isin(NOT_STREETS)], s.crs)
    venues = venue_rows(events.get("venues", {}), s)
    if venues.empty:
        venues = detected_rows(s)
    parts = [
        venues,
        osm_rows(entrances, "entrance"),
        osm_rows(transit, transit["mode"].map(TRANSIT_KIND)),
        osm_rows(plazas, "plaza"),
        streets,
    ]
    places = pd.concat([p[COLUMNS] for p in parts], ignore_index=True)
    places = gpd.GeoDataFrame(places, geometry="geometry", crs=s.crs)
    places = add_aliases(places, cfg["sites"].get(site, {}).get("aliases", {}))
    places = add_streets(places, roads, cfg["places"]["street_match_m"])
    pin = places.geometry.representative_point().to_crs(4326)
    places["lon"], places["lat"] = pin.x.round(6), pin.y.round(6)
    return places


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site", default=load_features_config()["counts_hourly"]["site"])
    args = ap.parse_args()
    places = build(args.site)
    out = site_settings(args.site).processed / "gazetteer.parquet"
    places.to_parquet(out, index=False)
    log.info(
        "gazetteer: %s places %s -> %s",
        len(places),
        places["kind"].value_counts().to_dict(),
        out,
    )


if __name__ == "__main__":
    main()

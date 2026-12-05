"""Index of BBBike's city extracts, so a drawn box can be cut from the city that covers it.

    python -m src.sites.bbbike_index

BBBike publishes about 240 city extracts of OpenStreetMap, each with a .poly boundary
(https://download.bbbike.org/osm/bbbike/). This reads the directory listing and every
city's .poly, one request a second with the project's client name, and writes
configs/bbbike_cities.yaml: each city's name, bbox and boundary simplified to at most
`MAX_POINTS` points. Run it again only to pick up new cities; the file is committed.
"""

from __future__ import annotations

import argparse
import re
import time
from typing import Any

import requests
import shapely
import yaml
from shapely.geometry import MultiPolygon, Polygon

from src.ingest.common import REPO_ROOT, USER_AGENT, log, setup_logging

BASE = "https://download.bbbike.org/osm/bbbike/"
OUT = REPO_ROOT / "configs" / "bbbike_cities.yaml"
MAX_POINTS = 50
HEADER = """\
# BBBike city extracts of OpenStreetMap: name, bbox (lon_min, lat_min, lon_max, lat_max)
# and boundary (simplified to at most 50 points, WGS84). Written by
# `python -m src.sites.bbbike_index` from https://download.bbbike.org/osm/bbbike/.
# A drawn box inside a city's boundary is cut from <url_template> (src/ingest/osm.py).
# Map data (c) OpenStreetMap contributors, available under the Open Database License
# (ODbL 1.0, https://opendatacommons.org/licenses/odbl/); extracts by BBBike.org.
"""


def city_names(listing: str) -> list[str]:
    """City folder names from the directory listing's links (Aachen/, Aarhus/, ...)."""
    return sorted(set(re.findall(r'href="([A-Za-z][A-Za-z0-9_-]*)/"', listing)))


def parse_poly(text: str) -> Polygon | MultiPolygon:
    """An Osmosis .poly file as a shapely shape (rings starting with ! are holes)."""
    lines = [ln.strip() for ln in text.splitlines()]
    shells: list[list[tuple[float, float]]] = []
    holes: list[list[tuple[float, float]]] = []
    ring: list[tuple[float, float]] | None = None
    is_hole = False
    for ln in lines[1:]:
        if not ln:
            continue
        if ring is None:
            if ln == "END":
                break
            ring, is_hole = [], ln.startswith("!")
        elif ln == "END":
            (holes if is_hole else shells).append(ring)
            ring = None
        else:
            x, y = ln.split()[:2]
            ring.append((float(x), float(y)))
    polys = [Polygon(s) for s in shells if len(s) >= 3]
    shape = polys[0] if len(polys) == 1 else MultiPolygon(polys)
    for h in holes:
        if len(h) >= 3:
            shape = shape.difference(Polygon(h))
    return shape


def simplify(shape, max_points: int = MAX_POINTS):
    """The shape with tolerance raised until it has at most max_points vertices; it is
    then buffered out by the last tolerance, so it never shrinks inside the original."""
    tol = 0.0
    out = shape
    while shapely.get_num_coordinates(out) > max_points:
        tol = tol * 2 if tol else 0.001
        out = shape.buffer(tol).simplify(tol)
    return out


def record(name: str, shape) -> dict[str, Any]:
    geoms = shape.geoms if isinstance(shape, MultiPolygon) else [shape]
    return {
        "name": name,
        "bbox": [round(v, 5) for v in shape.bounds],
        "poly": [
            [[round(x, 5), round(y, 5)] for x, y in g.exterior.coords] for g in geoms
        ],
    }


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    args = ap.parse_args()
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    listing = session.get(BASE, timeout=60)
    listing.raise_for_status()
    cities = []
    for name in city_names(listing.text):
        time.sleep(args.delay)
        r = session.get(f"{BASE}{name}/{name}.poly", timeout=60)
        if r.status_code != 200:
            log.warning("%s: no poly (HTTP %d)", name, r.status_code)
            continue
        try:
            cities.append(record(name, simplify(parse_poly(r.text))))
        except (ValueError, IndexError) as e:
            log.warning("%s: unreadable poly (%s)", name, e)
    doc = {"url_template": BASE + "{name}/{name}.osm.pbf", "cities": cities}
    OUT.write_text(HEADER + yaml.safe_dump(doc, sort_keys=False, width=200))
    log.info("wrote %d cities to %s", len(cities), OUT)


if __name__ == "__main__":
    main()

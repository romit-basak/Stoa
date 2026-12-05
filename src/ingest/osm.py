"""Download a weekly OpenStreetMap extract (.osm.pbf) covering a site.

Usage: python -m src.ingest.osm [--site melbourne] [--refresh]

Overpass times out on a full-metadata dump of a dense CBD, so configured sites use pre-cut
BBBike city extracts. Clipping to the site bbox happens in src/features, not here.

A site drawn as a box (src/sites) is small enough for Overpass: its `osm.extracts` entry is
`overpass`, and one query fetches only what the feature stages, the serving tables and the
gazetteer read, within the site's bbox (the box plus its metric buffer). The answer is
written as .osm.pbf, so every reader stays the same.

The extract is pinned: once a site's file exists it is kept, and a new one is downloaded only
with --refresh. Graph segment IDs (and the hand-checked sensor matches that use them) belong to
one extract, so replacing it is a deliberate step, not something a scheduled run does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import osmium
import requests
import shapely
import yaml

from src.ingest.common import (
    REPO_ROOT,
    USER_AGENT,
    DownloadError,
    download,
    load_config,
    log,
    raw_dir,
    record,
    setup_logging,
)

SOURCE = "osm"


def should_download(dest: Path, refresh: bool) -> bool:
    return refresh or not dest.exists()


class OverpassFailed(RuntimeError):
    """Every Overpass endpoint failed or answered with an error."""


def _bbox_filter(bbox) -> str:
    lon_min, lat_min, lon_max, lat_max = bbox
    return f"({lat_min},{lon_min},{lat_max},{lon_max})"


def overpass_query(
    bbox, spec: dict[str, Any], routes: list[str], detail_bbox=None
) -> str:
    """One Overpass QL query for everything the site build reads from OSM inside bbox.

    `selectors` are fetched for the whole bbox; `detail_selectors` (buildings and POIs) only
    for detail_bbox when it's given, since they matter only near the box. The selected
    objects come with every node and member they need (`>`). Route relations come without
    their members: the serving tables read only their stop lists.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    head = (
        f"[out:xml][timeout:{spec['timeout_s']}][maxsize:{spec['maxsize_bytes']}]"
        f"[bbox:{lat_min},{lon_min},{lat_max},{lon_max}];"
    )
    near = _bbox_filter(detail_bbox) if detail_bbox else ""
    parts = [f"{sel};" for sel in spec["selectors"]]
    parts += [f"{sel}{near};" for sel in spec.get("detail_selectors", [])]
    body = "(" + "".join(parts) + ");(._;>;)->.a;"
    if routes:
        pattern = "|".join(sorted(routes))
        body += f'rel[route~"^({pattern})$"]->.r;(.a;.r;);'
    else:
        body += ".a;"
    return head + body + "out body;"


def overpass_error(path: Path) -> str | None:
    """The error in an Overpass answer, if any: servers report runtime errors and overload
    with HTTP 200, as a remark at the end of the XML or as an HTML page."""
    with open(path, "rb") as f:
        head = f.read(2048).decode("utf-8", "replace")
        f.seek(max(0, path.stat().st_size - 4096))
        tail = f.read().decode("utf-8", "replace")
    if "<osm" not in head:
        text = head + tail
        if "Error</strong>:" in text:
            return text.split("Error</strong>:", 1)[1].split("</p>")[0].strip()
        return "the answer isn't OSM XML"
    if "<remark>" in tail and "error" in tail.lower():
        return tail[tail.index("<remark>") + 8 :].split("</remark>")[0].strip()
    return None


def xml_to_pbf(xml: Path, pbf: Path) -> int:
    """Write an OSM XML file as .osm.pbf; returns the number of objects written."""
    n = 0
    tmp = pbf.with_suffix(pbf.suffix + ".part")
    tmp.unlink(missing_ok=True)
    writer = osmium.SimpleWriter(osmium.io.File(str(tmp), "pbf"))
    try:
        for obj in osmium.FileProcessor(str(xml)):
            writer.add(obj)
            n += 1
    finally:
        writer.close()
    tmp.replace(pbf)
    return n


def fetch_overpass(
    bbox,
    dest: Path,
    spec: dict[str, Any],
    routes: list[str],
    detail_bbox=None,
    fetch=download,
) -> tuple[str, str]:
    """Fetch bbox from the first Overpass endpoint that answers, as .osm.pbf at dest.

    Returns (endpoint, query). Raises OverpassFailed naming each endpoint's problem.
    """
    query = overpass_query(bbox, spec, routes, detail_bbox)
    xml = dest.with_name(dest.name.replace(".osm.pbf", "") + ".osm")
    problems = []
    start = time.monotonic()
    for endpoint in spec["endpoints"]:
        if time.monotonic() - start > spec.get("budget_s", 120):
            problems.append(f"{endpoint}: skipped, out of time")
            continue
        try:
            fetch(
                endpoint,
                xml,
                method="POST",
                data={"data": query},
                timeout=spec["timeout_s"] + 10,
                retries=spec.get("retries", 1),
                backoff=spec.get("backoff_s", 5.0),
            )
            if err := overpass_error(xml):
                raise DownloadError(err)
            n = xml_to_pbf(xml, dest)
        except (DownloadError, RuntimeError) as e:
            problems.append(f"{endpoint}: {e}")
            continue
        finally:
            xml.unlink(missing_ok=True)
        log.info("Overpass: %d objects from %s -> %s", n, endpoint, dest.name)
        return endpoint, query
    raise OverpassFailed(
        "OpenStreetMap data couldn't be fetched from any Overpass server: "
        + "; ".join(problems)
    )


# --------------------------------------------------------------------------------------------
# Fallback: cut the box from a held extract
# --------------------------------------------------------------------------------------------


def extract_box(pbf: Path) -> tuple[float, float, float, float] | None:
    """The bbox a .osm.pbf's header declares (BBBike extracts declare one), else None."""
    reader = osmium.io.Reader(str(pbf), osmium.osm.osm_entity_bits.NOTHING)
    try:
        box = reader.header().box()
    finally:
        reader.close()
    if not box.valid():
        return None
    return (
        box.bottom_left.lon,
        box.bottom_left.lat,
        box.top_right.lon,
        box.top_right.lat,
    )


def covers(outer, inner) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def held_extract(cfg: dict[str, Any], bbox) -> Path | None:
    """A configured site's pinned extract (or a fallback extract held in data/raw/osm/
    fallback/) whose declared bbox covers bbox."""
    out = raw_dir(cfg, SOURCE)
    candidates = [
        out / f"{site}.osm.pbf"
        for site, src in cfg["osm"]["extracts"].items()
        if src != "overpass"
    ]
    candidates += sorted((out / "fallback").glob("*.osm.pbf"))
    for pbf in candidates:
        if pbf.exists() and (box := extract_box(pbf)) and covers(box, bbox):
            return pbf
    return None


SELECTOR_KEY = re.compile(r'\[\s*"?([^\]"~=!]+)')


def selector_keys(selectors: list[str]) -> set[str]:
    """The tag keys Overpass selectors test ('nwr[landuse~"..."]' -> landuse)."""
    return {m.group(1).strip() for sel in selectors for m in SELECTOR_KEY.finditer(sel)}


def cut_extract(
    src: Path,
    bbox,
    dest: Path,
    detail_bbox=None,
    detail_keys: set[str] | frozenset = frozenset(),
    network_keys: set[str] | frozenset = frozenset(),
) -> int:
    """Copy from src the tagged nodes and the ways with a node in bbox, and the relations
    with a member among them, plus every node and way they reference. Returns the objects
    written.

    As with Overpass's detail selectors, an object tagged only with detail keys (a building,
    a shop) is kept only within detail_bbox when one is given. Untagged nodes never reach
    Python (only their locations), which keeps a pass over a city extract short."""

    def within(b):
        def test(loc) -> bool:
            return loc.valid() and b[0] <= loc.lon <= b[2] and b[1] <= loc.lat <= b[3]

        return test

    inside = within(bbox)
    near = within(detail_bbox) if detail_bbox else inside

    def detail_only(tags) -> bool:
        keys = {t.k for t in tags}
        return bool(keys & detail_keys) and not keys & network_keys

    nodes: set[int] = set()
    near_nodes: set[int] = set()
    ways: set[int] = set()
    near_ways: set[int] = set()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    n = 0
    objects = (
        osmium.FileProcessor(str(src))
        .with_locations()
        # Untagged ways stay: multipolygon relations (most building relations) are found
        # through their member ways, which usually carry no tags.
        .with_filter(osmium.filter.EmptyTagFilter().enable_for(osmium.osm.NODE))
    )
    with osmium.BackReferenceWriter(
        osmium.io.File(str(tmp), "pbf"),
        ref_src=str(src),
        overwrite=True,
        remove_tags=False,
    ) as writer:
        # Most of a city extract lies outside the box, so the bbox test comes first and
        # the tag test only for what passes it.
        for obj in objects:
            if obj.is_node():
                if not inside(obj.location):
                    continue
                nodes.add(obj.id)
                is_near = near(obj.location)
                if is_near:
                    near_nodes.add(obj.id)
                keep = is_near or not detail_only(obj.tags)
            elif obj.is_way():
                if not any(inside(nd.location) for nd in obj.nodes):
                    continue
                ways.add(obj.id)
                is_near = any(near(nd.location) for nd in obj.nodes)
                if is_near:
                    near_ways.add(obj.id)
                # An untagged way is written only if a relation needs it (back reference).
                keep = bool(obj.tags) and (is_near or not detail_only(obj.tags))
            else:
                members = [(m.type, m.ref) for m in obj.members]
                if not any(
                    (t == "w" and r in ways) or (t == "n" and r in nodes)
                    for t, r in members
                ):
                    continue
                keep = not detail_only(obj.tags) or any(
                    (t == "w" and r in near_ways) or (t == "n" and r in near_nodes)
                    for t, r in members
                )
            if keep:
                writer.add(obj)
                n += 1
    tmp.replace(dest)
    return n


NO_SOURCE = (
    "No map source answered for this area. Try a city centre, or again in a minute."
)


class NoMapSource(RuntimeError):
    """No held extract, BBBike city or Overpass server could give the box's OSM data."""


def bbbike_cities(path: Path | None = None) -> dict[str, Any]:
    """configs/bbbike_cities.yaml (src/sites/bbbike_index.py): url_template and cities."""
    path = path or REPO_ROOT / "configs" / "bbbike_cities.yaml"
    if not path.exists():
        return {"cities": []}
    with open(path) as f:
        return yaml.safe_load(f)


def bbbike_city(bbox, index: dict[str, Any]) -> dict[str, Any] | None:
    """The smallest BBBike city whose boundary contains bbox, else None."""
    box = shapely.box(*bbox)
    found = []
    for city in index.get("cities", []):
        if not covers(city["bbox"], bbox):
            continue
        shape = shapely.MultiPolygon([shapely.Polygon(r) for r in city["poly"]])
        if shape.contains(box):
            found.append((shape.area, city["name"], city))
    return min(found, key=lambda t: t[:2])[2] if found else None


def bbbike_extract(
    cfg: dict[str, Any], city: dict[str, Any], index, fetch=None
) -> Path:
    """The city's extract in the shared cache (data/raw/osm/bbbike_cache/), fetched once."""
    cache = raw_dir(cfg, SOURCE) / cfg["osm"].get("bbbike_cache", "bbbike_cache")
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{city['name']}.osm.pbf"
    if not path.exists():
        url = index["url_template"].format(name=city["name"])
        (fetch or download)(url, path, timeout=600, retries=2, backoff=5.0)
        record(cache, path, url, license="ODbL-1.0 (extract by BBBike.org)")
    return path


def fetch_box(
    site: str, cfg: dict[str, Any], dest: Path, index: dict[str, Any] | None = None
) -> str:
    """A drawn box's extract, from the first source that has it; returns the source.

    In order: a held extract that covers the box (`held:<file>`); the BBBike city whose
    boundary contains it, downloaded once to a shared cache (`bbbike:<city>`); Overpass,
    trying each endpoint (`overpass:<host>`). Raises NoMapSource when none answers.
    """
    from src.features.osm_tables import config_routes, simulation_settings

    out = raw_dir(cfg, SOURCE)
    s, spec = cfg["sites"][site], cfg["osm"]["overpass"]
    bbox, detail = s["bbox"], s.get("osm_detail_bbox")
    index = bbbike_cities() if index is None else index

    def cut(src: Path, source: str) -> str:
        t = time.perf_counter()
        n = cut_extract(
            src,
            bbox,
            dest,
            detail,
            selector_keys(spec.get("detail_selectors", [])),
            selector_keys(spec["selectors"]),
        )
        log.info(
            "cut %d objects from %s in %.0f s", n, src.name, time.perf_counter() - t
        )
        record(
            out, dest, f"file:{src.name}", bbox=bbox, source=source, license="ODbL-1.0"
        )
        return source

    problems = []
    if held := held_extract(cfg, bbox):
        return cut(held, f"held:{held.name}")
    if city := bbbike_city(bbox, index):
        try:
            return cut(bbbike_extract(cfg, city, index), f"bbbike:{city['name']}")
        except (DownloadError, RuntimeError, OSError) as e:
            log.warning("BBBike %s failed: %s", city["name"], e)
            problems.append(f"BBBike {city['name']}: {e}")
    try:
        endpoint, query = fetch_overpass(
            bbox, dest, spec, config_routes(simulation_settings()), detail
        )
    except OverpassFailed as e:
        problems.append(str(e))
        log.error("no map source for %s: %s", site, "; ".join(problems))
        raise NoMapSource(NO_SOURCE) from e
    source = f"overpass:{endpoint.split('/')[2]}"
    record(
        out,
        dest,
        endpoint,
        bbox=bbox,
        detail_bbox=detail,
        source=source,
        query_sha256=hashlib.sha256(query.encode()).hexdigest(),
        license="ODbL-1.0",
    )
    return source


def box_source(cfg: dict[str, Any], site: str) -> str | None:
    """The source fetch_box recorded for the site's extract."""
    manifest = raw_dir(cfg, SOURCE) / "MANIFEST.json"
    if not manifest.exists():
        return None
    return json.loads(manifest.read_text()).get(f"{site}.osm.pbf", {}).get("source")


def run(site: str, refresh: bool = False, cfg: dict[str, Any] | None = None) -> Path:
    """Fetch the site's extract unless it is held already (or refresh). Returns its path."""
    cfg = cfg or load_config()
    source = cfg["osm"]["extracts"][site]
    out = raw_dir(cfg, SOURCE)
    dest = out / f"{site}.osm.pbf"

    if not should_download(dest, refresh):
        log.info("keeping pinned extract %s (use --refresh to replace it)", dest.name)
        return dest
    if source == "overpass":
        fetch_box(site, cfg, dest)
        return dest
    head = requests.head(source, headers={"User-Agent": USER_AGENT}, timeout=60)
    download(source, dest, timeout=1800)
    record(
        out,
        dest,
        source,
        extract_last_modified=head.headers.get("Last-Modified"),
        license="ODbL-1.0",
    )
    return dest


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="melbourne")
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="replace the pinned extract with the latest one (changes segment IDs)",
    )
    args = ap.parse_args()
    run(args.site, args.refresh)


if __name__ == "__main__":
    main()

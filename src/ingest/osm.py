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
import time
from pathlib import Path
from typing import Any

import osmium
import requests

from src.ingest.common import (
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
    for endpoint in spec["endpoints"]:
        try:
            fetch(
                endpoint,
                xml,
                method="POST",
                data={"data": query},
                timeout=spec["timeout_s"] + 30,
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


def cut_extract(src: Path, bbox, dest: Path) -> int:
    """Copy from src the tagged nodes and the ways with a node in bbox, and the relations
    with a member among them, plus every node and way they reference. Returns the objects
    selected. Untagged nodes never reach Python (only their locations), which keeps a pass
    over a city extract short."""
    lon_min, lat_min, lon_max, lat_max = bbox

    def inside(loc) -> bool:
        return (
            loc.valid()
            and lon_min <= loc.lon <= lon_max
            and lat_min <= loc.lat <= lat_max
        )

    nodes: set[int] = set()
    ways: set[int] = set()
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
        for obj in objects:
            if obj.is_node():
                keep = inside(obj.location)
                if keep:
                    nodes.add(obj.id)
            elif obj.is_way():
                keep = any(inside(nd.location) for nd in obj.nodes)
                if keep:
                    ways.add(obj.id)
            else:
                keep = any(
                    (m.type == "w" and m.ref in ways)
                    or (m.type == "n" and m.ref in nodes)
                    for m in obj.members
                )
            if keep:
                writer.add(obj)
                n += 1
    tmp.replace(dest)
    return n


def fetch_box(site: str, cfg: dict[str, Any], dest: Path) -> None:
    """A drawn box's extract: cut from a held extract that covers it, or fetched from
    Overpass, whichever `osm.overpass.prefer_held_extract` puts first; the other is the
    fallback."""
    from src.features.osm_tables import config_routes, simulation_settings

    out = raw_dir(cfg, SOURCE)
    s, spec = cfg["sites"][site], cfg["osm"]["overpass"]
    bbox, detail = s["bbox"], s.get("osm_detail_bbox")
    held = held_extract(cfg, bbox)

    def cut() -> None:
        t = time.perf_counter()
        n = cut_extract(held, bbox, dest)
        log.info(
            "cut %d objects from %s in %.0f s", n, held.name, time.perf_counter() - t
        )
        record(out, dest, f"file:{held.name}", bbox=bbox, license="ODbL-1.0")

    if held is not None and spec.get("prefer_held_extract", True):
        cut()
        return
    try:
        endpoint, query = fetch_overpass(
            bbox, dest, spec, config_routes(simulation_settings()), detail
        )
    except OverpassFailed:
        if held is None:
            raise
        log.warning("Overpass failed: cutting %s from %s", dest.name, held.name)
        cut()
        return
    record(
        out,
        dest,
        endpoint,
        bbox=bbox,
        detail_bbox=detail,
        query_sha256=hashlib.sha256(query.encode()).hexdigest(),
        license="ODbL-1.0",
    )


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

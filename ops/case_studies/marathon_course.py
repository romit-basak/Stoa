"""Build configs/boston_marathon_2026_course.geojson from the Boston OSM graph.

The course's last miles as road edges: Beacon St from the network clip to Kenmore Square,
Commonwealth Ave's inbound (southern) carriageway to Hereford St, Hereford St, and Boylston
St from Hereford St to Berkeley St (the finish and the runners' recovery corridor). The
finish is a point on Boylston St snapped onto that line.

Run from the repo root after the Boston site build:

    python ops/case_studies/marathon_course.py configs/boston_marathon_2026_course.geojson

The bounding boxes and the carriageway midline below were set by eye against the map.
"""

import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, box
from shapely.ops import nearest_points, unary_union

CRS = 26919  # UTM 19N, metres
EDGES = "data/interim/osm/boston/graph/routing_edges.parquet"
ROADS = {
    "primary",
    "secondary",
    "tertiary",
    "trunk",
    "residential",
    "unclassified",
    "primary_link",
    "secondary_link",
    "trunk_link",
}
# Boylston St by the Boston Public Library, before snapping.
FINISH = Point(-71.0786, 42.3499)


def pick(edges: gpd.GeoDataFrame, name: str, bb: tuple[float, ...]) -> gpd.GeoDataFrame:
    return edges[(edges["name"] == name) & edges.intersects(box(*bb))]


def midline(x: np.ndarray) -> np.ndarray:
    """Latitude of a line between Comm Ave's two carriageways: flat west of the bend near
    Massachusetts Ave, rising to the east."""
    return np.where(x < -71.0888, 42.34900, 42.34910 + (x + 71.0888) / 0.0022 * 0.00065)


def course_parts(edges: gpd.GeoDataFrame) -> dict[str, gpd.GeoDataFrame]:
    comm = pick(edges, "Commonwealth Avenue", (-71.0962, 42.3480, -71.0866, 42.3500))
    # Comparing midpoints in degrees is enough to tell the carriageways apart.
    mid = comm.geometry.interpolate(0.5, normalized=True)
    return {
        "beacon": pick(edges, "Beacon Street", (-71.1045, 42.3460, -71.0962, 42.3492)),
        "comm_south": comm[(mid.y < midline(mid.x)).to_numpy()],
        "hereford": pick(
            edges, "Hereford Street", (-71.0875, 42.3479, -71.0850, 42.3496)
        ),
        "boylston": pick(
            edges, "Boylston Street", (-71.0857, 42.3470, -71.0726, 42.3515)
        ),
    }


def gap_links(lines: list) -> list[LineString]:
    """Close gaps where the carriageway isn't in the walking graph (bridges, Kenmore
    Square): a loose end with no other piece within 1 m joins the nearest other piece when
    it is under 150 m away."""
    links = []
    for i, g in enumerate(lines):
        for end in (Point(g.coords[0]), Point(g.coords[-1])):
            others = [h for j, h in enumerate(lines) if j != i]
            d = [h.distance(end) for h in others]
            k = int(np.argmin(d))
            if 1.0 < d[k] < 150.0:
                links.append(LineString([end, nearest_points(others[k], end)[0]]))
    return links


def rounded(geometry: dict) -> dict:
    geometry["coordinates"] = json.loads(
        json.dumps(geometry["coordinates"]), parse_float=lambda x: round(float(x), 6)
    )
    return geometry


def main(out: str) -> None:
    edges = gpd.read_parquet(EDGES).to_crs(4326)
    edges = edges[edges["highway"].isin(ROADS)]
    parts = course_parts(edges)
    metric = pd.concat(parts.values()).to_crs(CRS).geometry.tolist()
    links = gap_links(metric)
    line = unary_union(metric + links)
    finish = gpd.GeoSeries([FINISH], crs=4326).to_crs(CRS).iloc[0]
    finish = line.interpolate(line.project(finish))
    course, finish = gpd.GeoSeries([line, finish], crs=CRS).to_crs(4326)
    description = (
        "The course's last miles as road edges from the Boston OSM extract: Beacon St from "
        "the network clip to Kenmore Square, Commonwealth Ave's inbound (southern) "
        "carriageway to Hereford St, Hereford St, and Boylston St from Hereford St to "
        "Berkeley St (the finish and the runners' recovery corridor)."
    )
    gj = {
        "type": "FeatureCollection",
        "name": "boston_marathon_2026_course",
        "description": description + " Data (c) OpenStreetMap contributors, ODbL.",
        "features": [
            {
                "type": "Feature",
                "properties": {"part": "course"},
                "geometry": rounded(course.__geo_interface__),
            },
            {
                "type": "Feature",
                "properties": {"part": "finish"},
                "geometry": rounded(finish.__geo_interface__),
            },
        ],
    }
    with open(out, "w") as f:
        json.dump(gj, f, separators=(",", ":"))
    counts = {k: len(v) for k, v in parts.items()}
    print(f"{counts}, {len(links)} gap links, {round(line.length)} m")


if __name__ == "__main__":
    main(sys.argv[1])

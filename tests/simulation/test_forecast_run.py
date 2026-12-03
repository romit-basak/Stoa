"""forecast_run reads the event site's own walking graph."""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry import LineString

from src.simulation import forecast_run as fr


def _edges(path, u):
    path.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {
            "u": [u],
            "v": [u + 1],
            "segment_id": [f"{u}-0"],
            "length_m": [10.0],
            "in_main_component": [True],
        },
        geometry=[LineString([(0, 0), (10, 0)])],
        crs=26919,
    ).to_parquet(path)


def test_load_graph_uses_the_site_graph(tmp_path, monkeypatch):
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    _edges(tmp_path / "walkers.parquet", 1)
    _edges(tmp_path / "osm" / "neu_boston" / "routing_edges.parquet", 7)
    s = {
        "routing_edges": "walkers.parquet",
        "forecast": {"routing_edges": "osm/{site}/routing_edges.parquet"},
    }
    edges, _, _ = fr.load_graph(s, (5.0, 0.0), 100.0, "neu_boston")
    assert list(edges["segment_id"]) == ["7-0"]
    edges, _, _ = fr.load_graph(s, (5.0, 0.0), 100.0)
    assert list(edges["segment_id"]) == ["1-0"]

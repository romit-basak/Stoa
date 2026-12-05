"""A small second site for walker tests: a 100 m street grid in UTM zone 19N ("testbox"),
beside a different graph saved as Melbourne's, so a run that loads the wrong site's graph
shows it."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString

N = 25
SPACING = 100.0
X0, Y0 = 327_000.0, 4_686_000.0
CRS = 32619
SITE = "testbox"
TZ = "America/New_York"


def node(i: int, j: int) -> int:
    return i * N + j


def xy(i: int, j: int) -> tuple[float, float]:
    return X0 + i * SPACING, Y0 + j * SPACING


def lonlat(i: int, j: int) -> tuple[float, float]:
    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    x, y = t.transform(*xy(i, j))
    return round(x, 7), round(y, 7)


def grid_edges(prefix: str, crs: int, x0: float, y0: float) -> gpd.GeoDataFrame:
    rows = []
    for i in range(N):
        for j in range(N):
            a = (x0 + i * SPACING, y0 + j * SPACING)
            if i + 1 < N:
                b = (a[0] + SPACING, a[1])
                rows.append((node(i, j), node(i + 1, j), f"{prefix}h{i}_{j}-0", a, b))
            if j + 1 < N:
                b = (a[0], a[1] + SPACING)
                rows.append((node(i, j), node(i, j + 1), f"{prefix}v{i}_{j}-0", a, b))
    return gpd.GeoDataFrame(
        {
            "u": [r[0] for r in rows],
            "v": [r[1] for r in rows],
            "segment_id": [r[2] for r in rows],
            "length_m": SPACING,
            "in_main_component": True,
        },
        geometry=[LineString([r[3], r[4]]) for r in rows],
        crs=crs,
    )


@dataclass
class FakeSite:
    crs: int


def install(tmp_path, monkeypatch):
    """Write both graphs under tmp_path and point the forecast's readers at them; return a
    SiteLayers for the second site."""
    from src.agents import forecast_walkers as fw
    from src.simulation import forecast_run as fr

    for site, prefix, crs, x0, y0 in (
        (SITE, "tb", CRS, X0, Y0),
        ("melbourne", "mel", 7855, 320_000.0, 5_810_000.0),
    ):
        d = tmp_path / f"data/interim/osm/{site}/graph"
        d.mkdir(parents=True)
        grid_edges(prefix, crs, x0, y0).to_parquet(d / "routing_edges.parquet")
    real = fr.settings()
    monkeypatch.setattr(fr, "settings", lambda: real)
    monkeypatch.setattr(fr, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        "src.features.common.site_settings", lambda site, *a, **k: FakeSite(CRS)
    )
    monkeypatch.setattr(
        fr,
        "access_transit",
        lambda *a, **k: pd.DataFrame(columns=["name", "mode", "x", "y"]),
    )
    return fw.SiteLayers(SITE)


ENTRY, EXIT = (12, 13), (12, 11)


def form(**over):
    """An event form with an entry gate north of the centre and an exit gate south of it,
    everyone on foot."""
    from src.api.agent_routes import EventForm

    body = {
        "date": "2026-12-12",
        "gates_open": "17:30",
        "start": "19:00",
        "end": "21:30",
        "crowd": 1000,
        "gates": [
            {"point": lonlat(*ENTRY), "role": "entry"},
            {"point": lonlat(*EXIT), "role": "exit"},
        ],
        "arrival_modes": {"walk": 1.0},
    }
    body.update(over)
    return EventForm.model_validate(body)

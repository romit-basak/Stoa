"""Sandbox mode (src/api/sandbox.py) with a stubbed build that writes a tiny site at once:
no OSM, DEM, weather or bucket is reached."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString

from src.agents import gazetteer, runtime
from src.api import features as api_features
from src.api import model as model_mod
from src.api import sandbox
from src.api.app import create_app
from src.features import common as fcommon
from src.features import training_frame as tf
from src.ingest import common
from src.serving import publish
from src.sites import build as site_build
from src.sites.derive import derive
from tests.api.test_app import HourModel

NEU = [-71.0920, 42.3380, -71.0864, 42.3416]
REQUIRED_OSM = [
    "graph/nodes.parquet",
    "graph/routing_edges.parquet",
    "pois.parquet",
    "transit.parquet",
    "entrances.parquet",
    "plazas.parquet",
    "venues.parquet",
    "transit_lines.parquet",
]


def boxes(n: int) -> list[list[float]]:
    """n small boxes next to each other, so each gets its own site id."""
    return [[NEU[0] + 0.01 * i, NEU[1], NEU[2] + 0.01 * i, NEU[3]] for i in range(n)]


def lookup(lon, lat, spec):
    return {
        "display_name": "Fenway, Boston",
        "address": {
            "suburb": "Fenway",
            "city": "Boston",
            "country_code": "us",
            "ISO3166-2-lvl4": "US-MA",
        },
    }


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repo root of its own for the built boxes' data, reading the real configs."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "configs").symlink_to(common.REPO_ROOT / "configs")
    for mod in (common, api_features, fcommon, runtime, gazetteer, publish):
        monkeypatch.setattr(mod, "REPO_ROOT", root)
    monkeypatch.setenv("STOA_SITE_DIR", str(tmp_path / "sites"))
    monkeypatch.delenv(sandbox.BUCKET_ENV, raising=False)
    return root


def write_site(bbox) -> str:
    """A built box: three segments, two of them inside the drawn box."""
    record = derive(bbox, lookup=lookup)
    record.write()
    sid, root = record.site_id, common.REPO_ROOT
    feats = root / "data" / "processed" / "features" / sid
    osm = root / "data" / "interim" / "osm" / sid
    for d in (feats, osm / "graph", root / "data" / "raw" / "calendars"):
        d.mkdir(parents=True, exist_ok=True)
    ids = ["1-0", "1-1", "9-0"]
    cols = tf.segment_features("portable")
    seg = pd.DataFrame({c: np.ones(3) for c in cols})
    seg.insert(0, "segment_id", ids)
    seg["in_feature_mask"] = [True, True, False]
    seg.to_parquet(feats / "osm_segment_features.parquet")
    x0, y0, x1, y1 = bbox
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    lines = [
        LineString([(x0 + 1e-4, ym), (xm, ym)]),
        LineString([(xm, ym), (x1 - 1e-4, ym)]),
        LineString([(x1 + 0.005, ym), (x1 + 0.006, ym)]),  # in the margin
    ]
    gpd.GeoDataFrame(
        {"segment_id": ids, "name": ["Huntington Ave", None, None]}
        | {"highway": ["footway"] * 3},
        geometry=lines,
        crs=4326,
    ).to_crs(record.crs).to_parquet(osm / "graph" / "edges.parquet")
    for rel in REQUIRED_OSM:
        (osm / rel).write_bytes(b"")
    (root / "data/raw/calendars" / f"{sid}_public_holidays.csv").write_text(
        "date,name\n"
    )
    return sid


def stub_build(bbox, progress=None, force=False):
    sid = write_site(bbox)
    from src.sites.derive import SiteRecord

    record = SiteRecord.read(sid)
    stages = []
    for name in ("osm", "extract", "graph"):
        if progress:
            progress(site_build.status(record, "building", name, stages, 0.0))
        stages.append({"name": name, "seconds": 0.0})
    stages[0]["source"] = "overpass:test"
    record.status, record.segments, record.build_s = "ready", 2, 0.1
    record.write()
    site_build._write_build(record, "ready", stages, None)
    if progress:
        progress(site_build.status(record, "ready", None, stages, 0.1))
    return record


def portable():
    return model_mod.LoadedModel(
        "portable",
        "/app/serving/portable",
        model_mod.expected_columns("portable"),
        HourModel(),
        "stoa-flow-portable",
        "3",
        {},
    )


def sandbox_client(monkeypatch, build=stub_build, store=None, cfg=None):
    monkeypatch.setenv("STOA_SANDBOX", "1")
    monkeypatch.setattr(sandbox, "build_site", build)
    if store is not None:
        monkeypatch.setattr(sandbox, "store_from_env", lambda prefix: store)
    if cfg is not None:
        monkeypatch.setattr(sandbox, "settings", lambda: {**sandbox_cfg(), **cfg})
    return TestClient(create_app(models={"portable": portable()}))


def sandbox_cfg():
    import yaml

    return yaml.safe_load((common.REPO_ROOT / "configs" / "sandbox.yaml").read_text())


def wait_ready(c, sid, timeout=10.0):
    t = time.time()
    while time.time() - t < timeout:
        st = c.get(f"/sites/{sid}").json()
        if st["status"] in ("ready", "failed"):
            return st
        time.sleep(0.02)
    raise AssertionError(f"{sid} didn't finish")


def test_post_get_and_list(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        r = c.post("/sites", json={"bbox": NEU})
        assert r.status_code == 202
        body = r.json()
        assert body["site_id"].startswith("box-") and body["status"] == "queued"
        assert 0 < body["area_km2"] < 1
        st = wait_ready(c, body["site_id"])
        assert st["status"] == "ready" and st["error"] is None
        assert [s["name"] for s in st["stages"]] == ["osm", "extract", "graph"]
        assert st["stages"][0]["source"] == "overpass:test"
        assert st["metering"]["segments"] == 2 and st["bbox"] == NEU
        # The same box again is ready at once, with the same id.
        again = c.post("/sites", json={"bbox": NEU}).json()
        assert again == {**body, "status": "ready"}
        listed = c.get("/sites").json()["sites"]
        assert listed[0]["site_id"] == body["site_id"]
        assert listed[0]["status"] == "ready" and listed[0]["label"]
        assert c.get("/sites/box-00000000").status_code == 404
        assert c.get("/sites/../etc").status_code == 404


def test_health_fails_when_builds_cannot_write(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        assert c.get("/health").status_code == 200
        # data/ isn't made yet here, so the check falls back to its parent, the repo root.
        monkeypatch.setattr(sandbox.os, "access", lambda p, mode: False)
        r = c.get("/health")
        assert r.status_code == 503
        assert str(repo / "data") in r.json()["detail"]
        assert "every box build would fail" in r.json()["detail"]


def test_a_restarted_instance_reports_finished_boxes(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
    with sandbox_client(monkeypatch) as c:
        st = c.get(f"/sites/{sid}").json()
        assert st["status"] == "ready" and st["stages"][0]["source"] == "overpass:test"
        assert c.get(f"/sites/{sid}/site").status_code == 200
    # A build cut short by a restart reports failed, with a sentence why.
    doc = site_build.read_build(sid)
    sandbox.persist({**doc, "status": "building", "stage": "graph"})
    with sandbox_client(monkeypatch) as c:
        st = c.get(f"/sites/{sid}").json()
        assert st["status"] == "failed" and "restarted" in st["error"]


@pytest.mark.parametrize(
    "bbox, words",
    [
        ([-71.12, 42.32, -71.08, 42.36], "limit"),  # about 11 km²
        ([179.99, 0.0, -179.99, 0.005], "antimeridian"),
        ([-71.09, 42.33, -71.08], "four numbers"),
        ([-71.09, 89.0, -71.08, 89.001], "poles"),
    ],
)
def test_boxes_that_cannot_be_built_are_422(repo, monkeypatch, bbox, words):
    def never(*a, **k):
        raise AssertionError("no build for a rejected box")

    with sandbox_client(monkeypatch, build=never) as c:
        r = c.post("/sites", json={"bbox": bbox})
        assert r.status_code == 422
        assert words in r.json()["detail"]


def test_a_third_build_while_two_run_is_409(repo, monkeypatch):
    gate = threading.Event()

    def slow(bbox, progress=None, force=False):
        gate.wait(10)
        return stub_build(bbox, progress, force)

    a, b, third = boxes(3)
    with sandbox_client(monkeypatch, build=slow) as c:
        ids = [c.post("/sites", json={"bbox": x}).json()["site_id"] for x in (a, b)]
        # The same box again while it builds isn't a new build.
        assert c.post("/sites", json={"bbox": a}).json()["status"] == "queued"
        r = c.post("/sites", json={"bbox": third})
        assert r.status_code == 409
        assert r.json()["detail"] == "Two areas are building; try again in a minute."
        assert c.get(f"/sites/{ids[0]}/site").status_code == 409  # not ready yet
        gate.set()
        for sid in ids:
            assert wait_ready(c, sid)["status"] == "ready"
        assert c.post("/sites", json={"bbox": third}).status_code == 202


def test_a_failed_build_says_why(repo, monkeypatch):
    def fails(bbox, progress=None, force=False):
        raise site_build.BuildFailed("OpenStreetMap has no walkable ways in this box.")

    with sandbox_client(monkeypatch, build=fails) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        st = wait_ready(c, sid)
        assert st["status"] == "failed"
        assert st["error"] == "OpenStreetMap has no walkable ways in this box."
        r = c.get(f"/sites/{sid}/map/segments", params={"bbox": "-72,42,-70,43"})
        assert r.status_code == 409 and "walkable" in r.json()["detail"]


def test_site_routes_serve_the_drawn_box_only(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
        site = c.get(f"/sites/{sid}/site")
        assert site.status_code == 200, site.text
        body = site.json()
        assert body["site"] == sid and body["bbox"] == NEU and body["box"] is True
        assert body["validated"] is False and body["variant"] == "portable"
        assert body["counts"] == {"segments": 2}
        caveats = " ".join(body["caveats"])
        assert "Validated in Melbourne" in caveats
        assert "inside the drawn box" in caveats and "isn't claimed" in caveats
        assert body["build_bbox"][0] < NEU[0]
        # The margin's segment isn't on the map or served.
        segs = c.get(f"/sites/{sid}/map/segments", params={"bbox": "-72,42,-70,43"})
        assert segs.status_code == 200, segs.text
        ids = sorted(f["properties"]["segment_id"] for f in segs.json()["features"])
        assert ids == ["1-0", "1-1"]
        model = c.get(f"/sites/{sid}/model").json()
        assert model["site"] == sid and model["variants_served"] == ["portable"]
        ses = c.post(f"/sites/{sid}/agent/sessions", json={})
        assert ses.status_code == 200, ses.text
        sess = ses.json()["session_id"]
        assert c.get(f"/sites/{sid}/agent/sessions/{sess}/scenario").status_code == 200
        # Unknown boxes have no routes.
        r = c.get("/sites/box-00000000/site")
        assert r.status_code == 404


def test_predict_on_a_box_refuses_the_margin(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
        r = c.post(
            f"/sites/{sid}/predict",
            json={
                "variant": "portable",
                "segment_ids": ["9-0"],
                "hours": ["2026-12-06T12:00"],
            },
        )
        assert r.status_code == 404
        assert r.json()["detail"] == {"unknown_segment_ids": ["9-0"]}


def test_only_three_boxes_stay_loaded(repo, monkeypatch):
    with sandbox_client(monkeypatch) as c:
        ids = []
        for x in boxes(4):
            sid = c.post("/sites", json={"bbox": x}).json()["site_id"]
            wait_ready(c, sid)
            ids.append(sid)
        first = c.post(f"/sites/{ids[0]}/agent/sessions", json={}).json()["session_id"]
        for sid in ids[1:]:
            assert c.get(f"/sites/{sid}/site").status_code == 200
        apps = c.app.state.site_apps
        assert apps.loaded() == ids[1:]
        # The dropped box loads again on its next request; its sessions went with it.
        r = c.get(f"/sites/{ids[0]}/agent/sessions/{first}/scenario")
        assert r.status_code == 404
        assert apps.loaded() == [*ids[2:], ids[0]]
        # A session belongs to its own box.
        s2 = c.post(f"/sites/{ids[2]}/agent/sessions", json={}).json()["session_id"]
        assert c.get(f"/sites/{ids[3]}/agent/sessions/{s2}/scenario").status_code == 404
        assert c.get(f"/sites/{ids[2]}/agent/sessions/{s2}/scenario").status_code == 200


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    @property
    def updated(self):
        return self.bucket.times.get(self.name)

    def exists(self):
        return self.name in self.bucket.data

    def upload_from_filename(self, path, timeout=None):
        self.bucket.data[self.name] = Path(path).read_bytes()
        self.bucket.times[self.name] = time.time()

    def download_to_filename(self, path, timeout=None):
        Path(path).write_bytes(self.bucket.data[self.name])

    def download_as_text(self):
        return self.bucket.data[self.name].decode()


class FakeBucket:
    def __init__(self):
        self.data, self.times = {}, {}

    def blob(self, name):
        return FakeBlob(self, name)

    def list_blobs(self, prefix=""):
        return [FakeBlob(self, n) for n in sorted(self.data) if n.startswith(prefix)]


class FakeClient:
    def __init__(self):
        self.b = FakeBucket()

    def bucket(self, name):
        assert name == "stoa-test"
        return self.b


def test_built_boxes_go_to_the_bucket_and_come_back(repo, monkeypatch):
    client = FakeClient()
    store = sandbox.GcsStore("stoa-test", "sandbox", client=client)
    with sandbox_client(monkeypatch, store=store) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
        t = time.time()
        while not store.has(sid) and time.time() - t < 10:
            time.sleep(0.02)
    names = set(client.b.data)
    assert f"sandbox/{sid}/site/build.json" in names
    assert f"sandbox/{sid}/site/site.yaml" in names
    feats = f"data/processed/features/{sid}/osm_segment_features.parquet"
    assert f"sandbox/{sid}/data/{feats}" in names
    assert f"sandbox/{sid}/data/data/interim/osm/{sid}/graph/edges.parquet" in names

    # A fresh instance with nothing on disk: the box comes from the bucket, ready at once.
    import shutil

    shutil.rmtree(repo / "data")
    shutil.rmtree(common.site_dir())

    def never(*a, **k):
        raise AssertionError("a box in the bucket isn't built again")

    with sandbox_client(monkeypatch, build=never, store=store) as c:
        assert [r["site_id"] for r in c.get("/sites").json()["sites"]] == [sid]
        r = c.post("/sites", json={"bbox": NEU})
        assert r.status_code == 202 and r.json()["status"] == "ready"
        assert (repo / feats).exists()
        assert c.get(f"/sites/{sid}/site").json()["counts"] == {"segments": 2}


def test_a_box_in_the_bucket_loads_on_its_first_site_request(repo, monkeypatch):
    client = FakeClient()
    store = sandbox.GcsStore("stoa-test", "sandbox", client=client)
    with sandbox_client(monkeypatch, store=store) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
        t = time.time()
        while not store.has(sid) and time.time() - t < 10:
            time.sleep(0.02)
    import shutil

    shutil.rmtree(repo / "data")
    shutil.rmtree(common.site_dir())
    with sandbox_client(monkeypatch, store=store) as c:
        assert c.get(f"/sites/{sid}").json()["status"] == "ready"
        assert c.get(f"/sites/{sid}/site").status_code == 200


def test_the_normal_app_has_no_sandbox_routes(monkeypatch):
    monkeypatch.delenv("STOA_SANDBOX", raising=False)
    app = create_app(tables=object(), models={})
    paths = set(app.openapi()["paths"])
    assert not any(p.startswith("/sites") for p in paths)
    assert {"/predict", "/site", "/health", "/agent/sessions"} <= paths
    c = TestClient(app)  # no lifespan: nothing is loaded
    assert c.post("/sites", json={"bbox": NEU}).status_code == 404


def test_a_forecast_animation_shades_the_box_only(repo, monkeypatch):
    from types import SimpleNamespace

    with sandbox_client(monkeypatch) as c:
        sid = c.post("/sites", json={"bbox": NEU}).json()["site_id"]
        wait_ready(c, sid)
        ses = c.post(f"/sites/{sid}/agent/sessions", json={}).json()["session_id"]
        deps = c.app.state.site_apps.get(sid).state.stoa["agent"]
        session = deps.sessions.get(ses).session
        times = pd.date_range("2026-12-07 18:00", periods=2, freq="5min")
        session.bundles["res-9"] = SimpleNamespace(
            kind="forecast", bundle_id="res-9", hours=[], caveats=["walkers"]
        )
        route = [[NEU[2] + 0.005, 42.34], [NEU[0] + 0.001, 42.34]]
        session.frames["res-9"] = SimpleNamespace(
            routes=pd.DataFrame(
                {
                    "route_id": [0],
                    "phase": ["arrival"],
                    "destination": ["walk ring 3"],
                    "gate": [0],
                    "length_m": [900.0],
                    "coordinates": [route],
                    "starts": [np.array([3.0, 2.0])],
                    "walkers": [5.0],
                }
            ),
            blocks=pd.DataFrame(
                {
                    "segment_id": ["1-0", "9-0"],
                    "block": [times[0], times[1]],
                    "to_venue": [3.0, 2.0],
                    "from_venue": [0.0, 0.0],
                }
            ),
            block_times=list(times),
            block_minutes=5,
            speed_mps=1.3,
            access=pd.DataFrame({"name": ["walk ring 3"], "mode": ["walk"]}),
        )
        r = c.get(f"/sites/{sid}/agent/sessions/{ses}/bundles/res-9/animation")
        assert r.status_code == 200, r.text
        body = r.json()
        assert [s["segment_id"] for s in body["segments"]] == ["1-0"]
        assert len(body["routes"]) == 1  # drawn whole, from the margin
        assert "inside the drawn box" in body["caveats"][-1]

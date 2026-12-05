"""Tests for the Explore replay recorder (no network: the fetch function is faked)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from src.dashboard import record_replay as rr


@pytest.mark.parametrize(
    ("method", "path", "name"),
    [
        ("GET", "/site", "GET_site.json"),
        ("post", "/agent/sessions", "POST_agent_sessions.json"),
        (
            "POST",
            "/agent/sessions/ses-1a2b/walkers",
            "POST_agent_sessions_X_walkers.json",
        ),
        (
            "GET",
            "/agent/sessions/ses-1/bundles/res-4/animation",
            "GET_agent_sessions_X_bundles_B_animation.json",
        ),
        ("GET", "/map/segments?bbox=1,2,3,4", "GET_map_segments.json"),
        ("GET", "/sites/box-3f9a1c2e", "GET_sites_S.json"),
        ("POST", "/sites", "POST_sites.json"),
    ],
)
def test_replay_name(method, path, name):
    assert rr.replay_name(method, path) == name


def test_replay_name_matches_the_page():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    js = (rr.REPO_ROOT / "src" / "dashboard" / "explore.js").read_text(encoding="utf-8")
    fn = re.search(
        r"function replayName\(method, path\) \{.*?\n  \}\n", js, re.DOTALL
    ).group(0)
    cases = [
        ("GET", "/agent/sessions/ses-1/bundles/res-4/geojson"),
        ("GET", "/map/segments?bbox=1,2,3,4"),
        ("GET", "/sites/box-1"),
        ("POST", "/agent/sessions"),
    ]
    script = (
        fn
        + f"console.log(JSON.stringify({json.dumps(cases)}.map(c => replayName(c[0], c[1]))));"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == [rr.replay_name(m, p) for m, p in cases]


def test_the_page_reuses_the_last_response_for_a_repeat_the_manifest_lacks():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    js = (rr.REPO_ROOT / "src" / "dashboard" / "explore.js").read_text(encoding="utf-8")
    fns = [
        re.search(pattern, js, re.DOTALL).group(0)
        for pattern in (
            r"function replayName\(method, path\) \{.*?\n  \}\n",
            r"async function replayFetch\(method, path\) \{.*?\n  \}\n",
        )
    ]
    script = "\n".join(
        [
            "class ApiError extends Error {}",
            "const detailText = (d) => String(d);",
            "const S = {replayBase: '/r/', replayCounts: {}, replayLast: {},",
            "  replayFiles: new Set(['GET_site.json', 'POST_x.json', 'POST_x.2.json'])};",
            "const asked = [];",
            "globalThis.fetch = async (url) => { asked.push(url);",
            "  return {ok: true, json: async () => ({url})}; };",
            *fns,
            "(async () => {",
            "  const got = [];",
            "  for (const [m, p] of [['GET', '/site'], ['GET', '/site'], ['POST', '/x'],",
            "      ['POST', '/x'], ['POST', '/x']]) got.push((await replayFetch(m, p)).url);",
            "  console.log(JSON.stringify({asked, got}));",
            "})();",
        ]
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True
    ).stdout
    res = json.loads(out)
    assert res["asked"] == ["/r/GET_site.json", "/r/POST_x.json", "/r/POST_x.2.json"]
    assert res["got"] == [
        "/r/GET_site.json",
        "/r/GET_site.json",
        "/r/POST_x.json",
        "/r/POST_x.2.json",
        "/r/POST_x.2.json",
    ]


class FakeApi:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, method, url, body):
        self.calls.append((method, url, body))
        for (m, suffix), queue in self.responses.items():
            if m == method and url.endswith(suffix) and queue:
                return queue.pop(0) if len(queue) > 1 else queue[0]
        return 404, {"detail": "Not Found"}


def test_run_script_saves_numbered_files_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "STOA_EXPLORE_CONFIG",
        json.dumps({"sites": {"m": {"url": "https://m.example/", "label": "M"}}}),
    )
    api = FakeApi(
        {
            ("POST", "/agent/sessions"): [
                (200, {"session_id": "ses-9", "scenario_id": "scn-1"})
            ],
            ("POST", "/run"): [
                (200, {"bundle_id": "res-1"}),
                (200, {"bundle_id": "res-2"}),
            ],
            ("POST", "/compare"): [(200, {"bundle_id": "res-3", "kind": "comparison"})],
            ("GET", "/geojson"): [(200, {"type": "FeatureCollection", "features": []})],
        }
    )
    script = {
        "site": "m",
        "steps": [
            "GET /site",
            {"method": "POST", "path": "/agent/sessions", "body": {}},
            {
                "method": "POST",
                "path": "/agent/sessions/{session}/run",
                "body": {"date": "2026-12-12"},
                "as": "before",
            },
            {
                "method": "POST",
                "path": "/agent/sessions/{session}/run",
                "body": {"date": "2026-12-12"},
            },
            {
                "method": "POST",
                "path": "/agent/sessions/{session}/compare",
                "body": {"before": "{before}", "after": "{bundle}"},
            },
            "GET /agent/sessions/{session}/bundles/{bundle}/geojson",
            "GET /agent/sessions/{session}/bundles/{before}/geojson",
        ],
    }
    manifest = rr.run_script(script, "demo", tmp_path, fetch=api)
    out = tmp_path / "demo"
    assert manifest["files"] == [
        "GET_site.json",
        "POST_agent_sessions.json",
        "POST_agent_sessions_X_run.json",
        "POST_agent_sessions_X_run.2.json",
        "POST_agent_sessions_X_compare.json",
        "GET_agent_sessions_X_bundles_B_geojson.json",
        "GET_agent_sessions_X_bundles_B_geojson.2.json",
    ]
    assert api.calls[0][1] == "https://m.example/site"
    assert api.calls[4][2] == {"before": "res-1", "after": "res-2"}
    assert api.calls[5][1].endswith("/bundles/res-3/geojson")
    assert json.loads((out / "GET_site.json").read_text()) == {
        "__status": 404,
        "detail": "Not Found",
    }
    saved = json.loads((out / "manifest.json").read_text())
    assert (
        saved["site"] == "m" and saved["label"] == "M" and saved["kind"] == "prebuilt"
    )
    assert saved["errors"] == ["GET /site: 404 Not Found"]


def test_run_script_waits_for_a_box_and_moves_the_base(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "STOA_EXPLORE_CONFIG", json.dumps({"sandbox_url": "https://sb.example"})
    )
    api = FakeApi(
        {
            ("POST", "https://sb.example/sites"): [
                (202, {"site_id": "box-1", "status": "queued"})
            ],
            ("GET", "/sites/box-1"): [
                (200, {"site_id": "box-1", "status": "building", "stage": "osm"}),
                (200, {"site_id": "box-1", "status": "ready", "stages": []}),
            ],
            ("GET", "/site"): [
                (200, {"site": "box-1", "validated": False, "caveats": ["c"]})
            ],
        }
    )
    sleeps = []
    script = {
        "steps": [
            {
                "method": "POST",
                "path": "/sites",
                "sandbox": True,
                "body": {"bbox": [0, 0, 0.001, 0.001]},
            },
            {
                "method": "GET",
                "path": "/sites/{site_id}",
                "sandbox": True,
                "wait_ready": True,
            },
            "GET /site",
        ]
    }
    manifest = rr.run_script(script, "box", tmp_path, fetch=api, sleep=sleeps.append)
    assert sleeps == [rr.POLL_S]
    assert api.calls[-1][1] == "https://sb.example/sites/box-1/site"
    assert manifest["kind"] == "box" and manifest["site"] == "box-1"
    assert manifest["files"] == ["POST_sites.json", "GET_sites_S.json", "GET_site.json"]
    assert (
        json.loads((tmp_path / "box" / "GET_sites_S.json").read_text())["status"]
        == "ready"
    )


def test_missing_placeholder_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "STOA_EXPLORE_CONFIG",
        json.dumps({"sites": {"m": {"url": "https://m.example"}}}),
    )
    with pytest.raises(ValueError, match="session"):
        rr.run_script(
            {"site": "m", "steps": ["GET /agent/sessions/{session}/scenario"]},
            "x",
            tmp_path,
            fetch=FakeApi({}),
        )

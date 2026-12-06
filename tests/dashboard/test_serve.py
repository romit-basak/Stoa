"""Tests for the dashboard server's config endpoint and the Explore page routes."""

from __future__ import annotations

import json
import threading
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from src.dashboard import serve


def test_config_keeps_api_url_without_explore_config():
    assert serve.build_api_config("https://api.example", None) == {
        "api_url": "https://api.example"
    }


def test_config_merges_explore_config():
    raw = json.dumps(
        {
            "sites": {
                "a": {"url": "https://a.example/", "label": "A"},
                "b": {"url": "https://b.example"},
                "broken": {"label": "no url"},
            },
            "sandbox_url": "https://sandbox.example/",
            "replay_url": "https://storage.example/replays",
        }
    )
    cfg = serve.build_api_config("https://api.example/", raw)
    assert cfg["api_url"] == "https://api.example/"
    assert cfg["sites"] == {
        "a": {"url": "https://a.example", "label": "A"},
        "b": {"url": "https://b.example", "label": "b"},
    }
    assert cfg["sandbox_url"] == "https://sandbox.example"
    assert cfg["replay_url"] == "https://storage.example/replays/"


def test_config_ignores_bad_json_and_falls_back_to_its_api_url(capsys):
    assert serve.build_api_config("", "{not json") == {"api_url": ""}
    assert "not valid JSON" in capsys.readouterr().out
    assert serve.build_api_config("", '{"api_url": "https://x.example/"}') == {
        "api_url": "https://x.example"
    }


@pytest.fixture
def server(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text("<p>dashboard</p>", encoding="utf-8")
    monkeypatch.setattr(serve.StoaDashboardHandler, "api_url", "https://api.example")
    monkeypatch.setattr(
        serve.StoaDashboardHandler,
        "explore_config",
        json.dumps({"sites": {"m": {"url": "https://m.example", "label": "M"}}}),
    )
    monkeypatch.setattr(serve.StoaDashboardHandler, "serve_root", tmp_path)
    handler = partial(serve.StoaDashboardHandler, directory=str(tmp_path))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return (
            resp.status,
            resp.headers.get("Content-Type"),
            resp.read().decode("utf-8"),
        )


def test_api_config_endpoint(server):
    status, ctype, body = _get(f"{server}/api-config.json")
    assert status == 200 and ctype.startswith("application/json")
    cfg = json.loads(body)
    assert cfg["api_url"] == "https://api.example"
    assert cfg["sites"]["m"] == {"url": "https://m.example", "label": "M"}


@pytest.mark.parametrize(
    ("path", "ctype", "marker"),
    [
        ("/explore", "text/html", "Stoa Explore"),
        ("/explore?replay=demo", "text/html", "/explore.js"),
        ("/explore.js", "text/javascript", "replayName"),
        ("/explore.css", "text/css", "prefers-color-scheme"),
        ("/explore_presets.json", "application/json", "redsox-2026-09-22"),
    ],
)
def test_explore_files_are_served(server, path, ctype, marker):
    status, got_type, body = _get(server + path)
    assert status == 200
    assert got_type.startswith(ctype)
    assert marker in body


def test_existing_dashboard_still_served(server):
    status, _, body = _get(f"{server}/")
    assert status == 200 and "dashboard" in body


def test_explore_page_pins_library_versions():
    html = (serve.PACKAGE_DIR / "explore.html").read_text(encoding="utf-8")
    assert "unpkg.com/leaflet@1.9.4/" in html
    assert "cdnjs.cloudflare.com/ajax/libs/leaflet.draw/1.0.4/" in html
    assert html.count('integrity="sha384-') == 4

"""ops/gcp/smoke_api.sh against a small local server: the sandbox branch and its checks."""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SMOKE = Path(__file__).resolve().parents[2] / "ops" / "gcp" / "smoke_api.sh"


def serve(routes: dict[tuple[str, str], tuple[int, dict]]):
    """A server answering (method, path) with (status, JSON); anything else is a 404."""

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, method: str) -> None:
            if method == "POST":
                self.rfile.read(int(self.headers.get("content-length") or 0))
            code, body = routes.get((method, self.path), (404, {"detail": "not found"}))
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._answer("GET")

        def do_POST(self):
            self._answer("POST")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


SANDBOX = {
    ("GET", "/health"): (
        200,
        {"status": "ok", "variants": ["portable", "rich"], "sandbox": True},
    ),
    ("GET", "/model"): (200, {"sandbox": True, "release": "r1", "models": {}}),
    ("GET", "/sites"): (200, {"sites": []}),
    ("POST", "/sites"): (
        422,
        {"detail": "The box is 12,000 km², over the 1 km² limit."},
    ),
}


def smoke(routes, *args):
    server = serve(routes)
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        return subprocess.run(
            ["bash", str(SMOKE), url, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        server.shutdown()


def test_a_sandbox_passes_on_its_box_routes():
    r = smoke(SANDBOX, "r1")
    assert r.returncode == 0, r.stderr
    assert "sandbox refuses an oversized box: ok" in r.stdout
    assert "SMOKE OK" in r.stdout


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (
            {("POST", "/sites"): (202, {"site_id": "box-1"})},
            "answered 202, expected 422",
        ),
        ({("GET", "/sites"): (500, {"detail": "boom"})}, "/sites"),
        (
            {("GET", "/health"): (503, {"detail": "can't write /app/data"})},
            "/health",
        ),
    ],
)
def test_a_sandbox_fails_when_a_route_is_wrong(change, words):
    r = smoke({**SANDBOX, **change})
    assert r.returncode != 0
    assert words in r.stderr


def test_a_sandbox_still_checks_the_release():
    r = smoke(SANDBOX, "r2")
    assert r.returncode != 0 and "expected 'r2'" in r.stderr


def test_a_site_without_an_example_segment_still_fails():
    routes = {
        ("GET", "/health"): (200, {"status": "ok", "variants": ["portable", "rich"]}),
        ("GET", "/model"): (200, {"release": "r1"}),
    }
    r = smoke(routes)
    assert r.returncode != 0 and "no example segment" in r.stderr

"""Serve the generated STOA web dashboard over HTTP (local or Cloud Run via GCS sync).

Usage:
    python -m src.dashboard.serve [--dir data/dashboard] [--host 127.0.0.1] [--port 8501]
    STOA_DASHBOARD_GCS=gs://stoa-dvc-data/dashboard python -m src.dashboard.serve --host 0.0.0.0

The Explore page is served at /explore from the files next to this module. Its API
addresses come from STOA_EXPLORE_CONFIG, a JSON string (docs/dashboard/explore.md).
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "data" / "dashboard"
PACKAGE_DIR = Path(__file__).resolve().parent

# Explore page files, served from the package so the image needs no build step for them.
EXPLORE_ROUTES = {
    "/explore": ("explore.html", "text/html; charset=utf-8"),
    "/explore/": ("explore.html", "text/html; charset=utf-8"),
    "/explore.html": ("explore.html", "text/html; charset=utf-8"),
    "/explore.js": ("explore.js", "text/javascript; charset=utf-8"),
    "/explore.css": ("explore.css", "text/css; charset=utf-8"),
    "/explore_presets.json": (
        "explore_presets.json",
        "application/json; charset=utf-8",
    ),
}

WAITING_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>STOA Dashboard · Initializing</title>
  <style>
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      display: grid; place-items: center; min-height: 100vh; margin: 0;
      background: linear-gradient(135deg, #FBF7FF 0%, #FFF3E8 100%);
      color: #1E1338;
    }
    .card {
      background: rgba(255,255,255,0.85); border-radius: 20px; padding: 32px 36px;
      box-shadow: 0 20px 50px rgba(49,20,96,0.12); max-width: 520px; text-align: center;
    }
    h1 { margin: 0 0 12px; color: #7C3AED; letter-spacing: 0.08em; }
    code { background: rgba(124,58,237,0.1); padding: 2px 6px; border-radius: 6px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>STOA</h1>
    <p>Dashboard assets have not been published to GCS yet.</p>
    <p>Upload <code>data/dashboard/*</code> to <code>STOA_DASHBOARD_GCS</code> or run
    <code>build_dashboard</code>, then visit <a href="/_refresh"><code>/_refresh</code></a>.</p>
  </div>
</body>
</html>
"""


def build_api_config(api_url: str, explore_raw: str | None) -> dict:
    """Return the `/api-config.json` body: `api_url` plus the Explore entries.

    `explore_raw` is the STOA_EXPLORE_CONFIG JSON. A bad value is ignored with a warning
    so the existing dashboard keeps working; `api_url` from the flag or STOA_API_URL wins.
    """
    extra: dict = {}
    if explore_raw and explore_raw.strip():
        try:
            parsed = json.loads(explore_raw)
        except json.JSONDecodeError as exc:
            print(f"warning: STOA_EXPLORE_CONFIG is not valid JSON: {exc}", flush=True)
            parsed = {}
        if isinstance(parsed, dict):
            extra = parsed
        else:
            print("warning: STOA_EXPLORE_CONFIG must be a JSON object", flush=True)
    config: dict = {"api_url": api_url or str(extra.get("api_url") or "").rstrip("/")}
    sites = extra.get("sites")
    if isinstance(sites, dict):
        clean = {}
        for key, site in sites.items():
            if isinstance(site, dict) and site.get("url"):
                clean[str(key)] = {
                    "url": str(site["url"]).rstrip("/"),
                    "label": str(site.get("label") or key),
                }
        if clean:
            config["sites"] = clean
    if extra.get("sandbox_url"):
        config["sandbox_url"] = str(extra["sandbox_url"]).rstrip("/")
    if extra.get("replay_url"):
        config["replay_url"] = str(extra["replay_url"]).rstrip("/") + "/"
    return config


def sync_from_gcs(gcs_uri: str, dest_dir: Path) -> int:
    """Download built dashboard files from a `gs://bucket/prefix` URI into `dest_dir`."""
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {gcs_uri!r}")
    bucket_name, _, prefix = gcs_uri[5:].partition("/")
    prefix = prefix.strip("/")
    prefix_slash = f"{prefix}/" if prefix else ""

    from google.cloud import storage

    dest_dir.mkdir(parents=True, exist_ok=True)
    bucket = storage.Client().bucket(bucket_name)
    count = 0
    for blob in bucket.list_blobs(prefix=prefix_slash):
        rel = blob.name[len(prefix_slash) :] if prefix_slash else blob.name
        if not rel or rel.endswith("/"):
            continue
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(target), timeout=600)
        count += 1
    print(f"synced {count} dashboard asset(s) from {gcs_uri} to {dest_dir}", flush=True)
    return count


class StoaDashboardHandler(SimpleHTTPRequestHandler):
    """HTTP handler exposing `/api-config.json` and `/_refresh` GCS sync."""

    gcs_source: str | None = None
    api_url: str = ""
    explore_config: str | None = None
    serve_root: Path = DEFAULT_DIR

    def _send_explore_file(self, name: str, content_type: str) -> None:
        path = PACKAGE_DIR / name
        if not path.exists():
            path = self.serve_root / name
        if not path.exists():
            self.send_error(404, f"{name} is not in this image")
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        route = urlsplit(self.path).path
        if route in EXPLORE_ROUTES:
            self._send_explore_file(*EXPLORE_ROUTES[route])
            return
        if route == "/api-config.json":
            config = build_api_config(self.api_url, self.explore_config)
            body = json.dumps(config).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/_refresh" and self.gcs_source:
            n = sync_from_gcs(self.gcs_source, self.serve_root)
            body = f"synced {n} asset(s) from {self.gcs_source}\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serve the STOA monitoring & live prediction dashboard."
    )
    parser.add_argument(
        "--dir", type=Path, default=DEFAULT_DIR, help="Built dashboard directory"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8501")))
    parser.add_argument(
        "--gcs-source",
        default=os.environ.get("STOA_DASHBOARD_GCS", ""),
        help="Optional gs://bucket/prefix URI to sync dashboard assets from on startup",
    )
    parser.add_argument(
        "--api-url",
        default=os.environ.get("STOA_API_URL", ""),
        help="Live stoa-api base URL exposed to the dashboard via /api-config.json",
    )
    args = parser.parse_args()

    serve_dir = args.dir.resolve()
    gcs_source = args.gcs_source or None
    api_url = args.api_url.strip().rstrip("/")
    if gcs_source:
        try:
            sync_from_gcs(gcs_source, serve_dir)
        except Exception as exc:  # noqa: BLE001
            print(
                f"warning: initial GCS sync from {gcs_source} failed: {exc}", flush=True
            )

    if not (serve_dir / "index.html").exists():
        # Serve a waiting page until the first build (the pipeline's build_dashboard task, or
        # `python -m src.dashboard.build`) writes one. Exiting instead made the always-restart
        # compose service crash-loop on the VM until a pipeline run had built the dashboard.
        print(f"no index.html in {serve_dir} yet: serving the waiting page", flush=True)
        serve_dir.mkdir(parents=True, exist_ok=True)
        (serve_dir / "index.html").write_text(WAITING_HTML, encoding="utf-8")

    StoaDashboardHandler.gcs_source = gcs_source
    StoaDashboardHandler.api_url = api_url
    StoaDashboardHandler.explore_config = os.environ.get("STOA_EXPLORE_CONFIG")
    StoaDashboardHandler.serve_root = serve_dir
    handler = partial(StoaDashboardHandler, directory=str(serve_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"STOA dashboard serving {serve_dir} at http://{args.host}:{args.port} "
        f"(api_url={api_url or 'unset'})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

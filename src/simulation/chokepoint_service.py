"""The stoa-microsim service: JuPedSim chokepoint runs over HTTP (chokepoint.md).

    python -m src.simulation.chokepoint_service        # listens on $PORT (8080)

- `GET /health` answers `{"status": "ok", "jupedsim": "<version>"}`.
- `POST /run` takes the JSON chokepoint.run_request builds (site CRS, metres) and returns
  chokepoint_run.run's tracks and counts. A request over the limits (2,000 agents, 15
  simulated minutes) gets 422; a second run while one is going gets 503.

It runs in its own container (ops/gcp/microsim.Dockerfile) with JuPedSim unmodified, which
keeps the LGPL-3.0 code out of the API image. Only the standard library serves HTTP, so the
image needs nothing beyond JuPedSim, numpy, shapely, pandas and PyYAML.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from src.simulation import chokepoint_run

MAX_BODY = 5_000_000
log = logging.getLogger("stoa.simulation.chokepoint_service")
_running = threading.Lock()


def jupedsim_version() -> str | None:
    try:
        import jupedsim

        return jupedsim.__version__
    except ImportError:
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "stoa-microsim"

    def reply(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body, separators=(",", ":")).encode()
        gz = "gzip" in self.headers.get("Accept-Encoding", "") and len(data) > 1024
        if gz:
            data = gzip.compress(data, compresslevel=5)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            version = jupedsim_version()
            status = 200 if version else 503
            self.reply(
                status, {"status": "ok" if version else "down", "jupedsim": version}
            )
        else:
            self.reply(404, {"detail": "not found"})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/run":
            self.reply(404, {"detail": "not found"})
            return
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0 or size > MAX_BODY:
            self.reply(413 if size else 400, {"detail": "body missing or too large"})
            return
        try:
            req = json.loads(self.rfile.read(size))
        except json.JSONDecodeError:
            self.reply(400, {"detail": "body is not JSON"})
            return
        if not _running.acquire(blocking=False):
            self.reply(503, {"detail": "a run is already going on this instance"})
            return
        try:
            self.reply(200, chokepoint_run.run(req))
        except chokepoint_run.BadRequest as e:
            self.reply(422, {"detail": str(e)})
        except Exception:
            log.exception("run failed")
            self.reply(500, {"detail": "the simulation failed"})
        finally:
            _running.release()

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), fmt % args)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    log.info("stoa-microsim on port %d (JuPedSim %s)", port, jupedsim_version())
    server.serve_forever()


if __name__ == "__main__":
    main()

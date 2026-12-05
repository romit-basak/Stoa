"""Record API responses for the Explore page's replay mode.

Usage:
    python -m src.dashboard.record_replay --name <name> --script <steps.yaml>
        [--out data/dashboard/replays] [--gcs gs://stoa-dvc-data/dashboard/replays]

The script is a YAML file naming a site (a key of STOA_EXPLORE_CONFIG "sites") and a list of
steps, each a call the page makes. Responses are saved as `<METHOD>_<path>.json` under
`<out>/<name>/`, with the path's "/" as "_" and session, bundle and drawn-site ids as X, B and S,
so `/explore?replay=<name>` can play them back without calling any API. A second call to the
same file name is saved as `<name>.2.json`, a third as `<name>.3.json`, and so on. Error
responses are saved as `{"__status": <code>, "detail": ...}` so a replay shows them too.

Step forms (placeholders such as {session}, {bundle}, {change}, {site_id}, {annotation} and
any `as:` name are filled from earlier responses):

    - GET /site
    - {method: POST, path: /agent/sessions, body: {}}
    - {method: POST, path: "/agent/sessions/{session}/run", body: {...}, as: before}
    - {method: POST, path: /sites, sandbox: true, body: {bbox: [...]}}
    - {method: GET, path: "/sites/{site_id}", sandbox: true, wait_ready: true}

After a `wait_ready` step reports `ready`, later site steps go to {sandbox_url}/sites/{site_id}.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "dashboard" / "replays"
POLL_S = 2.0
WAIT_LIMIT_S = 900.0
CAPTURE = {
    "session_id": "session",
    "bundle_id": "bundle",
    "change_id": "change",
    "site_id": "site_id",
    "annotation_id": "annotation",
}

# fetch(method, url, body) -> (status code, parsed JSON or {"detail": text})
Fetch = Callable[[str, str, Any], tuple[int, Any]]


def replay_name(method: str, path: str) -> str:
    """File name for one call; must match `replayName` in explore.js."""
    clean = path.split("?", 1)[0].strip("/")
    parts = clean.split("/") if clean else []
    out = []
    for i, part in enumerate(parts):
        prev = parts[i - 1] if i else ""
        if prev == "sessions":
            part = "X"
        elif prev == "bundles":
            part = "B"
        elif prev == "sites":
            part = "S"
        out.append(part)
    return f"{method.upper()}_{'_'.join(out)}.json"


def http_fetch(method: str, url: str, body: Any) -> tuple[int, Any]:
    """Call a live API with requests and return (status, JSON body)."""
    import requests

    from src.ingest.common import USER_AGENT

    resp = requests.request(
        method,
        url,
        json=body if method.upper() != "GET" else None,
        headers={"User-Agent": USER_AGENT},
        timeout=300,
    )
    try:
        data = resp.json()
    except ValueError:
        data = {"detail": resp.text}
    return resp.status_code, data


def load_explore_config() -> dict:
    raw = os.environ.get("STOA_EXPLORE_CONFIG", "").strip()
    return json.loads(raw) if raw else {}


def _fill(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        try:
            return value.format(**env)
        except (KeyError, IndexError) as exc:
            raise ValueError(f"no value yet for {exc} in {value!r}") from exc
    if isinstance(value, list):
        return [_fill(v, env) for v in value]
    if isinstance(value, dict):
        return {k: _fill(v, env) for k, v in value.items()}
    return value


def _parse_step(step: Any) -> dict:
    if isinstance(step, str):
        method, _, path = step.strip().partition(" ")
        return {"method": method, "path": path.strip()}
    if isinstance(step, dict) and "method" in step and "path" in step:
        return dict(step)
    raise ValueError(f"cannot read step {step!r}")


def run_script(
    script: dict,
    name: str,
    out_root: Path,
    site_url: str | None = None,
    sandbox_url: str | None = None,
    fetch: Fetch = http_fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Run every step, save the responses and a manifest, and return the manifest."""
    config = load_explore_config()
    site_key = script.get("site")
    sites = config.get("sites") or {}
    base = (site_url or (sites.get(site_key) or {}).get("url") or "").rstrip("/")
    sandbox = (sandbox_url or config.get("sandbox_url") or "").rstrip("/")
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {}
    counts: dict[str, int] = {}
    files: list[str] = []
    errors: list[str] = []
    kind = "prebuilt"
    label = script.get("label") or (sites.get(site_key) or {}).get("label") or site_key

    for raw in script.get("steps") or []:
        step = _parse_step(raw)
        method = str(step["method"]).upper()
        path = _fill(step["path"], env)
        body = _fill(step.get("body"), env) if "body" in step else None
        root = sandbox if step.get("sandbox") else base
        if not root:
            raise ValueError(
                f"no API address for {method} {path}: set STOA_EXPLORE_CONFIG or pass a URL"
            )
        url = root + path
        status, data = fetch(method, url, body)
        if step.get("wait_ready"):
            waited = 0.0
            while (
                status < 400
                and isinstance(data, dict)
                and data.get("status") not in ("ready", "failed")
            ):
                if waited >= WAIT_LIMIT_S:
                    raise TimeoutError(f"{url} not ready after {WAIT_LIMIT_S:.0f} s")
                sleep(POLL_S)
                waited += POLL_S
                status, data = fetch(method, url, body)
            if isinstance(data, dict) and data.get("status") == "ready":
                site_id = data.get("site_id") or env.get("site_id")
                base = f"{sandbox}/sites/{site_id}"
                kind = "box"
                site_key = site_id
                label = (
                    data.get("label") or script.get("label") or f"Drawn area {site_id}"
                )
        if status >= 400:
            detail = data.get("detail") if isinstance(data, dict) else data
            data = {"__status": status, "detail": detail}
            errors.append(f"{method} {path}: {status} {detail}")
        elif isinstance(data, dict):
            for field, var in CAPTURE.items():
                if data.get(field):
                    env[var] = str(data[field])
            if step.get("as") and data.get("bundle_id"):
                env[str(step["as"])] = str(data["bundle_id"])
        fname = replay_name(method, path)
        n = counts.get(fname, 0) + 1
        counts[fname] = n
        if n > 1:
            fname = fname[: -len(".json")] + f".{n}.json"
        (out_dir / fname).write_text(
            json.dumps(data, separators=(",", ":")), encoding="utf-8"
        )
        files.append(fname)
        print(f"{status} {method} {path} -> {fname}", flush=True)

    manifest = {
        "name": name,
        "site": site_key,
        "label": label,
        "kind": kind,
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": files,
        "errors": errors,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record API responses for /explore?replay=<name>."
    )
    parser.add_argument(
        "--name", required=True, help="Replay name (letters, digits, _ and -)"
    )
    parser.add_argument("--script", required=True, type=Path, help="YAML list of steps")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="Folder that holds replays"
    )
    parser.add_argument(
        "--site-url", help="Site API base URL (default: from STOA_EXPLORE_CONFIG)"
    )
    parser.add_argument(
        "--sandbox-url", help="Sandbox API base URL (default: from STOA_EXPLORE_CONFIG)"
    )
    parser.add_argument(
        "--gcs", help="Optional gs://bucket/prefix to upload the replay folder to"
    )
    args = parser.parse_args()
    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error("--name may hold only letters, digits, _ and -")
    script = yaml.safe_load(args.script.read_text(encoding="utf-8")) or {}
    manifest = run_script(script, args.name, args.out, args.site_url, args.sandbox_url)
    print(
        f"saved {len(manifest['files'])} response(s) to {args.out / args.name}",
        flush=True,
    )
    for err in manifest["errors"]:
        print(f"warning: recorded an error response: {err}", flush=True)
    if args.gcs:
        from src.dashboard.build import publish_to_gcs

        publish_to_gcs(args.out / args.name, f"{args.gcs.rstrip('/')}/{args.name}")


if __name__ == "__main__":
    main()

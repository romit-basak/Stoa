"""Run JuPedSim on a chokepoint area and return every agent's track (chokepoint.md).

The request is the JSON chokepoint.run_request builds, in the site's projected CRS:
- `area`: the walkable polygon (GeoJSON);
- `paths`: each route's walking line inside the area;
- `line`: the counting line through the chosen point, two points;
- `agents`: id, route and spawn second (after the window's start);
- `minutes`: the simulated stretch;
- `model`: optional overrides of the walking model (for example `speed_mps`).

The walking model is microsim.simulate with the microsimulation's settings
(configs/simulation.yaml, `chokepoint.model`, the same as areas.melbourne_park.microsim).
Each agent enters at its route's start in the area, follows waypoints along the route and
leaves at its end. Positions are kept every `check_s` (0.5 s) from the moment an agent
enters until it leaves or the run ends. Crossings of the counting line, either way, are
counted per 5-minute block from the tracks.

This needs JuPedSim (LGPL-3.0), unmodified, in its own environment or container (the
stoa-microsim service, chokepoint_service.py). Planning guidance, never a crowd-safety
assessment (core rule 7).
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.simulation import microsim, observed

BLOCK_S = 300


class BadRequest(ValueError):
    """The request breaks a limit or is malformed."""


def settings() -> dict[str, Any]:
    return observed.load_settings()["chokepoint"]


def model_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The walking model's settings, with the run capped at the chokepoint limit."""
    s = settings()
    cfg = dict(s["model"])
    cfg["speed_mps"] = s["speed_mps"]
    allowed = {"speed_mps", "seed"}
    for k, v in (overrides or {}).items():
        if k not in allowed:
            raise BadRequest(f"model setting {k!r} can't be changed per run")
        cfg[k] = v
    cfg["max_minutes"] = min(cfg["max_minutes"], s["max_minutes"])
    return cfg


def check(req: dict[str, Any]) -> None:
    s = settings()
    for key in ("area", "paths", "line", "agents", "minutes"):
        if key not in req:
            raise BadRequest(f"missing {key!r}")
    if len(req["agents"]) > s["max_agents"]:
        raise BadRequest(f"at most {s['max_agents']} agents")
    if not 0 < float(req["minutes"]) <= s["max_minutes"]:
        raise BadRequest(f"minutes must be between 1 and {s['max_minutes']}")
    known = {p["route"] for p in req["paths"]}
    if any(a["route"] not in known for a in req["agents"]):
        raise BadRequest("an agent's route has no path")


def crossings(track: np.ndarray, times: np.ndarray, line: np.ndarray) -> list[float]:
    """Seconds at which a track crosses the line segment, either way."""
    p, q = line
    if len(track) < 2 or not np.any(q - p):
        return []

    def side(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (
            b[..., 1] - a[..., 1]
        ) * (c[..., 0] - a[..., 0])

    a, b = track[:-1], track[1:]
    s1 = side(p, q, a)
    s2 = side(p, q, b)
    s3 = side(a, b, p)
    s4 = side(a, b, q)
    hit = (np.sign(s1) != np.sign(s2)) & (np.sign(s3) != np.sign(s4)) & (s2 != 0)
    return times[1:][hit].tolist()


def run(req: dict[str, Any], jps: Any = None) -> dict[str, Any]:
    """Simulate the request; tracks, 5-minute crossings at the line, and run figures."""
    from shapely.geometry import shape

    check(req)
    if jps is None:
        import jupedsim as jps
    cfg = model_config(req.get("model"))
    cfg["max_minutes"] = min(cfg["max_minutes"], float(req["minutes"]))
    area = shape(req["area"]).buffer(0)
    windows = {p["route"]: np.asarray(p["coords"], dtype=float) for p in req["paths"]}
    entries = pd.DataFrame(
        {
            "agent": [int(a["id"]) for a in req["agents"]],
            "route": [a["route"] for a in req["agents"]],
            "entry_s": [float(a["t_s"]) for a in req["agents"]],
        }
    )
    line = np.asarray(req["line"], dtype=float)

    started = time.perf_counter()
    rows: list[tuple[int, float, float, float]] = []
    _, most = microsim.simulate(jps, area, windows, entries, {}, cfg, tracks=rows)
    runtime = time.perf_counter() - started

    by_agent: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    for agent, t, x, y in rows:
        by_agent[agent].append((t, x, y))
    limit = cfg["max_minutes"] * 60
    n_blocks = int(np.ceil(limit / BLOCK_S))
    blocks = np.zeros(n_blocks, dtype=int)
    agents, still = [], 0
    for agent in sorted(by_agent):
        pts = np.asarray(by_agent[agent], dtype=float)
        times, xy = pts[:, 0], pts[:, 1:]
        for t in crossings(xy, times, line):
            blocks[min(int(t // BLOCK_S), n_blocks - 1)] += 1
        agents.append(
            {
                "id": agent,
                "t_start": round(float(times[0]), 2),
                "track": np.round(xy, 2).tolist(),
            }
        )
    if rows:
        end = max(t for _, t, _, _ in rows)
        still = sum(1 for a in by_agent.values() if a[-1][0] >= end >= limit - 1e-6)
    return {
        "dt_s": cfg["check_s"],
        "agents": agents,
        "counts_5min": [
            {"block_s": i * BLOCK_S, "crossing": int(c)} for i, c in enumerate(blocks)
        ],
        "stats": {
            "agents_requested": len(entries),
            "agents_entered": len(by_agent),
            "most_at_once": int(most),
            "still_in_area": int(still),
            "simulated_s": float(limit),
            "runtime_s": round(runtime, 2),
        },
    }

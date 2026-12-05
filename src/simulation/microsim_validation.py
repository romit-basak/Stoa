"""Checks the microsimulation's walking model against controlled experiments.

    jps-env/bin/python -m src.simulation.microsim_validation      # run both checks
    jps-env/bin/python -m src.simulation.microsim_validation --only corridor

The microsimulation (microsim.py) moves people with JuPedSim's Collision Free Speed Model
at the settings in configs/simulation.yaml. Melbourne's counts check how many people pass
a sensor, not how a crowd moves, so this replays two series of Jülich's HERMES
experiments (Düsseldorf, 2009; CC BY 4.0) in JuPedSim at those same settings:

- a corridor 1.8, 2.4 or 3 m wide and 8 m long, entered through openings of different
  widths and left through exits of different widths, which gives a range of densities;
- a bottleneck 2.4 to 5 m wide, 400 people each run.

Each simulated person enters at the place and time the same person first appears in the
experiment's trajectories, and walks to an exit area past the end of the camera's view.
Only the walking model differs, so the comparison is of what it does with the same people:
speed against density in the middle of the corridor, and the flow through the bottleneck.
The model is deterministic for given inputs, so each run is simulated once.

Settings: configs/microsim_validation.yaml. Run with the JuPedSim environment's Python
(getting_started.md); the data comes from `python -m src.ingest.juelich` then `--parse`.
Planning guidance for outdoor approach areas, never a crowd-safety assessment (core rule 7).
"""

from __future__ import annotations

import argparse
import json
import logging
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.simulation import observed

REPO_ROOT = observed.REPO_ROOT
FPS = 16

log = logging.getLogger("stoa.simulation.microsim_validation")


def load_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or REPO_ROOT / "configs" / "microsim_validation.yaml") as f:
        return yaml.safe_load(f)


def model_settings(cfg: dict[str, Any]) -> dict[str, float]:
    """The microsimulation's own time step, body radius and desired speed."""
    area = observed.load_settings()["areas"][cfg["settings_from"]]
    return {
        "dt": float(area["microsim"]["dt"]),
        "radius": float(area["microsim"]["agent_radius_m"]),
        "speed": float(area["walkers"]["speed_mps"]),
    }


def width(value: str) -> float:
    """A width from the metadata, which writes some as '1.8m'."""
    return float(str(value).strip().rstrip("m"))


# --- geometry -------------------------------------------------------------------------


def corridor_geometry(
    corridor_w: float, exit_w: float, upstream_x: tuple[float, float]
) -> Any:
    """The walkable area of one corridor run, closed where the metadata leaves it open.

    The corridor runs from y = 4 down to y = -4 between x = 0 and x = corridor_w, and is
    left through a centred exit exit_w wide. Before it (y 4 to 8.6) the sides are
    `upstream_x`; after it, an open area to the camera's far edge.
    """
    from shapely.geometry import box
    from shapely.ops import unary_union

    up = box(min(upstream_x[0], 0.0), 4.0, max(upstream_x[1], corridor_w), 8.6)
    corridor = box(0.0, -4.0, corridor_w, 4.0)
    g0 = (corridor_w - exit_w) / 2.0
    gap = box(g0, -4.1, g0 + exit_w, -4.0)
    down = box(-2.9, -7.2, 4.7, -4.1)
    return unary_union([up, corridor, gap, down]).buffer(0)


def bottleneck_geometry(wkt: str) -> tuple[Any, float]:
    """The walkable area of one bottleneck run, and the bottleneck's width.

    The metadata gives a 12 m wide room with two obstacles across it at y = -0.5 to 0.5
    and the gap between them. The room's sides would let people walk round the obstacles,
    which nobody did in the experiment, so the area before the gap is closed at the
    obstacles' outer edges.
    """
    from shapely import wkt as shapely_wkt
    from shapely.geometry import box
    from shapely.ops import unary_union

    poly = shapely_wkt.loads(wkt)
    holes = sorted(
        (min(x for x, _ in h.coords), max(x for x, _ in h.coords))
        for h in poly.interiors
    )
    (left_out, left_in), (right_in, right_out) = holes[0], holes[-1]
    up = box(left_out, 0.5, right_out, 8.6)
    gap = box(left_in, -0.5, right_in, 0.5)
    minx, miny, maxx, _ = poly.bounds
    down = box(minx, miny, maxx, -0.5)
    return unary_union([up, gap, down]).buffer(0), right_in - left_in


# --- trajectories and measures ---------------------------------------------------------


def observed_tracks(traj: pd.DataFrame, record_s: float) -> pd.DataFrame:
    """One run's trajectories as person, t (seconds from the first frame), x, y."""
    t = (traj["frame"] - traj["frame"].min()) / FPS
    return pd.DataFrame(
        {"person": traj["person"], "t": t, "x": traj["x"], "y": traj["y"]}
    ).sort_values(["person", "t"], ignore_index=True)


def entries(tracks: pd.DataFrame) -> pd.DataFrame:
    """Where and when each person first appears."""
    first = tracks.sort_values("t").groupby("person", as_index=False).first()
    return first.sort_values("t", ignore_index=True)


def with_speed(tracks: pd.DataFrame, window_s: float) -> pd.DataFrame:
    """Add each row's speed: displacement over window_s, centred on the row's time."""
    h = window_s / 2.0
    parts = []
    for _, g in tracks.groupby("person", sort=False):
        t = g["t"].to_numpy()
        ok = (t - h >= t[0]) & (t + h <= t[-1])
        if not ok.any():
            continue
        x0 = np.interp(t[ok] - h, t, g["x"].to_numpy())
        x1 = np.interp(t[ok] + h, t, g["x"].to_numpy())
        y0 = np.interp(t[ok] - h, t, g["y"].to_numpy())
        y1 = np.interp(t[ok] + h, t, g["y"].to_numpy())
        part = g.loc[ok].copy()
        part["speed"] = np.hypot(x1 - x0, y1 - y0) / window_s
        parts.append(part)
    if not parts:
        return tracks.assign(speed=np.nan).iloc[0:0]
    return pd.concat(parts, ignore_index=True)


def sample_times(tracks: pd.DataFrame, record_s: float) -> pd.DataFrame:
    """Keep rows at whole multiples of record_s (to within half a frame)."""
    k = np.round(tracks["t"] / record_s)
    keep = np.abs(tracks["t"] - k * record_s) < 0.5 / FPS
    return tracks.loc[keep].assign(t=(k[keep] * record_s).round(6))


def density_speed(
    tracks: pd.DataFrame, x0: float, x1: float, y0: float, y1: float
) -> pd.DataFrame:
    """Density (people per m²) and mean speed in a rectangle, at every sampled time
    with someone in it. `tracks` must carry speeds and be sampled at common times."""
    inside = tracks[tracks["x"].between(x0, x1) & tracks["y"].between(y0, y1)].dropna(
        subset=["speed"]
    )
    area = (x1 - x0) * (y1 - y0)
    g = inside.groupby("t")
    return pd.DataFrame(
        {"density": g.size() / area, "speed": g["speed"].mean()}
    ).reset_index()


def crossing_times(tracks: pd.DataFrame, y_line: float) -> pd.Series:
    """The first time each person is at or past y_line, walking towards -y."""
    past = tracks[tracks["y"] <= y_line]
    before = set(tracks.loc[tracks["y"] > y_line, "person"])
    times = past.groupby("person")["t"].min()
    return times[times.index.isin(before)].sort_values()


def flow(times: pd.Series, q: tuple[float, float]) -> float:
    """People per second crossing a line between two quantiles of crossing time."""
    if len(times) < 3:
        return float("nan")
    t0, t1 = np.quantile(times.to_numpy(), q)
    n = int(((times >= t0) & (times <= t1)).sum())
    return (n - 1) / (t1 - t0) if t1 > t0 and n > 1 else float("nan")


def binned(samples: pd.DataFrame, bins: list[float]) -> pd.DataFrame:
    """Mean speed and sample count per density bin."""
    cut = pd.cut(samples["density"], bins, right=False)
    g = samples.groupby(cut, observed=False)["speed"]
    out = pd.DataFrame({"speed": g.mean(), "samples": g.size()})
    out.index = [f"{b.left:g}-{b.right:g}" for b in out.index]
    return out


# --- simulation ------------------------------------------------------------------------


def replay(
    jps: Any,
    geometry: Any,
    exit_area: Any,
    people: pd.DataFrame,
    model: dict[str, float],
    record_s: float,
    max_seconds: float,
) -> pd.DataFrame:
    """Simulate the people entering at their own place and time; return their tracks.

    An entry that lands too close to someone already there is tried again next step, as
    in microsim.simulate, for as long as anyone is walking. An entry point within a body
    radius of a wall is moved just inside it; one JuPedSim still refuses with nobody else
    in the area is dropped. The tracks' `attrs` count who got in, who didn't, and who was
    still walking when the run stopped.
    """
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    from src.simulation.microsim import agent_parameters

    sim = jps.Simulation(
        model=jps.CollisionFreeSpeedModel(), geometry=geometry, dt=model["dt"]
    )
    stage = sim.add_exit_stage(exit_area)
    journey = sim.add_journey(jps.JourneyDescription([stage]))
    inner = geometry.buffer(-(model["radius"] + 0.05))
    queue = people.to_dict("records")
    upcoming, waiting, who, rows, dropped = 0, [], {}, [], 0
    every = max(1, round(record_s / model["dt"]))
    step = 0
    while (upcoming < len(queue) or waiting or sim.agent_count() > 0) and (
        sim.elapsed_time() < max_seconds
    ):
        now = sim.elapsed_time()
        due, waiting = waiting, []
        while upcoming < len(queue) and queue[upcoming]["t"] <= now:
            due.append(queue[upcoming])
            upcoming += 1
        for p in due:
            spot = Point(p["x"], p["y"])
            if not inner.contains(spot):
                spot = nearest_points(inner, spot)[0]
            extra = {"time_gap": model["time_gap"]} if "time_gap" in model else {}
            try:
                added = sim.add_agent(
                    agent_parameters(
                        jps,
                        journey_id=journey,
                        stage_id=stage,
                        position=(spot.x, spot.y),
                        desired_speed=model["speed"],
                        radius=model["radius"],
                        **extra,
                    )
                )
            except RuntimeError:
                if sim.agent_count() == 0:
                    dropped += 1
                else:
                    waiting.append(p)
                continue
            who[added] = p["person"]
        sim.iterate()
        step += 1
        if step % every == 0:
            t = round(sim.elapsed_time(), 6)
            rows += [(who[a.id], t, *a.position) for a in sim.agents()]
    not_entered = len(queue) - upcoming + len(waiting) + dropped
    if not_entered or sim.agent_count():
        log.warning(
            "stopped at %.0f s: %d still walking, %d never got in",
            sim.elapsed_time(),
            sim.agent_count(),
            not_entered,
        )
    tracks = pd.DataFrame(rows, columns=["person", "t", "x", "y"])
    tracks.attrs = {
        "entered": len(who),
        "not_entered": not_entered,
        "still_walking": sim.agent_count(),
    }
    return tracks


def corridor_runs(cfg: dict[str, Any], models: dict[str, dict], jps: Any) -> dict:
    from shapely.geometry import box

    c = cfg["corridor"]
    data = REPO_ROOT / cfg["data_dir"]
    traj = pd.read_parquet(data / "corridor_trajectories.parquet")
    runs = pd.read_parquet(data / "corridor_runs.parquet").set_index("run")
    samples, per_run = [], []
    for run, t in traj.groupby("run"):
        params = json.loads(runs.loc[run, "parameters"])
        w = width(params["corridor_width [m]"])
        e = width(params["exit_width [m]"])
        obs = observed_tracks(t, cfg["record_s"])
        up = obs[obs["y"].between(4.0, 8.2)]["x"].quantile([0.01, 0.99]).to_numpy()
        m = c["upstream_margin_m"]
        geometry = corridor_geometry(w, e, (up[0] - m, up[1] + m))
        exit_area = box(-2.8, -7.1, 4.6, -6.4).intersection(geometry)
        rect = (0.0, w, -c["half_length_m"], c["half_length_m"])
        sets = {"experiment": obs}
        for name, model in models.items():
            sets[name] = replay(
                jps,
                geometry,
                exit_area,
                entries(obs),
                model,
                cfg["record_s"],
                cfg["max_seconds"],
            )
        times = crossing_times(obs, 0.0)
        lo, hi = np.quantile(times, c["middle_quantiles"])
        for name, tracks in sets.items():
            s = sample_times(with_speed(tracks, cfg["speed_window_s"]), cfg["record_s"])
            ds = density_speed(s, *rect).assign(run=run, source=name)
            samples.append(ds)
            mid = ds[ds["t"].between(lo, hi)]
            cross = crossing_times(tracks, 0.0)
            per_run.append(
                {
                    "run": run,
                    "source": name,
                    "corridor_w": w,
                    "exit_w": e,
                    "people": obs["person"].nunique(),
                    "density": mid["density"].mean(),
                    "speed": mid["speed"].mean(),
                    "specific_flow": flow(cross, tuple(c["middle_quantiles"])) / w,
                    "last_crossing_s": cross.max() if len(cross) else np.nan,
                    "crossed": len(cross),
                    "not_entered": tracks.attrs.get("not_entered", 0),
                    "still_walking": tracks.attrs.get("still_walking", 0),
                }
            )
        log.info("corridor %s done", run)
    return {
        "samples": pd.concat(samples, ignore_index=True),
        "runs": pd.DataFrame(per_run),
    }


def bottleneck_runs(cfg: dict[str, Any], models: dict[str, dict], jps: Any) -> dict:
    from shapely.geometry import box

    data = REPO_ROOT / cfg["data_dir"]
    traj = pd.read_parquet(data / "bottleneck_trajectories.parquet")
    runs = pd.read_parquet(data / "bottleneck_runs.parquet").set_index("run")
    rows = []
    q = tuple(cfg["bottleneck"]["flow_quantiles"])
    for run, t in traj.groupby("run"):
        geometry, b = bottleneck_geometry(runs.loc[run, "wkt"])
        exit_area = box(-5.8, -7.9, 5.8, -6.6).intersection(geometry)
        obs = observed_tracks(t, cfg["record_s"])
        sets = {"experiment": obs}
        for name, model in models.items():
            sets[name] = replay(
                jps,
                geometry,
                exit_area,
                entries(obs),
                model,
                cfg["record_s"],
                cfg["max_seconds"],
            )
        for name, tracks in sets.items():
            cross = crossing_times(tracks, 0.0)
            j = flow(cross, q)
            rows.append(
                {
                    "run": run,
                    "source": name,
                    "width_m": round(b, 2),
                    "people": len(cross),
                    "flow": j,
                    "specific_flow": j / b,
                    "last_crossing_s": cross.max() if len(cross) else np.nan,
                    "not_entered": tracks.attrs.get("not_entered", 0),
                    "still_walking": tracks.attrs.get("still_walking", 0),
                }
            )
        log.info("bottleneck %s done", run)
    return {"runs": pd.DataFrame(rows)}


def free_speed(cfg: dict[str, Any]) -> float:
    """The experiments' free walking speed: median corridor speed at low density."""
    c = cfg["corridor"]
    data = REPO_ROOT / cfg["data_dir"]
    traj = pd.read_parquet(data / "corridor_trajectories.parquet")
    runs = pd.read_parquet(data / "corridor_runs.parquet").set_index("run")
    speeds = []
    for run, t in traj.groupby("run"):
        w = width(json.loads(runs.loc[run, "parameters"])["corridor_width [m]"])
        obs = observed_tracks(t, cfg["record_s"])
        s = sample_times(with_speed(obs, cfg["speed_window_s"]), cfg["record_s"])
        ds = density_speed(s, 0.0, w, -c["half_length_m"], c["half_length_m"])
        speeds.append(ds.loc[ds["density"] < cfg["free_speed_below_density"], "speed"])
    return float(pd.concat(speeds).median())


def selection_runs(runs: list[str]) -> set[str]:
    """Every other run, sorted by name, starting with the first: the runs that choose."""
    return set(sorted(runs)[::2])


def choose_time_gap(
    per_run: pd.DataFrame, grid: list[float]
) -> tuple[str, pd.DataFrame]:
    """The time-gap variant with the lowest mean absolute error in specific flow over the
    selection runs, and every variant's errors on the selection and the other runs."""
    exp = per_run[per_run["source"] == "experiment"].set_index("run")["specific_flow"]
    chosen = selection_runs(list(exp.index))
    rows = []
    for source, g in per_run[per_run["source"] != "experiment"].groupby("source"):
        err = (g.set_index("run")["specific_flow"] - exp).abs()
        sel = err[err.index.isin(chosen)]
        rest = err[~err.index.isin(chosen)]
        rows.append(
            {
                "source": source,
                "mae_selection": sel.mean(),
                "mae_other": rest.mean(),
                "runs_selection": int(sel.notna().sum()),
                "runs_other": int(rest.notna().sum()),
            }
        )
    errors = pd.DataFrame(rows).set_index("source")
    candidates = [tg_name(tg) for tg in grid]
    best = errors.loc[errors.index.isin(candidates), "mae_selection"].idxmin()
    return best, errors


def tg_name(tg: float) -> str:
    return f"jupedsim_free_speed_gap_{tg:g}"


COLOURS = {  # Okabe-Ito: told apart with any colour vision
    "experiment": "#000000",
    "jupedsim": "#D55E00",
    "chosen": "#0072B2",
    "jupedsim_free_speed_gap_0.25": "#009E73",
}


def figures(cfg: dict[str, Any]) -> None:
    """Speed against density in the corridor, and flow through the bottleneck."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = REPO_ROOT / cfg["output_dir"]
    chosen = json.loads((out / "chosen.json").read_text())["time_gap_variant"]
    labels = {
        "experiment": "Experiment (Jülich, HERMES 2009)",
        "jupedsim": "JuPedSim at the microsimulation's settings",
        chosen: f"Free speed, time gap {chosen.rsplit('_', 1)[-1]} s (chosen)",
        "jupedsim_free_speed_gap_0.25": "Free speed, time gap 0.25 s",
    }
    samples = pd.read_parquet(
        REPO_ROOT / cfg["samples_dir"] / "corridor_samples.parquet"
    )
    bins = cfg["corridor"]["density_bins"]
    mids = [(a + b) / 2 for a, b in pairwise(bins)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for source, label in labels.items():
        g = binned(samples[samples["source"] == source], bins)
        ok = g["samples"].to_numpy() >= cfg["corridor"]["min_samples"]
        colour = COLOURS.get(source, COLOURS["chosen"])
        ax.plot(
            np.array(mids)[ok],
            g["speed"].to_numpy()[ok],
            marker="o" if source == "experiment" else "s",
            markersize=5,
            linewidth=2,
            color=colour,
            label=label,
        )
    ax.set_xlabel("Density in the corridor's middle (people per m²)")
    ax.set_ylabel("Mean speed (m/s)")
    ax.set_ylim(0, 1.6)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "corridor_speed_density.png", dpi=150)
    plt.close(fig)

    b = pd.read_csv(out / "bottleneck_runs.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for source, label in labels.items():
        g = b[b["source"] == source].sort_values("width_m")
        colour = COLOURS.get(source, COLOURS["chosen"])
        ax.plot(
            g["width_m"],
            g["specific_flow"],
            marker="o" if source == "experiment" else "s",
            markersize=5,
            linewidth=2,
            color=colour,
            label=label,
        )
    ax.set_xlabel("Bottleneck width (m)")
    ax.set_ylabel("Specific flow (people per second per metre)")
    ax.set_ylim(0, 3.2)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "bottleneck_flow.png", dpi=150)
    plt.close(fig)
    log.info("wrote the figures to %s", out)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["corridor", "bottleneck"])
    ap.add_argument(
        "--figures", action="store_true", help="draw the figures from saved results"
    )
    args = ap.parse_args()
    cfg = load_config()
    if args.figures:
        figures(cfg)
        return
    import jupedsim as jps

    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    samples_dir = REPO_ROOT / cfg["samples_dir"]
    samples_dir.mkdir(parents=True, exist_ok=True)
    base = model_settings(cfg)
    v0 = free_speed(cfg)
    free = {**base, "speed": round(v0, 3)}
    models = {"jupedsim": base, "jupedsim_free_speed": free}
    models |= {tg_name(tg): {**free, "time_gap": tg} for tg in cfg["time_gap_grid"]}
    (out / "settings.json").write_text(
        json.dumps({"models": models, "free_speed_mps": v0}, indent=2) + "\n"
    )
    log.info("models: %s", models)
    if args.only in (None, "corridor"):
        res = corridor_runs(cfg, models, jps)
        res["runs"].round(4).to_csv(out / "corridor_runs.csv", index=False)
        bins = cfg["corridor"]["density_bins"]
        table = pd.concat(
            {
                name: binned(g, bins)
                for name, g in res["samples"].groupby("source", sort=False)
            },
            axis=1,
        )
        table.round(4).to_csv(out / "corridor_speed_density.csv")
        res["samples"].round(4).to_parquet(samples_dir / "corridor_samples.parquet")
        best, errors = choose_time_gap(res["runs"], cfg["time_gap_grid"])
        errors.round(4).to_csv(out / "corridor_flow_errors.csv")
        (out / "chosen.json").write_text(json.dumps({"time_gap_variant": best}) + "\n")
        log.info("chosen on the selection runs: %s", best)
    if args.only in (None, "bottleneck"):
        res = bottleneck_runs(cfg, models, jps)
        res["runs"].round(4).to_csv(out / "bottleneck_runs.csv", index=False)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()

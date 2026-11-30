"""When the crowd starts leaving an event, and the show end that implies.

For each event night and sensor of an area:

- the usual count per 5-minute block: the walkers' usual hourly count (walkers.background,
  the same weeks and quantile) spread evenly over the hour's blocks;
- the onset: the first block that starts `run` blocks in a row, each at least `factor`
  times the usual block and at least `min_excess` people above it;
- the peak block, and for sensors that report every minute, the peak minute;
- the network distance from the venue's gates (the walkers' origin nodes) to the sensor's
  segment, and the show end the onset implies at each walking speed: the onset less the
  walk. The first people out leave before the show ends, and a block only says the crowd
  arrived some time in those 5 minutes, so the implied end is an estimate, not a time.

Every onset rule in `onset.factors` and `onset.runs` is reported, to show how much the
answer depends on the rule. Settings are under each area's `onset:` in
configs/simulation.yaml; output goes to data/simulation/<area>/onset.csv.

    .venv/bin/python -m src.simulation.onset --area marvel_stadium
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

from src.simulation import observed, walkers

REPO_ROOT = observed.REPO_ROOT
TZ = observed.TZ

log = logging.getLogger("stoa.simulation.onset")


def usual_per_block(
    usual: dict[tuple[int, int], float], sensor: int, blocks: pd.Series, minutes: int
) -> np.ndarray:
    """The usual count in each block: the usual hourly count over the hour's blocks."""
    per_hour = 60 // minutes
    return np.array(
        [usual.get((sensor, b.hour), 0.0) / per_hour for b in pd.to_datetime(blocks)]
    )


def onset(
    blocks: pd.Series,
    counts: np.ndarray,
    usual: np.ndarray,
    factor: float,
    min_excess: float,
    run: int,
) -> pd.Timestamp | None:
    """The first block starting `run` blocks in a row that are well above usual.

    A block is above usual when it is at least `factor` times the usual count and at
    least `min_excess` people more. `blocks` must be consecutive and in order. None when
    no such run exists.
    """
    counts = np.asarray(counts, dtype=float)
    usual = np.asarray(usual, dtype=float)
    above = (counts >= factor * usual) & (counts - usual >= min_excess)
    for i in range(len(above) - run + 1):
        if above[i : i + run].all():
            return pd.Timestamp(blocks.iloc[i])
    return None


def full_blocks(
    counts: pd.DataFrame, sensor: int, start: pd.Timestamp, end: pd.Timestamp, minutes
) -> pd.DataFrame:
    """One sensor's counts in every block from start to end, with zeros where none."""
    index = pd.date_range(start, end, freq=f"{minutes}min", inclusive="left")
    one = counts[counts["location_id"] == sensor].set_index("block")["total"]
    return pd.DataFrame({"block": index, "total": one.reindex(index).fillna(0).values})


def gate_distances(
    graph: nx.Graph, origins: list[Any], sensor_nodes: dict[int, tuple[Any, Any]]
) -> dict[int, float]:
    """Shortest network distance in metres from any origin to each sensor's segment."""
    sources = {o for o in origins if o in graph}
    reach = nx.multi_source_dijkstra_path_length(graph, sources, weight="length_m")
    out = {}
    for sensor, ends in sensor_nodes.items():
        found = [reach[n] for n in ends if n in reach]
        out[sensor] = float(min(found)) if found else np.nan
    return out


def implied_end(when: pd.Timestamp, distance_m: float, speed: float) -> pd.Timestamp:
    """The time someone leaving the gates reaches the sensor at `when`, walking back."""
    return (when - pd.Timedelta(seconds=distance_m / speed)).round("s")


def run(area_name: str, settings: dict[str, Any] | None = None) -> pd.DataFrame:
    settings = settings or observed.load_settings()
    area = settings["areas"][area_name]
    cfg = area["walkers"]
    rule = area["onset"]
    minutes = area["block_minutes"]
    sensors = [s for s in area["sensors"] if s not in area.get("exclude_sensors", [])]

    events_yaml = yaml.safe_load((REPO_ROOT / settings["events_config"]).read_text())
    events = observed.area_events(observed.event_table(events_yaml), area)
    feed = observed.read_feed(REPO_ROOT / settings["minute_feed_dir"])
    per_minute = observed.minute_counts(feed, sensors)
    counts = observed.blocks(per_minute, minutes)

    hourly = pd.read_parquet(
        REPO_ROOT / settings["counts_hourly"],
        columns=["location_id", "ts_local", "pedestriancount", "direction_1"],
    )
    hourly = hourly[hourly["location_id"].isin(sensors)]
    hourly["ts_local"] = pd.to_datetime(hourly["ts_local"]).dt.tz_convert(TZ)
    if cfg.get("fill_hourly_from_minutes", False):
        hourly = walkers.fill_hourly(hourly, walkers.hourly_from_minutes(per_minute))
    event_days = pd.read_parquet(REPO_ROOT / settings["event_days"])
    event_dates = set(pd.to_datetime(event_days["date_local"]).dt.date)

    seg_map = pd.read_parquet(REPO_ROOT / settings["sensor_segment_map"])
    segment_of = dict(zip(seg_map["location_id"], seg_map["segment_id"]))
    sensor_segments = {s: segment_of[s] for s in sensors if s in segment_of}
    edges, graph, _ = walkers.load_area_graph(settings, area, sensor_segments)
    origins = walkers.origin_nodes(settings, area, edges)
    ends = edges.set_index("segment_id")[["u", "v"]]
    sensor_nodes = {
        s: tuple(ends.loc[seg])
        for s, seg in sensor_segments.items()
        if seg in ends.index
    }
    distance = gate_distances(graph, origins, sensor_nodes)

    rows = []
    for _, event in events.iterrows():
        night = str(event["night"])
        start = event["anchor"] + pd.Timedelta(hours=rule["search_from_hours"])
        end = event["anchor"] + pd.Timedelta(hours=area["window_to_hours"])
        hours = sorted({t.hour for t in pd.date_range(start, end, freq="h")})
        usual = walkers.background(
            hourly,
            night,
            hours,
            cfg["baseline_weeks"],
            event_dates,
            cfg["baseline_quantile"],
        )
        for sensor in sensors:
            table = full_blocks(counts, sensor, start, end, minutes)
            if table["total"].sum() == 0:
                continue
            base = usual_per_block(usual, sensor, table["block"], minutes)
            peak = table.loc[table["total"].idxmax()]
            minute = per_minute[
                (per_minute["location_id"] == sensor)
                & (per_minute["ts_local"] >= start)
                & (per_minute["ts_local"] < end)
            ]
            every_minute = minute["ts_local"].dt.minute.mod(minutes).ne(0).any()
            peak_minute = (
                minute.loc[minute["total"].idxmax(), "ts_local"]
                if every_minute
                else None
            )
            for factor in rule["factors"]:
                for length in rule["runs"]:
                    first = onset(
                        table["block"],
                        table["total"].to_numpy(),
                        base,
                        factor,
                        rule["min_excess"],
                        length,
                    )
                    row = {
                        "night": night,
                        "event": event["name"],
                        "location_id": sensor,
                        "factor": factor,
                        "run": length,
                        "onset": first,
                        "peak_block": peak["block"],
                        "peak_count": int(peak["total"]),
                        "peak_minute": peak_minute,
                        "gate_distance_m": round(distance.get(sensor, np.nan)),
                    }
                    for speed in rule["speeds_mps"]:
                        row[f"implied_end_{speed}"] = (
                            implied_end(first, distance[sensor], speed)
                            if first is not None and np.isfinite(distance.get(sensor))
                            else None
                        )
                    rows.append(row)
    result = pd.DataFrame(rows)
    out = REPO_ROOT / settings["output_dir"] / area_name
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "onset.csv", index=False)
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    ap = argparse.ArgumentParser(description="Egress onset and implied show end")
    ap.add_argument("--area", default="marvel_stadium")
    args = ap.parse_args()
    result = run(args.area)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()

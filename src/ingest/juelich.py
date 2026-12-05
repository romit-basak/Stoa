"""Jülich pedestrian experiments: trajectories and metadata for checking the microsimulation.

Usage:
    python -m src.ingest.juelich            # download (skips files already held)
    python -m src.ingest.juelich --parse    # one trajectories table per dataset

Two datasets from the Pedestrian Dynamics Data Archive (https://ped.fz-juelich.de/da/),
both from the HERMES experiments in Düsseldorf, May 2009: unidirectional flow through a
corridor with an open boundary (DOI 10.34735/ped.2009.14) and flow through a bottleneck
(DOI 10.34735/ped.2009.6). Each comes as a metadata JSON, which holds every run's geometry
as WKT in metres, and a zip of one trajectory text file per run. Videos are never fetched.

Licence: CC BY 4.0, the archive's terms (checked 4 December 2026; the dataset pages note
nothing else). Credit the archive, the HERMES project and the dataset DOIs.

Trajectory files are whitespace-separated with `#` comment lines: person id, frame, x, y,
z, with positions in centimetres and 16 frames a second (the archive's pages). Parsing
converts to metres and keeps the run name from the file name.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.ingest.common import download, load_config, log, raw_dir, record, setup_logging

SOURCE = "juelich"
FPS = 16


def fetch(cfg: dict[str, Any]) -> int:
    """Download each dataset's files not already held; return how many were fetched."""
    jc = cfg[SOURCE]
    out = raw_dir(cfg, SOURCE)
    fetched = 0
    for name, ds in jc["datasets"].items():
        for file in ds["files"]:
            dest = out / file
            if dest.exists():
                continue
            url = f"{jc['base_url']}/{file}"
            download(url, dest)
            record(out, dest, url, dataset=name, doi=ds["doi"], license=jc["license"])
            fetched += 1
    log.info("downloaded %d files", fetched)
    return fetched


def read_trajectories(text: str) -> pd.DataFrame:
    """One run's trajectory file: person, frame and position in metres."""
    rows = [
        line.split()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    df = pd.DataFrame([r[:5] for r in rows], columns=["person", "frame", "x", "y", "z"])
    df = df.astype({"person": int, "frame": int, "x": float, "y": float, "z": float})
    for c in ("x", "y", "z"):
        df[c] = df[c] / 100.0
    return df


def run_name(member: str) -> str:
    """The run name in a trajectory file's name, as the metadata spells it (`uo-180-180-120`)."""
    stem = Path(member).stem.lower()
    found = re.search(r"(uo|ao)[-_][0-9a-z]+(?:[-_][0-9a-z]+)*", stem)
    return (found.group(0) if found else stem).replace("_", "-")


def runs(metadata: Path) -> pd.DataFrame:
    """Every run in a metadata file: name, participants, geometry (WKT, metres), parameters."""
    meta = json.loads(metadata.read_text())["experiment"]["run"]
    return pd.DataFrame(
        {
            "run": [r["run_name"] for r in meta],
            "participants": [r.get("number_participants") for r in meta],
            "wkt": [r["wkt_geometry"].strip() for r in meta],
            "parameters": [json.dumps(r.get("parameter", {})) for r in meta],
            "status": [r.get("status") for r in meta],
        }
    )


def parse(cfg: dict[str, Any]) -> None:
    """Write <dataset>_trajectories.parquet and <dataset>_runs.parquet next to the raw files."""
    out = raw_dir(cfg, SOURCE)
    for name, ds in cfg[SOURCE]["datasets"].items():
        meta = next(f for f in ds["files"] if f.endswith(".json"))
        zipped = next(f for f in ds["files"] if f.endswith(".zip"))
        frames = []
        with zipfile.ZipFile(out / zipped) as z:
            for member in z.namelist():
                if not member.lower().endswith(".txt"):
                    continue
                df = read_trajectories(io.TextIOWrapper(z.open(member)).read())
                df.insert(0, "run", run_name(member))
                frames.append(df)
        traj = pd.concat(frames, ignore_index=True)
        traj.to_parquet(out / f"{name}_trajectories.parquet", index=False)
        table = runs(out / meta)
        table.to_parquet(out / f"{name}_runs.parquet", index=False)
        missing = sorted(set(table["run"]) - set(traj["run"]))
        log.info(
            "%s: %d runs with trajectories, %d rows; runs without a file: %s",
            name,
            traj["run"].nunique(),
            len(traj),
            missing or "none",
        )


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    if args.parse:
        parse(cfg)
    else:
        fetch(cfg)


if __name__ == "__main__":
    main()

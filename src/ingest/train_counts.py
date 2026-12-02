"""Train boardings and alightings per station, per service, per day (Transport Victoria).

Usage: python -m src.ingest.train_counts [--all]

Transport Victoria publishes "Train Service Passenger Counts": for every metropolitan and
V/Line train service on each business date, the estimated boardings and alightings at each
station it stops at, with the scheduled times. There is one CSV per financial year, about
2.8 GB each. This module streams each one and keeps only the stations listed under
`train_counts.stations` in configs/data.yaml, writing one Parquet file per year to
data/raw/train_counts/. Without --all, years already held are skipped (each year is
published once, after it ends).

The counts are modelled from myki taps scaled up to all passengers, rounded to 10, and less
accurate on unusual days. They are validation data for the event access shares, not model
features. CC BY 4.0; see docs/data_cards/train_service_passenger_counts.md.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import time
from collections.abc import Iterable
from typing import IO, Any

import pandas as pd
import requests
import urllib3

from src.ingest.common import USER_AGENT, load_config, raw_dir, record, setup_logging

SOURCE = "train_counts"
LICENSE = (
    "CC BY 4.0; © Authorised by the Department of Transport and Planning, "
    "1 Spring Street, Melbourne"
)
COUNTS = [
    "Passenger_Boardings",
    "Passenger_Alightings",
    "Passenger_Arrival_Load",
    "Passenger_Departure_Load",
]

FY = re.compile(r"FY - (?P<year>\d{4}-\d{2})")

log = logging.getLogger("stoa.ingest.train_counts")


class ResumingStream:
    """A read-only stream over a URL that hashes the bytes it passes on and, when the
    connection drops, reopens from the byte it reached (an HTTP range request). If-Range
    with the first response's ETag makes a changed file fail instead of being spliced.
    The CSV is never kept on disk: only its size and SHA-256 are recorded."""

    def __init__(
        self, url: str, retries: int = 8, backoff: float = 10.0, opener=None
    ) -> None:
        self.url = url
        self.retries = retries
        self.backoff = backoff
        self.opener = opener or _open
        self.sha = hashlib.sha256()
        self.bytes = 0
        self.resumes = 0
        self.resp = self.opener(url, {})
        if self.resp.status_code != 200:
            raise requests.HTTPError(f"{url}: HTTP {self.resp.status_code}")
        self.size = int(self.resp.headers["Content-Length"])
        self.etag = self.resp.headers.get("ETag")

    def _reopen(self, why: object) -> None:
        if self.resumes >= self.retries:
            raise requests.ConnectionError(
                f"{self.url}: gave up at byte {self.bytes} of {self.size}: {why}"
            )
        wait = self.backoff * 2**self.resumes
        self.resumes += 1
        log.warning(
            "%s at byte %d of %d; resuming in %.0f s", why, self.bytes, self.size, wait
        )
        self.resp.close()
        time.sleep(wait)
        headers = {"Range": f"bytes={self.bytes}-"}
        if self.etag:
            headers["If-Range"] = self.etag
        self.resp = self.opener(self.url, headers)
        if self.resp.status_code != 206:
            raise requests.HTTPError(
                f"{self.url}: resume got HTTP {self.resp.status_code}, not 206 "
                "(the file may have changed); run again"
            )

    def read(self, n: int = -1) -> bytes:
        while True:
            try:
                b = self.resp.raw.read(n)
            except (
                OSError,
                urllib3.exceptions.HTTPError,
                requests.RequestException,
            ) as e:
                self._reopen(e)
                continue
            if not b and self.bytes < self.size:
                self._reopen("stream ended early")
                continue
            self.sha.update(b)
            self.bytes += len(b)
            return b

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self.resp.close()


def _open(url: str, headers: dict[str, str]) -> requests.Response:
    r = requests.get(
        url,
        stream=True,
        timeout=120,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity", **headers},
    )
    if r.status_code >= 400:
        r.raise_for_status()
    return r


def read_filtered(
    stream: IO[bytes], stations: Iterable[str], chunksize: int = 1_000_000
) -> pd.DataFrame:
    """The rows of a passenger-counts CSV at the given stations, with typed columns."""
    keep = set(stations)
    parts = [
        c[c["Station_Name"].isin(keep)]
        for c in pd.read_csv(
            stream,
            chunksize=chunksize,
            dtype={
                "Train_Number": "string",
                "Arrival_Time_Scheduled": "string",
                "Departure_Time_Scheduled": "string",
            },
        )
    ]
    out = pd.concat(parts, ignore_index=True)
    out["Business_Date"] = pd.to_datetime(out["Business_Date"]).dt.date
    for c in COUNTS:
        out[c] = out[c].astype("int32")
    missing = keep - set(out["Station_Name"].unique())
    if missing:
        log.warning(
            "no rows for %s: check the names in configs/data.yaml", sorted(missing)
        )
    return out


def fetch(url: str, stations: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream one year's CSV and filter it, resuming where the connection drops."""
    stream = ResumingStream(url)
    try:
        rows = read_filtered(stream, stations)
    finally:
        stream.close()
    if stream.bytes != stream.size:
        raise requests.ConnectionError(
            f"{url}: read {stream.bytes} of {stream.size} bytes"
        )
    return rows, {
        "source_bytes": stream.bytes,
        "source_sha256": stream.sha.hexdigest(),
        "resumes": stream.resumes,
    }


def year_urls(package_api: str) -> dict[str, str]:
    """Financial year ("2023-24") -> CSV link, from the portal's dataset listing."""
    r = requests.get(package_api, timeout=60, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    out = {}
    for res in r.json()["result"]["resources"]:
        m = FY.search(res["name"])
        if m and res["url"].endswith(".csv"):
            out[m["year"]] = res["url"]
    return out


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="fetch every year again")
    args = ap.parse_args()
    cfg = load_config()
    tc = cfg[SOURCE]
    out = raw_dir(cfg, SOURCE)
    urls = year_urls(tc["package_api"])
    for year in tc["years"]:
        if year not in urls:
            raise SystemExit(f"FY {year} isn't listed at {tc['package_api']}")
        url = urls[year]
        dest = out / f"train_counts_fy_{year.replace('-', '_')}.parquet"
        if dest.exists() and not args.all:
            log.info("%s held, skipping", dest.name)
            continue
        log.info("streaming FY %s (only %d stations kept)", year, len(tc["stations"]))
        rows, meta = fetch(url, tc["stations"])
        rows.to_parquet(dest, index=False)
        record(
            out,
            dest,
            url,
            license=LICENSE,
            stations=tc["stations"],
            rows=len(rows),
            **meta,
        )
        log.info(
            "FY %s: %d rows, %s to %s",
            year,
            len(rows),
            rows["Business_Date"].min(),
            rows["Business_Date"].max(),
        )


if __name__ == "__main__":
    main()

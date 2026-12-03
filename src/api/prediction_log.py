"""Structured logs for the prediction API: JSON lines on stdout and one summary per prediction.

Cloud Run sends the container's stdout to Cloud Logging, which parses a line of JSON into the
entry's `jsonPayload` and reads its `severity` and `message`. `configure()` installs that
format for the root logger and lets `stoa.*` INFO lines through. Before it, those lines fell
below the root logger's default WARNING level and were dropped. uvicorn's own loggers keep
their handlers and don't propagate to the root, so its access lines are neither changed nor
doubled.

Every prediction the service makes (POST /predict, POST /storefronts/compare and the agent's
`run_prediction`) logs one `prediction_summary` record: which model and release made it, how
many rows, and the shape of the predictions as a histogram of log1p(predicted) in fixed bins.
The bins are `prediction_drift.histogram` in configs/validation.yaml, the same edges the drift
check (src/pipeline/prediction_drift.py) compares. The record holds no request text, segment
IDs or places, only counts and model labels. Logging never fails a request: any error while
summarizing is itself logged and dropped.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.ingest.common import REPO_ROOT

log = logging.getLogger("stoa.api.predictions")

MESSAGE = "prediction_summary"


class JsonFormatter(logging.Formatter):
    """One JSON object per record: severity, message, logger and time, plus the record's
    `json_fields` (pass them as `extra={"json_fields": {...}}`)."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
        }
        fields = getattr(record, "json_fields", None)
        if isinstance(fields, dict):
            out.update(fields)
        if record.exc_info:
            out["stack_trace"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class _Stdout(logging.StreamHandler):
    """A handler that writes to whatever sys.stdout is at the time, so a test runner that
    swaps it doesn't leave the handler holding a closed stream."""

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value) -> None:
        pass


def configure() -> None:
    """JSON lines on stdout for the root logger, and INFO for `stoa.*`. Safe to call twice.

    The root logger's level stays as it was, so other libraries' INFO chatter stays out;
    a `stoa.*` record at INFO still reaches the root's handler, because propagation checks
    only the handler's level.
    """
    root = logging.getLogger()
    if any(isinstance(h, _Stdout) for h in root.handlers):
        return
    handler = _Stdout()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    logging.getLogger("stoa").setLevel(logging.INFO)


@lru_cache(maxsize=1)
def bins() -> dict[str, float]:
    """The histogram's low edge, high edge and bin width."""
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "validation.yaml").read_text())
    h = cfg["prediction_drift"]["histogram"]
    return {
        "low": float(h["low"]),
        "high": float(h["high"]),
        "width": float(h["width"]),
    }


def edges(low: float, high: float, width: float) -> np.ndarray:
    n = round((high - low) / width)
    return low + width * np.arange(n + 1)


def histogram(values: np.ndarray, low: float, high: float, width: float) -> list[int]:
    """Counts of `values` in fixed bins from `low` to `high`. Values outside are counted in
    the first or last bin, so every value is counted once."""
    clipped = np.clip(values, low, high)
    return np.histogram(clipped, edges(low, high, width))[0].astype(int).tolist()


def summary(
    pred: pd.DataFrame,
    *,
    endpoint: str,
    variant: str | None,
    model_version: str | None,
    site: str | None,
    edited: bool = False,
    segments: int | None = None,
    hours: int | None = None,
) -> dict[str, Any]:
    """The fields of one `prediction_summary` record. `pred` has predicted, lower and upper,
    and segment_id and hour when `segments` and `hours` aren't given."""
    b = bins()
    p = pd.to_numeric(pred["predicted"], errors="coerce").to_numpy(float)
    lo = pd.to_numeric(pred["lower"], errors="coerce").to_numpy(float)
    hi = pd.to_numeric(pred["upper"], errors="coerce").to_numpy(float)
    ok = np.isfinite(p)
    logp = np.log1p(np.clip(p[ok], 0, None))
    both = np.isfinite(lo) & np.isfinite(hi)
    width = np.log1p(np.clip(hi[both], 0, None)) - np.log1p(np.clip(lo[both], 0, None))
    if segments is None:
        segments = int(pred["segment_id"].nunique()) if "segment_id" in pred else None
    if hours is None:
        hours = int(pred["hour"].nunique()) if "hour" in pred else None
    return {
        "endpoint": endpoint,
        "variant": variant,
        "release": os.environ.get("STOA_RELEASE") or None,
        "model_version": model_version,
        "site": site,
        "rows": len(pred),
        "segments": segments,
        "hours": hours,
        "edited": bool(edited),
        "hist": histogram(logp, b["low"], b["high"], b["width"]),
        "hist_low": b["low"],
        "hist_high": b["high"],
        "hist_width": b["width"],
        "mean_log_pred": round(float(logp.mean()), 4) if len(logp) else None,
        "mean_log_width": round(float(width.mean()), 4) if len(width) else None,
    }


def log_prediction(pred: pd.DataFrame, **fields: Any) -> None:
    """Log one `prediction_summary` record for `pred` (fields as `summary` takes them).
    An empty frame logs nothing, and an error here never reaches the caller."""
    try:
        if pred is None or len(pred) == 0:
            return
        log.info(MESSAGE, extra={"json_fields": summary(pred, **fields)})
    except Exception:  # a log line must never fail a prediction
        log.warning("couldn't log the prediction summary", exc_info=True)


def logged(
    predict: Callable[[list[str], list[pd.Timestamp]], pd.DataFrame], **fields: Any
) -> Callable[[list[str], list[pd.Timestamp]], pd.DataFrame]:
    """`predict(segment_ids, hours)` that also logs a summary of each frame it returns."""

    def wrapped(segment_ids: list[str], hours: list[pd.Timestamp]) -> pd.DataFrame:
        out = predict(segment_ids, hours)
        log_prediction(out, **fields)
        return out

    return wrapped

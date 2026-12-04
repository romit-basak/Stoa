"""The API's JSON log lines and the prediction summary (src/api/prediction_log.py)."""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest

from src.api import prediction_log as pl


def frame(predicted, lower=None, upper=None):
    p = np.asarray(predicted, float)
    return pd.DataFrame(
        {
            "segment_id": [f"s{i % 2}" for i in range(len(p))],
            "hour": [i // 2 for i in range(len(p))],
            "predicted": p,
            "lower": p * 0.5 if lower is None else lower,
            "upper": p * 2 if upper is None else upper,
        }
    )


def test_the_bins_come_from_config_and_cover_0_to_11():
    b = pl.bins()
    assert b == {"low": 0.0, "high": 11.0, "width": 0.5}
    assert len(pl.edges(**b)) == 23


def test_every_value_is_counted_once_even_outside_the_edges():
    h = pl.histogram(np.array([-1.0, 0.0, 0.2, 0.7, 10.9, 11.0, 50.0]), 0, 11, 0.5)
    assert len(h) == 22 and sum(h) == 7
    assert h[0] == 3 and h[1] == 1 and h[-1] == 3


def test_summary_fields(monkeypatch):
    monkeypatch.setenv("STOA_RELEASE", "rich-v4_portable-v3_t0a0bad2d")
    pred = frame([0.0, 9.0, 99.0, np.nan], lower=[0, 4, 49, 1], upper=[1, 19, 199, 2])
    out = pl.summary(
        pred, endpoint="/predict", variant="rich", model_version="m v1", site="x"
    )
    assert out["release"] == "rich-v4_portable-v3_t0a0bad2d"
    assert (out["rows"], out["segments"], out["hours"]) == (4, 2, 2)
    assert out["edited"] is False
    assert sum(out["hist"]) == 3  # the missing prediction isn't binned
    assert out["mean_log_pred"] == pytest.approx(np.mean(np.log1p([0, 9, 99])), 1e-3)
    w = np.log1p([1, 19, 199, 2]) - np.log1p([0, 4, 49, 1])
    assert out["mean_log_width"] == pytest.approx(w.mean(), 1e-3)
    assert (out["hist_low"], out["hist_high"], out["hist_width"]) == (0.0, 11.0, 0.5)


def test_json_lines_carry_severity_message_and_fields():
    rec = logging.LogRecord(
        "stoa.api", logging.INFO, __file__, 1, "hello %s", ("x",), None
    )
    rec.json_fields = {"rows": 3}
    line = json.loads(pl.JsonFormatter().format(rec))
    assert line["severity"] == "INFO" and line["message"] == "hello x"
    assert line["rows"] == 3 and line["logger"] == "stoa.api"


def test_configure_is_idempotent_and_lets_stoa_info_through(capsys):
    root = logging.getLogger()
    # An app started by another test may have configured it already.
    ours = [h for h in root.handlers if isinstance(h, pl._Stdout)]
    for h in ours:
        root.removeHandler(h)
    before = list(root.handlers)
    level = logging.getLogger("stoa").level
    try:
        pl.configure()
        pl.configure()
        added = [h for h in root.handlers if h not in before]
        assert len(added) == 1
        logging.getLogger("stoa.api").info("loaded %s", "rich")
        lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
        assert json.loads(lines[-1])["message"] == "loaded rich"
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
        logging.getLogger("stoa").setLevel(level)
        for h in ours:
            root.addHandler(h)


def test_an_empty_frame_logs_nothing_and_errors_never_raise(caplog):
    caplog.set_level(logging.INFO, logger="stoa.api.predictions")
    pl.log_prediction(
        frame([]), endpoint="/predict", variant="rich", model_version=None, site=None
    )
    assert not caplog.records
    pl.log_prediction(
        pd.DataFrame({"x": [1]}),
        endpoint="/predict",
        variant="rich",
        model_version=None,
        site=None,
    )
    assert [r.levelname for r in caplog.records] == ["WARNING"]

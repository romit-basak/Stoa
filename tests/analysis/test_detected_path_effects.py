"""The before/after helpers of src/analysis/detected_path_effects.py on small frames."""

import pandas as pd
import pytest

from src.analysis import detected_path_effects as dpe


def frame(values):
    hours = pd.date_range("2026-09-15 07:00", periods=3, freq="h")
    return pd.DataFrame(
        [
            {"segment_id": s, "hour": h, "predicted": v * (1 + i)}
            for s, v in values.items()
            for i, h in enumerate(hours)
        ]
    )


def test_a_split_segment_is_compared_through_its_pieces_length_weighted_mean():
    before = frame({"a": 10.0, "b": 20.0})
    after = frame({"a": 12.0, "b.p1a": 30.0, "b.p1b": 10.0})
    lengths = pd.Series({"a": 50.0, "b": 40.0, "b.p1a": 10.0, "b.p1b": 30.0})
    out = dpe.compare(
        before, after, ["a", "b"], {"b": ["b.p1a", "b.p1b"]}, lengths
    ).set_index("segment_id")
    assert out.loc["a", "before"] == 60.0 and out.loc["a", "after"] == 72.0
    assert out.loc["a", "change_pct"] == pytest.approx(20.0)
    # (30 * 10 + 10 * 30) / 40 = 15 per hour-unit, so 90 a day against 120.
    assert out.loc["b", "after"] == pytest.approx(90.0) and out.loc["b", "split"]
    assert out.loc["b", "change_pct"] == pytest.approx(-25.0)


def test_peak_and_end_text():
    pred = frame({"a": 10.0, "b": 5.0})
    assert dpe.peak(pred) == (9, 45.0)
    assert dpe.peak(pred, ["b"]) == (9, 15.0)
    assert dpe.end_text({"joins": None}) == "dead end"
    assert (
        dpe.end_text(
            {"joins": "x.p1a", "joins_label": "Path X", "split": True, "gap_m": 12.4}
        )
        == "Path X (split), 12 m"
    )

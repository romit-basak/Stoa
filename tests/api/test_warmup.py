"""The build-time warm-up (src/api/warmup.py) with a fake runtime: no data or numba."""

from __future__ import annotations

from src.api import warmup


class FakeRuntime:
    site = "melbourne"

    def __init__(self) -> None:
        self.calls = []

    def edited_tables(self, edits):
        self.calls.append(list(edits))


def test_warm_runs_one_closure_and_one_entrance(monkeypatch):
    rt = FakeRuntime()
    monkeypatch.setattr(warmup, "entrance_point", lambda runtime, seg: (144.96, -37.81))
    times = warmup.warm(rt, "123-0")
    assert set(times) == {"closure_s", "entrance_s"}
    (close,), (entrance,) = rt.calls
    assert close.kind == "close" and close.segment_ids == ("123-0",)
    assert entrance.kind == "add_entrance"
    assert entrance.point == (144.96, -37.81) and entrance.ref == "entrance-1"


def test_a_failed_recompute_fails_the_build(monkeypatch):
    class Broken(FakeRuntime):
        def edited_tables(self, edits):
            raise FileNotFoundError("data/interim/osm/melbourne/graph/edges.parquet")

    monkeypatch.setattr(warmup, "entrance_point", lambda runtime, seg: (0.0, 0.0))
    try:
        warmup.warm(Broken(), "123-0")
    except FileNotFoundError:
        return
    raise AssertionError("a missing table must stop the warm-up")


def test_the_served_variant_is_warmed_up():
    # The training site is served rich; a site served portable only warms the portable.
    assert warmup.served_variant(None) == "rich"
    assert warmup.served_variant("melbourne") == "rich"
    assert warmup.served_variant("neu_boston") == "portable"

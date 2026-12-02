import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.simulation import onset

TZ = onset.TZ


def blocks(start, n):
    return pd.Series(pd.date_range(start, periods=n, freq="5min", tz=TZ))


def test_the_usual_hour_is_spread_over_its_blocks():
    times = blocks("2026-11-28 22:50", 3)
    usual = onset.usual_per_block({(1, 22): 120.0, (1, 23): 60.0}, 1, times, 5)
    assert usual.tolist() == [10.0, 10.0, 5.0]


def test_the_onset_is_the_first_block_of_a_sustained_rise():
    times = blocks("2026-11-28 22:30", 8)
    counts = np.array([10, 60, 12, 50, 70, 300, 500, 400])
    usual = np.full(8, 10.0)
    # 22:35 is a lone spike; the rise that lasts starts at 22:45.
    first = onset.onset(times, counts, usual, factor=2, min_excess=20, run=3)
    assert first == pd.Timestamp("2026-11-28 22:45", tz=TZ)
    assert onset.onset(times, counts, usual, factor=2, min_excess=20, run=1) == (
        pd.Timestamp("2026-11-28 22:35", tz=TZ)
    )


def test_a_rise_too_small_in_people_is_not_an_onset():
    times = blocks("2026-11-28 22:30", 4)
    counts = np.array([3, 9, 9, 9])
    usual = np.full(4, 2.0)
    assert onset.onset(times, counts, usual, factor=2, min_excess=20, run=2) is None


def test_missing_blocks_are_filled_with_zeros():
    counts = pd.DataFrame(
        {
            "location_id": [1, 1, 2],
            "block": [
                pd.Timestamp("2026-11-28 22:00", tz=TZ),
                pd.Timestamp("2026-11-28 22:10", tz=TZ),
                pd.Timestamp("2026-11-28 22:05", tz=TZ),
            ],
            "total": [4, 6, 9],
        }
    )
    table = onset.full_blocks(
        counts,
        1,
        pd.Timestamp("2026-11-28 22:00", tz=TZ),
        pd.Timestamp("2026-11-28 22:15", tz=TZ),
        5,
    )
    assert table["total"].tolist() == [4, 0, 6]


def test_gate_distances_take_the_nearer_end_of_the_sensor_segment():
    graph = nx.Graph()
    graph.add_edge("gate", "a", length_m=100.0)
    graph.add_edge("a", "b", length_m=50.0)
    graph.add_edge("other_gate", "b", length_m=500.0)
    found = onset.gate_distances(
        graph, ["gate", "other_gate"], {7: ("a", "b"), 8: ("x", "y")}
    )
    assert found[7] == 100.0
    assert np.isnan(found[8])


def test_the_implied_end_walks_back_from_the_onset():
    when = pd.Timestamp("2026-11-28 22:55", tz=TZ)
    end = onset.implied_end(when, 390.0, 1.3)
    assert end == pd.Timestamp("2026-11-28 22:50", tz=TZ)
    assert onset.implied_end(when, 390.0, 1.0) < end
    assert (when - end).total_seconds() == pytest.approx(300.0)

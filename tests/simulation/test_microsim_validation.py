import numpy as np
import pandas as pd
import pytest

from src.simulation import microsim_validation as mv

shapely = pytest.importorskip("shapely")


def walk(person, y0, v, t, x=1.0):
    """A person walking towards -y at v m/s, sampled at the given times."""
    return pd.DataFrame({"person": person, "t": t, "x": x, "y": y0 - v * t})


def test_widths_with_units_are_read():
    assert mv.width("1.8m") == 1.8
    assert mv.width("2.4") == 2.4


def test_speed_is_displacement_over_the_window():
    t = np.arange(0, 10, 1 / 16)
    s = mv.with_speed(walk(1, 5.0, 1.2, t), window_s=1.0)
    assert s["speed"].to_numpy() == pytest.approx(1.2)
    # No speed where the window runs past either end of the track.
    assert s["t"].min() >= 0.5 and s["t"].max() <= t[-1] - 0.5


def test_density_and_speed_in_a_rectangle():
    t = np.arange(0, 4, 0.25)
    tracks = pd.concat([walk(1, 1.0, 0.5, t), walk(2, 1.5, 0.5, t, x=2.0)])
    tracks["speed"] = 0.5
    ds = mv.density_speed(tracks, 0.0, 3.0, -1.0, 1.0)
    at0 = ds.set_index("t").loc[0.0]
    assert at0["density"] == pytest.approx(1 / 6)  # one person in 3 m x 2 m
    assert at0["speed"] == pytest.approx(0.5)


def test_flow_counts_crossings_between_quantiles():
    times = pd.Series(np.arange(0, 101) * 0.5)  # two people a second
    assert mv.flow(times, (0.1, 0.9)) == pytest.approx(2.0)


def test_crossings_need_a_start_before_the_line():
    t = np.arange(0, 5, 0.25)
    tracks = pd.concat([walk(1, 1.0, 1.0, t), walk(2, -1.0, 1.0, t)])
    times = mv.crossing_times(tracks, 0.0)
    assert list(times.index) == [1]
    assert times.iloc[0] == pytest.approx(1.0)


def test_sample_times_keep_whole_multiples():
    tracks = walk(1, 5.0, 1.0, np.arange(0, 2, 1 / 16))
    kept = mv.sample_times(tracks, 0.25)
    assert kept["t"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]


def test_corridor_geometry_has_a_centred_exit():
    from shapely.geometry import Point

    g = mv.corridor_geometry(3.0, 0.8, (-0.5, 3.5))
    assert g.contains(Point(1.5, 0.0))  # in the corridor
    assert g.contains(Point(1.5, -4.05))  # through the exit's middle
    assert not g.contains(Point(0.3, -4.05))  # blocked beside the exit
    assert not g.contains(Point(-1.0, 0.0))  # no way round the corridor's wall


def test_bottleneck_geometry_closes_the_sides():
    from shapely.geometry import Point

    wkt = (
        "POLYGON ((-6 -8, 6 -8, 6 10, -6 10, -6 -8), "
        "(4.45 -0.5, 4.45 0.5, 2.1 0.5, 2.1 -0.5, 4.45 -0.5), "
        "(-0.3 0.5, -3.05 0.5, -3.05 -0.5, -0.3 -0.5, -0.3 0.5))"
    )
    g, b = mv.bottleneck_geometry(wkt)
    assert b == pytest.approx(2.4)
    assert g.contains(Point(1.0, 0.0))  # in the gap
    assert not g.contains(Point(-4.0, 0.0))  # no way round the left obstacle
    assert not g.contains(Point(5.0, 2.0))  # nor beside the right one upstream


def test_selection_runs_are_every_other_by_name():
    assert mv.selection_runs(["c", "a", "b", "d"]) == {"a", "c"}


def test_the_time_gap_is_chosen_on_the_selection_runs_only():
    runs = ["r1", "r2", "r3", "r4"]
    exp = pd.DataFrame({"run": runs, "source": "experiment", "specific_flow": 1.0})
    good_on_selection = pd.DataFrame(
        {"run": runs, "source": mv.tg_name(0.5), "specific_flow": [1.0, 3.0, 1.0, 3.0]}
    )
    good_elsewhere = pd.DataFrame(
        {"run": runs, "source": mv.tg_name(1.0), "specific_flow": [2.0, 1.0, 2.0, 1.0]}
    )
    best, errors = mv.choose_time_gap(
        pd.concat([exp, good_on_selection, good_elsewhere]), [1.0, 0.5]
    )
    assert best == mv.tg_name(0.5)
    assert errors.loc[mv.tg_name(0.5), "mae_other"] == pytest.approx(2.0)

import numpy as np
import pandas as pd
import pytest

from src.simulation import train_shares as ts

CFG = {
    "arrive_window_min": [-120, 15],
    "depart_window_min": [-15, 90],
    "within_days": 42,
    "min_usual_nights": 3,
    "clear_hours": 3,
}


def raw_counts(extra_a=0, extra_b=0, event_day="2024-05-04", busy_day="2024-05-18"):
    """Five Saturdays: A and B each have one service at 22:30 (after an event ending 22:00)
    and one at 17:30 (before an event starting 19:00). The event day adds riders; another
    Saturday (busy_day) is much busier, as if it had its own event."""
    rows = []
    for day in pd.date_range("2024-04-20", periods=5, freq="7D"):
        bump = 1.0 if str(day.date()) != busy_day else 10.0
        for st, base in (("A", 100), ("B", 40)):
            add_out = (
                {"A": extra_a, "B": extra_b}[st] if str(day.date()) == event_day else 0
            )
            add_in = add_out // 2
            for time, board, alight in (
                ("22:30:00", base * bump + add_out, 0),
                ("17:30:00", 0, base * bump + add_in),
                ("00:40:00", 10, 10),  # after midnight: still this business date
            ):
                rows.append(
                    {
                        "Business_Date": day.date(),
                        "Day_of_Week": "Saturday",
                        "Day_Type": "Saturday",
                        "Mode": "Metro Trains",
                        "Station_Name": st,
                        "Arrival_Time_Scheduled": time,
                        "Departure_Time_Scheduled": time,
                        "Passenger_Boardings": board,
                        "Passenger_Alightings": alight,
                    }
                )
    return pd.DataFrame(rows)


def events_frame():
    events = pd.DataFrame(
        {
            "day": [pd.Timestamp("2024-05-04")],
            "start_min": [19 * 60],
            "end_min": [22 * 60],
        }
    )
    busy = pd.concat(
        [
            events,
            pd.DataFrame({"day": [pd.Timestamp("2024-05-18")], "end_min": [22 * 60]}),
        ]
    )
    return events, busy


def test_clock_minutes_puts_late_services_after_midnight():
    m = ts.clock_minutes(pd.Series(["22:30:00", "00:40:00", "05:10:00"]))
    assert m.tolist() == [1350, 1480, 310]


def test_extra_riders_and_shares_recover_a_known_surge():
    counts = ts.prepare(raw_counts(extra_a=500, extra_b=300), ["A", "B"], True)
    events, busy = events_frame()
    extra = ts.extra_riders(counts, events, busy, CFG)
    # Usual nights: the three other Saturdays; the busy one is left out.
    assert extra.loc[0, "n_usual"] == 3
    assert extra.loc[0, "out:A"] == 500 and extra.loc[0, "out:B"] == 300
    assert extra.loc[0, "in:A"] == 250 and extra.loc[0, "in:B"] == 150
    sh = ts.shares(extra, pd.Series([2000.0]), ["A", "B"])
    assert sh.loc[0, "train_out"] == pytest.approx(0.4)
    assert sh.loc[0, "split_out:A"] == pytest.approx(0.625)
    assert sh.loc[0, "train_in"] == pytest.approx(0.2)


def test_too_few_usual_nights_or_no_surge_is_unmeasured():
    counts = ts.prepare(raw_counts(), ["A", "B"], True)
    events, busy = events_frame()
    sh = ts.shares(
        ts.extra_riders(counts, events, busy, CFG), pd.Series([2000.0]), ["A", "B"]
    )
    assert np.isnan(sh.loc[0, "train_out"])  # no extra riders: unknown, not zero
    strict = ts.extra_riders(counts, events, busy, {**CFG, "min_usual_nights": 4})
    assert strict.loc[0, "n_usual"] == 3 and "out:A" not in strict.columns


def test_within_destination_shares_sum_to_one_per_access_point():
    from src.simulation import forecast_validate as fv
    from src.simulation import walkers

    routes = [
        walkers.Route("A", ["s1"], [0.0], 100.0),
        walkers.Route("A", ["s2"], [0.0], 150.0),
        walkers.Route("B", ["s3"], [0.0], 300.0),
    ]
    f = fv.within_destination(routes, beta=3.0)
    assert f[:2].sum() == pytest.approx(1.0) and f[2] == pytest.approx(1.0)
    assert f[0] > f[1]  # the shorter route to A carries more

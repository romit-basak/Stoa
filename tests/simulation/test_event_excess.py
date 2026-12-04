import numpy as np
import pandas as pd
import pytest

from src.simulation import event_excess as ee
from src.simulation import event_shape as es


def afl_csv(tmp_path):
    p = tmp_path / "afl.csv"
    p.write_text(
        "date,local_time,melbourne_time,attendance,venue,season\n"
        "2024-05-03,7:40 PM,7:40 PM,41000,Docklands,2024\n"
        "2024-05-03,7:10 PM,7:10 PM,60000,M.C.G.,2024\n"
        "2024-05-04,1:45 PM,1:45 PM,,Docklands,2024\n"
        "2024-05-05,3:20 PM,3:20 PM,30000,M.C.G.,2024\n"
        "2008-05-05,3:20 PM,3:20 PM,30000,M.C.G.,2008\n"
        "2024-05-06,3:20 PM,3:20 PM,30000,Gabba,2024\n"
    )
    return p


def test_games_keep_listed_venues_with_attendance_and_flag_clashes(tmp_path):
    g = ee.load_games(
        afl_csv(tmp_path), {"marvel": "Docklands", "mcg": "M.C.G."}, 2009, 3
    )
    assert len(g) == 3 and set(g["venue"]) == {"marvel", "mcg"}
    assert (g["end"] - g["start"] == pd.Timedelta(hours=3)).all()
    clash = ee.clashes(g, 3, 2)
    # The two games on 3 May overlap; the MCG game on 5 May doesn't.
    assert clash.tolist() == [True, True, False]
    days = ee.all_afl_days(afl_csv(tmp_path), ["Docklands"])
    assert pd.Timestamp("2024-05-04") in days  # no attendance, still a game day


def test_rows_cover_the_window_and_scoring_is_narrower(tmp_path):
    g = ee.load_games(afl_csv(tmp_path), {"marvel": "Docklands"}, 2009, 3)
    sensors = {"marvel": pd.DataFrame({"location_id": [1, 2]})}
    rows = ee.game_rows(g, sensors, 3, 2)
    hours = sorted(rows["hour"].unique())
    # 19:40 start: 16:00 to 00:00 (end 22:40 + 2 h -> 00:40, its hour 00:00).
    assert hours[0] == pd.Timestamp("2024-05-03 16:00")
    assert hours[-1] == pd.Timestamp("2024-05-04 00:00")
    assert len(rows) == 2 * len(hours)
    w = ee.scoring_window(rows, 2, 1)
    scored = sorted(rows.loc[w, "hour"].unique())
    assert scored[0] == pd.Timestamp("2024-05-03 17:00")
    assert scored[-1] == pd.Timestamp("2024-05-03 23:00")


def test_usual_count_is_the_median_of_the_nearest_quiet_same_weekdays():
    hour = pd.Timestamp("2024-05-03 20:00")
    idx, vals = [], []
    for k, v in zip(range(-5, 6), [50, 40, 30, 20, 10, 999, 11, 21, 31, 41, 51]):
        idx.append((7, hour + pd.Timedelta(days=7 * k)))
        vals.append(v)
    counts = pd.Series(vals, index=pd.MultiIndex.from_tuples(idx))
    rows = pd.DataFrame({"location_id": [7], "hour": [hour]})
    # Nearest four: -1 (10), +1 (11), -2 (20), +2 (21) -> median 15.5.
    u = ee.usual_counts(rows, counts, set(), 5, 4, 2)
    assert u.loc[0, "usual"] == pytest.approx(15.5) and u.loc[0, "n_usual"] == 4
    # A busy day one week before is skipped: then -2, +1, +2, -3.
    busy = {pd.Timestamp("2024-04-26")}
    u = ee.usual_counts(rows, counts, busy, 5, 4, 2)
    assert u.loc[0, "usual"] == pytest.approx(np.median([11, 20, 21, 30]))
    u = ee.usual_counts(rows, counts, set(), 5, 4, 20)
    assert np.isnan(u.loc[0, "usual"])


def test_prior_sums_the_minutes_of_each_hour_relative_to_the_start():
    prof = pd.DataFrame(
        {
            "location_id": [5] * 120,
            "minute": np.arange(-60, 60),
            "walkers": np.ones(120),
        }
    )
    rows = pd.DataFrame(
        {
            "venue": ["v", "v", "v"],
            "location_id": [5, 5, 6],
            "start": pd.Timestamp("2024-05-03 19:30"),
            "hour": pd.to_datetime(
                ["2024-05-03 19:00", "2024-05-03 20:00", "2024-05-03 19:00"]
            ),
        }
    )
    p = ee.prior_per_10k(rows, {"v": prof})
    # 19:00-20:00 is minutes -30..29: 60 walkers; 20:00-21:00 is 30..89: 30 within the
    # profile; sensor 6 has no walkers.
    assert p.tolist() == [60.0, 30.0, 0.0]


def test_features_carry_no_ids_or_dates_and_constraints_have_signs():
    rows = pd.DataFrame(
        {
            "hour": [pd.Timestamp("2024-05-04 19:00")],
            "start": [pd.Timestamp("2024-05-04 19:40")],
            "end": [pd.Timestamp("2024-05-04 22:40")],
            "crowd": [40000.0],
            "gate_dist_m": [300.0],
            "rain_mm": [0.0],
            "temperature_c": [12.0],
            "usual": [100.0],
            "met_reach_len_400": [5.0],
            ee.PRIOR: [3.0],
            "location_id": [9],
            "venue": ["marvel"],
        }
    )
    f = ee.feature_frame(rows, ["met_reach_len_400"])
    for bad in ("location_id", "venue", "hour", "start", "season", "month"):
        assert bad not in f.columns
    assert f.loc[0, "is_weekend"] == 1.0
    assert f.loc[0, "hrs_from_start"] == pytest.approx(-1 / 6)
    cols = ee.variant_columns("hybrid", ["met_reach_len_400"])
    signs = dict(zip(cols, ee.monotone(cols)))
    assert signs["log_crowd"] == 1 and signs[ee.PRIOR] == 1
    assert signs["gate_dist_m"] == -1 and signs["temperature_c"] == 0
    assert ee.PRIOR not in ee.variant_columns("learned", [])


def test_monotone_model_never_falls_with_the_crowd():
    rng = np.random.default_rng(0)
    n = 2000
    f = pd.DataFrame(
        {
            "log_crowd": rng.uniform(9, 11.5, n),
            "gate_dist_m": rng.uniform(0, 1000, n),
            ee.PRIOR: rng.uniform(0, 50, n),
        }
    )
    y = (f["log_crowd"] - 9) * 20 - f["gate_dist_m"] / 50 + rng.normal(0, 5, n)
    m = ee.fit_model(f, y.to_numpy(), {"n_estimators": 50, "num_leaves": 7}, 7)
    probe = pd.DataFrame(
        {
            "log_crowd": np.linspace(9, 11.5, 20),
            "gate_dist_m": 500.0,
            ee.PRIOR: 10.0,
        }
    )
    assert (np.diff(m.predict(probe)) >= -1e-9).all()


def test_beta_shapes_sum_to_one_and_departures_shift_with_distance():
    fcfg = {
        "arrival": {"shape": [3.0, 1.5], "late_share": 0.1, "late_minutes": 30},
        "departure": {"shape": [1.2, 3.0], "minutes": 60},
    }
    rel = np.arange(-30, 90, 5)
    near = es.beta_shares(rel, "depart", 0.0, fcfg, 120, 5)
    far = es.beta_shares(rel, "depart", 10.0, fcfg, 120, 5)
    assert near.sum() == pytest.approx(1.0) and far.sum() == pytest.approx(1.0)
    assert np.argmax(far) > np.argmax(near)
    arr = es.beta_shares(np.arange(-180, 90, 5), "arrive", 5.0, fcfg, 120, 5)
    assert arr.sum() == pytest.approx(1.0)
    m = es.shape_metrics(near, near, 5)
    assert m["distance"] == pytest.approx(0.0) and m["peak_offset_min"] == 0


def test_event_end_comes_from_listing_curfew_duration_or_assumption():
    events = {
        "events": [
            {
                "name": "A",
                "kind": "concert",
                "venue": "x",
                "start": "2026-11-27T18:00",
                "end": "2026-11-27T22:45",
            },
            {
                "name": "B",
                "kind": "concert",
                "venue": "y",
                "start": "2026-11-14T18:00",
                "end": None,
            },
            {
                "name": "C",
                "kind": "cricket",
                "venue": "z",
                "start": "2026-11-21T19:15",
                "end": None,
                "duration_h": 3.5,
            },
            {
                "name": "D",
                "kind": "concert",
                "venue": "w",
                "start": "2026-10-27T19:30",
                "end": None,
            },
        ]
    }
    cfg = {
        "assumed_hours": {"concert": 3.0},
        "venues": {
            "x": {"nights": ["2026-11-27"]},
            "y": {"nights": ["2026-11-14"], "curfew": "23:00"},
            "z": {"nights": ["2026-11-21"]},
            "w": {"nights": ["2026-10-27"]},
        },
    }
    n = es.event_nights(cfg, events).set_index("venue")
    assert n.loc["x", "end_source"] == "listed"
    assert n.loc["y", "end"] == pd.Timestamp("2026-11-14 23:00")
    assert n.loc["z", "end"] == pd.Timestamp("2026-11-21 22:45")
    assert (n.loc["w", "end_source"], n.loc["w", "end"]) == (
        "assumed",
        pd.Timestamp("2026-10-27 22:30"),
    )


def test_spread_keeps_each_hours_extra_and_follows_the_shape():
    shape = np.array([1.0, 3.0, 0.0, 0.0])
    extra = np.array([10.0, 30.0, 5.0, 15.0])
    hours = np.array([0, 0, 1, 1])
    out = es.spread(shape, extra, hours)
    assert out.tolist() == [10.0, 30.0, 10.0, 10.0]  # an empty hour is spread evenly
    whole = es.spread(shape, extra, np.zeros(4))
    assert whole.sum() == pytest.approx(60.0) and whole[1] == pytest.approx(45.0)

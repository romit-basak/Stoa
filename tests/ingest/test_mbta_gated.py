import datetime as dt

import pandas as pd

from src.ingest import mbta_gated as m

# Service date 2026-09-08 at local midnight (EDT), as the hosted table stores it (UTC ms).
SEP8 = int(pd.Timestamp("2026-09-08 04:00", tz="UTC").timestamp() * 1000)
# 2026-11-02 is after the clocks went back (EST, UTC-5).
NOV2 = int(pd.Timestamp("2026-11-02 05:00", tz="UTC").timestamp() * 1000)


def row(oid, date, period, entries, station="Ruggles"):
    return {
        "service_date": date,
        "time_period": period,
        "stop_id": "place-rugg",
        "station_name": station,
        "route_or_line": "Orange Line",
        "gated_entries": entries,
        "ObjectId": oid,
    }


def test_tidy_places_periods_on_the_local_clock():
    out = m.tidy(
        [
            row(1, SEP8, "(16:00:00)", "120"),
            row(2, SEP8, "(01:30:00)", "7"),  # after midnight: the next morning
            row(3, NOV2, "(08:30:00)", "300"),
        ]
    )
    got = dict(zip(out["period_start_local"].astype(str), out["gated_entries"]))
    assert got == {
        "2026-09-08 16:00:00": 120,
        "2026-09-09 01:30:00": 7,
        "2026-11-02 08:30:00": 300,
    }
    assert set(out["service_date"]) == {dt.date(2026, 9, 8), dt.date(2026, 11, 2)}


def test_tidy_keeps_the_later_load_of_a_period():
    out = m.tidy([row(5, SEP8, "(08:30:00)", "122"), row(9, SEP8, "(08:30:00)", "123")])
    assert list(out["gated_entries"]) == [123]


def test_fetch_rows_pages_by_object_id():
    data = [row(i, SEP8, "(16:00:00)", "1") for i in range(1, 6)]
    seen = []

    def get(url, params):
        seen.append(params["where"])
        last = int(params["where"].rsplit(">", 1)[1])
        page = [r for r in data if r["ObjectId"] > last][: params["resultRecordCount"]]
        return {"features": [{"attributes": r} for r in page]}

    rows = m.fetch_rows("http://x", "station_name = 'Ruggles'", 2, get=get, pause_s=0)
    assert [r["ObjectId"] for r in rows] == [1, 2, 3, 4, 5]
    assert len(seen) == 4  # three pages and an empty one


def test_where_clause_ends_after_the_last_service_date():
    w = m.where_clause(["Ruggles", "O'Neill"], "2026-08-01", "2026-10-31")
    assert "'O''Neill'" in w and "service_date < DATE '2026-11-01'" in w

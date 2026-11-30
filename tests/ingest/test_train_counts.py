# ruff: noqa: E501  (a verbatim CSV sample)
import hashlib
import io

import pytest
import requests

from src.ingest.train_counts import ResumingStream, read_filtered

CSV = b"""Business_Date,Day_of_Week,Day_Type,Mode,Train_Number,Line_Name,Group,Direction,Origin_Station,Destination_Station,Station_Name,Station_Latitude,Station_Longitude,Station_Chainage,Stop_Sequence_Number,Arrival_Time_Scheduled,Departure_Time_Scheduled,Passenger_Boardings,Passenger_Alightings,Passenger_Arrival_Load,Passenger_Departure_Load
2024-07-06,Saturday,Saturday,Metro Trains,0123,Werribee,Werribee,D,Flinders Street,Werribee,Southern Cross,-37.818,144.952,1000,2,22:41:00,22:42:00,350,10,40,380
2024-07-06,Saturday,Saturday,Metro Trains,0123,Werribee,Werribee,D,Flinders Street,Werribee,Footscray,-37.801,144.903,5000,4,22:49:00,22:50:00,0,60,380,320
2024-07-06,Saturday,Saturday,V/Line,8001,Geelong,Geelong,D,Southern Cross,Geelong,Southern Cross,-37.818,144.952,0,1,22:50:00,22:50:00,200,0,0,200
"""


def test_read_filtered_keeps_only_listed_stations():
    rows = read_filtered(io.BytesIO(CSV), ["Southern Cross"], chunksize=1)
    assert list(rows["Station_Name"]) == ["Southern Cross", "Southern Cross"]
    assert rows["Passenger_Boardings"].sum() == 550
    assert rows["Train_Number"].iloc[0] == "0123"  # leading zero kept
    assert str(rows["Business_Date"].iloc[0]) == "2024-07-06"


class FakeResponse:
    def __init__(self, data, status, break_after=None):
        self.status_code = status
        self.headers = {"Content-Length": str(len(data)), "ETag": '"v1"'}
        self.raw = FakeRaw(data, break_after)

    def close(self):
        pass


class FakeRaw:
    def __init__(self, data, break_after):
        self.buf = io.BytesIO(data)
        self.break_after = break_after

    def read(self, n=-1):
        if self.break_after is not None and self.buf.tell() >= self.break_after:
            raise OSError("connection reset")
        if self.break_after is not None and n > 0:
            n = min(n, self.break_after - self.buf.tell())
        return self.buf.read(n)


def test_resuming_stream_picks_up_after_a_dropped_connection():
    calls = []

    def opener(url, headers):
        calls.append(headers)
        if not headers:
            return FakeResponse(CSV, 200, break_after=500)
        start = int(headers["Range"].split("=")[1].rstrip("-"))
        assert headers["If-Range"] == '"v1"'
        return FakeResponse(CSV[start:], 206)

    stream = ResumingStream("https://x/f.csv", backoff=0, opener=opener)
    rows = read_filtered(stream, ["Southern Cross"], chunksize=1)
    assert len(rows) == 2
    assert stream.bytes == len(CSV) and stream.resumes == 1
    assert stream.sha.hexdigest() == hashlib.sha256(CSV).hexdigest()
    assert calls[1]["Range"] == "bytes=500-"


def test_resuming_stream_refuses_a_changed_file():
    def opener(url, headers):
        if not headers:
            return FakeResponse(CSV, 200, break_after=500)
        return FakeResponse(CSV, 200)  # If-Range failed: the server sent the whole file

    stream = ResumingStream("https://x/f.csv", backoff=0, opener=opener)
    with pytest.raises(requests.HTTPError):
        read_filtered(stream, ["Southern Cross"], chunksize=1)


def test_year_urls_reads_financial_years_from_the_listing(monkeypatch):
    from src.ingest import train_counts

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "result": {
                    "resources": [
                        {
                            "name": "Train Service Passenger Counts - FY - 2023-24",
                            "url": "https://x/a_2023_2024.csv",
                        },
                        {
                            "name": "Train Service Passenger Counts - Model v2 - ARCHIVE",
                            "url": "https://x/b.zip",
                        },
                    ]
                }
            }

    monkeypatch.setattr(train_counts.requests, "get", lambda *a, **k: Response())
    assert train_counts.year_urls("https://x/api") == {
        "2023-24": "https://x/a_2023_2024.csv"
    }

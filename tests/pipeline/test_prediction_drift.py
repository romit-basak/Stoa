"""The prediction-drift check on fake log entries (no Cloud Logging, no email)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest

from src.pipeline import prediction_drift as pd_

TODAY = date(2026, 12, 3)
END = datetime(2026, 12, 3, tzinfo=UTC)
N_BINS = 22


def hist(center: int, rows: int) -> list[int]:
    """`rows` predictions spread over the bins around `center`."""
    shares = np.exp(-0.5 * ((np.arange(N_BINS) - center) / 2.0) ** 2)
    counts = np.floor(shares / shares.sum() * rows).astype(int)
    counts[center] += rows - counts.sum()
    return counts.tolist()


def entry(
    days_ago: float,
    center: int = 8,
    rows: int = 200,
    release: str = "rel-a",
    variant: str = "rich",
    edited: bool = False,
    low: float = 0.0,
    end: datetime = END,
) -> dict:
    t = end - timedelta(days=days_ago)
    return {
        "timestamp": t.isoformat(),
        "jsonPayload": {
            "message": "prediction_summary",
            "endpoint": "/predict",
            "site": "melbourne",
            "variant": variant,
            "release": release,
            "rows": rows,
            "edited": edited,
            "hist": hist(center, rows),
            "hist_low": low,
            "hist_high": 11.0,
            "hist_width": 0.5,
            "mean_log_pred": center * 0.5 + 0.25,
        },
    }


def steady(
    center_now: int = 8, release_now: str = "rel-a", end: datetime = END, **kw
) -> list[dict]:
    """Four records a day for 35 days: the reference at bin 8, the window at `center_now`."""
    out = []
    for d in range(35):
        for k in range(4):
            ago = d + k / 4 + 0.01
            recent = ago < 7
            out.append(
                entry(
                    ago,
                    center=center_now if recent else 8,
                    release=release_now if recent else "rel-a",
                    end=end,
                    **kw,
                )
            )
    return out


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Config pointing the report at tmp_path, and a record of emails sent."""
    cfg = pd_.config()
    cfg["reports_dir"] = str(tmp_path / "{site}")
    monkeypatch.setattr(pd_, "config", lambda: cfg)
    monkeypatch.setattr(pd_, "REPO_ROOT", tmp_path)
    sent: list[tuple[str, str]] = []
    from src.pipeline import alerts

    monkeypatch.setattr(
        alerts, "send_email", lambda subj, body, what="": sent.append((subj, body))
    )
    report = tmp_path / cfg["site"] / cfg["prediction_drift"]["report"]
    return cfg, sent, report


def fake(entries):
    calls = []

    def fetch(project, filter_, max_entries):
        calls.append((project, filter_))
        return entries

    fetch.calls = calls
    return fetch


def test_the_filter_reads_only_the_services_summaries_in_the_35_days(setup):
    f = fake([])
    pd_.run(dry_run=True, today=TODAY, fetch=f)
    [(project, flt)] = f.calls
    assert project == "stoa-511822"
    assert 'resource.labels.service_name="stoa-api"' in flt
    assert 'jsonPayload.message="prediction_summary"' in flt
    assert 'timestamp>="2026-10-29T00:00:00+00:00"' in flt
    assert 'timestamp<"2026-12-03T00:00:00+00:00"' in flt


def test_no_drift_when_the_predictions_look_the_same(setup):
    _, sent, report = setup
    d = pd_.run(today=TODAY, fetch=fake(steady()))
    [r] = d.results
    assert r.key == "melbourne/rich" and r.release == "rel-a"
    assert r.psi is not None and r.psi < 0.05 and not r.drifted
    assert r.rows_current == 7 * 4 * 200 and r.rows_reference == 28 * 4 * 200
    assert not d.alert and d.reason == "no prediction drift"
    assert d.window == ["2026-11-26", "2026-12-02"]
    assert d.reference == ["2026-10-29", "2026-11-25"]
    assert sent == [] and json.loads(report.read_text())["alerted_on"] is None


def test_a_shift_sends_one_alert_and_never_asks_for_a_retrain(setup, monkeypatch):
    _, sent, report = setup
    import src.models.flow.retrain_trigger as rt

    monkeypatch.setattr(
        rt,
        "request",
        lambda *a, **k: pytest.fail("prediction drift asked for a retrain"),
    )
    d = pd_.run(today=TODAY, fetch=fake(steady(center_now=13)))
    [r] = d.results
    assert r.drifted and r.psi > 0.25
    assert r.mean_log_current > r.mean_log_reference
    assert d.alert and "no retrain" in d.reason
    [(subject, body)] = sent
    assert "prediction drift" in subject and "No retrain" in body
    saved = json.loads(report.read_text())
    assert saved["alerted_on"] == str(TODAY) and saved["results"][0]["drifted"]


def test_the_alert_is_throttled(setup):
    _, sent, report = setup

    def on(day):
        end = datetime(day.year, day.month, day.day, tzinfo=UTC)
        return pd_.run(today=day, fetch=fake(steady(center_now=13, end=end)))

    on(TODAY)
    later = on(TODAY + timedelta(days=3))
    assert not later.alert and f"alerted on {TODAY}" in later.reason
    assert len(sent) == 1
    # The throttle remembers the first alert, so it lifts a week after it.
    assert json.loads(report.read_text())["alerted_on"] == str(TODAY)
    again = on(TODAY + timedelta(days=7))
    assert again.alert and len(sent) == 2


def test_too_few_rows_gives_no_score(setup):
    _, sent, _ = setup
    few = [entry(1.0, center=13), entry(10.0), entry(20.0)]
    d = pd_.run(today=TODAY, fetch=fake(few))
    [r] = d.results
    assert r.psi is None and not r.drifted and "too few predictions" in r.reason
    assert not d.alert and d.reason == "not enough predictions to compare"
    assert sent == []


def test_a_new_release_resets_the_reference(setup):
    _, sent, _ = setup
    # A new release went live 5 days ago with different predictions: its reference is empty,
    # so no score, where comparing across releases would have alerted.
    entries = [e for e in steady(center_now=13, release_now="rel-b")]
    for e in entries:
        ago = (END - datetime.fromisoformat(e["timestamp"])).total_seconds() / 86400
        if 5 <= ago < 7:
            e["jsonPayload"]["release"] = "rel-a"
    d = pd_.run(dry_run=True, today=TODAY, fetch=fake(entries))
    [r] = d.results
    assert r.release == "rel-b" and r.rows_reference == 0
    assert r.psi is None and "replaced an earlier one" in r.reason
    assert not d.alert and sent == []


def test_a_release_live_through_both_windows_is_compared(setup):
    d = pd_.run(dry_run=True, today=TODAY, fetch=fake(steady(release_now="rel-a")))
    assert d.results[0].psi is not None


def test_edited_runs_and_other_bins_are_left_out(setup):
    base = steady()
    extra = [entry(1.0, center=20, rows=5000, edited=True) for _ in range(50)]
    extra += [entry(1.0, center=20, rows=5000, low=1.0) for _ in range(50)]
    d = pd_.run(dry_run=True, today=TODAY, fetch=fake(base + extra))
    [r] = d.results
    assert r.rows_current == 7 * 4 * 200 and not r.drifted


def test_variants_are_scored_separately(setup):
    entries = steady() + steady(center_now=13, variant="portable")
    d = pd_.run(dry_run=True, today=TODAY, fetch=fake(entries))
    by = {r.key: r for r in d.results}
    assert not by["melbourne/rich"].drifted and by["melbourne/portable"].drifted
    assert d.alert and "melbourne/portable" in d.reason


def test_a_dry_run_writes_nothing_and_sends_nothing(setup):
    _, sent, report = setup
    d = pd_.run(dry_run=True, today=TODAY, fetch=fake(steady(center_now=13)))
    assert d.alert and sent == [] and not report.exists()


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, pages):
        self.pages, self.bodies = pages, []

    def post(self, url, json, timeout):
        self.bodies.append(dict(json))
        return self.pages.pop(0)


def test_fetch_follows_pages_and_refusal_means_no_access():
    s = FakeSession(
        [
            FakeResponse(200, {"entries": [{"a": 1}], "nextPageToken": "t"}),
            FakeResponse(200, {"entries": [{"a": 2}]}),
        ]
    )
    assert pd_.fetch_entries("p", "f", 100, session=s) == [{"a": 1}, {"a": 2}]
    assert s.bodies[0]["resourceNames"] == ["projects/p"]
    assert s.bodies[1]["pageToken"] == "t"
    with pytest.raises(pd_.NoAccess, match="logging.viewer"):
        pd_.fetch_entries("p", "f", 100, session=FakeSession([FakeResponse(403, {})]))


def test_no_access_exits_99_so_airflow_skips(monkeypatch):
    def refuse(**kw):
        raise pd_.NoAccess("no Google credentials")

    monkeypatch.setattr(pd_, "run", refuse)
    monkeypatch.setattr("sys.argv", ["prediction_drift"])
    with pytest.raises(SystemExit) as e:
        pd_.main()
    assert e.value.code == pd_.SKIP_EXIT_CODE

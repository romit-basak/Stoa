import pandas as pd
import pytest

from src.models.flow.retrain_trigger import decide, fresh_requests, request

NOW = pd.Timestamp("2026-12-07 01:00", tz="UTC")
DAY = pd.Timedelta(days=1)


def test_two_monitors_asking_on_one_night_start_one_retrain(tmp_path):
    request("drift", "temperature drifted", tmp_path, NOW)
    request("decay", "rich decayed two weeks running", tmp_path, NOW)
    reason, why = decide(fresh_requests(tmp_path, NOW, 24), [None, None], NOW, 14)
    assert reason == "decay"  # a decay run may use the registry's recent-window check
    assert "temperature drifted" in why and "rich decayed" in why


def test_old_requests_are_already_decided(tmp_path):
    request("decay", "last week", tmp_path, NOW - 7 * DAY)
    assert fresh_requests(tmp_path, NOW, 24) == []
    assert decide([], [None], NOW, 14) == (None, "no monitor asked for a retrain")


def test_the_cooldown_counts_training_runs_and_earlier_triggers(tmp_path):
    request("drift", "drift", tmp_path, NOW)
    asked = fresh_requests(tmp_path, NOW, 24)
    for started in ([NOW - 3 * DAY, None], [None, NOW - 3 * DAY]):
        reason, why = decide(asked, started, NOW, 14)
        assert reason is None and "cooldown" in why
    assert decide(asked, [NOW - 30 * DAY, NOW - 20 * DAY], NOW, 14)[0] == "drift"


def test_only_known_monitors_can_ask(tmp_path):
    with pytest.raises(ValueError, match="unknown source"):
        request("hunch", "", tmp_path, NOW)

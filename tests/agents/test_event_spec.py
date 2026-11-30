from datetime import date

import pytest
from pydantic import ValidationError

from src.agents.event_spec import EventSpec, gates_open_time, missing, resolve_date

TEXT = "Saturday's game at Marvel, 7:25pm start, gates open 90 minutes before. Expect a sellout."


def spec(**fields) -> dict:
    return {k: v for k, v in fields.items()}


def test_a_value_the_text_doesnt_contain_is_refused():
    data = spec(
        start={"value": "19:25", "source": "user_text", "evidence": "7:30pm start"}
    )
    with pytest.raises(ValidationError, match="not in the user's text"):
        EventSpec.model_validate(data, context={"text": TEXT})


def test_evidence_matches_despite_case_spacing_and_curly_quotes():
    data = spec(
        start={"value": "19:25", "source": "user_text", "evidence": "7:25PM   start"},
        date={
            "value": "Saturday",
            "source": "user_text",
            "evidence": "Saturday’s game",
        },
    )
    s = EventSpec.model_validate(data, context={"text": TEXT})
    assert s.date.value == "saturday"


def test_a_default_needs_no_span_of_the_text():
    data = spec(
        end={"value": "22:30", "source": "default", "evidence": "afl_duration_default"}
    )
    assert EventSpec.model_validate(data, context={"text": TEXT}).end.value == "22:30"


def test_empty_evidence_is_refused():
    data = spec(start={"value": "19:25", "source": "user_text", "evidence": " "})
    with pytest.raises(ValidationError):
        EventSpec.model_validate(data, context={"text": TEXT})


@pytest.mark.parametrize("bad", ["7:25", "25:00", "19.25"])
def test_times_must_be_24_hour_hh_mm(bad):
    with pytest.raises(ValidationError):
        EventSpec.model_validate(
            spec(start={"value": bad, "source": "user_text", "evidence": "start"})
        )


def test_missing_lists_required_fields_and_relative_gates_open_counts():
    s = EventSpec.model_validate(
        spec(
            start={"value": "19:25", "source": "user_text", "evidence": "7:25pm start"},
            gates_open_minutes_before={
                "value": 90,
                "source": "user_text",
                "evidence": "90 minutes before",
            },
        ),
        context={"text": TEXT},
    )
    assert missing(s) == ["kind", "venue", "date", "end", "expected_crowd", "gates"]
    assert gates_open_time(s) == "17:55"  # code does the arithmetic, not the model


def test_weekdays_resolve_to_the_next_occurrence_today_included():
    thursday = date(2026, 11, 26)
    assert resolve_date("saturday", thursday) == date(2026, 11, 28)
    assert resolve_date("thursday", thursday) == thursday
    assert resolve_date("tomorrow", thursday) == date(2026, 11, 27)
    assert resolve_date("2026-12-05", thursday) == date(2026, 12, 5)

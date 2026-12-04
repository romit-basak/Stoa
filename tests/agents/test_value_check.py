import datetime as dt

from src.agents import value_check as vc
from src.agents.event_spec import EventExtraction


def extraction(text: str, **fields) -> EventExtraction:
    return EventExtraction.model_validate(fields, context={"text": text})


def sourced(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def test_numbers_and_times_in_words_are_found():
    assert 85000 in vc.numbers_in("around eighty-five thousand people")
    assert 60000 in vc.numbers_in("Expect 60k.")
    assert 87043 in vc.numbers_in("expecting 87,043")
    assert (19, 45) in vc.times_in("seven forty-five in the evening")
    assert (12, 0) in vc.times_in("from noon")
    assert (14, 10) in vc.times_in("Kick-off 2:10 pm") and (2, 10) not in vc.times_in(
        "2:10 pm"
    )
    assert 90 in vc.minutes_in("an hour and a half before")
    assert vc.shares_in("Half by train, a quarter by tram") >= {0.5, 0.25}


def test_values_written_in_the_evidence_pass():
    text = "Saturday's game at Marvel, 7:25pm start, gates open 90 minutes before. 40% by train."
    ex = extraction(
        text,
        start=sourced("19:25", "7:25pm start"),
        gates_open=sourced(
            {"minutes": 90, "direction": "before", "anchor": "start"},
            "gates open 90 minutes before",
        ),
        arrival_modes=sourced({"train": 0.4}, "40% by train"),
        date=sourced({"day": "weekday", "weekday": "saturday"}, "Saturday"),
    )
    assert vc.unsupported(ex) == {}


def test_a_time_converted_from_utc_is_unsupported():
    # The eval's hard case: the model turned "10:00 UTC" into Melbourne time.
    text = "Kick-off is 10:00 UTC at Marvel."
    ex = extraction(text, start=sourced("21:00", "10:00 UTC"))
    assert list(vc.unsupported(ex)) == ["start"]


def test_a_share_worked_out_by_subtraction_is_unsupported():
    text = "About 30% by train and the rest by tram."
    ex = extraction(
        text, arrival_modes=sourced({"train": 0.3, "tram": 0.7}, text.rstrip("."))
    )
    bad = vc.unsupported(ex)
    assert list(bad) == ["arrival_modes"] and "tram 0.7" in bad["arrival_modes"][0]


def test_value_problems_name_the_field():
    text = "AFL at Marvel on Saturday 22 August."
    ex = extraction(
        text, date=sourced(dt.date(2026, 8, 22).isoformat(), "Saturday 22 August")
    )
    assert vc.value_problems(ex)[0].startswith("date: '2026-08-22'")

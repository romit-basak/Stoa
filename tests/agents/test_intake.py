import datetime as dt
import json

import pytest

from src.agents.event_spec import EventSpec, with_defaults
from src.agents.intake import ModelUnavailable, extract, questions

TEXT = "Saturday's game at Marvel, 7:25pm start, gates open 90 minutes before. Expect a sellout."
GOOD = {
    "venue": {
        "source": "user_text",
        "evidence": "Marvel",
        "value": {"mention": "Marvel", "kind": "venue"},
    },
    "start": {"source": "user_text", "evidence": "7:25pm start", "value": "19:25"},
}
INVENTED = {"start": {"source": "user_text", "evidence": "7:30pm", "value": "19:30"}}


class Fake:
    """Answers in turn, recording each prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a if isinstance(a, str) else json.dumps(a)


def test_a_good_answer_is_used_with_one_call():
    fake = Fake(GOOD)
    spec = extract(TEXT, fake, 2000)
    assert spec.start.value == dt.time(19, 25) and len(fake.prompts) == 1
    assert "<planner_text>\n" + TEXT in fake.prompts[0]


def test_a_refused_answer_is_retried_once_with_the_reason():
    fake = Fake(INVENTED, GOOD)
    assert extract(TEXT, fake, 2000).start.value == dt.time(19, 25)
    assert "not in the user's text" in fake.prompts[1]


@pytest.mark.parametrize(
    "first,second",
    [
        (INVENTED, INVENTED),
        ("not json", "{"),
        # Only code may fill defaults: a model writing "default" would skip the evidence check.
        ({"end": {"source": "default", "evidence": "x", "value": "22:00"}}, INVENTED),
    ],
)
def test_two_refused_answers_fall_back_to_the_form(first, second):
    fake = Fake(first, second)
    assert extract(TEXT, fake, 2000) is None
    assert len(fake.prompts) == 2


def test_a_failed_call_falls_back_to_the_form_without_retrying():
    fake = Fake(ModelUnavailable("timed out"), GOOD)
    assert extract(TEXT, fake, 2000) is None and len(fake.prompts) == 1


def test_text_over_the_limit_is_refused_before_any_call():
    fake = Fake(GOOD)
    with pytest.raises(ValueError, match="limit"):
        extract("x" * 2001, fake, 2000)
    assert fake.prompts == []


def test_questions_ask_for_missing_fields_and_leave_places_to_the_map():
    spec = with_defaults(
        EventSpec.from_extraction(extract(TEXT, Fake(GOOD), 2000), "melbourne", TEXT)
    )
    qs = questions(spec)
    # The kind is optional; crowd size, gates and arrival modes are asked for.
    assert qs[0] == "What day is it?" and len(qs) == 6
    assert not any("What kind of event" in q for q in qs)
    assert any("arrive" in q for q in qs)
    # The venue was given: it's confirmed on the map, not asked for.
    assert not any("Which venue" in q for q in qs)


def test_a_known_kind_gives_a_labelled_default_end_instead_of_a_question():
    kind = {"kind": {"source": "user_text", "evidence": "game", "value": "afl"}}
    spec = with_defaults(
        EventSpec.from_extraction(
            extract(TEXT, Fake(GOOD | kind), 2000), "melbourne", TEXT
        )
    )
    assert spec.end.source == "default"
    assert "What time does it finish?" not in questions(spec)


UTC = "Kick-off is 10:00 UTC at Marvel."
CONVERTED = {
    "start": {"source": "user_text", "evidence": "10:00 UTC", "value": "21:00"}
}
VENUE = {
    "venue": {
        "source": "user_text",
        "evidence": "Marvel",
        "value": {"mention": "Marvel", "kind": "venue"},
    }
}


def test_a_value_not_in_its_evidence_is_sent_back_with_the_reason():
    fake = Fake(VENUE | CONVERTED, VENUE)
    caught = []
    ex = extract(UTC, fake, 2000, caught)
    assert ex.start is None and ex.venue is not None
    assert "never convert" in fake.prompts[1] and "'21:00'" in fake.prompts[1]
    assert caught and caught[0].startswith("start:")


def test_a_value_still_unsupported_after_the_retry_is_dropped_and_asked_for():
    fake = Fake(VENUE | CONVERTED, VENUE | CONVERTED)
    ex = extract(UTC, fake, 2000)
    assert ex is not None and ex.start is None and ex.venue is not None
    spec = with_defaults(EventSpec.from_extraction(ex, "melbourne", UTC))
    assert "What time does it start?" in questions(spec)


def test_a_failed_retry_keeps_the_answer_without_the_unsupported_value():
    fake = Fake(VENUE | CONVERTED, ModelUnavailable("timeout"))
    ex = extract(UTC, fake, 2000)
    assert ex is not None and ex.start is None and ex.venue is not None

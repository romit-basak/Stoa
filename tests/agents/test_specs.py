"""The event and adjustment specs: sources, evidence spans, and what the model can't set."""

import datetime as dt
import json

import pytest
from pydantic import ValidationError

from src.agents.adjustment_spec import (
    AdjustmentExtraction,
    AdjustmentSpec,
    EffectTableMissing,
)
from src.agents.event_spec import (
    EventExtraction,
    EventSpec,
    RelativeDate,
    default_arrival_modes,
    missing,
    resolve_date,
    resolve_times,
    with_defaults,
)
from src.agents.fields import Source, Sourced, text_only_schema
from src.agents.places import ConfirmedPlace

TEXT = (
    "We've got a sold-out concert at Marvel Stadium on 12 December, starting at 7:30pm. "
    "Gates open 90 minutes before. Gate 3 on Bourke Street will be closed, "
    "and about 30% of people come by train."
)


def u(value, evidence):
    return {"value": value, "source": "user_text", "evidence": evidence}


def extraction(**fields):
    base = {
        "kind": u("concert", "concert"),
        "venue": u({"mention": "Marvel Stadium", "kind": "venue"}, "Marvel Stadium"),
        "date": u("2026-12-12", "12 December"),
        "start": u("19:30", "starting at 7:30pm"),
        "gates_open": u(
            {"minutes": 90, "direction": "before", "anchor": "start"},
            "Gates open 90 minutes before",
        ),
        "expected_crowd": u("sellout", "sold-out"),
        "closures": [
            u(
                {"mention": "Gate 3 on Bourke Street", "kind": "gate"},
                "gate 3 on bourke street will be closed",
            )
        ],
        "arrival_modes": u({"train": 0.3}, "about 30% of people come by train"),
    }
    base.update(fields)
    return EventExtraction.model_validate(base, context={"text": TEXT})


def test_valid_extraction_round_trips_through_json():
    ex = extraction()
    again = EventExtraction.model_validate_json(
        ex.model_dump_json(), context={"text": TEXT}
    )
    assert again == ex
    assert ex.date.value == dt.date(2026, 12, 12)


def test_invented_value_fails_the_evidence_check():
    with pytest.raises(ValidationError, match="not in the user's text"):
        extraction(expected_crowd=u(45000, "45,000 people"))


def test_evidence_check_ignores_case_whitespace_and_curly_quotes():
    ex = extraction(kind=u("concert", "We’ve  got a SOLD-OUT concert"))
    assert ex.kind.value == "concert"


def test_extraction_needs_the_users_text():
    with pytest.raises(ValidationError, match="needs the user's text"):
        EventExtraction.model_validate({"kind": u("concert", "concert")})


def test_the_model_can_only_claim_the_users_text_as_a_source():
    for source in ("default", "public_data", "map"):
        with pytest.raises(ValidationError, match="source must be user_text"):
            extraction(kind={"value": "concert", "source": source, "evidence": "x"})
    with pytest.raises(ValidationError, match="source must be user_text"):
        extraction(
            gates=[
                {
                    "value": {"mention": "Gate 3", "kind": "gate"},
                    "source": "map",
                    "evidence": "picked",
                }
            ]
        )


def test_code_filled_values_skip_the_span_check_but_need_evidence():
    v = Sourced[str](value="concert", source=Source.DEFAULT, evidence="a default")
    assert v.source == Source.DEFAULT
    with pytest.raises(ValidationError, match="blank"):
        Sourced[str](value="concert", source=Source.DEFAULT, evidence=" ")


def test_times_are_local_clock_times_not_utc():
    with pytest.raises(ValidationError, match="without a UTC offset"):
        extraction(start=u("08:25:00Z", "7:25pm start"))
    with pytest.raises(ValidationError, match="without a UTC offset"):
        extraction(start=u("19:25+11:00", "7:25pm start"))


def test_the_schema_given_to_the_model_offers_only_user_text_and_known_kinds():
    schema = text_only_schema(EventExtraction.model_json_schema())
    assert schema["$defs"]["Source"]["enum"] == ["user_text"]
    assert set(Source) - {Source.USER_TEXT}  # the stored specs keep every source
    text = json.dumps(schema)
    assert '"concert"' in text and '"afl"' in text  # kind is an enum, not free text
    adj = text_only_schema(AdjustmentExtraction.model_json_schema())
    assert adj["$defs"]["Source"]["enum"] == ["user_text"]


def test_model_cannot_set_site_coordinates_or_confirmations():
    with pytest.raises(ValidationError, match="Extra inputs"):
        extraction(site=u("melbourne", "Marvel"))
    with pytest.raises(ValidationError, match="Extra inputs"):
        extraction(
            venue=u({"mention": "Marvel Stadium", "lat": -37.8}, "Marvel Stadium")
        )
    with pytest.raises(ValidationError, match="Extra inputs"):
        extraction(
            venue=u(
                {"query": {"mention": "Marvel Stadium"}, "confirmed": {"label": "x"}},
                "Marvel Stadium",
            )
        )


def test_json_schema_for_the_model_has_no_fields_it_must_not_fill():
    schema = json.dumps(EventExtraction.model_json_schema())
    for word in ("site", "confirmed", "segment_ids", "osm"):
        assert f'"{word}"' not in schema
    adj = json.dumps(AdjustmentExtraction.model_json_schema())
    assert '"strength"' not in adj and '"effect"' not in adj


def test_unknown_kind_and_bad_shares_are_rejected():
    with pytest.raises(ValidationError, match="Input should be"):
        extraction(kind=u("rodeo", "concert"))
    with pytest.raises(ValidationError, match="more than 1"):
        extraction(arrival_modes=u({"train": 0.7, "tram": 0.5}, "come by train"))


def test_relations_need_anchors():
    with pytest.raises(ValidationError, match="needs an anchor"):
        extraction(
            venue=u({"mention": "Marvel Stadium", "relation": "north_of"}, "Marvel")
        )


def test_start_cannot_be_relative():
    with pytest.raises(ValidationError, match="start can't be relative"):
        extraction(
            start=u(
                {"minutes": 30, "direction": "after", "anchor": "end"},
                "starting at 7:30pm",
            )
        )


def spec():
    return EventSpec.from_extraction(extraction(), site="melbourne", text=TEXT)


def test_spec_takes_site_from_the_map_and_checks_evidence_again():
    s = spec()
    assert s.site.source == Source.MAP
    with pytest.raises(ValidationError, match="not in the user's text"):
        EventSpec.model_validate(s.model_dump() | {"text": "something else entirely"})
    with pytest.raises(ValidationError, match="comes from the map"):
        EventSpec.model_validate(s.model_dump() | {"site": u("melbourne", "Marvel")})


def test_missing_lists_absent_fields_and_unconfirmed_places():
    s = spec()
    gaps = missing(s)
    assert "end" in gaps and "gates" in gaps
    assert "venue: confirm on the map" in gaps
    assert "closures[0]: confirm on the map" in gaps
    s = s.confirm("venue", ConfirmedPlace(label="Marvel Stadium", osm="way/22971441"))
    s = s.confirm("closures", ConfirmedPlace(label="Gate 3", segment_ids=("1-0",)))
    gaps = missing(s)
    assert not any("confirm" in g for g in gaps)


def test_kind_is_optional_and_without_it_the_end_is_asked_for():
    s = EventSpec.from_extraction(
        extraction(kind=None, arrival_modes=None), site="melbourne", text=TEXT
    )
    gaps = missing(s)
    assert "kind" not in gaps
    assert "arrival_modes" in gaps and "expected_crowd" not in gaps
    assert with_defaults(s).end is None  # no kind, so no default length: ask


def test_arrival_default_is_labelled_and_only_used_when_configured():
    s = EventSpec.from_extraction(
        extraction(arrival_modes=None), site="melbourne", text=TEXT
    )
    assert default_arrival_modes(s).arrival_modes is None  # none sourced yet
    table = {"melbourne": {"source": "a survey", "shares": {"train": 0.5, "walk": 0.2}}}
    filled = default_arrival_modes(s, table)
    assert filled.arrival_modes.source == Source.DEFAULT
    assert "a survey" in filled.arrival_modes.evidence
    assert default_arrival_modes(spec(), table).arrival_modes.value == {"train": 0.3}


def test_confirmed_place_needs_a_location():
    with pytest.raises(ValidationError, match="needs an OSM object"):
        ConfirmedPlace(label="Gate 3")


def test_default_end_is_labelled_and_times_resolve_in_code():
    s = with_defaults(spec())
    assert s.end.source == Source.DEFAULT
    assert "default_hours.concert" in s.end.evidence
    t = resolve_times(s, today=dt.date(2026, 11, 29))
    assert t["start"] == dt.datetime(2026, 12, 12, 19, 30)
    assert t["gates_open"] == dt.datetime(2026, 12, 12, 18, 0)
    assert t["end"] == dt.datetime(2026, 12, 12, 22, 30)  # concert default: 3 h


def test_absolute_end_before_start_crosses_midnight():
    text = TEXT + " It finishes at 12:30am."
    ex = EventExtraction.model_validate(
        extraction().model_dump(mode="json")
        | {"end": u("00:30", "finishes at 12:30am")},
        context={"text": text},
    )
    s = EventSpec.from_extraction(ex, site="melbourne", text=text)
    assert resolve_times(s, dt.date(2026, 11, 29))["end"] == dt.datetime(
        2026, 12, 13, 0, 30
    )


def test_relative_dates_resolve_from_today():
    today = dt.date(2026, 11, 29)  # a Sunday
    assert resolve_date(RelativeDate(day="tomorrow"), today) == dt.date(2026, 11, 30)
    sat = RelativeDate(day="weekday", weekday="saturday")
    assert resolve_date(sat, today) == dt.date(2026, 12, 5)
    sun = RelativeDate(day="weekday", weekday="sunday")
    assert resolve_date(sun, today) == today
    with pytest.raises(ValidationError):
        RelativeDate(day="weekday")


def test_merge_adds_a_later_turn():
    s = spec()
    more = "It ends at 10:45pm, and gate 5 is the main entry."
    ex = EventExtraction.model_validate(
        {
            "end": u("22:45", "ends at 10:45pm"),
            "gates": [u({"mention": "gate 5", "kind": "gate"}, "gate 5")],
        },
        context={"text": more},
    )
    merged = s.merge(ex, more)
    assert merged.end.value == dt.time(22, 45)
    assert merged.kind == s.kind
    assert len(merged.gates) == 1 and len(merged.closures) == 1
    assert merged.text.endswith(more)


ADJ_TEXT = "Fans avoid the underpass on Flinders Street after dark."


def adjustment(**fields):
    base = {
        "statement": "Fans avoid the underpass on Flinders Street after dark.",
        "places": [
            u({"mention": "the underpass on Flinders Street"}, "underpass on Flinders")
        ],
        "conditions": u({"light": "dark"}, "after dark"),
        "direction": u("fewer", "avoid"),
    }
    base.update(fields)
    return AdjustmentExtraction.model_validate(base, context={"text": ADJ_TEXT})


def test_adjustment_rejects_a_strength_from_the_model():
    with pytest.raises(ValidationError, match="Extra inputs"):
        adjustment(strength="strong")


def test_adjustment_statement_must_be_verbatim():
    with pytest.raises(ValidationError, match="verbatim"):
        adjustment(statement="Fans never use the underpass.")


def test_adjustment_hours_are_checked():
    with pytest.raises(ValidationError, match="hours must be"):
        adjustment(conditions=u({"hours": [25, 3]}, "after dark"))


def test_effect_comes_from_the_table_after_the_user_picks_a_level():
    a = AdjustmentSpec.from_extraction(adjustment(), site="melbourne", text=ADJ_TEXT)
    with pytest.raises(ValueError, match="confirmed"):
        a.segment_ids()
    a = a.confirm(0, ConfirmedPlace(label="Underpass", segment_ids=("7-0", "7-1")))
    assert a.segment_ids() == ["7-0", "7-1"]
    with pytest.raises(ValueError, match="strength"):
        a.effect({"fewer": {"slight": 0.9}})
    a = a.with_strength("slight")
    assert a.effect({"fewer": {"slight": 0.9}}) == 0.9
    with pytest.raises(EffectTableMissing):
        a.effect({})  # an empty table: nothing derived from data yet
    # The derived table in configs/agents.yaml: "fewer" multipliers are below one.
    assert 0 < a.effect() < 1


def test_the_schema_asks_for_local_times_without_an_offset():
    # JSON Schema's `format: time` requires an offset, which made Gemini invent one.
    schema = json.dumps(EventExtraction.model_json_schema())
    assert '"format": "time"' not in schema
    assert "24-hour HH:MM, no offset" in schema
    ex = extraction(start=u("19:30", "starting at 7:30pm"))
    assert ex.start.value == dt.time(19, 30)

"""Sourced values: every field the intake fills records where its value came from (core rule 3).

A value is stored as {value, source, evidence}. For `user_text`, the evidence must be a span of
what the user typed; the check ignores case and runs of whitespace. A value the model claims
came from the user, with no such span, fails validation, which catches invented values.
"""

from __future__ import annotations

import copy
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, field_validator

T = TypeVar("T")


class Source(StrEnum):
    USER_TEXT = "user_text"  # a span of what the user typed
    MAP = "map"  # picked or confirmed by the user on the map
    DEFAULT = "default"  # a labelled default; evidence names it
    PUBLIC_DATA = "public_data"  # a public dataset; evidence names it


class Sourced(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid", frozen=True)

    value: T
    source: Source
    evidence: str

    @field_validator("evidence")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("evidence can't be blank")
        return v


def normalise(text: str) -> str:
    """Case-folded, curly quotes made straight, whitespace runs collapsed."""
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return " ".join(text.casefold().split())


def evidence_errors(obj: Any, text: str, path: str = "") -> list[str]:
    """Every user_text value under `obj` whose evidence isn't a span of `text`."""
    errors: list[str] = []
    if isinstance(obj, Sourced):
        if obj.source == Source.USER_TEXT and normalise(obj.evidence) not in normalise(
            text
        ):
            errors.append(
                f"{path or 'value'}: evidence {obj.evidence!r} is not in the user's text"
            )
        return errors + evidence_errors(obj.value, text, path)
    if isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            sub = f"{path}.{name}" if path else name
            errors += evidence_errors(getattr(obj, name), text, sub)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            errors += evidence_errors(item, text, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, item in obj.items():
            errors += evidence_errors(item, text, f"{path}.{k}")
    return errors


def check_evidence(obj: Any, context: dict[str, Any] | None) -> None:
    """Raise if any user_text evidence under `obj` isn't in the user's text (from `context`)."""
    text = (context or {}).get("text")
    if text is None:
        raise ValueError(
            "checking the model's output needs the user's text in the context"
        )
    errors = evidence_errors(obj, text)
    if errors:
        raise ValueError("; ".join(errors))


def other_sources(obj: Any, path: str = "") -> list[str]:
    """Every value under `obj` whose source isn't user_text, as 'field (source)'."""
    found: list[str] = []
    if isinstance(obj, Sourced):
        if obj.source != Source.USER_TEXT:
            found.append(f"{path or 'value'} ({obj.source})")
        return found + other_sources(obj.value, path)
    if isinstance(obj, BaseModel):
        for name in type(obj).model_fields:
            found += other_sources(
                getattr(obj, name), f"{path}.{name}" if path else name
            )
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            found += other_sources(item, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, item in obj.items():
            found += other_sources(item, f"{path}.{k}")
    return found


def check_user_text_only(obj: Any) -> None:
    """Raise if anything under `obj` claims a source other than the user's text. Only code
    and the user (on the map) fill defaults, public data and map picks; a model allowed to
    claim them would skip the evidence check."""
    found = other_sources(obj)
    if found:
        raise ValueError(
            f"{', '.join(found)}: source must be user_text; "
            "leave out what the text doesn't say"
        )


def text_only_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A model's JSON schema with `source` narrowed to user_text, for handing to the LLM, so
    the schema itself offers no other source."""
    out = copy.deepcopy(schema)
    src = out.get("$defs", {}).get("Source")
    if src is None or "enum" not in src:
        raise ValueError("schema has no Source enum to narrow")
    src["enum"] = [Source.USER_TEXT.value]
    return out

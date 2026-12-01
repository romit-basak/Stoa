"""Sourced values: every field the intake fills records where its value came from (core rule 3).

A value is stored as {value, source, evidence}. For `user_text`, the evidence must be a span of
what the user typed; the check ignores case and runs of whitespace. A value the model claims
came from the user, with no such span, fails validation, which catches invented values.
"""

from __future__ import annotations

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

"""A scenario, kept on the server: the event, the network edits and the adjustments that apply,
and the changes waiting for the user's confirmation.

The model never changes a scenario directly. Tools that would change it add a pending
`Change` with a summary written by code; only the UI confirms or rejects it
(llm_agents.md, "Guardrails"). A run uses confirmed changes only.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.adjustment_spec import AdjustmentSpec
from src.agents.event_spec import EventSpec
from src.scenarios.new_ids import made_by

ChangeKind = Literal[
    "close", "reopen", "add_entrance", "add_path", "event_fields", "adjustment"
]
Line = tuple[tuple[float, float], ...]
Status = Literal["pending", "confirmed", "rejected"]


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    change_id: str
    kind: ChangeKind
    summary: str = Field(description="Written by code, shown to the user to confirm")
    segment_ids: tuple[str, ...] = ()
    payload: dict[str, Any] = Field(
        default={},
        description="The validated spec for event_fields and adjustment; point, label and "
        "ref for add_entrance; line, label, ref and candidate_id for add_path",
    )
    status: Status = "pending"


class NetworkEdit(BaseModel):
    """A confirmed close, reopen, added entrance or added path, in the order confirmed (the
    closure engine's Edit). An entrance has the point the user confirmed on the map
    ([lon, lat]), its label and `ref`, its link's segment id (`entrance-<n>`). A path has the
    line the user drew or confirmed ([lon, lat] points), its label, `ref` (`path-<n>`) and,
    for a detected path, the segmentation `candidate_id`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["close", "reopen", "add_entrance", "add_path"]
    segment_ids: tuple[str, ...] = ()
    point: tuple[float, float] | None = None
    label: str | None = None
    ref: str | None = None
    line: Line | None = None
    candidate_id: str | None = None


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str
    site: str
    event: EventSpec | None = None
    adjustments: list[AdjustmentSpec] = []
    edits: list[NetworkEdit] = []
    changes: list[Change] = []

    def change(self, change_id: str) -> Change:
        for c in self.changes:
            if c.change_id == change_id:
                return c
        raise KeyError(change_id)

    def propose(self, change: Change) -> Scenario:
        return self.model_copy(update={"changes": [*self.changes, change]})

    def pending(self) -> list[Change]:
        return [c for c in self.changes if c.status == "pending"]

    def closed(self) -> set[str]:
        """Segments closed after the confirmed edits, applied in order."""
        out: set[str] = set()
        for e in self.edits:
            if e.kind == "close":
                out |= set(e.segment_ids)
            elif e.kind == "reopen":
                out -= set(e.segment_ids)
        return out

    def entrances(self) -> list[NetworkEdit]:
        """The added entrances, in the order confirmed."""
        return [e for e in self.edits if e.kind == "add_entrance"]

    def paths(self) -> list[NetworkEdit]:
        """The added paths, in the order confirmed."""
        return [e for e in self.edits if e.kind == "add_path"]

    # The UI calls these; no tool does.
    def confirm(self, change_id: str, strength: str | None = None) -> Scenario:
        """Confirm a pending change. An adjustment needs the strength the user picked."""
        c = self.change(change_id)
        if c.status != "pending":
            raise ValueError(f"{change_id} is already {c.status}")
        if c.kind == "adjustment" and strength is None:
            raise ValueError("an adjustment needs the strength the user picked")
        update: dict[str, Any] = {
            "changes": [
                x.model_copy(update={"status": "confirmed"})
                if x.change_id == change_id
                else x
                for x in self.changes
            ]
        }
        if c.kind in ("close", "reopen"):
            update["edits"] = [
                *self.edits,
                NetworkEdit(kind=c.kind, segment_ids=c.segment_ids),
            ]
        elif c.kind == "add_entrance":
            update["edits"] = [
                *self.edits,
                NetworkEdit(
                    kind="add_entrance",
                    point=tuple(c.payload["point"]),
                    label=c.payload.get("label"),
                    ref=c.payload["ref"],
                ),
            ]
        elif c.kind == "add_path":
            update["edits"] = [
                *self.edits,
                NetworkEdit(
                    kind="add_path",
                    line=tuple(tuple(p) for p in c.payload["line"]),
                    label=c.payload.get("label"),
                    ref=c.payload["ref"],
                    candidate_id=c.payload.get("candidate_id"),
                ),
            ]
        elif c.kind == "event_fields":
            update["event"] = EventSpec.model_validate(c.payload)
        elif c.kind == "adjustment":
            update["adjustments"] = [
                *self.adjustments,
                AdjustmentSpec.model_validate(c.payload).with_strength(strength),
            ]
        return self.model_copy(update=update)

    def reject(self, change_id: str) -> Scenario:
        c = self.change(change_id)
        if c.status != "pending":
            raise ValueError(f"{change_id} is already {c.status}")
        return self.model_copy(
            update={
                "changes": [
                    x.model_copy(update={"status": "rejected"})
                    if x.change_id == change_id
                    else x
                    for x in self.changes
                ]
            }
        )

    def apply_edit(
        self, kind: Literal["close", "reopen"], segment_ids: tuple[str, ...]
    ) -> Scenario:
        """An edit the user made on the map themselves: it applies at once, with no pending
        step, because the user is its source."""
        return self.model_copy(
            update={
                "edits": [*self.edits, NetworkEdit(kind=kind, segment_ids=segment_ids)]
            }
        )

    def add_entrance(
        self, point: tuple[float, float], ref: str, label: str | None = None
    ) -> Scenario:
        """An entrance the user drew on the map themselves: it applies at once."""
        edit = NetworkEdit(kind="add_entrance", point=point, label=label, ref=ref)
        return self.model_copy(update={"edits": [*self.edits, edit]})

    def add_path(
        self,
        line: Line,
        ref: str,
        label: str | None = None,
        candidate_id: str | None = None,
    ) -> Scenario:
        """A path the user drew on the map, or a detected one they picked: it applies at
        once, because the user is its source."""
        edit = NetworkEdit(
            kind="add_path",
            line=tuple(tuple(p) for p in line),
            label=label,
            ref=ref,
            candidate_id=candidate_id,
        )
        return self.model_copy(update={"edits": [*self.edits, edit]})

    def remove_entrance(self, ref: str) -> Scenario:
        """Undo an added entrance. The edit is dropped, and so are its new segments (its link
        and the pieces it split, also when a later edit split them again) from any later
        close or reopen; other edits keep their order."""
        return self._remove_addition(ref)

    def remove_path(self, ref: str) -> Scenario:
        """Undo an added path, as remove_entrance undoes an entrance."""
        return self._remove_addition(ref)

    def _remove_addition(self, ref: str) -> Scenario:
        edits = []
        for e in self.edits:
            if e.ref == ref:
                continue
            ids = tuple(s for s in e.segment_ids if not made_by(s, ref))
            if e.kind in ("add_entrance", "add_path") or ids:
                edits.append(e.model_copy(update={"segment_ids": ids}))
        return self.model_copy(update={"edits": edits})

    def update_pending_event(self, change_id: str, payload: dict[str, Any]) -> Scenario:
        """Replace a pending event change's spec (a place confirmed before the change)."""
        return self.model_copy(
            update={
                "changes": [
                    x.model_copy(update={"payload": payload})
                    if x.change_id == change_id
                    else x
                    for x in self.changes
                ]
            }
        )

    def update_pending(self, change_id: str, payload: dict[str, Any]) -> Scenario:
        """Replace a pending change's spec, e.g. an adjustment whose place the user just
        confirmed on the map. Confirmed and rejected changes can't be edited."""
        if self.change(change_id).status != "pending":
            raise ValueError(f"{change_id} isn't pending")
        return self.update_pending_event(change_id, payload)

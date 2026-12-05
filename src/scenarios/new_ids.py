"""Ids of the segments a scenario adds: an entrance's link, an added path, and the pieces of a
segment either one splits.

OSM segment ids are `<way_id>-<k>` (plus `xing-...` and `area-...` from the graph build), so
`entrance-<n>`, `path-<n>`, `<segment>.e<n>a` / `<segment>.e<n>b` (split by an entrance) and
`<segment>.p<n>a` / `<segment>.p<n>b` (split by a path's end) can't collide with them. Kept
apart from the closure engine so the agent's tools can check ids without loading it.
"""

from __future__ import annotations

import re

ENTRANCE_ID = re.compile(r"^entrance-(\d+)$")
PATH_ID = re.compile(r"^path-(\d+)$")
PIECE_ID = re.compile(r"\.([ep])(\d+)[ab]$")


def is_new_id(segment_id: str) -> bool:
    """True for the ids a scenario gives new segments (links, paths and pieces)."""
    return bool(
        ENTRANCE_ID.match(segment_id)
        or PATH_ID.match(segment_id)
        or PIECE_ID.search(segment_id)
    )


def piece_ids(parent: str, ref: str) -> tuple[str, str]:
    """The two pieces of `parent` split by entrance `ref` ('entrance-3') or by an end of path
    `ref` ('path-2')."""
    m = ENTRANCE_ID.match(ref)
    if m:
        return f"{parent}.e{m.group(1)}a", f"{parent}.e{m.group(1)}b"
    m = PATH_ID.match(ref)
    if m:
        return f"{parent}.p{m.group(1)}a", f"{parent}.p{m.group(1)}b"
    raise ValueError(
        f"a new segment's ref is 'entrance-<n>' or 'path-<n>', not {ref!r}"
    )


def made_by(segment_id: str, ref: str) -> bool:
    """True if the edit `ref` made this new segment: its link or path, or a piece it split,
    including pieces that a later edit split again (they keep its mark in their id)."""
    if segment_id == ref:
        return True
    m = ENTRANCE_ID.match(ref) or PATH_ID.match(ref)
    if not m:
        return False
    mark = "e" if ref.startswith("entrance-") else "p"
    return bool(re.search(rf"\.{mark}{m.group(1)}[ab](?=\.|$)", segment_id))


def owner(segment_id: str) -> str | None:
    """The ref of the edit that made a new segment ('entrance-3', 'path-2'): the id itself for
    a link or a path, else the last split in a piece's id. None for a stored segment."""
    if ENTRANCE_ID.match(segment_id) or PATH_ID.match(segment_id):
        return segment_id
    m = PIECE_ID.search(segment_id)
    if not m:
        return None
    return f"{'entrance' if m.group(1) == 'e' else 'path'}-{m.group(2)}"

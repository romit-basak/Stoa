"""Ids of the segments a scenario adds: an entrance's link and the pieces of a path it splits.

OSM segment ids are `<way_id>-<k>` (plus `xing-...` and `area-...` from the graph build), so
`entrance-<n>` and `<segment>.e<n>a` / `<segment>.e<n>b` can't collide with them. Kept apart
from the closure engine so the agent's tools can check ids without loading it.
"""

from __future__ import annotations

import re

ENTRANCE_ID = re.compile(r"^entrance-(\d+)$")
PIECE_ID = re.compile(r"\.e(\d+)[ab]$")


def is_new_id(segment_id: str) -> bool:
    """True for the ids a scenario gives new segments (links and pieces)."""
    return bool(ENTRANCE_ID.match(segment_id) or PIECE_ID.search(segment_id))


def piece_ids(parent: str, ref: str) -> tuple[str, str]:
    """The two pieces of `parent` split by entrance `ref` ('entrance-3')."""
    m = ENTRANCE_ID.match(ref)
    if not m:
        raise ValueError(f"an entrance's ref is 'entrance-<n>', not {ref!r}")
    return f"{parent}.e{m.group(1)}a", f"{parent}.e{m.group(1)}b"

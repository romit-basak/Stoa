"""Tests for how the Explore page draws fair walkers: routes joined from shared path lines,
and each dot stopping for the whole of the stops it makes (run with node)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "explore.js"


def run(names: list[str], body: str) -> object:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    js = JS.read_text(encoding="utf-8")
    fns = [
        re.search(rf"  function {n}\(.*?\n  \}}\n", js, re.DOTALL).group(0)
        for n in names
    ]
    out = subprocess.run(
        [node, "-e", "".join(fns) + f"console.log(JSON.stringify({body}));"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out)


def test_join_lines_flips_each_path_to_meet_the_last():
    lines = [[[0, 0], [1, 0]], [[2, 0], [1, 0]], [[2, 0], [2, 1]]]
    assert run(["joinLines"], f"joinLines({json.dumps(lines)})") == {
        "coords": [[0, 0], [1, 0], [2, 0], [2, 1]],
        "spans": [[0, 1], [1, 2], [2, 3]],
    }
    # The first path is flipped when its far end meets the second.
    assert run(["joinLines"], f"joinLines({json.dumps(lines[1::-1])})") == {
        "coords": [[2, 0], [1, 0], [0, 0]],
        "spans": [[0, 1], [1, 2]],
    }


def test_dense_starts_from_pairs():
    assert run(["denseStarts"], "denseStarts([[0, 2], [3, 1], [9, 5]], 4)") == [
        2,
        0,
        0,
        1,
    ]


def test_a_dot_stops_for_the_whole_stop_or_not_at_all():
    # 100 m at 1 m/s with one 60 s stop at 50 m that every dot makes.
    body = (
        "[10, 50, 80, 110, 150, 170].map(e => "
        "dotAt(e, 1, 100, [{d: 50, share: 1, secs: 60}], 0, 0))"
    )
    assert run(["unit", "dotAt"], body) == [
        [10, False],
        [50, True],
        [50, True],
        [50, False],
        [90, False],
        None,
    ]


def test_the_share_of_dots_that_stop_matches_the_route():
    body = (
        "(() => { let n = 0; for (let i = 0; i < 20000; i++) "
        "if (dotAt(60, 1, 100, [{d: 50, share: 0.05, secs: 60}], 7, i)[1]) n++; "
        "return n / 20000; })()"
    )
    assert run(["unit", "dotAt"], body) == pytest.approx(0.05, abs=0.006)

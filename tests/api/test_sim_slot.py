"""One crowd simulation at a time per instance (src/api/sim_slot.py, issue #163)."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from src.api import sim_slot


def test_a_second_run_is_refused_at_once_and_the_slot_frees_after_an_error():
    with sim_slot.simulation_slot():
        with pytest.raises(HTTPException) as e, sim_slot.simulation_slot():
            pass
        assert e.value.status_code == 429
        assert e.value.headers == {"Retry-After": "60"}
        assert "replay" in e.value.detail
    with pytest.raises(RuntimeError), sim_slot.simulation_slot():
        raise RuntimeError("a run that failed")
    with sim_slot.simulation_slot():
        pass

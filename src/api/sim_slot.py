"""One crowd simulation at a time per API instance.

Walker forecasts (POST /agent/sessions/{sid}/walkers) and live fairs (POST .../fair) are
CPU-bound. An instance has 4 vCPU and takes up to 4 requests at once, so overlapping runs
used to share the CPU: a run that takes about 2 minutes alone took 14 to 15 minutes beside
others, and one hit Cloud Run's 900 s request timeout (issue #163). A run started from a page
that was then reloaded keeps going on the server, so overlaps happen without anyone meaning
to start two.

`simulation_slot()` lets one run in at a time. Another request doesn't wait for it: it gets
a 429 straight away, with a message the page shows as it is. The slot is per process, which
is per instance on Cloud Run; session affinity keeps a session's requests on one instance.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

_SLOT = threading.BoundedSemaphore(1)

BUSY = (
    "Another crowd simulation is still running on this server, perhaps one started from a "
    "page that was reloaded. Try again in a minute or two, or play a recorded replay."
)


@contextmanager
def simulation_slot() -> Iterator[None]:
    """Run the block if no other simulation is running here; otherwise answer 429."""
    if not _SLOT.acquire(blocking=False):
        raise HTTPException(429, BUSY, headers={"Retry-After": "60"})
    try:
        yield
    finally:
        _SLOT.release()

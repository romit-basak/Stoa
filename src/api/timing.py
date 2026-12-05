"""Where a request's time goes: a Server-Timing header on every response, and an opt-in
sampling profile.

Code marks a stage with `with stage("features"):`; the middleware sums each stage's time per
request and sends it back as

    Server-Timing: weather;dur=3.1, features;dur=412.0, features.events;dur=301.2, ...,
                   other;dur=20.4, total;dur=455.9

in milliseconds. A name with a dot is part of the stage before the dot, so it isn't counted
again in `other`, which is `total` minus the top-level stages (routing, request parsing and
whatever isn't marked). `total` stops when the response's headers are sent, so it includes
FastAPI's own validation and JSON encoding of the body. Outside a request `stage` does
nothing, and inside one it costs two clock reads, so it is always on.

With STOA_PROFILE=1 in the environment, a request with `?profile=1` gets a plain-text
profile instead of its normal body: the 40 functions with the most samples on their stack
(cumulative), from a sampler that reads every Python thread's stack every 2 ms while the
request runs, plus what the container sees of its CPUs. A sampler rather than cProfile,
because FastAPI runs sync endpoints in a worker thread that cProfile, enabled in the
event-loop thread, never sees. Leave STOA_PROFILE unset in normal deploys: then `profile` is
an ignored query parameter.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_current: ContextVar[dict[str, float] | None] = ContextVar("stoa_timing", default=None)

PROFILE_INTERVAL_S = 0.002
PROFILE_TOP = 40


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Add the block's wall time to stage `name` of the current request (if any)."""
    acc = _current.get()
    if acc is None:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        acc[name] = acc.get(name, 0.0) + time.perf_counter() - t


def header(stages: dict[str, float], total_s: float) -> str:
    """The Server-Timing value for stage times in seconds."""
    top = sum(v for k, v in stages.items() if "." not in k)
    parts = [f"{k};dur={v * 1000:.1f}" for k, v in stages.items()]
    parts.append(f"other;dur={max(total_s - top, 0.0) * 1000:.1f}")
    parts.append(f"total;dur={total_s * 1000:.1f}")
    return ", ".join(parts)


def profiling_enabled() -> bool:
    return os.environ.get("STOA_PROFILE", "") == "1"


def _wants_profile(scope: dict[str, Any]) -> bool:
    qs = scope.get("query_string", b"").decode("latin-1")
    return any(p in ("profile=1", "profile=true") for p in qs.split("&"))


class ServerTiming:
    """ASGI middleware: times each HTTP request and adds the Server-Timing header."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.profile = profiling_enabled()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        if self.profile and _wants_profile(scope):
            await self._profiled(scope, receive, send)
            return
        stages: dict[str, float] = {}
        token = _current.set(stages)
        t0 = time.perf_counter()

        async def send_timed(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                value = header(stages, time.perf_counter() - t0)
                message = dict(message)
                message["headers"] = [
                    *message.get("headers", []),
                    (b"server-timing", value.encode("latin-1")),
                ]
            await send(message)

        try:
            await self.app(scope, receive, send_timed)
        finally:
            _current.reset(token)

    async def _profiled(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        """Run the request with the sampler on, drop its body, answer with the profile."""
        stages: dict[str, float] = {}
        token = _current.set(stages)
        status: list[int] = []
        sampler = Sampler()

        async def swallow(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status.append(int(message["status"]))

        t0 = time.perf_counter()
        sampler.start()
        try:
            await self.app(scope, receive, swallow)
        finally:
            sampler.stop()
            _current.reset(token)
        total = time.perf_counter() - t0
        lines = [
            f"status {status[0] if status else '?'}, {total * 1000:.1f} ms",
            f"server-timing: {header(stages, total)}",
            "",
            *sampler.report(),
            "",
            "environment:",
            *(f"  {k}: {v}" for k, v in environment().items()),
        ]
        body = ("\n".join(lines) + "\n").encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


# A thread whose innermost frame is one of these is waiting, not working.
_IDLE = {
    ("threading.py", "wait"),
    ("threading.py", "_wait_for_tstate_lock"),
    ("selectors.py", "select"),
    ("queue.py", "get"),
    ("thread.py", "_worker"),
}


class Sampler:
    """Counts, every PROFILE_INTERVAL_S, the functions on each busy Python thread's stack."""

    def __init__(self, interval_s: float = PROFILE_INTERVAL_S) -> None:
        self.interval_s = interval_s
        self.cumulative: Counter[tuple[str, int, str]] = Counter()
        self.own: Counter[tuple[str, int, str]] = Counter()
        self.samples = 0
        self.busy = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        # The sampler needs the GIL to read stacks; the default 5 ms switch interval would
        # make it tick far less often than asked. Restored in stop().
        self._switch = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch, self.interval_s / 2))
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        sys.setswitchinterval(self._switch)

    def _run(self) -> None:
        me = threading.get_ident()
        while not self._stop.wait(self.interval_s):
            self.samples += 1
            for tid, frame in sys._current_frames().items():
                if tid == me:
                    continue
                leaf = (
                    os.path.basename(frame.f_code.co_filename),
                    frame.f_code.co_name,
                )
                if leaf in _IDLE:
                    continue
                self.busy += 1
                seen: set[tuple[str, int, str]] = set()
                f = frame
                first = True
                while f is not None:
                    code = f.f_code
                    key = (code.co_filename, code.co_firstlineno, code.co_name)
                    if first:
                        self.own[key] += 1
                        first = False
                    if key not in seen:
                        seen.add(key)
                        self.cumulative[key] += 1
                    f = f.f_back

    def report(self, top: int = PROFILE_TOP) -> list[str]:
        ms = self.interval_s * 1000
        out = [
            (
                f"{self.samples} ticks of {ms:.0f} ms, {self.busy} busy thread samples; "
                f"cumulative and own are in samples (x {ms:.0f} ms is roughly time)"
            ),
            f"{'cumulative':>10} {'own':>6}  function",
        ]
        for key, n in self.cumulative.most_common(top):
            path, line, name = key
            out.append(
                f"{n:>10} {self.own.get(key, 0):>6}  {_short(path)}:{line}({name})"
            )
        return out


def _short(path: str) -> str:
    for marker in ("site-packages/", "/src/"):
        i = path.find(marker)
        if i >= 0:
            return path[i + len(marker) :] if marker != "/src/" else path[i + 1 :]
    return path


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def environment() -> dict[str, Any]:
    """What the process sees of its CPUs and thread pools (profile output only)."""
    env: dict[str, Any] = {"os.cpu_count": os.cpu_count()}
    try:
        env["sched_getaffinity"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        env["sched_getaffinity"] = None
    env["cgroup cpu.max"] = _read("/sys/fs/cgroup/cpu.max")
    env["cgroup v1 cfs_quota_us/period_us"] = (
        f"{_read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')}/"
        f"{_read('/sys/fs/cgroup/cpu/cpu.cfs_period_us')}"
    )
    for var in (
        "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMBA_CPU_NAME",
        "NUMBA_THREADING_LAYER",
        "K_REVISION",
    ):
        env[var] = os.environ.get(var)
    env["kernel"] = " ".join(os.uname()[2:4]) if hasattr(os, "uname") else None
    # gVisor (Cloud Run's first-generation sandbox) reports an old fixed kernel version here.
    env["/proc/version"] = (_read("/proc/version") or "")[:120]
    cpuinfo = _read("/proc/cpuinfo") or ""
    models = {
        ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines() if "model name" in ln
    }
    env["cpu model"] = ", ".join(sorted(models)) or None
    env["python"] = sys.version.split()[0]
    try:
        import numpy
        import pandas

        env["numpy/pandas"] = f"{numpy.__version__}/{pandas.__version__}"
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_info

        env["threadpools"] = [
            f"{p.get('internal_api')} {p.get('num_threads')} threads "
            f"({os.path.basename(p.get('filepath', ''))})"
            for p in threadpool_info()
        ]
    except ImportError:
        env["threadpools"] = "threadpoolctl not installed"
    return env

"""The ops VM's idle stop and the jobs it races with (ops/vm/idle-stop.sh, deploy.sh, train.sh,
backup.sh, vm.sh). The scripts run for real against stub commands (ss, docker, systemctl,
logger, gcloud) in a temporary directory."""

from __future__ import annotations

import fcntl
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

VM_DIR = Path(__file__).resolve().parents[2] / "ops" / "vm"
JOBS = ["deploy.sh", "train.sh", "backup.sh"]
LOCK_START = "# Hold the VM's busy lock"

needs_flock = pytest.mark.skipif(
    shutil.which("flock") is None or not Path("/proc/uptime").exists(),
    reason="needs Linux (flock, /proc/uptime), as on the VM",
)


def _stub(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


class Vm:
    """A fake VM for idle-stop.sh: SSH session counts, active DAG runs, a poweroff recorder."""

    def __init__(self, tmp: Path, ssh: list[int] | None = None, runs: str = "0"):
        self.tmp = tmp
        self.run_dir = tmp / "run"
        self.bin = tmp / "bin"
        self.run_dir.mkdir()
        self.bin.mkdir()
        # Each `ss` call prints the next count of SSH sessions; the last one repeats.
        (tmp / "ssh_seq").write_text("\n".join(map(str, ssh or [0])) + "\n")
        _stub(
            self.bin,
            "ss",
            'f="$STUB/ssh_seq"; n=$(head -1 "$f")\n'
            '[ "$(wc -l <"$f")" -gt 1 ] && { tail -n +2 "$f" >"$f.t"; mv "$f.t" "$f"; }\n'
            'for ((i = 0; i < n; i++)); do echo "ESTAB 0 0 10.0.0.2:22 35.235.240.1:4000"; done\n',
        )
        _stub(self.bin, "docker", f'echo "{runs}"\n')
        _stub(self.bin, "systemctl", 'echo "$*" >> "$STUB/systemctl"\n')
        _stub(self.bin, "logger", 'shift 2; echo "$*" >> "$STUB/log"\n')

    def env(self) -> dict[str, str]:
        return {
            **os.environ,
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "STUB": str(self.tmp),
            "STOA_RUN_DIR": str(self.run_dir),
            "STOA_DIR": str(self.tmp),
            "STOA_IDLE_MIN_UPTIME": "0",
            "STOA_IDLE_CHECKS": "3",
        }

    def check(self) -> None:
        subprocess.run(
            ["bash", str(VM_DIR / "idle-stop.sh")], env=self.env(), check=True
        )

    @property
    def count(self) -> int:
        return int((self.run_dir / "stoa-idle-count").read_text())

    @property
    def powered_off(self) -> bool:
        f = self.tmp / "systemctl"
        return f.exists() and "poweroff" in f.read_text()

    @property
    def log(self) -> str:
        f = self.tmp / "log"
        return f.read_text() if f.exists() else ""


def _lock_block(script: str) -> str:
    """The busy-lock block of a job script: from its comment to the first `fi` line."""
    lines = (VM_DIR / script).read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(LOCK_START))
    end = next(i for i in range(start, len(lines)) if lines[i] == "fi")
    return "\n".join(lines[start : end + 1])


def test_every_job_takes_the_same_busy_lock():
    blocks = {s: _lock_block(s) for s in JOBS}
    assert len(set(blocks.values())) == 1, "the busy-lock blocks have drifted apart"
    for s in JOBS:
        text = (VM_DIR / s).read_text()
        # Taken before the script does any work (right after `cd /srv/stoa`).
        assert text.index(LOCK_START) < text.index("docker compose"), s


@needs_flock
def test_three_idle_checks_power_off_and_leave_the_marker(tmp_path):
    vm = Vm(tmp_path)
    vm.check()
    vm.check()
    assert not vm.powered_off and vm.count == 2
    vm.check()
    assert vm.powered_off
    assert (vm.run_dir / "stoa-shutting-down").exists()


@needs_flock
def test_ssh_session_arriving_before_the_final_check_cancels_the_stop(tmp_path):
    # The 23 November race: idle at the first look of the 3rd check, then CI connects.
    vm = Vm(tmp_path, ssh=[0, 0, 0, 1])  # 4th `ss` = the re-count
    vm.check()
    vm.check()
    vm.check()
    assert not vm.powered_off
    assert not (vm.run_dir / "stoa-shutting-down").exists()
    assert vm.count == 0
    assert "just connected" in vm.log


@needs_flock
def test_a_job_holding_the_lock_keeps_the_vm_up(tmp_path):
    vm = Vm(tmp_path)
    vm.check()
    vm.check()
    with open(vm.run_dir / "stoa-busy.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_SH)  # what a running deploy.sh holds
        vm.check()
    assert not vm.powered_off and vm.count == 0
    assert "deploy, training start or backup" in vm.log


@needs_flock
@pytest.mark.parametrize("ssh,runs", [([0], "2"), ([1], "0")], ids=["dag-runs", "ssh"])
def test_dag_runs_and_ssh_keep_the_vm_up(tmp_path, ssh, runs):
    vm = Vm(tmp_path, ssh=ssh, runs=runs)
    for _ in range(3):
        vm.check()
    assert vm.count == 0 and not vm.powered_off


@needs_flock
def test_job_refuses_with_75_once_the_vm_is_shutting_down(tmp_path):
    vm = Vm(tmp_path)
    (vm.run_dir / "stoa-shutting-down").touch()
    r = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n{_lock_block('deploy.sh')}\necho ran"],
        env=vm.env(),
        check=False,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 75
    assert "ran" not in r.stdout and "shutting down" in r.stderr


@needs_flock
def test_lock_timeout_exits_1_not_75(tmp_path):
    # 75 would make vm.sh wait for a stop that never comes (review of #89).
    vm = Vm(tmp_path)
    with open(vm.run_dir / "stoa-busy.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # what idle-stop.sh holds, for a moment
        r = subprocess.run(
            ["bash", "-c", f"set -euo pipefail\n{_lock_block('backup.sh')}\necho ran"],
            env={**vm.env(), "STOA_BUSY_LOCK_WAIT": "1"},
            check=False,
            capture_output=True,
            text=True,
        )
    assert r.returncode == 1
    assert "ran" not in r.stdout and "something is stuck" in r.stderr


@needs_flock
def test_running_job_block_holds_the_lock_against_the_idle_stop(tmp_path):
    vm = Vm(tmp_path)
    started = tmp_path / "started"
    job = subprocess.Popen(
        [
            "bash",
            "-c",
            f"set -euo pipefail\n{_lock_block('train.sh')}\ntouch {started}; sleep 30",
        ],
        env=vm.env(),
    )
    try:
        for _ in range(50):
            if started.exists():
                break
            time.sleep(0.1)
        assert started.exists()
        for _ in range(3):
            vm.check()
        assert not vm.powered_off
    finally:
        job.kill()
        job.wait()
    for _ in range(3):
        vm.check()
    assert vm.powered_off  # the lock goes with the process


class Cloud:
    """A fake gcloud for vm.sh: the VM's state, and exit codes for the SSH commands it runs."""

    def __init__(
        self, tmp: Path, state: str, codes: list[int], state_after_fail: str = ""
    ):
        self.tmp = tmp
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        (tmp / "state").write_text(state)
        (tmp / "codes").write_text("\n".join(map(str, codes)) + "\n")
        (tmp / "calls").write_text("")
        _stub(
            bin_dir,
            "gcloud",
            'S="$STUB"; shift 2  # --project P\n'
            'case "$1 $2 $3" in\n'
            '  "compute instances describe")\n'
            '    s=$(cat "$S/state"); echo "$s"\n'
            '    [ "$s" = STOPPING ] && echo TERMINATED > "$S/state"; exit 0 ;;\n'
            '  "compute instances start")\n'
            '    echo start >> "$S/calls"; echo RUNNING > "$S/state"; exit 0 ;;\n'
            "esac\n"
            '[ "$1 $2" = "compute ssh" ] || exit 2\n'
            'while [ "$1" != --command ]; do shift; done; cmd=$2\n'
            '[ "$cmd" = true ] && exit 0\n'
            'echo "ssh $cmd" | head -1 >> "$S/calls"\n'
            'rc=$(head -1 "$S/codes"); tail -n +2 "$S/codes" > "$S/c.t"; mv "$S/c.t" "$S/codes"\n'
            f'after="{state_after_fail}"\n'
            '[ "$rc" != 0 ] && [ -n "$after" ] && echo "$after" > "$S/state"\n'
            'exit "$rc"\n',
        )
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "STUB": str(tmp),
            "STOA_VM_POLL": "0",
        }

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(VM_DIR / "vm.sh"), *args],
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    @property
    def calls(self) -> list[str]:
        return [
            c.split()[0] if c.startswith("ssh") else c
            for c in (self.tmp / "calls").read_text().splitlines()
        ]


def test_deploy_retries_once_after_the_vm_shut_down_under_it(tmp_path):
    cloud = Cloud(tmp_path, "RUNNING", [75, 0], state_after_fail="TERMINATED")
    r = cloud.run("deploy")
    assert r.returncode == 0, r.stderr
    assert cloud.calls == ["ssh", "start", "ssh"]
    assert "retrying" in r.stderr


def test_dropped_connection_while_the_vm_powers_off_is_retried(tmp_path):
    cloud = Cloud(tmp_path, "RUNNING", [255, 0], state_after_fail="STOPPING")
    r = cloud.run("train")
    assert r.returncode == 0, r.stderr
    assert cloud.calls == ["ssh", "start", "ssh"]


def test_ssh_error_on_a_vm_that_stays_up_is_not_retried(tmp_path):
    cloud = Cloud(tmp_path, "RUNNING", [255])
    r = cloud.run("deploy")
    assert r.returncode == 255
    assert cloud.calls == ["ssh"]


def test_job_failure_is_not_retried(tmp_path):
    cloud = Cloud(tmp_path, "RUNNING", [1])  # e.g. deploy.sh refusing during a DAG run
    assert cloud.run("deploy").returncode == 1
    assert cloud.calls == ["ssh"]


def test_only_one_retry(tmp_path):
    cloud = Cloud(tmp_path, "RUNNING", [75, 75], state_after_fail="TERMINATED")
    assert cloud.run("backup").returncode == 75
    assert cloud.calls == ["ssh", "start", "ssh"]


def test_start_waits_for_a_vm_that_is_still_stopping(tmp_path):
    cloud = Cloud(tmp_path, "STOPPING", [0])
    r = cloud.run("deploy")
    assert r.returncode == 0, r.stderr
    assert cloud.calls == ["start", "ssh"]
    assert "stopping; waiting" in r.stdout

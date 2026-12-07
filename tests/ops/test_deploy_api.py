"""ops/gcp/deploy_api.sh, run for real against stub gcloud, docker, curl and smoke test.

The script is copied into a throwaway git repo next to stub build_api_context.sh and
smoke_api.sh, so every decision (what to deploy, when to move traffic, when to roll back) runs
the real code while no cloud call is made.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "ops" / "gcp" / "deploy_api.sh"
RELEASE = "rich-v4_portable-v3_t0a0bad2d"
URL = "https://stoa-api-test.a.run.app"
CANDIDATE = "https://candidate---stoa-api-test.a.run.app"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


GCLOUD = r"""
S="$STUB"; echo "gcloud $*" >> "$S/calls"
[ "$1" = --project ] && shift 2
case "$1 $2" in
  "auth list")
    [ -f "$S/no_login" ] && exit 0
    echo me@example.com
    # A gcloud that prints more than one line: `| head -1` under pipefail would kill it.
    # It must die with the pipe, as gcloud (one process) does, so exit with seq's status.
    [ -f "$S/noisy_auth" ] && { seq 200000; exit $?; }
    exit 0 ;;
  "auth configure-docker") exit 0 ;;
  "storage ls") [ -f "$S/incomplete" ] && exit 1; exit 0 ;;
esac
# A fake bucket for the deploy lock: gs://<bucket>/<path> is $S/bucket/<path>, and each
# object's generation is in <path>.gen. Creating with --if-generation-match=0 is atomic
# (noclobber), as in GCS, so two scripts can really race for it.
obj() { echo "$S/bucket/${1#gs://*/}"; }
gen_arg=""; for a in "$@"; do case "$a" in --if-generation-match=*) gen_arg=${a#*=} ;; esac; done
case "$1 $2" in
  "storage cat")
    case "${@: -1}" in */CURRENT) cat "$S/current" ;; *) cat "$(obj "${@: -1}")" 2>/dev/null ;; esac
    exit ;;
  "storage cp")
    src=${@: -2:1}; dst=${@: -1}
    case "$src" in gs://*) mkdir -p "$dst/$(basename "$src")"; exit 0 ;; esac
    [ -f "$S/lock_denied" ] && { echo "403 Forbidden" >&2; exit 1; }
    # The holder released the lock just after this create lost: a 412 with no lock left.
    [ -f "$S/phantom_412" ] && { rm "$S/phantom_412"; echo "412 Precondition Failed" >&2; exit 1; }
    f=$(obj "$dst"); mkdir -p "$(dirname "$f")"
    if [ "$gen_arg" = 0 ]; then
      ( set -C; cat "$src" > "$f" ) 2>/dev/null || { echo "412 Precondition Failed" >&2; exit 1; }
    else cat "$src" > "$f"; fi
    echo "$RANDOM$RANDOM" > "$f.gen"; date +%s > "$f.created"
    echo "lock-create $dst" >> "$S/calls"; exit 0 ;;
  "storage objects")
    f=$(obj "$4")
    # describe_fails: the next N describes fail (a lookup lost right after creating the lock).
    n=$(cat "$S/describe_fails" 2>/dev/null || echo 0)
    [ "$n" -gt 0 ] && { echo $((n - 1)) > "$S/describe_fails"; exit 1; }
    [ -f "$f" ] || exit 1
    case "$*" in
      *creation_time*) printf '%s\t%s.0\n' "$(cat "$f.gen")" "$(cat "$f.created")" ;;
      *) cat "$f.gen" ;;
    esac
    exit 0 ;;
  "storage rm")
    f=$(obj "${@: -1}"); [ -f "$f" ] || exit 1
    [ -z "$gen_arg" ] || [ "$gen_arg" = "$(cat "$f.gen")" ] || exit 1
    rm -f "$f" "$f.gen"; echo "lock-rm ${@: -1}" >> "$S/calls"; exit 0 ;;
esac
if [ "$1 $2 $3" = "run services describe" ]; then
  case "$*" in
    *"value(status.url)"*) [ -s "$S/url" ] || exit 1; cat "$S/url" ;;
    *latestCreatedRevisionName*) echo rev-new ;;
    *json*) cat "$S/traffic.json" ;;
  esac
  exit 0
fi
if [ "$1 $2" = "run deploy" ]; then [ -s "$S/url" ] || echo "$URL" > "$S/url"; exit 0; fi
if [ "$1 $2 $3" = "run services update-traffic" ]; then exit 0; fi
if [ "$1 $2" = "builds submit" ]; then exit 0; fi
echo "unexpected gcloud call: $*" >&2; exit 2
"""


class Deploy:
    def __init__(
        self, tmp: Path, *, live: dict | None, smoke: list[int], current=RELEASE
    ):
        self.tmp = tmp
        self.repo = tmp / "repo"
        gcp = self.repo / "ops" / "gcp"
        gcp.mkdir(parents=True)
        shutil.copy(SCRIPT, gcp / "deploy_api.sh")
        shutil.copy(SCRIPT.with_name("deploy_lock.sh"), gcp / "deploy_lock.sh")
        _stub(gcp / "build_api_context.sh", 'mkdir -p "$2"\n')
        # Each smoke test takes the next exit code: the candidate's, then the live URL's.
        (tmp / "smoke").write_text("\n".join(map(str, smoke)) + "\n")
        _stub(
            gcp / "smoke_api.sh",
            'echo "smoke $*" >> "$STUB/calls"\n'
            'rc=$(head -1 "$STUB/smoke"); tail -n +2 "$STUB/smoke" > "$STUB/s.t"\n'
            'mv "$STUB/s.t" "$STUB/smoke"; exit "${rc:-0}"\n',
        )
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git[:3], "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "init"], check=True)
        self.commit = subprocess.run(
            [*git, "rev-parse", "--short=7", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        _stub(bin_dir / "gcloud", GCLOUD)
        _stub(bin_dir / "docker", 'echo "docker $1" >> "$STUB/calls"\n')
        _stub(bin_dir / "curl", 'cat "$STUB/model.json"\n')
        (tmp / "calls").write_text("")
        (tmp / "current").write_text(current + "\n")
        (tmp / "url").write_text(URL if live is not None else "")
        (tmp / "model.json").write_text(json.dumps(live or {}))
        traffic = [{"revisionName": "rev-old", "percent": 100}]
        traffic.append(
            {"revisionName": "rev-new", "tag": "candidate", "url": CANDIDATE}
        )
        (tmp / "traffic.json").write_text(json.dumps({"status": {"traffic": traffic}}))
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "STUB": str(tmp),
            "URL": URL,
            "GITHUB_OUTPUT": str(tmp / "outputs"),
            "RUNNER_TEMP": str(tmp),
            "STOA_DEPLOY_LOCK_POLL": "0.2",
            "STOA_DEPLOY_LOCK_RETRY": "0.1",
        }
        self.lock = tmp / "bucket" / "serving" / "locks" / "stoa-api"

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(self.repo / "ops" / "gcp" / "deploy_api.sh"), *args],
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    @property
    def calls(self) -> str:
        return (self.tmp / "calls").read_text()

    @property
    def outputs(self) -> dict[str, str]:
        f = self.tmp / "outputs"
        lines = f.read_text().splitlines() if f.exists() else []
        return dict(line.split("=", 1) for line in lines)

    def live(self, commit: str | None = None) -> dict:
        return {"release": RELEASE, "commit": commit or self.commit}


def _assert_cleaned_up(d: Deploy) -> None:
    """The candidate tag went first, then the lock, and no lock is left behind."""
    lines = d.calls.splitlines()
    tag = max(i for i, c in enumerate(lines) if "--remove-tags candidate" in c)
    assert lines[-1].startswith("lock-rm ") and tag < len(lines) - 1
    assert not d.lock.exists()


def _same(tmp_path, **kw) -> Deploy:
    d = Deploy(tmp_path, live=None, smoke=[0, 0])
    (tmp_path / "model.json").write_text(json.dumps(d.live(**kw)))
    (tmp_path / "url").write_text(URL)
    return d


def test_nothing_to_deploy_when_live_serves_the_release_and_commit(tmp_path):
    d = _same(tmp_path)
    r = d.run()
    assert r.returncode == 0, r.stderr
    assert "nothing to deploy" in r.stdout
    assert "docker build" not in d.calls and "run deploy" not in d.calls
    assert d.outputs["deploy"] == "false"


def test_new_commit_deploys_by_default_but_not_on_the_six_hourly_check(tmp_path):
    d = _same(tmp_path, commit="0000000")
    assert "would deploy" in d.run("--plan").stdout
    r = d.run("--skip-same-release")
    assert r.returncode == 0 and "nothing to deploy" in r.stdout


def test_update_goes_through_a_candidate_then_moves_traffic(tmp_path):
    d = _same(tmp_path)
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    calls = d.calls.splitlines()

    def at(s: str) -> int:
        return next(i for i, c in enumerate(calls) if s in c)

    assert "--no-traffic --tag candidate" in calls[at("run deploy")]
    assert at("run deploy") < at(f"smoke {CANDIDATE} {RELEASE}")
    assert at(f"smoke {CANDIDATE}") < at("--to-revisions rev-new=100")
    assert at("--to-revisions rev-new=100") < at(f"smoke {URL} {RELEASE}")
    _assert_cleaned_up(d)
    assert "docker build" in d.calls and "docker push" in d.calls
    o = d.outputs
    assert (
        o["deploy"] == "true"
        and o["previous"] == "rev-old"
        and o["revision"] == "rev-new"
    )
    assert o["tag"].endswith(f":{RELEASE}-{d.commit}") and o["url"] == URL
    assert o["release_json"].endswith(f"{RELEASE}/release.json")


def test_the_service_is_sized_for_the_agent_routes(tmp_path):
    # docs/api/resource_use.md: a recompute needs several vCPUs, 3-4 GB and minutes, and
    # sessions live in one instance's memory. The thread counts follow the vCPUs.
    d = _same(tmp_path)
    assert d.run("--force").returncode == 0
    deploy = next(c for c in d.calls.splitlines() if " run deploy " in f" {c} ")
    for flag in (
        "--cpu 4",
        "--memory 8Gi",
        "--min-instances 0",
        "--timeout 900",
        "--concurrency 4",
        "--session-affinity",
        "--set-env-vars STOA_SITE=melbourne,OMP_NUM_THREADS=4,NUMBA_NUM_THREADS=4",
    ):
        assert flag in deploy, flag
    assert "--clear-env-vars" not in deploy


def test_a_demo_keeps_one_instance_warm(tmp_path):
    d = _same(tmp_path)
    d.env.update(STOA_API_MIN_INSTANCES="1", STOA_API_CPU="2", STOA_API_MEMORY="6Gi")
    assert d.run("--force").returncode == 0
    deploy = next(c for c in d.calls.splitlines() if " run deploy " in f" {c} ")
    assert "--min-instances 1" in deploy and "--cpu 2 --memory 6Gi" in deploy
    assert "OMP_NUM_THREADS=2,NUMBA_NUM_THREADS=2" in deploy


def test_failed_candidate_never_gets_traffic(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "smoke").write_text("1\n")
    r = d.run("--force")
    assert r.returncode == 1
    assert "failed its smoke test; rev-old keeps serving" in r.stderr
    assert "update-traffic" in d.calls  # only to remove the tag
    assert "--to-revisions" not in d.calls
    _assert_cleaned_up(d)
    assert d.outputs["revision"] == "rev-new"  # the email step can name it


def test_failed_live_check_rolls_back(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "smoke").write_text("0\n1\n")
    r = d.run("--force")
    assert r.returncode == 1
    assert "moving traffic back to rev-old" in r.stderr
    calls = d.calls
    assert calls.index("--to-revisions rev-new=100") < calls.index(
        "--to-revisions rev-old=100"
    )
    _assert_cleaned_up(d)


def test_first_deploy_serves_directly(tmp_path):
    d = Deploy(tmp_path, live=None, smoke=[0, 0])
    r = d.run()
    assert r.returncode == 0, r.stderr
    assert "--no-traffic" not in d.calls and "update-traffic" not in d.calls
    assert d.outputs["previous"] == ""
    assert "as a new service" not in r.stdout and "deployed:" in r.stdout


@pytest.mark.parametrize(
    "setup,message",
    [
        (lambda t: (t / "current").write_text("../../etc\n"), "not a release name"),
        (lambda t: (t / "incomplete").touch(), "isn't complete"),
        (lambda t: (t / "no_login").touch(), "gcloud auth login"),
    ],
    ids=["bad-current", "incomplete", "no-login"],
)
def test_stops_before_building(tmp_path, setup, message):
    d = Deploy(tmp_path, live=None, smoke=[0, 0])
    setup(tmp_path)
    r = d.run("--force")
    assert r.returncode == 1 and message in r.stderr
    assert "docker build" not in d.calls and "run deploy" not in d.calls


def test_named_release_is_validated_too(tmp_path):
    d = Deploy(tmp_path, live=None, smoke=[0, 0])
    r = d.run("--release", "x; rm -rf /")
    assert r.returncode == 1 and "not a release name" in r.stderr


def _tagged(d: Deploy, tag: str) -> str:
    """Give the stub's traffic a revision under `tag`; returns its URL."""
    url = f"https://{tag}---stoa-api-test.a.run.app"
    traffic = json.loads((d.tmp / "traffic.json").read_text())
    traffic["status"]["traffic"].append(
        {"revisionName": "rev-new", "tag": tag, "url": url}
    )
    (d.tmp / "traffic.json").write_text(json.dumps(traffic))
    return url


def test_no_promote_deploys_under_its_tag_and_never_moves_traffic(tmp_path):
    d = _same(
        tmp_path
    )  # the live API serves this release and commit: it deploys anyway
    tagged = _tagged(d, "profile")
    d.env.update(
        STOA_API_EXTRA_ENV="STOA_PROFILE=1",
        STOA_API_THREADS="2",
        STOA_API_EXECUTION_ENV="gen2",
    )
    r = d.run("--no-promote", "--tag", "profile")
    assert r.returncode == 0, r.stderr
    deploy = next(c for c in d.calls.splitlines() if " run deploy " in f" {c} ")
    assert "--no-traffic --tag profile" in deploy
    assert "OMP_NUM_THREADS=2,NUMBA_NUM_THREADS=2,STOA_PROFILE=1" in deploy
    assert "--execution-environment gen2" in deploy
    assert f"smoke {tagged} {RELEASE}" in d.calls
    # No traffic moved, the tag kept for measuring, and no smoke test of the live URL.
    assert "--to-revisions" not in d.calls and "--remove-tags" not in d.calls
    assert f"smoke {URL}" not in d.calls
    assert d.outputs["candidate_url"] == tagged
    assert not d.lock.exists()


def test_no_promote_defaults_to_the_preview_tag_and_needs_a_service(tmp_path):
    d = _same(tmp_path)
    _tagged(d, "preview")
    r = d.run("--no-promote")
    assert r.returncode == 0, r.stderr
    assert "--no-traffic --tag preview" in d.calls
    first = Deploy(tmp_path / "new", live=None, smoke=[0])
    r = first.run("--no-promote")
    assert r.returncode == 1 and "needs an existing service" in r.stderr
    assert "run deploy" not in first.calls


@pytest.mark.parametrize(
    "args,message",
    [
        (["--tag", "x"], "goes with --no-promote"),
        (["--no-promote", "--tag", "candidate"], "the deploy's own"),
        (["--no-promote", "--tag", "Bad_Tag"], "bad tag"),
    ],
)
def test_tag_is_checked(tmp_path, args, message):
    d = _same(tmp_path)
    r = d.run(*args)
    assert r.returncode == 2 and message in r.stderr
    assert "run deploy" not in d.calls


def test_cloud_build_and_prebuilt_image_skip_local_docker(tmp_path):
    d = _same(tmp_path)
    assert d.run("--force", "--cloud-build").returncode == 0
    assert "builds submit" in d.calls and "docker build" not in d.calls
    e = _same(tmp_path / "img")
    r = e.run("--force", "--image", "reg/stoa-api:some-tag")
    assert r.returncode == 0, r.stderr
    assert "docker" not in e.calls.replace("configure-docker", "")
    assert "storage cp -r" not in e.calls and "builds submit" not in e.calls
    assert "--image reg/stoa-api:some-tag" in e.calls


def _path_without_docker(d: Deploy) -> str:
    """The test's PATH with every docker removed: links to each other command found on it."""
    keep = d.tmp / "nodocker"
    keep.mkdir()
    for folder in d.env["PATH"].split(os.pathsep):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            src = os.path.join(folder, name)
            if (
                name != "docker"
                and not (keep / name).exists()
                and os.access(src, os.X_OK)
            ):
                (keep / name).symlink_to(src)
    return str(keep)


def test_a_machine_without_docker_can_plan_and_cloud_build(tmp_path):
    d = _same(tmp_path)
    d.env["PATH"] = _path_without_docker(d)
    r = d.run("--force", "--cloud-build")
    assert r.returncode == 0, r.stderr
    assert "builds submit" in d.calls
    assert d.run("--plan").returncode == 0
    # A local build still says plainly that docker is missing.
    r = d.run("--force")
    assert r.returncode != 0 and "docker isn't installed" in r.stderr


# --- The deploy lock (deploy_lock.sh): one deploy or rollback at a time, from any machine.


def _hold(
    d: Deploy, created: int, started: int | None = None, holder="deploy by romit"
) -> None:
    """Someone else's lock: `created` is the bucket's clock, `started` the holder's."""
    d.lock.parent.mkdir(parents=True, exist_ok=True)
    d.lock.write_text(
        f"started={created if started is None else started}\nholder={holder}\n"
    )
    d.lock.with_name("stoa-api.gen").write_text("111\n")
    d.lock.with_name("stoa-api.created").write_text(f"{created}\n")


def test_lock_is_taken_before_the_plan_and_released_when_nothing_to_deploy(tmp_path):
    d = _same(tmp_path)
    r = d.run()
    assert r.returncode == 0 and "nothing to deploy" in r.stdout
    lines = d.calls.splitlines()
    create = next(i for i, c in enumerate(lines) if c.startswith("lock-create "))
    assert create < next(i for i, c in enumerate(lines) if "value(status.url)" in c)
    assert lines[-1].startswith("lock-rm ") and not d.lock.exists()


def test_plan_takes_no_lock(tmp_path):
    d = _same(tmp_path)
    _hold(d, created=int(time.time()))
    r = d.run("--plan")
    assert r.returncode == 0 and "lock" not in d.calls.replace("gcloud", "")


def test_held_lock_waits_then_gives_up_without_changing_anything(tmp_path):

    d = _same(tmp_path)
    _hold(d, created=int(time.time()))
    d.env["STOA_DEPLOY_LOCK_WAIT"] = "1"
    r = d.run("--force")
    assert r.returncode == 1
    assert "waiting: stoa-api is being changed (deploy by romit)" in r.stdout
    assert "nothing was changed" in r.stderr
    assert "docker build" not in d.calls and "run deploy" not in d.calls
    assert "update-traffic" not in d.calls
    assert d.lock.exists() and "romit" in d.lock.read_text()  # theirs, untouched


def test_stale_lock_from_a_killed_run_is_broken(tmp_path):
    d = _same(tmp_path)
    _hold(d, created=1)
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    assert "breaking a stale deploy lock" in r.stdout
    _assert_cleaned_up(d)


def test_lock_write_error_is_not_mistaken_for_a_held_lock(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "lock_denied").touch()
    d.env["STOA_DEPLOY_LOCK_WAIT"] = (
        "2"  # if it were mistaken for a held lock, fail fast
    )
    d.env["STOA_DEPLOY_LOCK_RETRY"] = "0.5"
    start = time.monotonic()
    r = d.run("--force")
    assert r.returncode == 1
    assert "403" in r.stderr and "couldn't create" in r.stderr
    assert time.monotonic() - start >= 1.0  # three tries, paused between them
    assert "waiting" not in r.stdout and "docker build" not in d.calls


def test_release_leaves_a_lock_someone_else_now_holds(tmp_path):
    # A run that outlived the stale limit had its lock broken and retaken by another run:
    # its exit must not delete the new holder's lock.
    d = _same(tmp_path)
    script = d.repo / "ops" / "gcp" / "deploy_lock.sh"
    r = subprocess.run(
        [
            "bash",
            "-c",
            f"""set -euo pipefail
PROJECT=p BUCKET=b SERVICE=stoa-api
g() {{ gcloud --project "$PROJECT" "$@"; }}
. {script}
lock_acquire deploy
printf 'started=9\\nholder=other\\n' > "$STUB/bucket/serving/locks/stoa-api"
echo 999 > "$STUB/bucket/serving/locks/stoa-api.gen"
lock_release""",
        ],
        env=d.env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert "couldn't remove the deploy lock" in r.stderr
    assert d.lock.exists() and "other" in d.lock.read_text()


def test_two_deploys_at_once_take_turns(tmp_path):
    # Romit's race: a by-hand run during a workflow run. Both run the real script at the
    # same moment against one fake service; the second must wait for the first to finish.
    d = _same(tmp_path)
    (tmp_path / "smoke").write_text("0\n" * 8)
    slow = d.repo / "ops" / "gcp" / "smoke_api.sh"
    slow.write_text(
        slow.read_text().replace(
            'echo "smoke $*"',
            'echo "smoke-start $*" >> "$STUB/calls"; sleep 1; echo "smoke $*"',
        )
    )
    cmd = ["bash", str(d.repo / "ops" / "gcp" / "deploy_api.sh"), "--force"]
    procs = [
        subprocess.Popen(
            cmd, env=d.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        for _ in range(2)
    ]
    outs = [p.communicate(timeout=60) for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    assert sum("waiting: stoa-api is being changed" in o for o, _ in outs) == 1
    # Never two changes in flight: each run's deploy..lock-rm block is contiguous.
    events = [
        c.split()[0] if c.startswith("lock-") else "change"
        for c in d.calls.splitlines()
        if c.startswith("lock-") or " run deploy " in c or "update-traffic" in c
    ]
    assert events == (["lock-create"] + ["change"] * 3 + ["lock-rm"]) * 2, events
    assert not d.lock.exists()


# --- Review nits on #91.


@pytest.mark.parametrize("under_actions", [False, True], ids=["by-hand", "actions"])
def test_failed_run_cleans_its_download_only_by_hand(tmp_path, under_actions):
    d = _same(tmp_path)
    (tmp_path / "smoke").write_text("1\n")  # the candidate fails
    if not under_actions:
        del d.env["GITHUB_OUTPUT"]
    r = d.run("--force")
    assert r.returncode == 1
    left = list(tmp_path.glob("stoa-deploy.*"))
    # Under Actions the email step still reads release.json; by hand nothing is left behind.
    assert bool(left) is under_actions


def test_noisy_gcloud_auth_list_does_not_stop_the_script(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "noisy_auth").touch()
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    assert "as me@example.com" in r.stdout
    assert "deployed:" in r.stdout


def test_lock_released_just_after_a_lost_create_is_retried(tmp_path):
    # Found by the two-runs test: the other run's lock was gone by the time this run looked.
    d = _same(tmp_path)
    (tmp_path / "phantom_412").touch()
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    assert "couldn't create" not in r.stderr
    _assert_cleaned_up(d)


def test_stale_check_uses_the_bucket_clock_not_the_holders(tmp_path):
    # The holder's clock says 1970, but the bucket made the lock just now: it's not stale.
    d = _same(tmp_path)
    _hold(d, created=int(time.time()), started=1)
    d.env["STOA_DEPLOY_LOCK_WAIT"] = "1"
    r = d.run("--force")
    assert r.returncode == 1 and "breaking" not in r.stdout
    assert d.lock.exists() and "romit" in d.lock.read_text()


def test_lock_whose_generation_was_never_read_is_still_released(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "describe_fails").write_text(
        "3\n"
    )  # all three lookups after the create
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    _assert_cleaned_up(d)


def test_without_its_generation_a_run_leaves_a_lock_that_isnt_its_own(tmp_path):
    d = _same(tmp_path)
    script = d.repo / "ops" / "gcp" / "deploy_lock.sh"
    (tmp_path / "describe_fails").write_text("3\n")
    r = subprocess.run(
        [
            "bash",
            "-c",
            f"""set -euo pipefail
PROJECT=p BUCKET=b SERVICE=stoa-api
g() {{ gcloud --project "$PROJECT" "$@"; }}
. {script}
lock_acquire deploy
[ -z "$LOCK_GEN" ] || {{ echo "expected no generation"; exit 3; }}
printf 'started=9\\nholder=other\\n' > "$STUB/bucket/serving/locks/stoa-api"
lock_release""",
        ],
        env=d.env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "isn't this run's any more" in r.stderr
    assert d.lock.exists() and "other" in d.lock.read_text()

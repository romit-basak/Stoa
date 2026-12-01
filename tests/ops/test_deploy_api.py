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
  "auth list") [ -f "$S/no_login" ] || echo me@example.com; exit 0 ;;
  "auth configure-docker") exit 0 ;;
  "storage cat") cat "$S/current"; exit 0 ;;
  "storage ls") [ -f "$S/incomplete" ] && exit 1; exit 0 ;;
  "storage cp") mkdir -p "${@: -1}/$(basename "${@: -2:1}")"; exit 0 ;;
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
        }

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
    assert "--remove-tags candidate" in calls[-1]
    assert "docker build" in d.calls and "docker push" in d.calls
    o = d.outputs
    assert (
        o["deploy"] == "true"
        and o["previous"] == "rev-old"
        and o["revision"] == "rev-new"
    )
    assert o["tag"].endswith(f":{RELEASE}-{d.commit}") and o["url"] == URL
    assert o["release_json"].endswith(f"{RELEASE}/release.json")


def test_failed_candidate_never_gets_traffic(tmp_path):
    d = _same(tmp_path)
    (tmp_path / "smoke").write_text("1\n")
    r = d.run("--force")
    assert r.returncode == 1
    assert "failed its smoke test; rev-old keeps serving" in r.stderr
    assert "update-traffic" in d.calls  # only to remove the tag
    assert "--to-revisions" not in d.calls
    assert "--remove-tags candidate" in d.calls.splitlines()[-1]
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
    assert "--remove-tags candidate" in calls.splitlines()[-1]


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

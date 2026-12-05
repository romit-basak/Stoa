"""The Explore deploy scripts, run for real against stub gcloud, gh, docker and curl.

Covers deploy_api.sh's Explore wiring, deploy_sandbox.sh, deploy_microsim.sh and
smoke_microsim.sh, deploy_cities.sh, deploy_dashboard_cloudrun.sh and demo_day.sh. Each script
is copied into a throwaway repo, so every decision runs the real code while no cloud call is
made. The stub gcloud keeps one folder per service (svc/<name>.url, .json, .latest) and logs
every call; `run deploy` also writes its arguments as JSON, so the env vars can be parsed the
way gcloud parses them.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tests.ops.test_deploy_api import GCLOUD, RELEASE, Deploy, _same

REPO = Path(__file__).resolve().parents[2]
OPS = REPO / "ops" / "gcp"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


# Handles the run, projects, builds and iam calls per service; anything else (auth list, the
# deploy lock's storage calls) falls through to test_deploy_api's stub.
PREFIX = r"""
S="$STUB"; a=("$@"); [ "$1" = --project ] && a=("${@:3}")
svc_dir="$S/svc"; mkdir -p "$svc_dir"
case "${a[0]} ${a[1]} ${a[2]}" in
  "run services describe")
    echo "gcloud $*" >> "$S/calls"; d="$svc_dir/${a[3]}"
    case "$*" in
      *"value(status.url)"*) [ -s "$d.url" ] || exit 1; cat "$d.url" ;;
      *latestCreatedRevisionName*) cat "$d.latest" 2>/dev/null || echo "${a[3]}-rev" ;;
      *json*) [ -f "$d.json" ] || exit 1; cat "$d.json" ;;
    esac
    exit 0 ;;
  "run services update" | "run services update-traffic")
    echo "gcloud $*" >> "$S/calls"
    case "$*" in *cpu-throttling*) echo "${a[3]}-new" > "$svc_dir/${a[3]}.latest" ;; esac
    exit 0 ;;
  "run services add-iam-policy-binding")
    echo "gcloud $*" >> "$S/calls"
    for x in "$@"; do
      [ -f "$S/iam_fail" ] && [ "$x" = "serviceAccount:$(cat "$S/iam_fail")" ] && exit 1
    done
    exit 0 ;;
esac
case "${a[0]} ${a[1]}" in
  "run deploy")
    echo "gcloud $*" >> "$S/calls"
    python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$S/deploy_args.jsonl"
    prev=""; for x in "$@"; do [ "$prev" = --env-vars-file ] && cp "$x" "$S/envfile"; prev=$x; done
    [ -s "$svc_dir/${a[2]}.url" ] || echo "https://${a[2]}.run.app" > "$svc_dir/${a[2]}.url"
    exit 0 ;;
  "projects describe") echo 123; exit 0 ;;
  "builds submit")
    echo "gcloud $*" >> "$S/calls"
    prev=""; for x in "$@"; do
      if [ "$prev" = --config ]; then
        if [ "$x" = /dev/stdin ]; then cat; else cat "$x"; fi > "$S/cloudbuild.yaml"
      fi
      prev=$x
    done
    exit 0 ;;
  "auth print-identity-token") echo user-token; exit 0 ;;
  "services enable" | "artifacts repositories") echo "gcloud $*" >> "$S/calls"; exit 0 ;;
esac
"""


def env_of(args: list[str]) -> dict[str, str]:
    """The env vars of one `run deploy`, merged as gcloud's UpdateAction does."""
    env: dict[str, str] = {}
    for flag, value in itertools.pairwise(args):
        if flag != "--set-env-vars":
            continue
        sep = ","
        if value.startswith("^"):
            end = value.index("^", 1)
            sep, value = value[1:end], value[end + 1 :]
        for pair in value.split(sep):
            key, _, val = pair.partition("=")
            assert key not in env, f"gcloud refuses {key} set twice"
            env[key] = val
    return env


def deploys(tmp: Path) -> list[list[str]]:
    f = tmp / "deploy_args.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def python_shim(bin_dir: Path) -> None:
    # The scripts' python3 is this interpreter, which has PyYAML.
    _stub(bin_dir / "python3", f'exec "{sys.executable}" "$@"\n')


def service(tmp: Path, name: str, url: str | None = None, **json_doc) -> None:
    d = tmp / "svc"
    d.mkdir(exist_ok=True)
    if url:
        (d / f"{name}.url").write_text(url + "\n")
    if json_doc:
        (d / f"{name}.json").write_text(json.dumps(json_doc))


def run(cmd: list[str], env: dict, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, env=env, check=False, capture_output=True, text=True, **kw
    )


# --- deploy_api.sh: every API service gets the microsim URL and the dashboard origin.


# Only the two Explore services are answered here; the API's own calls go to the deploy stub.
WIRING = r"""
S="$STUB"; a=("$@"); [ "$1" = --project ] && a=("${@:3}")
case "${a[0]} ${a[1]} ${a[2]} ${a[3]}" in
  "run services describe stoa-microsim" | "run services describe stoa-dashboard")
    echo "gcloud $*" >> "$S/calls"; d="$S/svc/${a[3]}"
    case "$*" in
      *"value(status.url)"*) [ -s "$d.url" ] || exit 1; cat "$d.url" ;;
      *json*) [ -f "$d.json" ] || exit 1; cat "$d.json" ;;
    esac
    exit 0 ;;
esac
if [ "${a[0]} ${a[1]}" = "run deploy" ]; then
  python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >> "$S/deploy_args.jsonl"
fi
"""


def wired(tmp: Path, *, microsim: bool = True, dashboard: bool = True) -> Deploy:
    d = _same(tmp)
    _stub(tmp / "bin" / "gcloud", WIRING + GCLOUD)
    if microsim:
        service(tmp, "stoa-microsim", "https://stoa-microsim-x.a.run.app")
    if dashboard:
        service(
            tmp,
            "stoa-dashboard",
            status={"url": "https://stoa-dashboard-x.a.run.app"},
            metadata={
                "annotations": {
                    "run.googleapis.com/urls": json.dumps(
                        [
                            "https://stoa-dashboard-123.us-east1.run.app",
                            "https://stoa-dashboard-x.a.run.app",
                        ]
                    )
                }
            },
        )
    return d


def test_every_api_deploy_carries_the_microsim_url_and_the_dashboard_origins(tmp_path):
    d = wired(tmp_path)
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    (args,) = deploys(tmp_path)
    env = env_of(args)
    assert env["STOA_SITE"] == "melbourne" and env["NUMBA_NUM_THREADS"] == "4"
    assert env["STOA_MICROSIM_URL"] == "https://stoa-microsim-x.a.run.app"
    assert env["STOA_MICROSIM_AUDIENCE"] == env["STOA_MICROSIM_URL"]
    assert env["STOA_CORS_ORIGINS"].split(",") == [
        "https://stoa-dashboard-x.a.run.app",
        "https://stoa-dashboard-123.us-east1.run.app",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]
    assert "explore wiring:" in r.stdout


def test_nothing_is_added_when_no_explore_service_exists(tmp_path):
    d = wired(tmp_path, microsim=False, dashboard=False)
    r = d.run("--force")
    assert r.returncode == 0, r.stderr
    (args,) = deploys(tmp_path)
    assert set(env_of(args)) == {"STOA_SITE", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"}
    assert "nothing added" in r.stdout


def test_wiring_can_be_given_turned_off_or_left_to_extra_env(tmp_path):
    d = wired(tmp_path)
    d.env.update(
        STOA_API_CORS_ORIGINS="https://a.example,https://b.example",
        STOA_API_EXTRA_ENV="STOA_MICROSIM_URL=https://elsewhere",
    )
    assert d.run("--force").returncode == 0
    env = env_of(deploys(tmp_path)[-1])
    assert env["STOA_CORS_ORIGINS"] == "https://a.example,https://b.example"
    # Left to STOA_API_EXTRA_ENV, which deploy_api.sh passes on once it reads it.
    assert env.get("STOA_MICROSIM_URL") in (None, "https://elsewhere")
    assert env["STOA_MICROSIM_AUDIENCE"] == "https://stoa-microsim-x.a.run.app"

    d.env.update(STOA_EXPLORE_WIRING="0")
    del d.env["STOA_API_EXTRA_ENV"]
    assert d.run("--force").returncode == 0
    assert "STOA_CORS_ORIGINS" not in env_of(deploys(tmp_path)[-1])


def test_extra_flags_reach_the_deploy(tmp_path):
    d = wired(tmp_path)
    d.env["STOA_API_EXTRA_FLAGS"] = "--no-cpu-throttling --service-account sa@p.iam"
    assert d.run("--force").returncode == 0
    args = deploys(tmp_path)[-1]
    assert "--no-cpu-throttling" in args
    assert args[args.index("--service-account") + 1] == "sa@p.iam"


# --- deploy_sandbox.sh: deploy_api.sh for stoa-api-sandbox, with the sandbox's settings.


def sandbox_repo(tmp: Path, deploy_api: str | None = None) -> Path:
    gcp = tmp / "repo" / "ops" / "gcp"
    gcp.mkdir(parents=True)
    shutil.copy(OPS / "deploy_sandbox.sh", gcp)
    if deploy_api is None:
        shutil.copy(OPS / "deploy_api.sh", gcp)
    else:
        _stub(gcp / "deploy_api.sh", deploy_api)
    return gcp / "deploy_sandbox.sh"


def test_sandbox_sets_its_service_env_and_flags_and_passes_options_on(tmp_path):
    script = sandbox_repo(
        tmp_path,
        "# EXTRA_ENV=${STOA_API_EXTRA_ENV:-}\n"
        'env | grep -E "^STOA_" | sort > "$OUT"; echo "args $*" >> "$OUT"\n',
    )
    out = tmp_path / "out"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("STOA_") or k == "STOA_GCP_PROJECT"
    }
    r = run(["bash", str(script), "--cloud-build", "--force"], {**env, "OUT": str(out)})
    assert r.returncode == 0, r.stderr
    got = dict(
        line.split("=", 1) for line in out.read_text().splitlines() if "=" in line
    )
    assert got["STOA_API_SERVICE"] == "stoa-api-sandbox"
    assert got["STOA_SITE"] == "melbourne"
    assert got["STOA_API_CPU"] == "4" and got["STOA_API_MEMORY"] == "8Gi"
    assert (
        got["STOA_API_EXTRA_ENV"] == "STOA_SANDBOX=1,STOA_SANDBOX_BUCKET=stoa-dvc-data"
    )
    assert got["STOA_API_EXTRA_FLAGS"] == (
        "--no-cpu-throttling --service-account stoa-sandbox@stoa-511822.iam.gserviceaccount.com"
    )
    assert "args --cloud-build --force" in out.read_text()


def test_sandbox_refuses_a_deploy_api_without_extra_env(tmp_path):
    script = sandbox_repo(tmp_path, "exit 0\n")
    r = run(["bash", str(script)], dict(os.environ))
    assert r.returncode == 1 and "STOA_API_EXTRA_ENV" in r.stderr


@pytest.mark.skipif(
    "EXTRA_ENV=${STOA_API_EXTRA_ENV" not in (OPS / "deploy_api.sh").read_text(),
    reason="needs deploy_api.sh with STOA_API_EXTRA_ENV (romit/latency-profile)",
)
def test_sandbox_through_the_real_deploy_api(tmp_path):
    d = wired(tmp_path)
    shutil.copy(OPS / "deploy_sandbox.sh", d.repo / "ops" / "gcp")
    d.env["STOA_API_EXTRA_ENV"] = "STOA_MICROSIM_URL=https://given"
    r = run(
        ["bash", str(d.repo / "ops" / "gcp" / "deploy_sandbox.sh"), "--force"], d.env
    )
    assert r.returncode == 0, r.stderr
    args = deploys(tmp_path)[-1]
    assert args[args.index("run") + 2] == "stoa-api-sandbox"
    assert "--no-cpu-throttling" in args and "--service-account" in args
    env = env_of(args)  # no key twice
    assert env["STOA_SANDBOX"] == "1" and env["STOA_SANDBOX_BUCKET"] == "stoa-dvc-data"
    assert env["STOA_MICROSIM_URL"] == "https://given"
    assert "STOA_CORS_ORIGINS" in env


# --- deploy_microsim.sh and smoke_microsim.sh.


class Microsim:
    URL = "https://stoa-microsim-x.a.run.app"

    def __init__(self, tmp: Path, *, live: bool, smoke: int = 0):
        self.tmp = tmp
        self.repo = tmp / "repo"
        gcp = self.repo / "ops" / "gcp"
        gcp.mkdir(parents=True)
        for d in ("src", "configs"):
            (self.repo / d).mkdir()
            (self.repo / d / "x.txt").write_text("x")
        shutil.copy(OPS / "deploy_microsim.sh", gcp)
        (gcp / "microsim.Dockerfile").write_text("FROM scratch\n")
        _stub(
            gcp / "smoke_microsim.sh",
            f'echo "smoke $*" >> "$STUB/calls"; exit {smoke}\n',
        )
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git[:3], "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "init"], check=True)
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        _stub(bin_dir / "gcloud", PREFIX + GCLOUD)
        _stub(bin_dir / "docker", 'echo "docker $*" >> "$STUB/calls"\n')
        (tmp / "calls").write_text("")
        if live:
            service(
                tmp,
                "stoa-microsim",
                self.URL,
                status={"traffic": [{"revisionName": "ms-old", "percent": 100}]},
            )
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "STUB": str(tmp),
            "TMPDIR": str(tmp),
        }

    def run(self, *args: str) -> subprocess.CompletedProcess:
        return run(
            ["bash", str(self.repo / "ops" / "gcp" / "deploy_microsim.sh"), *args],
            self.env,
        )

    @property
    def calls(self) -> list[str]:
        return (self.tmp / "calls").read_text().splitlines()


def test_microsim_first_deploy_is_private_and_sized_for_one_run(tmp_path):
    m = Microsim(tmp_path, live=False)
    r = m.run()
    assert r.returncode == 0, r.stderr
    (args,) = deploys(tmp_path)
    flags = " ".join(args)
    for flag in (
        "--cpu 2",
        "--memory 4Gi",
        "--concurrency 1",
        "--min-instances 0",
        "--max-instances 2",
        "--timeout 300",
        "--no-allow-unauthenticated",
    ):
        assert flag in flags, flag
    commit = args[args.index("--labels") + 1].removeprefix("stoa-commit=")
    assert args[args.index("--image") + 1].endswith(f"/stoa/stoa-microsim:{commit}")
    grants = [c for c in m.calls if "add-iam-policy-binding" in c]
    assert any(
        "serviceAccount:123-compute@developer.gserviceaccount.com" in c for c in grants
    )
    assert any("serviceAccount:stoa-sandbox@stoa-511822" in c for c in grants)
    assert all("roles/run.invoker" in c for c in grants)
    assert "smoke https://stoa-microsim.run.app" in m.calls
    assert not any("update-traffic" in c for c in m.calls)
    assert any(c.startswith("docker build --platform linux/amd64") for c in m.calls)
    assert not list(tmp_path.glob("stoa-microsim.*"))  # the build context is cleaned up


def test_microsim_update_serves_the_new_revision_or_rolls_back(tmp_path):
    m = Microsim(tmp_path, live=True)
    assert m.run().returncode == 0
    assert any(
        "update-traffic stoa-microsim" in c and "--to-latest" in c for c in m.calls
    )

    bad = Microsim(tmp_path / "bad", live=True, smoke=1)
    r = bad.run()
    assert r.returncode == 1 and "moving traffic back to ms-old" in r.stderr
    assert "--to-revisions ms-old=100" in bad.calls[-1]


def test_microsim_public_skips_the_grants_and_a_missing_account_only_warns(tmp_path):
    m = Microsim(tmp_path, live=False)
    m.env["STOA_MICROSIM_PUBLIC"] = "1"
    assert m.run().returncode == 0
    assert "--allow-unauthenticated" in deploys(tmp_path)[0]
    assert not any("add-iam-policy-binding" in c for c in m.calls)

    p = Microsim(tmp_path / "p", live=False)
    (tmp_path / "p" / "iam_fail").write_text(
        "stoa-sandbox@stoa-511822.iam.gserviceaccount.com"
    )
    r = p.run()
    assert r.returncode == 0, r.stderr
    assert "couldn't grant roles/run.invoker to stoa-sandbox@" in r.stderr


def test_microsim_cloud_build_plan_and_missing_dockerfile(tmp_path):
    m = Microsim(tmp_path, live=False)
    assert m.run("--cloud-build").returncode == 0
    assert any("builds submit" in c for c in m.calls)
    assert not any(c.startswith("docker") for c in m.calls)
    yaml_text = (tmp_path / "cloudbuild.yaml").read_text()
    assert "linux/amd64" in yaml_text and "ops/gcp/microsim.Dockerfile" in yaml_text

    p = Microsim(tmp_path / "plan", live=True)
    r = p.run("--plan")
    assert (
        r.returncode == 0
        and "would deploy" in r.stdout
        and "serving: ms-old" in r.stdout
    )
    assert not deploys(tmp_path / "plan")

    n = Microsim(tmp_path / "none", live=False)
    (n.repo / "ops" / "gcp" / "microsim.Dockerfile").unlink()
    r = n.run()
    assert r.returncode == 1 and "microsim.Dockerfile" in r.stderr


SMOKE_CURL = r"""
for x in "$@"; do case "$x" in Authorization:*) echo "$x" > "$STUB/auth" ;; esac; done
prev=""
for x in "$@"; do [ "$prev" = --data-binary ] && printf '%s' "$x" > "$STUB/body"; prev=$x; done
case "${@: -1}" in
  */health) cat "$STUB/health.json" ;;
  */run) cat "$STUB/run.json" ;;
esac
"""


def smoke(tmp: Path, health: dict, out: dict, **env) -> subprocess.CompletedProcess:
    bin_dir = tmp / "bin"
    bin_dir.mkdir(exist_ok=True)
    _stub(bin_dir / "curl", SMOKE_CURL)
    _stub(bin_dir / "gcloud", PREFIX + GCLOUD)
    (tmp / "health.json").write_text(json.dumps(health))
    (tmp / "run.json").write_text(json.dumps(out))
    full = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB": str(tmp),
        **env,
    }
    return run(["bash", str(OPS / "smoke_microsim.sh"), "https://ms.run.app/"], full)


def run_out(entered=5, crossed=5) -> dict:
    return {
        "stats": {"agents_entered": entered, "runtime_s": 0.01},
        "counts_5min": [{"block_s": 0, "crossing": crossed}],
    }


def test_microsim_smoke_passes_on_the_corridor_with_a_token(tmp_path):
    r = smoke(tmp_path, {"status": "ok", "jupedsim": "1.4.2"}, run_out())
    assert r.returncode == 0, r.stderr
    assert "microsim smoke passed" in r.stdout
    assert (tmp_path / "auth").read_text().strip() == "Authorization: Bearer user-token"
    body = json.loads((tmp_path / "body").read_text())
    # What chokepoint_run.check asks for, inside its limits (2,000 agents, 15 minutes).
    assert {"area", "paths", "line", "agents", "minutes"} <= set(body)
    assert len(body["agents"]) == 5 and 0 < body["minutes"] <= 15
    assert {a["route"] for a in body["agents"]} <= {p["route"] for p in body["paths"]}


@pytest.mark.parametrize(
    "health,out,message",
    [
        ({"status": "down", "jupedsim": None}, run_out(), "/health"),
        ({"status": "ok", "jupedsim": "1.4.2"}, run_out(crossed=3), "/run"),
    ],
    ids=["no-jupedsim", "lost-walkers"],
)
def test_microsim_smoke_fails_loudly(tmp_path, health, out, message):
    r = smoke(tmp_path, health, out, STOA_SMOKE_TOKEN="none")
    assert r.returncode == 1 and message in r.stderr
    assert not (tmp_path / "auth").exists()


# --- deploy_cities.sh.


def cities(tmp: Path, published: dict[str, str], *args: str) -> tuple:
    gcp = tmp / "repo" / "ops" / "gcp"
    gcp.mkdir(parents=True)
    (tmp / "repo" / "configs").mkdir()
    shutil.copy(REPO / "configs" / "data.yaml", tmp / "repo" / "configs")
    shutil.copy(OPS / "deploy_cities.sh", gcp)
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    python_shim(bin_dir)
    _stub(bin_dir / "gh", 'echo "gh $*" >> "$STUB/calls"\n')
    rel = tmp / "rel"
    rel.mkdir()
    for site, name in published.items():
        (rel / site).write_text(name + "\n")
    _stub(
        bin_dir / "gcloud",
        'site=$(basename "$(dirname "${@: -1}")"); cat "$STUB/rel/$site" 2>/dev/null\n',
    )
    (tmp / "calls").write_text("")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "STUB": str(tmp)}
    r = run(["bash", str(gcp / "deploy_cities.sh"), *args], env)
    return r, (tmp / "calls").read_text().splitlines()


def test_cities_start_the_workflow_per_published_site(tmp_path):
    r, calls = cities(tmp_path, {"boston": RELEASE, "manhattan": RELEASE}, "--force")
    assert r.returncode == 0, r.stderr
    assert calls == [
        "gh workflow run deploy-api.yml --ref main -f site=boston -f force=true",
        "gh workflow run deploy-api.yml --ref main -f site=manhattan -f force=true",
    ]


def test_cities_stop_with_the_publish_command_when_a_release_is_missing(tmp_path):
    r, calls = cities(tmp_path, {"boston": RELEASE})
    assert r.returncode == 1 and calls == []
    assert "src.serving.publish --site manhattan" in r.stderr


@pytest.mark.parametrize(
    "site,message",
    [
        ("atlantis", "isn't a site"),
        ("melbourne", "stoa-api"),
        ("neu_boston", "Cloud Run"),
    ],
)
def test_cities_refuse_sites_they_cant_deploy(tmp_path, site, message):
    r, calls = cities(tmp_path, {site: RELEASE}, site)
    assert r.returncode == 1 and message in r.stderr and calls == []


# --- deploy_dashboard_cloudrun.sh: STOA_EXPLORE_CONFIG from the deployed services.


def dashboard(tmp: Path, **env) -> subprocess.CompletedProcess:
    gcp = tmp / "repo" / "ops" / "gcp"
    gcp.mkdir(parents=True)
    shutil.copy(OPS / "deploy_dashboard_cloudrun.sh", gcp)
    (gcp / "dashboard.Dockerfile").write_text("FROM scratch\n")
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    _stub(bin_dir / "gcloud", PREFIX + GCLOUD)
    (tmp / "calls").write_text("")
    full = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB": str(tmp),
        "TMPDIR": str(tmp),
        **env,
    }
    return run(["bash", str(gcp / "deploy_dashboard_cloudrun.sh")], full)


def test_dashboard_gets_the_explore_config_of_the_services_that_exist(tmp_path):
    service(tmp_path, "stoa-api", "https://stoa-api-x.a.run.app")
    service(tmp_path, "stoa-api-boston", "https://stoa-api-boston-x.a.run.app")
    service(tmp_path, "stoa-api-sandbox", "https://stoa-api-sandbox-x.a.run.app")
    r = dashboard(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "stoa-api-manhattan isn't deployed" in r.stdout
    (args,) = deploys(tmp_path)
    assert "--env-vars-file" in args and "--set-env-vars" not in args
    env = json.loads((tmp_path / "envfile").read_text())
    assert env["STOA_API_URL"] == "https://stoa-api-x.a.run.app"
    assert env["STOA_DASHBOARD_GCS"] == "gs://stoa-dvc-data/dashboard"
    explore = json.loads(env["STOA_EXPLORE_CONFIG"])
    assert explore == {
        "sites": {
            "melbourne": {"url": "https://stoa-api-x.a.run.app", "label": "Melbourne"},
            "boston": {"url": "https://stoa-api-boston-x.a.run.app", "label": "Boston"},
        },
        "sandbox_url": "https://stoa-api-sandbox-x.a.run.app",
    }
    assert not list(tmp_path.glob("stoa-dashboard-env.*"))


def test_dashboard_replay_url_and_no_sandbox(tmp_path):
    service(tmp_path, "stoa-api", "https://stoa-api-x.a.run.app")
    r = dashboard(tmp_path, STOA_EXPLORE_REPLAY_URL="https://replays.example/")
    assert r.returncode == 0, r.stderr
    assert "drawn boxes aren't offered" in r.stdout
    explore = json.loads(
        json.loads((tmp_path / "envfile").read_text())["STOA_EXPLORE_CONFIG"]
    )
    assert explore["replay_url"] == "https://replays.example/"
    assert "sandbox_url" not in explore and list(explore["sites"]) == ["melbourne"]


# --- demo_day.sh.


def svc_json(
    rev, *, cpu="4", memory="8Gi", latest=None, pinned=True, rmin="0", smin=None
):
    traffic = {"revisionName": rev, "percent": 100}
    if not pinned:
        traffic["latestRevision"] = True
    doc = {
        "metadata": {
            "annotations": {} if smin is None else {"run.googleapis.com/minScale": smin}
        },
        "spec": {
            "template": {
                "metadata": {"annotations": {"autoscaling.knative.dev/minScale": rmin}},
                "spec": {
                    "containers": [
                        {"resources": {"limits": {"cpu": cpu, "memory": memory}}}
                    ]
                },
            }
        },
        "status": {"traffic": [traffic], "latestCreatedRevisionName": latest or rev},
    }
    return doc


def demo(tmp: Path, action: str, services: dict[str, dict]) -> tuple:
    gcp = tmp / "repo" / "ops" / "gcp"
    gcp.mkdir(parents=True)
    shutil.copy(OPS / "demo_day.sh", gcp)
    shutil.copy(OPS / "deploy_lock.sh", gcp)
    bin_dir = tmp / "bin"
    bin_dir.mkdir()
    _stub(bin_dir / "gcloud", PREFIX + GCLOUD)
    (tmp / "calls").write_text("")
    for name, doc in services.items():
        service(tmp, name, **doc)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB": str(tmp),
        "STOA_DEPLOY_LOCK_POLL": "0.2",
        "STOA_DEPLOY_LOCK_RETRY": "0.1",
    }
    r = run(["bash", str(gcp / "demo_day.sh"), action], env)
    return r, (tmp / "calls").read_text().splitlines()


FLEET = {
    "stoa-api": svc_json("api-1"),
    "stoa-api-boston": svc_json("bos-1", memory="12Gi"),
    "stoa-api-sandbox": svc_json("sbx-1"),
    "stoa-microsim": svc_json("ms-1", cpu="2", memory="4Gi", pinned=False),
    "stoa-dashboard": svc_json("dash-1", cpu="1000m", memory="512Mi", pinned=False),
}


def test_demo_up_warms_every_service_and_prints_the_hourly_cost(tmp_path):
    r, calls = demo(tmp_path, "up", FLEET)
    assert r.returncode == 0, r.stderr
    assert "stoa-api-manhattan: not deployed, skipped" in r.stdout
    for name in FLEET:
        assert any(f"services update {name} " in c and "--min 1" in c for c in calls), (
            name
        )
        assert any(
            f"services update {name} " in c and "--no-cpu-throttling" in c
            for c in calls
        )
    # Pinned services move to the new revision; latest-following ones get it on their own.
    assert any(
        "update-traffic stoa-api " in c and "--to-revisions stoa-api-new=100" in c
        for c in calls
    )
    assert not any("update-traffic stoa-microsim" in c for c in calls)
    # 4 vCPU/8 GiB 0.3168 (x2), 4/12 0.3456, 2/4 0.1584, 1/0.5 0.0684 per hour.
    assert "about $1.2060 an hour ($28.94 a day)" in r.stdout
    assert "ops/gcp/demo_day.sh down" in r.stdout
    # Each API service was changed under its deploy lock, and no lock is left.
    assert sum(c.startswith("lock-create ") for c in calls) == 3
    assert sum(c.startswith("lock-rm ") for c in calls) == 3
    locks = tmp_path / "bucket" / "serving" / "locks"
    assert not any((locks / name).exists() for name in FLEET)


def test_demo_leaves_cpu_alone_when_the_latest_revision_isnt_serving(tmp_path):
    fleet = {"stoa-api": svc_json("api-1", latest="api-2-failed")}
    r, calls = demo(tmp_path, "up", fleet)
    assert r.returncode == 0, r.stderr
    assert "CPU left as is" in r.stderr
    assert any("--min 1" in c for c in calls)
    assert not any("cpu-throttling" in c for c in calls)


def test_demo_down_throttles_all_but_the_sandbox_and_flags_revision_minimums(tmp_path):
    fleet = {
        "stoa-api": svc_json("api-1", rmin="1", smin="1"),
        "stoa-api-sandbox": svc_json("sbx-1"),
    }
    for doc in fleet.values():
        ann = doc["spec"]["template"]["metadata"]["annotations"]
        ann["run.googleapis.com/cpu-throttling"] = "false"
    r, calls = demo(tmp_path, "down", fleet)
    assert r.returncode == 0, r.stderr
    assert any("services update stoa-api " in c and "--min 0" in c for c in calls)
    assert any(
        "services update stoa-api " in c and "--cpu-throttling" in c for c in calls
    )
    assert any(
        "services update stoa-api-sandbox " in c and "--min 0" in c for c in calls
    )
    assert not any("stoa-api-sandbox" in c and "cpu-throttling" in c for c in calls)
    assert "revision keeps 1 instance(s)" in r.stderr


def test_demo_status_changes_nothing(tmp_path):
    r, calls = demo(tmp_path, "status", FLEET)
    assert r.returncode == 0, r.stderr
    assert not any("services update" in c or "lock-" in c for c in calls)
    assert "$1.2060 an hour" in r.stdout


def test_scripts_parse():
    for name in (
        "deploy_api.sh",
        "deploy_sandbox.sh",
        "deploy_microsim.sh",
        "smoke_microsim.sh",
        "deploy_cities.sh",
        "deploy_dashboard_cloudrun.sh",
        "demo_day.sh",
    ):
        r = run(["bash", "-n", str(OPS / name)], dict(os.environ))
        assert r.returncode == 0, (name, r.stderr)

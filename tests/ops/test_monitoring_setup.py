"""ops/gcp/monitoring_setup.sh, run for real against stub gcloud and curl.

The script and its templates are copied into a throwaway folder, so every decision (create or
update, which channels, what the policies say) runs the real code while no cloud call is made.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

OPS = Path(__file__).resolve().parents[2] / "ops" / "gcp"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


GCLOUD = r"""
S="$STUB"; echo "gcloud $*" >> "$S/calls"
[ "$1" = --project ] && shift 2
key() { # the value of --$1=... among the remaining arguments
  local k=$1; shift
  for a in "$@"; do case "$a" in --$k=*) echo "${a#*=}"; return ;; esac; done
}
case "$1 $2 $3" in
  "auth list "*) echo me@example.com; exit 0 ;;
  "auth print-access-token"*) echo tok; exit 0 ;;
  "services enable "*) exit 0 ;;
  "run services describe") echo https://stoa-api-test.a.run.app; exit 0 ;;
  "logging metrics describe") [ -f "$S/metric_$4" ]; exit ;;
  "logging metrics create")
    touch "$S/metric_$4"; cp "$(key config-from-file "$@")" "$S/metric_$4.yaml"; exit 0 ;;
  "logging metrics update") exit 0 ;;
  "monitoring uptime list-configs") cat "$S/uptime" 2>/dev/null; exit 0 ;;
  "monitoring uptime create")
    echo projects/p/uptimeCheckConfigs/stoa-api-health-abc123 | tee "$S/uptime"; exit 0 ;;
  "monitoring uptime update") exit 0 ;;
  "monitoring policies list")
    f=$(key filter "$@"); title=${f#displayName=\"}; title=${title%\"}
    grep -F "	$title" "$S/policies" 2>/dev/null | cut -f1; exit 0 ;;
  "monitoring policies create")
    p=$(key policy-from-file "$@"); n=$(wc -l < "$S/policies" 2>/dev/null || echo 0); n=$((n + 0))
    t=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["displayName"])' "$p")
    printf 'projects/p/alertPolicies/%s\t%s\n' "$n" "$t" >> "$S/policies"
    cp "$p" "$S/policy_$n.json"; exit 0 ;;
  "monitoring policies update") exit 0 ;;
  "projects add-iam-policy-binding "*) exit 0 ;;
esac
echo "unexpected gcloud call: $*" >&2; exit 1
"""

CURL = r"""
S="$STUB"; method=GET body=""
while [ $# -gt 0 ]; do
  case "$1" in
    -X) method=$2; shift 2 ;;
    -H) shift 2 ;;
    -d) body=$2; shift 2 ;;
    -*) shift ;;
    *) url=$1; shift ;;
  esac
done
echo "curl $method $url" >> "$S/calls"
[ -f "$S/channels.json" ] || echo '{"notificationChannels": []}' > "$S/channels.json"
if [ "$method" = GET ]; then cat "$S/channels.json"; exit 0; fi
python3 - "$S/channels.json" "$body" <<'PY'
import json, sys
path, body = sys.argv[1], json.loads(sys.argv[2])
data = json.load(open(path))
body["name"] = f"projects/p/notificationChannels/{len(data['notificationChannels']) + 1}"
data["notificationChannels"].append(body)
json.dump(data, open(path, "w"))
print(json.dumps(body))
PY
"""


@pytest.fixture
def env(tmp_path):
    ops = tmp_path / "repo" / "ops" / "gcp"
    ops.mkdir(parents=True)
    shutil.copy(OPS / "monitoring_setup.sh", ops)
    shutil.copytree(OPS / "monitoring", ops / "monitoring")
    stub = tmp_path / "stub"
    bin_ = stub / "bin"
    bin_.mkdir(parents=True)
    _stub(bin_ / "gcloud", GCLOUD)
    _stub(bin_ / "curl", CURL)
    # One address already has a channel (the budget alerts made one), so it is reused.
    (stub / "channels.json").write_text(
        json.dumps(
            {
                "notificationChannels": [
                    {
                        "type": "email",
                        "name": "projects/p/notificationChannels/77",
                        "labels": {"email_address": "B@example.com"},
                    }
                ]
            }
        )
    )
    return ops / "monitoring_setup.sh", stub


def run(script: Path, stub: Path, *args: str) -> subprocess.CompletedProcess:
    e = {
        "PATH": f"{stub / 'bin'}:{os.environ['PATH']}",
        "STUB": str(stub),
        "STOA_ALERT_EMAILS": "a@example.com, b@example.com",
        "HOME": str(stub),
        "TMPDIR": str(stub),
    }
    return subprocess.run(
        ["bash", str(script), *args],
        env=e,
        capture_output=True,
        text=True,
        check=False,
    )


def calls(stub: Path) -> list[str]:
    return (stub / "calls").read_text().splitlines()


def test_first_run_creates_everything(env):
    script, stub = env
    r = run(script, stub)
    assert r.returncode == 0, r.stderr
    c = calls(stub)
    assert any(
        "services enable monitoring.googleapis.com logging.googleapis.com" in x
        for x in c
    )
    for m in ("stoa_api_predictions", "stoa_api_mean_log_prediction"):
        assert any(f"logging metrics create {m}" in x for x in c)
        text = (stub / f"metric_{m}.yaml").read_text()
        assert 'service_name="stoa-api"' in text and "__" not in text
    up = next(x for x in c if "monitoring uptime create" in x)
    assert "host=stoa-api-test.a.run.app" in up and "--path=/health" in up
    # One new channel; the existing one for b@ is reused.
    assert sum("curl POST" in x for x in c) == 1
    p0 = json.loads((stub / "policy_0.json").read_text())
    p1 = json.loads((stub / "policy_1.json").read_text())
    assert "uptime" in p0["displayName"]
    assert (
        'check_id="stoa-api-health-abc123"'
        in p0["conditions"][0]["conditionThreshold"]["filter"]
    )
    cond = p1["conditions"][0]["conditionThreshold"]
    assert cond["thresholdValue"] == 0.05 and "5xx" in cond["filter"]
    assert cond["aggregations"][0]["alignmentPeriod"] == "600s"
    assert "__" not in json.dumps(p0) + json.dumps(p1)
    for p in (p0, p1):
        assert p["notificationChannels"] == [
            "projects/p/notificationChannels/2",
            "projects/p/notificationChannels/77",
        ]
    iam = next(x for x in c if "add-iam-policy-binding" in x)
    assert "serviceAccount:stoa-airflow-dvc@stoa-511822.iam.gserviceaccount.com" in iam
    assert "roles/logging.viewer" in iam


def test_a_second_run_updates_and_creates_nothing(env):
    script, stub = env
    assert run(script, stub).returncode == 0
    (stub / "calls").write_text("")
    r = run(script, stub)
    assert r.returncode == 0, r.stderr
    c = calls(stub)
    assert not [x for x in c if " create" in x or "curl POST" in x]
    assert sum("logging metrics update" in x for x in c) == 2
    assert sum("monitoring policies update" in x for x in c) == 2
    assert any(
        "monitoring uptime update projects/p/uptimeCheckConfigs/" in x for x in c
    )


def test_plan_changes_nothing(env):
    script, stub = env
    r = run(script, stub, "--plan")
    assert r.returncode == 0, r.stderr
    changing = ("create", "update", "enable", "add-iam", "curl POST")
    assert not [x for x in calls(stub) if any(w in x for w in changing)]
    assert "would run" in r.stdout

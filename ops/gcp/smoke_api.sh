#!/usr/bin/env bash
# Check a deployed prediction API end to end (deploy-api.yml runs it before and after moving
# traffic; run it by hand to verify a deployment).
#
#   ops/gcp/smoke_api.sh <base url> [expected release]
#
# Passes when /health lists both variants, /model serves the expected release (if given), and
# /predict returns a sane prediction from each variant for a sensor segment (the one /model
# names, since segment IDs change with the OSM extract) at 08:00 and 13:00 tomorrow,
# Melbourne time (the forecast's range). Exits non-zero on the first failure.
# For a service that isn't public, set STOA_SMOKE_TOKEN=$(gcloud auth print-identity-token).
set -euo pipefail
url=${1:?usage: smoke_api.sh <base url> [expected release]}
url=${url%/}
want=${2:-}
segment=${STOA_SMOKE_SEGMENT:-} # default: the sensor segment GET /model names

fail() { echo "SMOKE FAIL: $*" >&2; exit 1; }
auth=()
[[ -n "${STOA_SMOKE_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $STOA_SMOKE_TOKEN")
get() {
  curl -sS --fail-with-body --retry 5 --retry-all-errors --retry-delay 3 --max-time 120 \
    ${auth[@]+"${auth[@]}"} "$@"
}

health=$(get "$url/health") || fail "/health: $health"
echo "health: $health"
for v in rich portable; do
  grep -q "\"$v\"" <<<"$health" || fail "/health doesn't list $v"
done

model=$(get "$url/model") || fail "/model: $model"
release=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("release") or "")' <<<"$model")
echo "release: ${release:-none}"
if [[ -z "$segment" ]]; then
  segment=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("example_segment_id") or "")' <<<"$model")
  [[ -n "$segment" ]] || fail "/model names no example segment; set STOA_SMOKE_SEGMENT"
fi
if [[ -n "$want" && "$release" != "$want" ]]; then
  fail "serving release '$release', expected '$want'"
fi

read -r h1 h2 < <(python3 -c '
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
d = (datetime.now(ZoneInfo("Australia/Melbourne")) + timedelta(days=1)).date()
print(f"{d}T08:00 {d}T13:00")')
for v in rich portable; do
  body="{\"variant\":\"$v\",\"segment_ids\":[\"$segment\"],\"hours\":[\"$h1\",\"$h2\"]}"
  out=$(get "$url/predict" -H 'content-type: application/json' -d "$body") || fail "/predict $v: $out"
  OUT=$out python3 - "$v" <<'PY' || fail "/predict $v returned $out"
import json, os, sys
r = json.loads(os.environ["OUT"])
preds = r["predictions"]
assert len(preds) == 2, "expected 2 predictions"
for p in preds:
    assert 0 <= p["lower"] <= p["predicted_count"] <= p["upper"], p
    assert p["predicted_count"] > 0, p
print(f"{sys.argv[1]}: {r['model_version']}: "
      + ", ".join(f"{p['hour']} {p['predicted_count']:.0f} [{p['lower']:.0f}-{p['upper']:.0f}]" for p in preds))
PY
done
echo "SMOKE OK: $url"

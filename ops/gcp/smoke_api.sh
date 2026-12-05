#!/usr/bin/env bash
# Check a deployed prediction API end to end (deploy-api.yml runs it before and after moving
# traffic; run it by hand to verify a deployment).
#
#   ops/gcp/smoke_api.sh <base url> [expected release]
#
# Passes when /health lists every variant the site serves (`variants_served` in /model), /model
# serves the expected release (if given), and /predict returns a sane prediction from each of
# those variants for a sensor segment (the one /model names, since segment IDs change with the
# OSM extract) at 08:00 and 13:00 tomorrow, in the site's own time zone (the forecast's range). Then the agent and map routes, which read the graph
# and OSM layers in the release: a session is created and runs one hour on that segment (no
# LLM, no network edit), /map/segments answers for a small box around the site's centre,
# /map/venues answers, and /storefronts/compare answers for the centre (a candidate there may
# not snap to a storefront; the check is that the tables loaded). Set STOA_SMOKE_STOREFRONTS=0
# for a site without storefront tables. Closures and walkers are left out: they take minutes.
# A sandbox (/model says "sandbox": true) gets /health, /model and its /sites routes only.
# Exits non-zero on the first failure.
# For a service that isn't public, set STOA_SMOKE_TOKEN=$(gcloud auth print-identity-token).
set -euo pipefail
url=${1:?usage: smoke_api.sh <base url> [expected release]}
url=${url%/}
want=${2:-}
segment=${STOA_SMOKE_SEGMENT:-} # default: the sensor segment GET /model names

fail() { echo "SMOKE FAIL: $*" >&2; exit 1; }
# Responses go to Python through a file: a large one (the map segments) passed in an
# environment variable or argument exceeds Linux's 128 KB limit on a single string.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
keep() { local f; f=$(mktemp "$tmp/out.XXXXXX"); printf '%s' "$1" > "$f"; echo "$f"; }
auth=()
[[ -n "${STOA_SMOKE_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $STOA_SMOKE_TOKEN")
get() {
  curl -sS --fail-with-body --retry 5 --retry-all-errors --retry-delay 3 --max-time 120 \
    ${auth[@]+"${auth[@]}"} "$@"
}

health=$(get "$url/health") || fail "/health: $health"
echo "health: $health"
model=$(get "$url/model") || fail "/model: $model"
# A site other than the training site serves the portable model only.
variants=$(python3 -c 'import json,sys; print(" ".join(json.load(sys.stdin).get("variants_served") or ["rich", "portable"]))' <<<"$model")
for v in $variants; do
  grep -q "\"$v\"" <<<"$health" || fail "/health doesn't list $v"
done
release=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("release") or "")' <<<"$model")
echo "release: ${release:-none}"
if [[ -n "$want" && "$release" != "$want" ]]; then
  fail "serving release '$release', expected '$want'"
fi

# The sandbox (STOA_SANDBOX=1) serves no site at its root, only drawn boxes under /sites, and
# its /health already fails when it can't write where builds go. Check the box routes answer
# and stop: building a box takes about a minute.
if python3 -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("sandbox") else 1)' <<<"$model"; then
  out=$(get "$url/sites") || fail "/sites: ${out:0:300}"
  OUT=$(keep "$out") python3 -c '
import json, os
r = json.load(open(os.environ["OUT"]))
assert isinstance(r["sites"], list), r
print("sandbox sites:", len(r["sites"]))' || fail "/sites returned ${out:0:300}"
  code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 60 ${auth[@]+"${auth[@]}"} \
    -H 'content-type: application/json' -d '{"bbox":[0,0,1,1]}' "$url/sites") || true
  [[ "$code" == 422 ]] || fail "POST /sites with a box far over 1 km² answered $code, expected 422"
  echo "sandbox refuses an oversized box: ok"
  echo "SMOKE OK: $url"
  exit 0
fi

if [[ -z "$segment" ]]; then
  segment=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("example_segment_id") or "")' <<<"$model")
  [[ -n "$segment" ]] || fail "/model names no example segment; set STOA_SMOKE_SEGMENT"
fi

tz=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("timezone") or "Australia/Melbourne")' <<<"$model")
read -r h1 h2 < <(python3 -c '
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
d = (datetime.now(ZoneInfo(sys.argv[1])) + timedelta(days=1)).date()
print(f"{d}T08:00 {d}T13:00")' "$tz")
day=${h1%T*}
for v in $variants; do
  body="{\"variant\":\"$v\",\"segment_ids\":[\"$segment\"],\"hours\":[\"$h1\",\"$h2\"]}"
  out=$(get "$url/predict" -H 'content-type: application/json' -d "$body") || fail "/predict $v: $out"
  OUT=$(keep "$out") python3 - "$v" <<'PY' || fail "/predict $v returned $out"
import json, os, sys
r = json.load(open(os.environ["OUT"]))
preds = r["predictions"]
assert len(preds) == 2, "expected 2 predictions"
for p in preds:
    assert 0 <= p["lower"] <= p["predicted_count"] <= p["upper"], p
    assert p["predicted_count"] > 0, p
print(f"{sys.argv[1]}: {r['model_version']}: "
      + ", ".join(f"{p['hour']} {p['predicted_count']:.0f} [{p['lower']:.0f}-{p['upper']:.0f}]" for p in preds))
PY
done
site=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["site"])' <<<"$model")
read -r lon lat < <(python3 -c 'import json,sys; c=json.load(sys.stdin)["center"]; print(c[0], c[1])' <<<"$model")
post() { get "$1" -H 'content-type: application/json' -d "$2"; }

session=$(post "$url/agent/sessions" "{\"site\":\"$site\"}") || fail "/agent/sessions: $session"
sid=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])' <<<"$session") \
  || fail "/agent/sessions returned $session"
body="{\"segment_ids\":[\"$segment\"],\"date\":\"$day\",\"from_hour\":8,\"to_hour\":9}"
out=$(post "$url/agent/sessions/$sid/run" "$body") || fail "agent run: $out"
OUT=$(keep "$out") python3 -c '
import json, os
b = json.load(open(os.environ["OUT"]))
assert b.get("bundle_id") and b.get("figures"), b
print("agent run:", b["bundle_id"], b.get("model"))' || fail "agent run returned $out"

box=$(python3 -c "print(f'{$lon-0.002},{$lat-0.002},{$lon+0.002},{$lat+0.002}')")
out=$(get "$url/map/segments?bbox=$box") || fail "/map/segments: ${out:0:300}"
OUT=$(keep "$out") python3 -c '
import json, os
f = json.load(open(os.environ["OUT"]))["features"]
assert f, "no segments around the centre"
print("map segments:", len(f))' || fail "/map/segments returned ${out:0:300}"
out=$(get "$url/map/venues") || fail "/map/venues: ${out:0:300}"
echo "map venues: ok"

if [[ "${STOA_SMOKE_STOREFRONTS:-1}" != 0 ]]; then
  body="{\"candidates\":[{\"lon\":$lon,\"lat\":$lat}],\"date\":\"$day\"}"
  out=$(post "$url/storefronts/compare" "$body") || fail "/storefronts/compare: ${out:0:300}"
  OUT=$(keep "$out") python3 -c '
import json, os
r = json.load(open(os.environ["OUT"]))
assert len(r["candidates"]) == 1, r
print("storefronts:", r["area"], r["model_version"])' || fail "/storefronts/compare returned ${out:0:300}"
fi
echo "SMOKE OK: $url"

#!/usr/bin/env bash
# Check a deployed stoa-microsim service (deploy_microsim.sh runs it after each deploy; run it
# by hand to verify one).
#
#   ops/gcp/smoke_microsim.sh <base url>
#
# Passes when GET /health says "ok" with a JuPedSim version, and POST /run on a tiny synthetic
# corridor (60 m by 6 m, five walkers two seconds apart, one simulated minute) brings all five
# in and counts all five at the line halfway along. The run takes about 0.01 s on a laptop.
# The service is private by default, so the calls carry an ID token: STOA_SMOKE_TOKEN, or
# `gcloud auth print-identity-token` for whoever is logged in (an account with
# roles/run.invoker or run.admin on the service). STOA_SMOKE_TOKEN=none sends no token.
set -euo pipefail
url=${1:?usage: smoke_microsim.sh <base url>}
url=${url%/}

fail() { echo "MICROSIM SMOKE FAIL: $*" >&2; exit 1; }
token=${STOA_SMOKE_TOKEN:-}
if [ -z "$token" ]; then
  token=$(gcloud auth print-identity-token 2>/dev/null || true)
fi
auth=()
if [ -n "$token" ] && [ "$token" != none ]; then auth=(-H "Authorization: Bearer $token"); fi

health=$(curl -sS --fail --max-time 120 --retry 3 --retry-all-errors \
  ${auth[@]+"${auth[@]}"} "$url/health") || fail "GET /health didn't answer 200"
python3 -c '
import json, sys
h = json.loads(sys.argv[1])
assert h.get("status") == "ok" and h.get("jupedsim"), h
print("health ok: JuPedSim", h["jupedsim"])' "$health" || fail "/health: $health"

# Site CRS in metres, as chokepoint.run_request builds it.
request='{"area": {"type": "Polygon", "coordinates": [[[0, -3], [60, -3], [60, 3], [0, 3], [0, -3]]]},
 "paths": [{"route": 0, "coords": [[0, 0], [60, 0]]}],
 "line": [[30, -3], [30, 3]],
 "agents": [{"id": 0, "route": 0, "t_s": 0}, {"id": 1, "route": 0, "t_s": 2},
            {"id": 2, "route": 0, "t_s": 4}, {"id": 3, "route": 0, "t_s": 6},
            {"id": 4, "route": 0, "t_s": 8}],
 "minutes": 1}'
run=$(curl -sS --fail --max-time 150 -X POST -H "Content-Type: application/json" \
  ${auth[@]+"${auth[@]}"} --data-binary "$request" "$url/run") || fail "POST /run didn't answer 200"
python3 -c '
import json, sys
out = json.loads(sys.argv[1])
st = out["stats"]
crossed = sum(c["crossing"] for c in out["counts_5min"])
assert st["agents_entered"] == 5 and crossed == 5, (st, crossed)
print("run ok: 5 walkers entered, 5 counted at the line, %s s" % st["runtime_s"])' "$run" \
  || fail "/run: ${run:0:300}"
echo "microsim smoke passed: $url"

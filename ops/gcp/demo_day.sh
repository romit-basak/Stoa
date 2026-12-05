#!/usr/bin/env bash
# Keep the Explore services warm for a demo or grading window, then put them back to sleep
# (docs/api/deployment.md, "Explore services").
#
#   ops/gcp/demo_day.sh up       # one warm instance each, CPU always allocated
#   ops/gcp/demo_day.sh down     # back to min 0 and throttled CPU: idle costs nothing
#   ops/gcp/demo_day.sh status   # each service's settings now, and the hourly cost of "up"
#
# Services: STOA_DEMO_SERVICES (default the four APIs, stoa-microsim and stoa-dashboard); one
# that isn't deployed is skipped.
# - Minimum instances use the service-level setting (gcloud's --min), which needs no new
#   revision and survives a redeploy (deploy_api.sh sets only the revision-level one).
# - CPU allocation is a revision setting, so changing it makes a revision from the service's
#   template, which is the latest revision created. That is only safe when the latest revision
#   is the one serving: otherwise (a failed candidate, a rollback, a --no-promote preview) the
#   CPU setting is left alone with a warning, and the min-instance change still applies. When
#   traffic is pinned to a revision, it moves to the new one; a later deploy keeps the setting.
# - `down` leaves stoa-api-sandbox's CPU always allocated (STOA_DEMO_KEEP_CPU): its boxes build
#   after POST /sites answers, and with min 0 an idle sandbox costs nothing anyway.
# API services take the deploy lock (deploy_lock.sh), so this never races a deploy.
#
# Reset after grading: `ops/gcp/demo_day.sh down`. "up" bills around the clock (see status).
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
BUCKET=${STOA_SERVING_BUCKET:-stoa-dvc-data}
SERVICES=${STOA_DEMO_SERVICES:-stoa-api stoa-api-boston stoa-api-manhattan stoa-api-sandbox stoa-microsim stoa-dashboard}
KEEP_CPU=${STOA_DEMO_KEEP_CPU:-stoa-api-sandbox}
# Cloud Run, Tier 1 regions (us-east1), instance-based billing (what an always-allocated
# instance pays), USD before the free tier.
PRICE_VCPU_S=${STOA_PRICE_VCPU_S:-0.000018}
PRICE_GIB_S=${STOA_PRICE_GIB_S:-0.000002}
here=$(cd "$(dirname "$0")" && pwd)

action=${1:-}
case "$action" in
  up | down | status) ;;
  -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *) echo "usage: demo_day.sh up|down|status (see --help)" >&2; exit 2 ;;
esac

say() { echo "==> $*"; }
g() { gcloud --project "$PROJECT" "$@"; }

# One line about a service, from its JSON: serving revision, latest created revision, whether
# traffic is pinned, service min, CPU throttling, vCPU and GiB of the template, revision min.
facts() {
  python3 -c '
import json, re, sys
s = json.load(sys.stdin)
st, md = s.get("status", {}), s.get("metadata", {})
tpl = s.get("spec", {}).get("template", {})
ann = tpl.get("metadata", {}).get("annotations", {})
traffic = [t for t in st.get("traffic", []) if t.get("percent")]
top = max(traffic, key=lambda t: t["percent"]) if traffic else {}
serving = top.get("revisionName") or st.get("latestReadyRevisionName", "")
pinned = "no" if top.get("latestRevision") else "yes"
lim = (tpl.get("spec", {}).get("containers") or [{}])[0].get("resources", {}).get("limits", {})
cpu = lim.get("cpu", "1")
cpu = float(cpu[:-1]) / 1000 if cpu.endswith("m") else float(cpu)
mem = lim.get("memory", "512Mi")
num, unit = re.fullmatch(r"([\d.]+)([A-Za-z]*)", mem).groups()
gib = float(num) * {"Gi": 1, "Mi": 1 / 1024, "G": 1e9 / 2**30, "M": 1e6 / 2**30}.get(unit, 1)
smin = md.get("annotations", {}).get("run.googleapis.com/minScale", "0")
throttled = ann.get("run.googleapis.com/cpu-throttling", "true")
rmin = ann.get("autoscaling.knative.dev/minScale", "0")
print(serving, st.get("latestCreatedRevisionName", ""), pinned, smin, throttled, cpu, gib, rmin)'
}

cost_line() { # <vcpu> <gib> -> dollars per hour, warm and always allocated
  python3 -c 'import sys; c, m, pc, pm = map(float, sys.argv[1:]); print(f"{(c * pc + m * pm) * 3600:.4f}")' \
    "$1" "$2" "$PRICE_VCPU_S" "$PRICE_GIB_S"
}

lock_for() { # API services share deploy_api.sh's lock
  case "$1" in stoa-api | stoa-api-*) return 0 ;; *) return 1 ;; esac
}
SERVICE=""
if [ "$action" != status ]; then
  # shellcheck source=ops/gcp/deploy_lock.sh
  . "$here/deploy_lock.sh"
  trap 'lock_release' EXIT
fi

set_cpu() { # <service> <true|false>: a new revision with that CPU throttling, if safe
  local svc=$1 want=$2 serving=$3 latest=$4 pinned=$5 have=$6 new
  if [ "$have" = "$want" ]; then return 0; fi
  if [ "$serving" != "$latest" ]; then
    echo "warning: $svc serves $serving but its latest revision is $latest; CPU left as is" \
      "(redeploy it, then run this again)" >&2
    return 0
  fi
  local flag=--cpu-throttling
  [ "$want" = false ] && flag=--no-cpu-throttling
  g run services update "$svc" --region "$REGION" "$flag" --quiet
  new=$(g run services describe "$svc" --region "$REGION" --format='value(status.latestCreatedRevisionName)')
  if [ "$pinned" = yes ] && [ -n "$new" ] && [ "$new" != "$serving" ]; then
    g run services update-traffic "$svc" --region "$REGION" --to-revisions "$new=100" --quiet
  fi
  say "$svc: CPU throttling $want ($new)"
}

total=0
printf '%-22s %-6s %-10s %5s %7s %9s\n' service min throttled vCPU GiB '$/h warm'
for svc in $SERVICES; do
  json=$(g run services describe "$svc" --region "$REGION" --format=json 2>/dev/null || true)
  if [ -z "$json" ]; then
    echo "$svc: not deployed, skipped"
    continue
  fi
  read -r serving latest pinned smin throttled cpu gib rmin <<<"$(facts <<<"$json")"
  if [ "$action" != status ]; then
    if lock_for "$svc"; then SERVICE=$svc; lock_acquire "demo-day $action"; fi
    if [ "$action" = up ]; then
      g run services update "$svc" --region "$REGION" --min 1 --quiet
      set_cpu "$svc" false "$serving" "$latest" "$pinned" "$throttled"
      smin=1 throttled=false
    else
      g run services update "$svc" --region "$REGION" --min 0 --quiet
      if [[ " $KEEP_CPU " != *" $svc "* ]]; then
        set_cpu "$svc" true "$serving" "$latest" "$pinned" "$throttled"
        throttled=true
      fi
      smin=0
      [ "$rmin" = 0 ] || echo "warning: $svc's revision keeps $rmin instance(s) of its own;" \
        "redeploy it with STOA_API_MIN_INSTANCES=0 to let it scale to zero" >&2
    fi
    if lock_for "$svc"; then lock_release; SERVICE=""; fi
  fi
  hourly=$(cost_line "$cpu" "$gib")
  total=$(python3 -c 'import sys; print(f"{float(sys.argv[1]) + float(sys.argv[2]):.4f}")' "$total" "$hourly")
  printf '%-22s %-6s %-10s %5s %7.2f %9s\n' "$svc" "$smin" "$throttled" "$cpu" "$gib" "$hourly"
done
daily=$(python3 -c 'import sys; print(f"{float(sys.argv[1]) * 24:.2f}")' "$total")
echo "Warm and always allocated, one instance each: about \$$total an hour (\$$daily a day)," \
  "plus requests beyond one instance (max 2 each). Down: \$0 when idle."
if [ "$action" = up ]; then
  echo "Reset after the demo or grading window: ops/gcp/demo_day.sh down"
fi

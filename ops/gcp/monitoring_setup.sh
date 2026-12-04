#!/usr/bin/env bash
# Set up Cloud Monitoring for the prediction API (src/api/): log-based metrics, an uptime check,
# email channels and alert policies. Safe to rerun: each piece is looked up first and updated
# in place if it exists, so a second run creates nothing new (docs/api/deployment.md, "Logs and
# monitoring").
#
#   ops/gcp/monitoring_setup.sh           # create or update everything
#   ops/gcp/monitoring_setup.sh --plan    # say what would be created or updated, change nothing
#
# 1. Enables the Cloud Monitoring and Cloud Logging APIs.
# 2. Log-based metrics on the API's prediction_summary lines (src/api/prediction_log.py):
#    stoa_api_predictions, a counter by variant, endpoint and release, and
#    stoa_api_mean_log_prediction, a distribution of each prediction's mean log1p(predicted).
# 3. An uptime check on the service's /health, every 5 minutes from three US regions.
# 4. An email notification channel per address in STOA_ALERT_EMAILS (comma-separated; read
#    from the repo's .env when unset). An existing email channel for the same address is reused.
# 5. Alert policies from ops/gcp/monitoring/: the uptime check failing, and 5xx responses above
#    5% of requests over 10 minutes. Both notify the channels from step 4.
# 6. Grants roles/logging.viewer to the account the Airflow containers run as on the VM (the
#    stoa-airflow-dvc key; docs/pipeline/cloud_vm.md), so the prediction-drift check
#    (src/pipeline/prediction_drift.py) can read the logs.
#
# Needs gcloud (logged in: `gcloud auth login`), python3 and curl, and on the project: the
# Monitoring and Logging admin roles (an Editor has both) and resourcemanager.projectIamAdmin
# for step 6 (an Owner). Settings: STOA_GCP_PROJECT, STOA_API_REGION, STOA_API_SERVICE,
# STOA_ALERT_EMAILS, STOA_VM_SA.
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
SERVICE=${STOA_API_SERVICE:-stoa-api}
VM_SA=${STOA_VM_SA:-stoa-airflow-dvc@$PROJECT.iam.gserviceaccount.com}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
files="$here/monitoring"
UPTIME_NAME="$SERVICE /health"
MONITORING_API="https://monitoring.googleapis.com/v3/projects/$PROJECT"

plan_only=false
while [ $# -gt 0 ]; do
  case "$1" in
    --plan) plan_only=true; shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

say() { echo "==> $*"; }
die() { echo "monitoring_setup: $*" >&2; exit 1; }
g() { gcloud --project "$PROJECT" "$@"; }
# Run a command that changes something, or only say it under --plan.
change() {
  if "$plan_only"; then echo "    would run: $*"; else "$@"; fi
}
# The template with __SERVICE__, __PROJECT__ and __CHECK_ID__ filled in, written to $work.
render() {
  local src=$1 out="$work/$(basename "$1")"
  sed -e "s|__SERVICE__|$SERVICE|g" -e "s|__PROJECT__|$PROJECT|g" \
    -e "s|__CHECK_ID__|${check_id:-}|g" "$src" >"$out"
  echo "$out"
}

for tool in gcloud python3 curl; do
  command -v "$tool" >/dev/null || die "$tool isn't installed"
done
account=$(gcloud auth list --filter=status:ACTIVE --format='value(account)' --limit=1 2>/dev/null || true)
account=${account%%$'\n'*}
[ -n "$account" ] || die "gcloud isn't logged in: run \`gcloud auth login\`"
say "project $PROJECT, service $SERVICE ($REGION), as $account"
"$plan_only" && say "plan only: nothing will change"
work=$(mktemp -d "${TMPDIR:-/tmp}/stoa-monitoring.XXXXXX")
trap 'rm -rf "$work"' EXIT

# --- 1. APIs.
say "enabling the Monitoring and Logging APIs"
change g services enable monitoring.googleapis.com logging.googleapis.com --quiet

# --- 2. Log-based metrics.
for pair in stoa_api_predictions:metric_prediction_summaries.yaml \
  stoa_api_mean_log_prediction:metric_mean_log_prediction.yaml; do
  name=${pair%%:*}
  cfg=$(render "$files/${pair#*:}")
  if g logging metrics describe "$name" --format='value(name)' >/dev/null 2>&1; then
    say "updating log metric $name"
    change g logging metrics update "$name" --config-from-file="$cfg" --quiet
  else
    say "creating log metric $name"
    change g logging metrics create "$name" --config-from-file="$cfg" --quiet
  fi
done

# --- 3. Uptime check on /health.
url=$(g run services describe "$SERVICE" --region "$REGION" --format='value(status.url)' 2>/dev/null || true)
[ -n "$url" ] || die "no Cloud Run service $SERVICE in $REGION: deploy it first (ops/gcp/deploy_api.sh)"
host=${url#https://}
host=${host%%/*}
check=$(g monitoring uptime list-configs --filter="displayName=\"$UPTIME_NAME\"" \
  --format='value(name)' 2>/dev/null || true)
check=${check%%$'\n'*}
# 60 s: a cold start loads the model before /health answers. /health says "ok" only once a
# model is loaded, and 503 before.
uptime_settings=(--period=5 --timeout=60 --path=/health
  --matcher-content='"status":"ok"' --matcher-type=contains-string)
if [ -n "$check" ]; then
  say "updating the uptime check on $url/health"
  change g monitoring uptime update "$check" "${uptime_settings[@]}" \
    --set-regions=usa-virginia,usa-oregon,usa-iowa --quiet
else
  say "creating the uptime check on $url/health"
  if "$plan_only"; then
    echo "    would create it for host $host"
  else
    check=$(g monitoring uptime create "$UPTIME_NAME" --resource-type=uptime-url \
      --resource-labels="host=$host,project_id=$PROJECT" --protocol=https --port=443 \
      "${uptime_settings[@]}" --status-classes=2xx \
      --regions=usa-virginia,usa-oregon,usa-iowa --format='value(name)')
  fi
fi
check_id=${check##*/}

# --- 4. Email channels, one per address; an existing one for the address is reused.
emails=${STOA_ALERT_EMAILS:-}
if [ -z "$emails" ] && [ -f "$repo/.env" ]; then
  emails=$(sed -n 's/^STOA_ALERT_EMAILS=//p' "$repo/.env" | tail -1 | tr -d "\"'")
fi
token=$(gcloud auth print-access-token)
api() { # method, path under the project, optional JSON body
  curl -sS --fail-with-body -X "$1" -H "Authorization: Bearer $token" \
    -H "x-goog-user-project: $PROJECT" -H "Content-Type: application/json" \
    "$MONITORING_API/$2" ${3:+-d "$3"}
}
existing=$(api GET 'notificationChannels?filter=type%3D%22email%22&pageSize=1000')
channels=()
IFS=',' read -r -a addresses <<<"$emails"
for raw in ${addresses[@]+"${addresses[@]}"}; do
  email=$(echo "$raw" | tr -d '[:space:]')
  [ -n "$email" ] || continue
  name=$(python3 -c '
import json, sys
chans = json.loads(sys.argv[1] or "{}").get("notificationChannels", [])
print(next((c["name"] for c in chans if c.get("labels", {}).get("email_address", "").lower() == sys.argv[2].lower()), ""))' "$existing" "$email")
  if [ -n "$name" ]; then
    say "email channel for $email exists"
  else
    say "creating an email channel for $email"
    body=$(python3 -c 'import json, sys; print(json.dumps({"type": "email", "displayName": f"Stoa alerts: {sys.argv[1]}", "labels": {"email_address": sys.argv[1]}}))' "$email")
    if "$plan_only"; then
      echo "    would create it"
      continue
    fi
    name=$(api POST notificationChannels "$body" | python3 -c 'import json, sys; print(json.load(sys.stdin)["name"])')
  fi
  channels+=("$name")
done
[ ${#channels[@]} -gt 0 ] || say "warning: no alert emails (STOA_ALERT_EMAILS), so the policies notify nobody"

# --- 5. Alert policies, matched by display name.
for f in policy_uptime.json policy_5xx_ratio.json; do
  if [ "$f" = policy_uptime.json ] && [ -z "$check_id" ]; then
    say "the uptime policy needs the uptime check, which --plan didn't create"
    continue
  fi
  policy=$(render "$files/$f")
  python3 - "$policy" ${channels[@]+"${channels[@]}"} <<'PY'
import json, sys
path, chans = sys.argv[1], sys.argv[2:]
p = json.load(open(path))
p["notificationChannels"] = chans
json.dump(p, open(path, "w"), indent=2)
PY
  title=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["displayName"])' "$policy")
  found=$(g monitoring policies list --filter="displayName=\"$title\"" --format='value(name)' 2>/dev/null || true)
  found=${found%%$'\n'*}
  if [ -n "$found" ]; then
    say "updating alert policy \"$title\""
    change g monitoring policies update "$found" --policy-from-file="$policy" --quiet
  else
    say "creating alert policy \"$title\""
    change g monitoring policies create --policy-from-file="$policy" --quiet
  fi
done

# --- 6. Let the VM's Airflow account read the logs (the prediction-drift check).
say "granting roles/logging.viewer to $VM_SA"
change g projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$VM_SA" \
  --role=roles/logging.viewer --condition=None --format=none --quiet

say "done: metrics, the uptime check on $url/health and ${#channels[@]} email channel(s)"

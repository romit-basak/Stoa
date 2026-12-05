#!/usr/bin/env bash
# Build and deploy the always-on STOA monitoring & simulation dashboard to Cloud Run.
#
# Runs in the team GCP project (stoa-511822, us-east1). Syncs built dashboard assets from
# gs://stoa-dvc-data/dashboard (published automatically by Airflow's build_dashboard task),
# so the dashboard remains accessible 24/7 even when the stoa-ops VM is stopped.
#
# Usage:
#   ops/gcp/deploy_dashboard_cloudrun.sh
#   STOA_DASHBOARD_PUBLIC=1 ops/gcp/deploy_dashboard_cloudrun.sh   # allow unauthenticated access
#
# The Explore page (/explore) reads its API addresses from STOA_EXPLORE_CONFIG
# (docs/dashboard/explore.md), built here from the deployed services' URLs:
# - sites: each "site=service:Label" in STOA_EXPLORE_SITES (default Melbourne on stoa-api,
#   Boston on stoa-api-boston, Manhattan on stoa-api-manhattan) whose service exists;
# - sandbox_url: stoa-api-sandbox (STOA_SANDBOX_SERVICE), if deployed;
# - replay_url: STOA_EXPLORE_REPLAY_URL, if set (otherwise the page reads /replays/ here).
# A service deployed later shows up at the next run of this script. The JSON holds commas,
# so the variables go in through --env-vars-file.
set -euo pipefail

PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_GCP_REGION:-us-east1}
REPO_NAME=${STOA_AR_REPO:-stoa}
SERVICE=${STOA_DASHBOARD_SERVICE:-stoa-dashboard}
SA_EMAIL=${STOA_DASHBOARD_SA:-stoa-airflow-dvc@${PROJECT}.iam.gserviceaccount.com}
GCS_URI=${STOA_DASHBOARD_GCS:-gs://stoa-dvc-data/dashboard}
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO_NAME}/${SERVICE}:latest"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

gcloud --project "$PROJECT" services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com

if ! gcloud --project "$PROJECT" artifacts repositories describe "$REPO_NAME" \
  --location "$REGION" >/dev/null 2>&1; then
  gcloud --project "$PROJECT" artifacts repositories create "$REPO_NAME" \
    --repository-format=docker \
    --location="$REGION" \
    --description="STOA container images"
fi

# Build from repo root using ops/gcp/dashboard.Dockerfile
cp "$ROOT/ops/gcp/dashboard.Dockerfile" "$ROOT/Dockerfile.cloudrun.tmp"
trap 'rm -f "$ROOT/Dockerfile.cloudrun.tmp"' EXIT

gcloud --project "$PROJECT" builds submit "$ROOT" \
  --config /dev/stdin <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-f', 'Dockerfile.cloudrun.tmp', '-t', '${IMAGE}', '.']
images:
  - '${IMAGE}'
EOF

AUTH_FLAG="--no-allow-unauthenticated"
if [ "${STOA_DASHBOARD_PUBLIC:-0}" = "1" ]; then
  AUTH_FLAG="--allow-unauthenticated"
fi

service_url() {
  gcloud --project "$PROJECT" run services describe "$1" \
    --region "$REGION" --format='value(status.url)' 2>/dev/null || true
}
API_URL=${STOA_API_URL:-$(service_url stoa-api)}

# STOA_EXPLORE_CONFIG from the services that exist now.
sites_json="{}"
for entry in ${STOA_EXPLORE_SITES:-melbourne=stoa-api:Melbourne boston=stoa-api-boston:Boston manhattan=stoa-api-manhattan:Manhattan}; do
  site=${entry%%=*} rest=${entry#*=}
  svc=${rest%%:*} label=${rest#*:}
  url=$(service_url "$svc")
  if [ -z "$url" ]; then
    echo "Explore: $svc isn't deployed, so $site isn't offered."
    continue
  fi
  sites_json=$(python3 -c 'import json, sys; d = json.loads(sys.argv[1]); d[sys.argv[2]] = {"url": sys.argv[3], "label": sys.argv[4]}; print(json.dumps(d))' \
    "$sites_json" "$site" "$url" "$label")
done
SANDBOX_URL=$(service_url "${STOA_SANDBOX_SERVICE:-stoa-api-sandbox}")
[ -n "$SANDBOX_URL" ] || echo "Explore: no sandbox service, so drawn boxes aren't offered."
ENV_FILE=$(mktemp "${TMPDIR:-/tmp}/stoa-dashboard-env.XXXXXX")
trap 'rm -f "$ROOT/Dockerfile.cloudrun.tmp" "$ENV_FILE"' EXIT
# A JSON object is valid YAML, which is what --env-vars-file reads.
python3 - "$ENV_FILE" "$GCS_URI" "$API_URL" "$sites_json" "$SANDBOX_URL" "${STOA_EXPLORE_REPLAY_URL:-}" <<'PY'
import json, sys

out, gcs, api, sites, sandbox, replay = sys.argv[1:]
explore = {"sites": json.loads(sites)}
if sandbox:
    explore["sandbox_url"] = sandbox
if replay:
    explore["replay_url"] = replay
env = {
    "STOA_DASHBOARD_GCS": gcs,
    "STOA_API_URL": api,
    "STOA_EXPLORE_CONFIG": json.dumps(explore, separators=(",", ":")),
}
with open(out, "w") as f:
    json.dump(env, f, indent=2)
print("STOA_EXPLORE_CONFIG=" + env["STOA_EXPLORE_CONFIG"])
PY

gcloud --project "$PROJECT" run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --service-account "$SA_EMAIL" \
  --env-vars-file "$ENV_FILE" \
  --memory 512Mi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 3 \
  "$AUTH_FLAG"

echo "Deployed $SERVICE in $PROJECT ($REGION) with STOA_API_URL=${API_URL:-unset}."
echo "Trigger a live reload after a new pipeline run via: <service-url>/_refresh"

#!/usr/bin/env bash
# Deploy stoa-api-sandbox, the API that builds and serves boxes drawn on the Explore map
# (STOA_SANDBOX=1; docs/api/deployment.md, "Explore services").
#
#   ops/gcp/deploy_sandbox.sh [deploy_api.sh options]   # e.g. --cloud-build, --force, --plan
#
# It is deploy_api.sh with the Melbourne release (the sandbox serves Melbourne at its root
# and drawn boxes under /sites), so the build, the candidate revision, the smoke test and the
# rollback are the same. On top of that it sets:
# - STOA_SANDBOX=1 and STOA_SANDBOX_BUCKET (default stoa-dvc-data): built boxes are cached in
#   gs://<bucket>/sandbox/<site_id>/, so a box asked for again loads at once;
# - --no-cpu-throttling: a box builds in the background after POST /sites has answered, which
#   a throttled instance would starve. With min 0 an idle sandbox still costs nothing;
# - --service-account stoa-sandbox@ (STOA_SANDBOX_SA; empty for the Compute Engine default),
#   an account that can write gs://<bucket>/sandbox/ and nothing else (the IAM commands are in
#   docs/api/deployment.md);
# - 4 vCPU and 8 GiB (STOA_API_CPU, STOA_API_MEMORY still win);
# - min instances from STOA_API_MIN_INSTANCES (0; demo_day.sh keeps one warm for the day).
# STOA_MICROSIM_URL and STOA_CORS_ORIGINS come from deploy_api.sh's Explore wiring, as on every
# API service. Needs the deploy_api.sh with STOA_API_EXTRA_ENV (romit/latency-profile).
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
here=$(cd "$(dirname "$0")" && pwd)
SA=${STOA_SANDBOX_SA-stoa-sandbox@$PROJECT.iam.gserviceaccount.com}

grep -qF 'EXTRA_ENV=${STOA_API_EXTRA_ENV' "$here/deploy_api.sh" \
  || { echo "deploy_sandbox: deploy_api.sh here doesn't read STOA_API_EXTRA_ENV yet" >&2; exit 1; }

export STOA_API_SERVICE=${STOA_SANDBOX_SERVICE:-stoa-api-sandbox}
export STOA_SITE=melbourne
export STOA_API_CPU=${STOA_API_CPU:-4}
export STOA_API_MEMORY=${STOA_API_MEMORY:-8Gi}
export STOA_API_EXTRA_ENV="STOA_SANDBOX=1,STOA_SANDBOX_BUCKET=${STOA_SANDBOX_BUCKET:-stoa-dvc-data}${STOA_API_EXTRA_ENV:+,$STOA_API_EXTRA_ENV}"
export STOA_API_EXTRA_FLAGS="--no-cpu-throttling${SA:+ --service-account $SA}${STOA_API_EXTRA_FLAGS:+ $STOA_API_EXTRA_FLAGS}"
exec "$here/deploy_api.sh" "$@"

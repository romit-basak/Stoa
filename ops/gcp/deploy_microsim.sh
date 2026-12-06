#!/usr/bin/env bash
# Build and deploy stoa-microsim, the JuPedSim chokepoint service the Explore map's
# microsimulation calls (src/simulation/chokepoint_service.py, ops/gcp/microsim.Dockerfile;
# docs/api/deployment.md, "Explore services").
#
#   ops/gcp/deploy_microsim.sh                 # build with local Docker, deploy, smoke-test
#   ops/gcp/deploy_microsim.sh --cloud-build   # build on Cloud Build instead (no Docker needed)
#   ops/gcp/deploy_microsim.sh --image <tag>   # deploy an image already pushed
#   ops/gcp/deploy_microsim.sh --plan          # say what it would do, change nothing
#
# The image is x86 only (JuPedSim has no Linux ARM wheel). The service runs 2 vCPU and 4 GiB,
# --concurrency 1 (the service refuses a second run on one instance with 503, so each run gets
# its own instance), min 0 and max 2 instances, and a 300 s timeout (the API waits 280 s).
# After the deploy, smoke_microsim.sh checks /health and a tiny run; if that fails, traffic
# goes back to the revision that served before.
#
# Access is private by default: only the accounts in STOA_MICROSIM_INVOKERS get
# roles/run.invoker (default: the Compute Engine default account, which the site APIs run as,
# and stoa-sandbox@, which the sandbox runs as; a missing account is skipped with a warning).
# The API sends an ID token for STOA_MICROSIM_AUDIENCE (src/api/service_auth.py), which
# deploy_api.sh sets with STOA_MICROSIM_URL on every API service. STOA_MICROSIM_PUBLIC=1
# allows unauthenticated calls instead, for an API image that doesn't send the token yet.
#
# Settings: STOA_GCP_PROJECT, STOA_API_REGION, STOA_MICROSIM_SERVICE, STOA_MICROSIM_IMAGE,
# STOA_MICROSIM_MIN_INSTANCES (0; demo_day.sh sets 1 for the day), STOA_MICROSIM_SA (the
# runtime account; default the Compute Engine default). Needs gcloud (logged in), git, curl,
# python3, and Docker unless --cloud-build or --image; run.admin and artifactregistry.writer.
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
SERVICE=${STOA_MICROSIM_SERVICE:-stoa-microsim}
IMAGE=${STOA_MICROSIM_IMAGE:-$REGION-docker.pkg.dev/$PROJECT/stoa/$SERVICE}
MIN_INSTANCES=${STOA_MICROSIM_MIN_INSTANCES:-0}
PUBLIC=${STOA_MICROSIM_PUBLIC:-0}
RUNTIME_SA=${STOA_MICROSIM_SA:-}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)

cloud_build=false image_tag="" plan_only=false
while [ $# -gt 0 ]; do
  case "$1" in
    --cloud-build) cloud_build=true; shift ;;
    --image) image_tag=${2:?--image needs an image tag}; shift 2 ;;
    --plan) plan_only=true; shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

say() { echo "==> $*"; }
die() { echo "deploy_microsim: $*" >&2; exit 1; }
g() { gcloud --project "$PROJECT" "$@"; }
describe() { g run services describe "$SERVICE" --region "$REGION" "$@"; }

for tool in gcloud git curl python3; do
  command -v "$tool" >/dev/null || die "$tool isn't installed"
done
account=$(gcloud auth list --filter=status:ACTIVE --format='value(account)' --limit=1 2>/dev/null || true)
account=${account%%$'\n'*}
[ -n "$account" ] || die "gcloud isn't logged in: run \`gcloud auth login\`"
if ! "$plan_only" && ! "$cloud_build" && [ -z "$image_tag" ]; then
  docker info >/dev/null 2>&1 || die "Docker isn't running: start it, or use --cloud-build"
fi
[ -n "$image_tag" ] || [ -f "$repo/ops/gcp/microsim.Dockerfile" ] \
  || die "ops/gcp/microsim.Dockerfile isn't in this checkout (it comes with the microsim service)"

commit=$(git -C "$repo" rev-parse --short=7 HEAD)
url=$(describe --format='value(status.url)' 2>/dev/null || true)
previous=""
if [ -n "$url" ]; then
  previous=$(describe --format=json | python3 -c '
import json, sys
t = [x for x in json.load(sys.stdin).get("status", {}).get("traffic", []) if x.get("percent")]
print(max(t, key=lambda x: x["percent"])["revisionName"] if t else "")')
fi
if [ -n "${STOA_MICROSIM_INVOKERS+set}" ]; then
  invokers=$STOA_MICROSIM_INVOKERS
else
  number=$(g projects describe "$PROJECT" --format='value(projectNumber)' 2>/dev/null || true)
  invokers="${number:+$number-compute@developer.gserviceaccount.com }stoa-sandbox@$PROJECT.iam.gserviceaccount.com"
fi
access="private (invokers: ${invokers:-none})"
[ "$PUBLIC" = 1 ] && access="public"
say "project $PROJECT, service $SERVICE ($REGION), as $account; $access"
if "$plan_only"; then
  if [ -n "$url" ]; then say "would deploy $commit to $url (serving: ${previous:-?})"
  else say "would deploy $commit as a new service"; fi
  exit 0
fi

# --- Build and push.
work=$(mktemp -d "${TMPDIR:-/tmp}/stoa-microsim.XXXXXX")
trap 'rm -rf "$work"' EXIT
if [ -n "$image_tag" ]; then
  tag=$image_tag
  say "deploying the pushed image $tag (no build)"
else
  # The Dockerfile copies a few files from src/ and configs/; the context is just those trees.
  mkdir -p "$work/ctx/ops/gcp"
  cp -R "$repo/src" "$repo/configs" "$work/ctx/"
  cp "$repo/ops/gcp/microsim.Dockerfile" "$work/ctx/ops/gcp/"
  tag="$IMAGE:$commit"
  say "building $tag"
  if "$cloud_build"; then
    cat > "$work/cloudbuild.yaml" <<YAML
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, --platform, linux/amd64, -f, ops/gcp/microsim.Dockerfile, -t, $tag, .]
images: [$tag]
timeout: 1200s
YAML
    g builds submit "$work/ctx" --region "$REGION" --config "$work/cloudbuild.yaml" --quiet
  else
    gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet >/dev/null 2>&1
    docker build --platform linux/amd64 -f "$work/ctx/ops/gcp/microsim.Dockerfile" \
      -t "$tag" "$work/ctx"
    docker push "$tag"
  fi
fi

# --- Deploy.
auth_flag=--no-allow-unauthenticated
[ "$PUBLIC" = 1 ] && auth_flag=--allow-unauthenticated
say "deploying ${previous:+(serving: $previous)}"
g run deploy "$SERVICE" --region "$REGION" --image "$tag" \
  --cpu 2 --memory 4Gi --concurrency 1 --min-instances "$MIN_INSTANCES" --max-instances 2 \
  --timeout 300 --port 8080 --cpu-boost "$auth_flag" \
  ${RUNTIME_SA:+--service-account "$RUNTIME_SA"} \
  --labels "stoa-commit=$commit" --quiet
revision=$(describe --format='value(status.latestCreatedRevisionName)')
url=$(describe --format='value(status.url)')
# A rollback pins traffic to a named revision, and a pinned service sends a new revision
# nothing; the new one should serve.
[ -z "$previous" ] || g run services update-traffic "$SERVICE" --region "$REGION" --to-latest --quiet

if [ "$PUBLIC" != 1 ]; then
  for member in $invokers; do
    g run services add-iam-policy-binding "$SERVICE" --region "$REGION" \
      --member "serviceAccount:$member" --role roles/run.invoker --quiet >/dev/null 2>&1 \
      && say "invoker: $member" \
      || echo "warning: couldn't grant roles/run.invoker to $member (does it exist?)" >&2
  done
fi

say "smoke-testing $revision at $url"
if ! "$here/smoke_microsim.sh" "$url"; then
  if [ -n "$previous" ]; then
    echo "deploy_microsim: the smoke test failed: moving traffic back to $previous" >&2
    g run services update-traffic "$SERVICE" --region "$REGION" --to-revisions "$previous=100" --quiet
  fi
  exit 1
fi
say "deployed: $SERVICE serves $commit ($revision) on $url"
say "API services pick up its URL at their next deploy (deploy_api.sh's Explore wiring)"

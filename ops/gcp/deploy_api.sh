#!/usr/bin/env bash
# Deploy the prediction API (src/api/) to Cloud Run with a published release baked in, safely:
# the same steps deploy-api.yml runs, so one command does it from any machine with gcloud and
# Docker (docs/api/deployment.md, "Replicating the deployment").
#
#   ops/gcp/deploy_api.sh                    # deploy CURRENT, unless the API already serves it
#   ops/gcp/deploy_api.sh --release <name>   # a named release
#   ops/gcp/deploy_api.sh --force            # deploy even if nothing changed
#   ops/gcp/deploy_api.sh --plan             # say what would be deployed, change nothing
#   ops/gcp/deploy_api.sh --no-promote --tag profile   # a revision on its own URL, no traffic
#
# 1. Plan: the release is CURRENT in gs://<bucket>/serving/<site>/ (what stoa_train's
#    publish_champion wrote) unless named. It must be complete in the bucket. The live API's
#    /model says which release and commit it serves; if both match, there's nothing to do.
#    --skip-same-release skips when only the release matches (the 6-hourly check: code pushes
#    deploy on their own).
# 2. Build: download the release, assemble the context (build_api_context.sh), build
#    ops/gcp/api.Dockerfile for linux/amd64, push it to Artifact Registry.
# 3. Deploy a revision with no traffic, under the tag `candidate`, and smoke-test that
#    revision's own URL (smoke_api.sh). Only then does traffic move to it.
# 4. Smoke-test the live URL; if it fails, traffic goes back to the previous revision.
# 5. Remove the candidate tag, whatever happened, so a failed revision keeps no URL.
# A first deploy (no service yet) serves directly, since nothing else is serving.
#
# --no-promote stops after step 3: the revision keeps its tag (--tag, default `preview`) and its
# own URL (https://<tag>---<service>-...run.app), traffic never moves, and the tag is left for
# you to remove (`gcloud run services update-traffic <service> --remove-tags <tag>`). It always
# deploys (no "nothing changed" check). For measuring a variant without touching what serves
# (docs/api/resource_use.md, "Where the time goes on Cloud Run").
# Build options: --cloud-build builds the same context and Dockerfile on Cloud Build instead
# of local Docker (no Docker needed; native amd64, so the numba warm-up isn't emulated);
# --image <tag> skips the download and build and deploys an image already pushed.
# Steps 1-5 run under the deploy lock (deploy_lock.sh), so a by-hand run and a workflow run,
# or two teammates, never change the service at the same time: the second waits.
#
# Needs gcloud (logged in: `gcloud auth login`), Docker, git, python3 and curl, and on the
# project: run.admin (an Editor can update the service but not make a new one public),
# artifactregistry.writer, iam.serviceAccountUser on the runtime account, and read access to
# the bucket's serving/ prefix. Settings: STOA_GCP_PROJECT, STOA_API_REGION, STOA_API_SERVICE,
# STOA_SITE, STOA_SERVING_BUCKET, STOA_API_IMAGE; STOA_SMOKE_TOKEN for a private service.
# Service size: STOA_API_CPU (default 4), STOA_API_MEMORY (8Gi), STOA_API_MIN_INSTANCES (0; set
# 1 for a demo or grading window, so sessions and the warm cache survive idle time).
# Variants for --no-promote measurements: STOA_API_THREADS (OMP_NUM_THREADS and
# NUMBA_NUM_THREADS, default the CPU count), STOA_API_EXTRA_ENV (more KEY=VALUE pairs,
# comma-separated, e.g. STOA_PROFILE=1), STOA_API_EXECUTION_ENV (gen1 or gen2; default gen1,
# as the service ran before the profile, so a test revision's setting never carries over).
#
# Under GitHub Actions each value is also written to $GITHUB_OUTPUT as soon as it is known, so
# the workflow's email and summary steps see how far a failed run got.
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
SERVICE=${STOA_API_SERVICE:-stoa-api}
SITE=${STOA_SITE:-melbourne}
BUCKET=${STOA_SERVING_BUCKET:-stoa-dvc-data}
IMAGE=${STOA_API_IMAGE:-$REGION-docker.pkg.dev/$PROJECT/stoa/$SERVICE}
# A site can ask for more in configs/data.yaml (sites.<site>.serve_resources); the
# STOA_API_CPU and STOA_API_MEMORY variables still win.
site_res() {
  python3 - "$(cd "$(dirname "$0")/../.." && pwd)/configs/data.yaml" "$SITE" "$1" <<'PY' 2>/dev/null || true
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
print(cfg.get("sites", {}).get(sys.argv[2], {}).get("serve_resources", {}).get(sys.argv[3], ""))
PY
}
CPU=${STOA_API_CPU:-$(site_res cpu)}
CPU=${CPU:-4}
MEMORY=${STOA_API_MEMORY:-$(site_res memory)}
MEMORY=${MEMORY:-8Gi}
MIN_INSTANCES=${STOA_API_MIN_INSTANCES:-0}
THREADS=${STOA_API_THREADS:-$CPU}
EXTRA_ENV=${STOA_API_EXTRA_ENV:-}
EXECUTION_ENV=${STOA_API_EXECUTION_ENV:-gen1}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)

release="" force=false skip_same_release=false plan_only=false
promote=true tag_name="" cloud_build=false image_tag=""
while [ $# -gt 0 ]; do
  case "$1" in
    --release) release=${2:?--release needs a name}; shift 2 ;;
    --force) force=true; shift ;;
    --no-promote) promote=false; force=true; shift ;;
    --tag) tag_name=${2:?--tag needs a name}; shift 2 ;;
    --cloud-build) cloud_build=true; shift ;;
    --image) image_tag=${2:?--image needs an image tag}; shift 2 ;;
    --skip-same-release) skip_same_release=true; shift ;;
    --plan) plan_only=true; shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

if [ -n "$tag_name" ] && "$promote"; then
  echo "--tag goes with --no-promote (a promoted deploy uses the tag \`candidate\`)" >&2; exit 2
fi
"$promote" || tag_name=${tag_name:-preview}
[[ -z "$tag_name" || "$tag_name" =~ ^[a-z][a-z0-9-]{0,45}$ ]] || { echo "bad tag: $tag_name" >&2; exit 2; }
[ "$tag_name" != candidate ] || { echo "--tag candidate is the deploy's own; pick another" >&2; exit 2; }
case "$EXECUTION_ENV" in "" | gen1 | gen2) ;; *) echo "STOA_API_EXECUTION_ENV: gen1 or gen2" >&2; exit 2 ;; esac

say() { echo "==> $*"; }
die() { echo "deploy_api: $*" >&2; exit 1; }
out() { # key=value for the workflow's later steps; a no-op outside GitHub Actions
  [ -n "${GITHUB_OUTPUT:-}" ] && echo "$1=$2" >> "$GITHUB_OUTPUT"
  return 0
}
g() { gcloud --project "$PROJECT" "$@"; }
describe() { g run services describe "$SERVICE" --region "$REGION" "$@"; }
json_get() { python3 -c 'import json,sys; print(json.loads(sys.stdin.read() or "{}").get(sys.argv[1]) or "")' "$1"; }

# Explore wiring (docs/api/deployment.md, "Explore services"). explore_wiring fills explore_env
# with one more --set-env-vars flag (gcloud merges repeated ones), in gcloud's ^@^ form since
# the values hold commas:
# - STOA_MICROSIM_URL and STOA_MICROSIM_AUDIENCE: stoa-microsim's URL, which the chokepoint
#   route calls with an ID token for it (src/api/service_auth.py);
# - STOA_CORS_ORIGINS: the dashboard's URLs and the local Explore page's origins.
# Each is looked up from the deployed service (STOA_MICROSIM_SERVICE, STOA_DASHBOARD_SERVICE)
# unless STOA_API_MICROSIM_URL or STOA_API_CORS_ORIGINS gives it. One that isn't found stays
# unset: the chokepoint route then answers 503, and the API's default origins apply. A key
# already in STOA_API_EXTRA_ENV is left to it, since gcloud refuses a key set twice.
# STOA_EXPLORE_WIRING=0 adds nothing (for a trial service).
explore_wiring() {
  explore_env=()
  [ "${STOA_EXPLORE_WIRING:-1}" != 0 ] || return 0
  local microsim=${STOA_API_MICROSIM_URL:-} cors=${STOA_API_CORS_ORIGINS:-} dash="" pair
  local pairs=()
  if [ -z "$microsim" ]; then
    microsim=$(g run services describe "${STOA_MICROSIM_SERVICE:-stoa-microsim}" \
      --region "$REGION" --format='value(status.url)' 2>/dev/null || true)
  fi
  if [ -z "$cors" ]; then
    # Both of the dashboard's addresses (the hashed *.a.run.app one and the project-number one).
    dash=$(g run services describe "${STOA_DASHBOARD_SERVICE:-stoa-dashboard}" \
      --region "$REGION" --format=json 2>/dev/null | python3 -c '
import json, sys
try:
    s = json.load(sys.stdin)
    urls = [s.get("status", {}).get("url")]
    urls += json.loads(s.get("metadata", {}).get("annotations", {}).get("run.googleapis.com/urls", "[]"))
except (ValueError, AttributeError):
    sys.exit()
print(",".join(dict.fromkeys(u.rstrip("/") for u in urls if isinstance(u, str) and u)))' || true)
    [ -z "$dash" ] || cors="$dash,http://localhost:8501,http://127.0.0.1:8501"
  fi
  microsim=${microsim%/}
  [[ ",${STOA_API_EXTRA_ENV:-}," == *",STOA_MICROSIM_URL="* ]] || pairs+=(${microsim:+"STOA_MICROSIM_URL=$microsim"})
  [[ ",${STOA_API_EXTRA_ENV:-}," == *",STOA_MICROSIM_AUDIENCE="* ]] || pairs+=(${microsim:+"STOA_MICROSIM_AUDIENCE=$microsim"})
  [[ ",${STOA_API_EXTRA_ENV:-}," == *",STOA_CORS_ORIGINS="* ]] || pairs+=(${cors:+"STOA_CORS_ORIGINS=$cors"})
  if [ ${#pairs[@]} -eq 0 ]; then
    say "explore wiring: no microsim or dashboard service found, nothing added"
    return 0
  fi
  for pair in "${pairs[@]}"; do
    [[ "$pair" != *@* ]] || die "explore wiring: '$pair' holds an @, which the env flag can't carry"
  done
  explore_env=(--set-env-vars "^@^$(IFS=@; echo "${pairs[*]}")")
  say "explore wiring: ${pairs[*]}"
}

# --- 0. Preflight: what a fresh machine needs, said plainly instead of failing half way.
# Docker is needed only for a local build: --plan, --cloud-build and --image never call it.
tools=(gcloud git python3 curl)
if ! "$plan_only" && ! "$cloud_build" && [ -z "$image_tag" ]; then tools+=(docker); fi
for tool in "${tools[@]}"; do
  command -v "$tool" >/dev/null || die "$tool isn't installed (docs/api/deployment.md lists what to install)"
done
# --limit=1, and `|| true`: under pipefail, `| head -1` could kill gcloud with SIGPIPE and stop
# the script without a word.
account=$(gcloud auth list --filter=status:ACTIVE --format='value(account)' --limit=1 2>/dev/null || true)
account=${account%%$'\n'*}
[ -n "$account" ] || die "gcloud isn't logged in: run \`gcloud auth login\`"
if ! "$plan_only" && ! "$cloud_build" && [ -z "$image_tag" ]; then
  docker info >/dev/null 2>&1 || die "Docker isn't running: start Docker Desktop (or the docker service), or use --cloud-build"
fi
say "project $PROJECT, service $SERVICE ($REGION), as $account"

# One deploy or rollback of this service at a time, from any machine (deploy_lock.sh). Taken
# before the plan, so what the live API serves can't change under it. Released on exit, after
# the candidate tag is removed.
tagged="" work=""
cleanup() {
  # By hand, the downloaded release goes too, also when a step failed. Under Actions the email
  # step still reads its release.json (and the runner's temp dir is wiped after the job).
  if [ -n "$work" ] && [ -z "${GITHUB_OUTPUT:-}" ]; then rm -rf "$work"; fi
  if [ -n "$tagged" ] && "$promote"; then
    g run services update-traffic "$SERVICE" --region "$REGION" --remove-tags candidate \
      --quiet >/dev/null 2>&1 || echo "warning: couldn't remove the candidate tag" >&2
  fi
  lock_release
}
if ! "$plan_only"; then
  # shellcheck source=ops/gcp/deploy_lock.sh
  . "$here/deploy_lock.sh"
  trap cleanup EXIT
  lock_acquire deploy
fi

# --- 1. Plan.
root="gs://$BUCKET/serving/$SITE"
if [ -z "$release" ]; then
  release=$(g storage cat "$root/CURRENT" | tr -d '[:space:]') || die "can't read $root/CURRENT"
fi
# The only shape src/serving/publish.py writes; anything else stops here.
[[ "$release" =~ ^rich-v[0-9]+_portable-v[0-9]+_t[0-9a-f]{8}$ ]] || die "not a release name: '$release'"
g storage ls "$root/releases/$release/COMPLETE" >/dev/null 2>&1 \
  || die "release $release isn't complete in $root/releases/"
commit=$(git -C "$repo" rev-parse --short=7 HEAD)
[ -z "$(git -C "$repo" status --porcelain -- src configs ops/gcp)" ] \
  || say "note: src/, configs/ or ops/gcp/ has uncommitted changes; the image includes them but is labelled $commit"

url=$(describe --format='value(status.url)' 2>/dev/null || true)
live_release="" live_commit=""
if [ -n "$url" ]; then
  auth=()
  [ -n "${STOA_SMOKE_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $STOA_SMOKE_TOKEN")
  model=$(curl -sS --max-time 120 --retry 3 --retry-all-errors ${auth[@]+"${auth[@]}"} "$url/model" || true)
  live_release=$(json_get release <<<"$model" || true)
  live_commit=$(json_get commit <<<"$model" || true)
fi
say "release $release (live: ${live_release:-none}), commit $commit (live: ${live_commit:-none})"

deploy=true
if ! "$force" && [ "$live_release" = "$release" ]; then
  if "$skip_same_release" || [ "$live_commit" = "$commit" ]; then deploy=false; fi
fi
out release "$release"
out commit "$commit"
out live_release "$live_release"
out deploy "$deploy"
if [ "$deploy" = false ]; then
  say "the live API already serves $release at ${live_commit:-?}: nothing to deploy (--force to redeploy)"
  exit 0
fi
if ! "$promote" && [ -z "$url" ]; then
  die "--no-promote needs an existing service: a first deploy has to serve"
fi
if "$plan_only"; then
  if ! "$promote"; then say "would deploy $release at $commit without traffic, tag $tag_name"
  elif [ -n "$url" ]; then say "would deploy $release at $commit to $url"
  else say "would deploy $release at $commit as a new service"; fi
  exit 0
fi

# --- 2. Build and push.
if [ -n "$image_tag" ]; then
  tag=$image_tag
  out tag "$tag"
  say "deploying the pushed image $tag (no build)"
else
  work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/stoa-deploy.XXXXXX")
  out release_json "$work/dl/$release/release.json"
  say "downloading the release"
  mkdir -p "$work/dl"
  # Whole-file downloads: sliced ones of the larger tables can fail their checksum.
  # Its per-file progress goes to a log, shown only if the download fails.
  if ! CLOUDSDK_STORAGE_SLICED_OBJECT_DOWNLOAD_THRESHOLD=0 \
    g storage cp -r "$root/releases/$release" "$work/dl/" >"$work/download.log" 2>&1; then
    cat "$work/download.log" >&2
    die "couldn't download $release"
  fi
  "$here/build_api_context.sh" "$work/dl/$release" "$work/ctx" >/dev/null
  tag="$IMAGE:$release-$commit"
  out tag "$tag"
  say "building $tag"
  if "$cloud_build"; then
    # The same build as below, run by Cloud Build on a native amd64 machine.
    cat > "$work/cloudbuild.yaml" <<YAML
steps:
- name: gcr.io/cloud-builders/docker
  args: [build, --platform, linux/amd64, -f, ops/gcp/api.Dockerfile,
         --build-arg, STOA_RELEASE=$release, --build-arg, STOA_COMMIT=$commit,
         --build-arg, STOA_SITE=$SITE, -t, $tag, .]
images: [$tag]
options: {machineType: E2_HIGHCPU_8}
timeout: 3600s
YAML
    g builds submit "$work/ctx" --region "$REGION" --config "$work/cloudbuild.yaml" --quiet
  else
    gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet >/dev/null 2>&1
    docker build --platform linux/amd64 -f "$work/ctx/ops/gcp/api.Dockerfile" \
      --build-arg STOA_RELEASE="$release" --build-arg STOA_COMMIT="$commit" \
      --build-arg STOA_SITE="$SITE" -t "$tag" "$work/ctx"
    docker push "$tag"
  fi
fi

# --- 3. Deploy without traffic, smoke-test the candidate.
previous=""
no_traffic=() # a new service can't start without traffic; nothing is serving yet
if [ -n "$url" ]; then
  previous=$(describe --format=json | python3 -c '
import json, sys
t = [x for x in json.load(sys.stdin)["status"]["traffic"] if x.get("percent")]
print(max(t, key=lambda x: x["percent"])["revisionName"])')
  no_traffic=(--no-traffic --tag "${tag_name:-candidate}")
  tagged=1 # from here on, the candidate tag goes whatever happens (cleanup)
fi
out previous "$previous"
say "deploying a revision ${previous:+without traffic (serving: $previous)}"
# The Explore wiring (explore_wiring, above) and any more deploy flags, space-separated in
# STOA_API_EXTRA_FLAGS (the sandbox's --no-cpu-throttling and --service-account come this way,
# from deploy_sandbox.sh).
explore_wiring
read -r -a extra_flags <<<"${STOA_API_EXTRA_FLAGS:-}"
# Sized for the agent routes, from the measurements in docs/api/resource_use.md:
# - 4 vCPU / 8 GiB: a closure or entrance recompute is parallel numba code (2-6 minutes on
#   1-2 vCPU) and peaks at 3-4 GB; the tables and models alone take ~600 MiB;
# - --timeout 900: a recompute plus any wait behind another one (one runs at a time per
#   process, FlowRuntime.edited_tables);
# - --concurrency 4: bounds that queue, so a fifth request goes to another instance;
# - --session-affinity: agent sessions live in one instance's memory (best effort);
# - min 0 keeps idle cost at zero unless STOA_API_MIN_INSTANCES says otherwise; max 2 caps
#   the bill on a public URL.
# --set-env-vars replaces every env var set on the service earlier (as --clear-env-vars did),
# so each revision runs what its image says plus the site and the thread counts (which follow
# --cpu). Without STOA_SITE every service would serve the training site.
g run deploy "$SERVICE" --region "$REGION" --image "$tag" \
  --cpu "$CPU" --memory "$MEMORY" --min-instances "$MIN_INSTANCES" --max-instances 2 \
  --concurrency 4 --timeout 900 --session-affinity --cpu-boost --port 8080 \
  ${explore_env[@]+"${explore_env[@]}"} ${extra_flags[@]+"${extra_flags[@]}"} \
  --allow-unauthenticated \
  --set-env-vars "STOA_SITE=$SITE,OMP_NUM_THREADS=$THREADS,NUMBA_NUM_THREADS=$THREADS${EXTRA_ENV:+,$EXTRA_ENV}" \
  --labels "stoa-release=$release,stoa-commit=$commit" \
  ${EXECUTION_ENV:+--execution-environment "$EXECUTION_ENV"} \
  ${no_traffic[@]+"${no_traffic[@]}"} --quiet
revision=$(describe --format='value(status.latestCreatedRevisionName)')
url=$(describe --format='value(status.url)')
candidate_url=$url
if [ -n "$previous" ]; then
  candidate_url=$(describe --format=json | python3 -c '
import json, sys
print(next(x["url"] for x in json.load(sys.stdin)["status"]["traffic"] if x.get("tag") == sys.argv[1]))' "${tag_name:-candidate}")
fi
out revision "$revision"
out url "$url"
say "smoke-testing $revision at $candidate_url"
"$here/smoke_api.sh" "$candidate_url" "$release" \
  || die "$revision failed its smoke test; ${previous:-nothing} keeps serving"
if ! "$promote"; then
  say "not promoted: $revision is on $candidate_url (tag $tag_name), $previous keeps all traffic"
  say "remove the tag when done: gcloud run services update-traffic $SERVICE --region $REGION --remove-tags $tag_name"
  out candidate_url "$candidate_url"
  exit 0
fi

# --- 4. Move traffic, check the live URL, roll back if it fails.
if [ -n "$previous" ]; then
  say "moving traffic to $revision"
  g run services update-traffic "$SERVICE" --region "$REGION" --to-revisions "$revision=100" --quiet
fi
say "checking the live URL"
if ! "$here/smoke_api.sh" "$url" "$release"; then
  if [ -n "$previous" ]; then
    echo "deploy_api: the live URL failed its check: moving traffic back to $previous" >&2
    g run services update-traffic "$SERVICE" --region "$REGION" --to-revisions "$previous=100" --quiet
  fi
  exit 1
fi
say "deployed: $SERVICE serves $release at $commit ($revision) on $url"

#!/usr/bin/env bash
# Deploy the prebuilt Explore cities, stoa-api-boston and stoa-api-manhattan, through
# deploy-api.yml's `site` input (docs/api/deployment.md, "Explore services").
#
#   ops/gcp/deploy_cities.sh                    # boston and manhattan
#   ops/gcp/deploy_cities.sh boston             # one city
#   ops/gcp/deploy_cities.sh --force manhattan  # redeploy a release that is already live
#
# Each city needs a published release first: gs://<bucket>/serving/<site>/CURRENT, written by
# `python -m src.serving.publish --site <site>` on the VM after `stoa_site_build` (the command
# is printed when it's missing). The publish starts deploy-api.yml itself when the VM has
# STOA_GITHUB_DISPATCH_TOKEN; this script starts it by hand otherwise, or again. The workflow
# runs deploy_api.sh for stoa-api-<site>, with the site's serve_resources (configs/data.yaml)
# and the Explore wiring (STOA_MICROSIM_URL, STOA_CORS_ORIGINS).
#
# Needs gh (logged in, with Actions write on the repo), gcloud (read on serving/) and python3.
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
BUCKET=${STOA_SERVING_BUCKET:-stoa-dvc-data}
REF=${STOA_DEPLOY_REF:-main}
repo=$(cd "$(dirname "$0")/../.." && pwd)

force=false sites=()
while [ $# -gt 0 ]; do
  case "$1" in
    --force) force=true; shift ;;
    -h | --help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    *) sites+=("$1"); shift ;;
  esac
done
[ ${#sites[@]} -gt 0 ] || sites=(boston manhattan)

say() { echo "==> $*"; }
die() { echo "deploy_cities: $*" >&2; exit 1; }
for tool in gh gcloud python3; do
  command -v "$tool" >/dev/null || die "$tool isn't installed"
done

# The configured sites (needs PyYAML; without it the check is skipped, and a site with no
# release still stops below).
known=$(python3 - "$repo/configs/data.yaml" 2>/dev/null <<'PY' || true
import sys, yaml
print(" ".join(yaml.safe_load(open(sys.argv[1])).get("sites", {})))
PY
)
for site in "${sites[@]}"; do
  [ -z "$known" ] || [[ " $known " == *" $site "* ]] \
    || die "$site isn't a site in configs/data.yaml ($known)"
  # Cloud Run names allow lowercase letters, digits and hyphens: stoa-api-<site> must be one.
  [[ "$site" =~ ^[a-z][a-z0-9-]*$ ]] || die "$site can't be part of a Cloud Run service name"
  [ "$site" != melbourne ] || die "melbourne is stoa-api, deployed on every push and publish"
done

missing=()
for site in "${sites[@]}"; do
  current=$(gcloud --project "$PROJECT" storage cat "gs://$BUCKET/serving/$site/CURRENT" 2>/dev/null \
    | tr -d '[:space:]' || true)
  if [ -z "$current" ]; then missing+=("$site"); else say "$site: release $current"; fi
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "deploy_cities: no published release for: ${missing[*]}. Publish on the VM first:" >&2
  echo "  ops/vm/vm.sh ssh" >&2
  for site in "${missing[@]}"; do
    echo "  cd /srv/stoa && sudo docker compose exec -T airflow-scheduler \\" >&2
    echo "    bash -c 'cd /opt/stoa && python -m src.serving.publish --site $site'" >&2
  done
  exit 1
fi

for site in "${sites[@]}"; do
  args=(-f "site=$site")
  "$force" && args+=(-f force=true)
  gh workflow run deploy-api.yml --ref "$REF" "${args[@]}"
  say "started deploy-api.yml for $site (stoa-api-$site)"
done
say "follow them: gh run list --workflow deploy-api.yml --limit ${#sites[@]}, then gh run watch <id>"

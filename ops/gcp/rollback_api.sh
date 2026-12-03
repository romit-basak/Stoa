#!/usr/bin/env bash
# Move the prediction API back to an earlier revision (each revision is one release, with its
# model baked in, so this is a model rollback too). deploy-api.yml rolls back by itself when
# the live check after a traffic switch fails; this is the by-hand version.
#
#   ops/gcp/rollback_api.sh              # to the newest older revision that passes its test
#   ops/gcp/rollback_api.sh <revision>   # to a named revision
#   ops/gcp/rollback_api.sh --list       # revisions, newest first, with their release
#
# 1. The target is smoke-tested through a temporary tag URL (ops/gcp/smoke_api.sh) while the
#    serving revision keeps all traffic. A named target that fails changes nothing. Without a
#    name, the older revisions are tried newest first (up to 3) and the first that passes is
#    used: a deploy whose candidate failed its checks leaves that revision behind, with no
#    traffic, and this skips it.
# 2. Traffic moves to the target, and the live URL is checked.
# 3. The bucket's CURRENT is set to the target's release, so deploy-api.yml's 6-hourly check
#    doesn't redeploy the newer release. CURRENT moves again at the next stoa_train publish of
#    a different champion: roll back the registry too (src.models.flow.registry --rollback)
#    to keep the older model served.
#
# Takes the same lock as deploy_api.sh (deploy_lock.sh), so it never runs alongside a deploy.
# Needs: run.admin (or run.developer) on the service, and write access to the bucket.
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
SERVICE=${STOA_API_SERVICE:-stoa-api}
SITE=${STOA_SITE:-melbourne}
BUCKET=${STOA_SERVING_BUCKET:-stoa-dvc-data}
TAG=rollback
here=$(dirname "$0")
g() { gcloud --project "$PROJECT" "$@"; }
traffic() {
  g run services update-traffic "$SERVICE" --region "$REGION" --quiet "$@" >/dev/null
}

if [[ "${1:-}" == --list ]]; then
  g run revisions list --service "$SERVICE" --region "$REGION" --sort-by=~metadata.creationTimestamp \
    --format='table(metadata.name, metadata.labels.stoa-release, metadata.creationTimestamp, status.conditions[0].status:label=READY)'
  exit 0
fi

# Not while a deploy (or another rollback) is changing the service: deploy_lock.sh waits for it.
# shellcheck source=ops/gcp/deploy_lock.sh
. "$here/deploy_lock.sh"
trap lock_release EXIT
lock_acquire rollback

service_json=$(g run services describe "$SERVICE" --region "$REGION" --format=json)
# The revision with the most traffic.
serving=$(python3 -c '
import json, sys
t = [x for x in json.loads(sys.argv[1])["status"]["traffic"] if x.get("percent")]
print(max(t, key=lambda x: x["percent"])["revisionName"])' "$service_json")

# Revisions to try: the named one, or the older ones, newest first.
if [[ -n "${1:-}" ]]; then
  [[ "$1" != "$serving" ]] || { echo "$1 is already serving" >&2; exit 1; }
  tries=("$1")
else
  tries=()
  while IFS= read -r r; do tries+=("$r"); done < <(
    g run revisions list --service "$SERVICE" --region "$REGION" \
      --sort-by=~metadata.creationTimestamp --format='value(metadata.name)' \
      | awk -v s="$serving" 'found {print} $0 == s {found=1}' | head -n "${STOA_ROLLBACK_TRIES:-3}")
  [[ ${#tries[@]} -gt 0 ]] || { echo "no revision older than $serving" >&2; exit 1; }
fi
root="gs://$BUCKET/serving/$SITE"

# 1. Test each without traffic, through a tag URL; keep the first that passes.
target=""
for r in "${tries[@]}"; do
  rel=$(g run revisions describe "$r" --region "$REGION" --format='value(metadata.labels.stoa-release)')
  if ! [[ "$rel" =~ ^rich-v[0-9]+_portable-v[0-9]+_t[0-9a-f]{8}$ ]]; then
    echo "skipping $r: no stoa-release label ('$rel'), not a deploy-api.yml revision" >&2
    continue
  fi
  if ! g storage ls "$root/releases/$rel/COMPLETE" >/dev/null 2>&1; then
    echo "skipping $r: release $rel isn't complete in the bucket" >&2
    continue
  fi
  echo "testing $r ($rel) without traffic"
  traffic --update-tags "$TAG=$r"
  tag_url=$(g run services describe "$SERVICE" --region "$REGION" --format=json | python3 -c '
import json, sys
print(next(x["url"] for x in json.load(sys.stdin)["status"]["traffic"] if x.get("tag") == sys.argv[1]))' "$TAG")
  if "$here/smoke_api.sh" "$tag_url" "$rel"; then
    target=$r
    release=$rel
    break
  fi
  echo "$r failed its smoke test" >&2
done
if [[ -z "$target" ]]; then
  traffic --remove-tags "$TAG" 2>/dev/null || true
  echo "no revision passed: traffic stays on $serving" >&2
  exit 1
fi
echo "rolling $SERVICE back: $serving -> $target ($release)"

# 2. Move traffic, drop the tag, check the live URL.
traffic --to-revisions "$target=100"
traffic --remove-tags "$TAG"
url=$(g run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
"$here/smoke_api.sh" "$url" "$release"

# 3. Pin CURRENT, so the 6-hourly check keeps this release.
previous_current=$(g storage cat "$root/CURRENT" 2>/dev/null | tr -d '[:space:]' || true)
printf '%s\n' "$release" | g storage cp - "$root/CURRENT"
echo "CURRENT: ${previous_current:-none} -> $release"
echo "To keep it after the next retrain, also roll back the registry on the VM:"
echo "  python -m src.models.flow.registry --rollback"

#!/usr/bin/env bash
# Move the prediction API's traffic back to an earlier revision (each revision is one release,
# with its model baked in, so this is a model rollback too). deploy-api.yml does this itself
# when the smoke test fails after a traffic switch; this is the by-hand version.
#
#   ops/gcp/rollback_api.sh              # to the revision before the one serving now
#   ops/gcp/rollback_api.sh <revision>   # to a named revision
#   ops/gcp/rollback_api.sh --list       # revisions, newest first, with their release
set -euo pipefail
PROJECT=${STOA_GCP_PROJECT:-stoa-511822}
REGION=${STOA_API_REGION:-us-east1}
SERVICE=${STOA_API_SERVICE:-stoa-api}
g() { gcloud --project "$PROJECT" "$@"; }

revisions() {
  g run revisions list --service "$SERVICE" --region "$REGION" --sort-by=~metadata.creationTimestamp \
    --format='value(metadata.name)'
}

if [[ "${1:-}" == --list ]]; then
  g run revisions list --service "$SERVICE" --region "$REGION" --sort-by=~metadata.creationTimestamp \
    --format='table(metadata.name, metadata.labels.stoa-release, metadata.creationTimestamp, status.conditions[0].status:label=READY)'
  exit 0
fi

# The revision with the most traffic.
serving=$(g run services describe "$SERVICE" --region "$REGION" --format=json | python3 -c '
import json, sys
t = [x for x in json.load(sys.stdin)["status"]["traffic"] if x.get("percent")]
print(max(t, key=lambda x: x["percent"])["revisionName"])')

target=${1:-}
if [[ -z "$target" ]]; then
  # The newest revision older than the serving one.
  target=$(revisions | awk -v s="$serving" 'found {print; exit} $0 == s {found=1}')
  [[ -n "$target" ]] || { echo "no revision older than $serving" >&2; exit 1; }
fi
echo "moving $SERVICE traffic: $serving -> $target"
g run services update-traffic "$SERVICE" --region "$REGION" --to-revisions "$target=100"
url=$(g run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
"$(dirname "$0")/smoke_api.sh" "$url"

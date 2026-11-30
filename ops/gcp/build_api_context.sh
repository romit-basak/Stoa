#!/usr/bin/env bash
# Assemble the API image's build context: the repo's code plus one published release.
#
#   ops/gcp/build_api_context.sh <release dir> <out dir>
#
# <release dir> is a release from src/serving/publish.py: downloaded from
# gs://stoa-dvc-data/serving/<site>/releases/<name>/ (deploy-api.yml), or built locally with
# `python -m src.serving.publish --dry-run` (data/serving/<name>/).
set -euo pipefail
release=${1:?usage: build_api_context.sh <release dir> <out dir>}
out=${2:?usage: build_api_context.sh <release dir> <out dir>}
repo=$(cd "$(dirname "$0")/../.." && pwd)

for f in release.json rich/model.json portable/model.json; do
  [[ -f "$release/$f" ]] || { echo "$release isn't a release: no $f" >&2; exit 1; }
done

rm -rf "$out"
mkdir -p "$out/ops/gcp"
cp -R "$repo/src" "$repo/configs" "$out/"
cp "$repo/ops/gcp/api.Dockerfile" "$repo/ops/gcp/api-requirements.txt" "$out/ops/gcp/"
cp -R "$release" "$out/release"
find "$out" -name __pycache__ -type d -prune -exec rm -rf {} +
# The release name, for the image tag and STOA_RELEASE.
python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['release'])" "$release/release.json"

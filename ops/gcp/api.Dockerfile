# The Stoa prediction API (src/api/) with a published release baked in, for Cloud Run.
#
# Built by .github/workflows/deploy-api.yml from a context that ops/gcp/build_api_context.sh
# assembles (the repo's src/ and configs/ plus one release from gs://stoa-dvc-data/serving/),
# never from the repo root: the root's .dockerignore keeps data/ out. The image holds
# everything a prediction needs except the weather forecast, so a revision is one model
# version, and rolling back is moving traffic to an older revision.
FROM python:3.11-slim

# LightGBM links against OpenMP; rasterio's bundled GDAL links against libexpat.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# The API runs as this user (USER below).
RUN useradd --create-home stoa

# The models' own pins (from MLflow, what they were trained with), so unpickling sees the
# same pandas, scikit-learn and LightGBM. Loading needs only mlflow-skinny, not the full
# server; the rest is what src/api imports.
COPY release/rich/model/requirements.txt /tmp/req/rich.txt
COPY release/portable/model/requirements.txt /tmp/req/portable.txt
COPY ops/gcp/api-requirements.txt /tmp/req/api.txt
# awk, not cat: MLflow writes the files without a final newline.
RUN awk 1 /tmp/req/rich.txt /tmp/req/portable.txt \
        | sed -E 's/^mlflow==/mlflow-skinny==/' | sort -u > /tmp/req/models.txt \
    && pip install --no-cache-dir -r /tmp/req/models.txt -r /tmp/req/api.txt \
    && rm -rf /tmp/req

COPY configs/ configs/
COPY src/ src/
# The tables at their repo paths (data/processed/..., data/raw/...), where the code looks.
# Owned by the API's user: the sandbox (src/api/sandbox.py) builds drawn boxes under data/.
COPY --chown=stoa release/files/ ./
COPY release/rich/ serving/rich/
COPY release/portable/ serving/portable/
COPY release/release.json serving/release.json

ARG STOA_RELEASE
ARG STOA_COMMIT
# The site whose release this image carries; the app and the warm-up below serve it.
ARG STOA_SITE=melbourne
# numba (the scenario engine's network kernels, docs/api/resource_use.md):
# - NUMBA_CACHE_DIR: compiled kernels go here, in a directory the API's user owns, and the
#   warm-up below fills it, so a new instance doesn't compile on its first closure;
# - NUMBA_CPU_NAME=generic: the cache is keyed on the CPU, so it is built for a generic one
#   at build time and used as such at run time, whatever CPU Cloud Run lands on;
# - NUMBA_THREADING_LAYER=omp: libgomp1 is installed above; failing loudly beats falling
#   back to the workqueue layer. OMP_NUM_THREADS and NUMBA_NUM_THREADS are set per deploy
#   to the vCPU count (ops/gcp/deploy_api.sh).
ENV STOA_RELEASE=${STOA_RELEASE} \
    STOA_COMMIT=${STOA_COMMIT} \
    STOA_SITE=${STOA_SITE} \
    STOA_MODEL_URI_RICH=/app/serving/rich \
    STOA_MODEL_URI_PORTABLE=/app/serving/portable \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    NUMBA_CACHE_DIR=/app/.numba-cache \
    NUMBA_CPU_NAME=generic \
    NUMBA_THREADING_LAYER=omp

RUN mkdir -p /app/.numba-cache \
    && chown stoa /app/.numba-cache
USER stoa
# One closure and one added entrance on the release's own tables (src/api/warmup.py): it
# compiles the kernels into the cache and fails the build if the release lacks a table the
# agent routes read. It runs after the last COPY because numba checks each source file's
# modification time against the cache.
RUN python -m src.api.warmup
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT}"]

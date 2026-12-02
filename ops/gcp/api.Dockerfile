# The Stoa prediction API (src/api/) with a published release baked in, for Cloud Run.
#
# Built by .github/workflows/deploy-api.yml from a context that ops/gcp/build_api_context.sh
# assembles (the repo's src/ and configs/ plus one release from gs://stoa-dvc-data/serving/),
# never from the repo root: the root's .dockerignore keeps data/ out. The image holds
# everything a prediction needs except the weather forecast, so a revision is one model
# version, and rolling back is moving traffic to an older revision.
FROM python:3.11-slim

# LightGBM links against OpenMP.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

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
COPY release/files/ ./
COPY release/rich/ serving/rich/
COPY release/portable/ serving/portable/
COPY release/release.json serving/release.json

ARG STOA_RELEASE
ARG STOA_COMMIT
ENV STOA_RELEASE=${STOA_RELEASE} \
    STOA_COMMIT=${STOA_COMMIT} \
    STOA_MODEL_URI_RICH=/app/serving/rich \
    STOA_MODEL_URI_PORTABLE=/app/serving/portable \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

RUN useradd --create-home stoa
USER stoa
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT}"]

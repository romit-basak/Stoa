# The stoa-microsim service (src/simulation/chokepoint_service.py): JuPedSim chokepoint runs
# for the Explore map, as its own Cloud Run service (docs/simulation/chokepoint.md).
#
# JuPedSim is LGPL-3.0. It is installed unmodified from PyPI and lives only in this image,
# never in the API image, which calls this service over HTTP. The image holds no project
# data: each request carries its own area and agents.
#
# JuPedSim's wheel declares PySide6 and VTK (about 280 MB) for its visualiser, which a run
# never imports, so the wheel goes in with --no-deps and only what `import jupedsim` needs
# is added: numpy, shapely and deprecated (with wrapt). There is no Linux ARM wheel, so the
# image is x86 only.
#
#   docker build --platform linux/amd64 -f ops/gcp/microsim.Dockerfile -t stoa-microsim .
#   docker run --rm -p 8080:8080 stoa-microsim
FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --no-deps jupedsim==1.4.2 \
    && pip install --no-cache-dir \
        "numpy>=2.2,<3" "shapely>=2.0,<3" "deprecated~=1.2.18" \
        "pandas>=2.2" "pyyaml>=6"

# Only the modules a run imports, and the config holding the walking model's settings.
COPY configs/simulation.yaml configs/simulation.yaml
COPY src/__init__.py src/__init__.py
COPY src/simulation/__init__.py src/simulation/observed.py src/simulation/microsim.py \
     src/simulation/chokepoint_run.py src/simulation/chokepoint_service.py \
     src/simulation/

RUN useradd --create-home stoa
USER stoa

# One run at a time per instance: deploy with --concurrency 1.
ENV PORT=8080 PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["python", "-m", "src.simulation.chokepoint_service"]

FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
# pysteps ships no Linux wheel for 3.12; its Cython extensions build here.
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
COPY packages ./packages
RUN uv venv /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install --no-cache .

FROM python:3.12-slim
# OpenMP runtime for pysteps' compiled extensions.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY config ./config
# A second copy the host mount can't hide, to spot a stale settings.yaml.
COPY config/settings.yaml /app/defaults/settings.yaml
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    NEVIS_CONFIG=/app/config/settings.yaml \
    NEVIS_DEFAULT_CONFIG=/app/defaults/settings.yaml \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib
# Memory (BeachUnraid, 12 Dec 2026: 1.7–2.8 GB RSS per `nevis run`, almost all
# freed-but-kept glibc arena pages). Two malloc arenas instead of one per
# thread; a fixed trim threshold also fixes the mmap threshold, so big numpy
# buffers go back to the OS when freed. Native pools (OpenMP for pysteps and
# LightGBM, OpenBLAS for numpy/scipy) otherwise start a thread per core for
# every calling thread. Any of these can be overridden from .env.
ENV MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1
# Unraid convention: nobody:users (99:100).
USER 99:100
VOLUME ["/data"]
ENTRYPOINT ["nevis"]
CMD ["run"]

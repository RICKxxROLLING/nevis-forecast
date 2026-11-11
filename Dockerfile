FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml ./
COPY packages ./packages
RUN uv venv /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install --no-cache .

FROM python:3.12-slim
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY config ./config
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    NEVIS_CONFIG=/app/config/settings.yaml \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib
# Unraid convention: nobody:users (99:100).
USER 99:100
VOLUME ["/data"]
ENTRYPOINT ["nevis"]
CMD ["run"]

# Build the wheel in a full image, run it in a slim one: the runtime image
# carries no compiler and no build cache.
FROM python:3.11-slim AS builder

WORKDIR /build
RUN python -m pip install --no-cache-dir --upgrade pip build

COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m build --wheel --outdir /dist


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DQD_ARTIFACTS=/app/artifacts

WORKDIR /app

COPY --from=builder /dist/*.whl /tmp/
RUN python -m pip install --no-cache-dir /tmp/*.whl[api] && rm -rf /tmp/*.whl

COPY configs ./configs
COPY data ./data

# Train at build time so the image ships with a model ready to serve.
RUN dqd train && python -c "from dqd.model import DetectionModel; DetectionModel.load('artifacts')"

# Drop privileges: nothing in the runtime path needs root.
RUN useradd --create-home --uid 10001 dqd && chown -R dqd:dqd /app
USER dqd

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "dqd.api:app", "--host", "0.0.0.0", "--port", "8000"]

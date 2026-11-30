# syntax=docker/dockerfile:1
# Hebrew speech-to-text service. Built for linux/arm64 (Oracle Ampere VM).
# The model is NOT in the image: it lives in the `ivrit-models` volume at /models,
# filled once by the `model-fetch` compose service.

# python:3.14.10-slim-trixie, multi-arch index digest as of 2026-11-27.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MODELS_DIR=/models \
    LOG_DIR=/logs

# ffmpeg: CLI for inspecting/converting problem files by hand. Decoding inside
# the service uses PyAV's bundled FFmpeg libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 ivrit \
    && useradd --system --uid 10001 --gid ivrit --home-dir /app --shell /usr/sbin/nologin ivrit \
    && mkdir -p /models /logs \
    && chown ivrit:ivrit /models /logs

WORKDIR /app
COPY requirements.txt .
RUN pip install --require-hashes --only-binary :all: -r requirements.txt

COPY app/ app/

USER ivrit
VOLUME ["/models", "/logs"]
EXPOSE 8000

# 503 while the model is loading or failed to load; 200 once ready.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

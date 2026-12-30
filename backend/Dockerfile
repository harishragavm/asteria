# ASTERIA Backend — Production Google Cloud Run Container
# Build from repository root:
#   docker build -f backend/Dockerfile -t asteria-backend backend

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    FREE_ONLY_MODE=true

# Minimal runtime system packages for HTTPS TLS certs and headless OpenCV image validation
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# Copy only FastAPI application modules (secrets, local .env, and SQLite/JSON storage are excluded)
COPY main.py /app/main.py
COPY migrate_to_postgres.py /app/migrate_to_postgres.py
COPY services /app/services

RUN useradd --create-home --shell /usr/sbin/nologin asteria \
    && mkdir -p /app/storage/uploads /app/storage/models /app/storage/concepts \
    && chown -R asteria:asteria /app

USER asteria

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8080'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=3).read()"

# Honor Cloud Run runtime PORT and X-Forwarded-* headers; exec forwards SIGTERM for graceful DB pool shutdown
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 65"]

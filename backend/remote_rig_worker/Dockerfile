# ASTERIA Remote Rigging Worker (Headless Blender 4.2 LTS + FastAPI)
# Build from the backend/ directory:
#   docker build -f remote_rig_worker/Dockerfile -t asteria-remote-rig-worker .

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BLENDER_VERSION=4.2.0 \
    BLENDER_MINOR=4.2 \
    PATH="/opt/blender:${PATH}" \
    REMOTE_RIG_WORKER_HOST=0.0.0.0 \
    REMOTE_RIG_WORKER_PORT=8080 \
    REMOTE_RIG_WORKER_MAX_CONCURRENT_JOBS=1

# Headless Blender runtime libraries (no desktop environment)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxrender1 \
    libgl1 \
    libgomp1 \
    libfontconfig1 \
    libx11-6 \
    libxkbcommon0 \
    libsm6 \
    libice6 \
    && rm -rf /var/lib/apt/lists/*

# Official Blender 4.2.0 LTS Linux x86_64 portable distribution
RUN curl -fsSL "https://download.blender.org/release/Blender${BLENDER_MINOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz" -o /tmp/blender.tar.xz \
    && tar -xf /tmp/blender.tar.xz -C /opt/ \
    && mv "/opt/blender-${BLENDER_VERSION}-linux-x64" /opt/blender \
    && rm -f /tmp/blender.tar.xz \
    && /opt/blender/blender --version

WORKDIR /app

COPY remote_rig_worker/requirements.txt /app/remote_rig_worker/requirements.txt
RUN pip install --no-cache-dir -r /app/remote_rig_worker/requirements.txt

COPY remote_rig_worker /app/remote_rig_worker
COPY workers/blender_autorig.py /app/workers/blender_autorig.py

RUN useradd --create-home --shell /usr/sbin/nologin asteria \
    && chown -R asteria:asteria /app

USER asteria

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).read()"

CMD ["uvicorn", "remote_rig_worker.app:app", "--host", "0.0.0.0", "--port", "8080"]

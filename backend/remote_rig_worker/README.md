# ASTERIA Standalone Remote Rigging Worker (`asteria.rig.v1`)

Standalone, headless Blender auto-rigging HTTP service designed to run on a remote host or container so the local ASTERIA machine (e.g., Intel i3 / 4 GB RAM) does **not** need Blender installed locally.

## Files
- `app.py` — Standalone FastAPI HTTP server (`GET /health`, `POST /`).
- `worker_service.py` — Token auth, request validation, concurrency gate, temp directory lifecycle, Blender subprocess execution, and output rig verification.
- `configuration.py` — Isolated environment configuration loader and token redactor.
- `glb_inspector.py` — Pure-Python glTF 2.0 complexity check and post-rig capability inspector (`valid_glb`, `has_skeleton`, `has_skin_weights`).
- `requirements.txt` — Minimal HTTP worker dependencies (`fastapi`, `uvicorn[standard]`, `python-multipart`).
- `Dockerfile` — Reproducible `python:3.11-slim-bookworm` + Blender 4.2.0 LTS headless Linux container.

Reuses `backend/workers/blender_autorig.py` (`CANONICAL_HUMANOID_BONES`, 16-bone A-pose rig).

---

## Runtime & Hardware Requirements
- **OS / Architecture:** Linux `x86_64` (for official Blender 4.2 LTS binary) or Windows/macOS host with Blender 4.2+ installed.
- **Python:** 3.10–3.12 (for FastAPI worker; Blender uses its own bundled Python runtime).
- **CPU & RAM:** Minimum **2 vCPU / 2 GB RAM** (4 GB RAM recommended for `ARMATURE_AUTO` Bone Heat skinning on dense meshes up to 300k faces).
- **Storage:** ~1.5 GB for Blender + container image plus ephemeral `/tmp` space for 50 MB input / 64 MB output GLBs (cleaned automatically after every request).

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `REMOTE_RIG_WORKER_TOKEN` | *(required)* | Shared secret token compared with `hmac.compare_digest`. Rejects all `POST /` requests if unset. |
| `BLENDER_EXECUTABLE` | `blender` on `PATH` | Explicit path to Blender binary. |
| `REMOTE_RIG_AUTORIG_SCRIPT` | auto-detected | Path to `blender_autorig.py` (`./blender_autorig.py` or `../workers/blender_autorig.py`). |
| `REMOTE_RIG_WORKER_TIMEOUT_SECONDS` | `60` | Per-job Blender execution timeout (`10`–`300` seconds). |
| `REMOTE_RIG_WORKER_MAX_CONCURRENT_JOBS` | `1` | Max simultaneous Blender processes (`1`–`4`). Overflow requests immediately receive HTTP `429`. |
| `REMOTE_RIG_WORKER_MAX_INPUT_BYTES` | `52428800` | Max upload size (50 MB). |
| `REMOTE_RIG_WORKER_MAX_OUTPUT_BYTES` | `67108864` | Max output GLB size (64 MB). |
| `REMOTE_RIG_WORKER_MAX_MESH_TRIANGLES` | `300000` | Pre-Blender triangle limit parsed from GLB header/JSON. |
| `REMOTE_RIG_WORKER_MAX_MESH_VERTICES` | `350000` | Pre-Blender vertex limit parsed from GLB header/JSON. |
| `REMOTE_RIG_WORKER_HOST` | `0.0.0.0` | Listen address. |
| `REMOTE_RIG_WORKER_PORT` | `8080` | Listen port. |

Never log or expose `REMOTE_RIG_WORKER_TOKEN` in responses, container build args, or public logs.

---

## Worker Startup Commands

### 1. Run with Docker (recommended for remote hosts)
Build from `backend/` so `workers/blender_autorig.py` is included in context:
```bash
cd backend
docker build -f remote_rig_worker/Dockerfile -t asteria-remote-rig-worker .
docker run --rm -p 8080:8080 \
  -e REMOTE_RIG_WORKER_TOKEN="<your-strong-random-token>" \
  asteria-remote-rig-worker
```

### 2. Run directly on a host with Blender installed
```bash
cd backend
pip install -r remote_rig_worker/requirements.txt
export REMOTE_RIG_WORKER_TOKEN="<your-strong-random-token>"
export BLENDER_EXECUTABLE="/opt/blender/blender"
uvicorn remote_rig_worker.app:app --host 0.0.0.0 --port 8080
```

---

## HTTP Endpoints (`asteria.rig.v1`)

### `GET /health` (also `/healthz`)
Returns non-sensitive readiness JSON (no tokens or filesystem paths):
```json
{
  "status": "ok",
  "service": "asteria-remote-rig-worker",
  "protocol_version": "asteria.rig.v1",
  "rig_target": "humanoid_apose_v1",
  "blender_available": true,
  "rigging_ready": true,
  "auth_configured": true,
  "max_input_bytes": 52428800,
  "max_output_bytes": 67108864,
  "timeout_seconds": 60.0,
  "max_concurrent_jobs": 1,
  "active_jobs": 0
}
```

### `POST /`
- **Auth Headers:** `Authorization: Bearer <token>` and/or `X-Asteria-Worker-Token: <token>`
- **Multipart Fields:** `mesh` (binary GLB), `protocol_version="asteria.rig.v1"`, `category="human"|"cartoon"`, `style`, `rig_target="humanoid_apose_v1"`, `output_format="glb"`, `max_faces` (`2000`–`50000`), optional `landmarks_json`.
- **Success (`200`):** Binary GLB (`Content-Type: model/gltf-binary`) after independent post-export verification confirming `valid_glb`, `has_skeleton`, and `has_skin_weights`.
- **Errors:** Structured JSON `{"success": false, "reason_code": "...", "error": "...", "protocol_version": "asteria.rig.v1"}`.

---

## Connecting ASTERIA Backend
In your ASTERIA `backend/.env` (when ready to enable remote rigging):
```ini
RIGGING_ENABLED=true
REMOTE_RIG_INFERENCE_URL=https://<your-worker-host>/
REMOTE_RIG_INFERENCE_TOKEN=<same-strong-random-token>
RIGGING_TIMEOUT_SECONDS=60
```

---

## Free-Hosting Limitations
- No hosting provider guarantees permanent, always-on free CPU/GPU compute suitable for headless Blender rigging.
- Free-tier PaaS containers typically cap memory at **512 MB–1 GB** (often causing OOM kills during `ARMATURE_AUTO` Bone Heat weighting), enforce strict HTTP request timeouts (`30s`), or spin down after inactivity.
- Colab / Kaggle notebooks are ephemeral and do not provide persistent production URLs without manual restarts and external tunneling.

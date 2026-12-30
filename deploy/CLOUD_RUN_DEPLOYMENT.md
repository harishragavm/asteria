# ASTERIA — Phase 3.0 Google Cloud Run Deployment Foundation

This document describes the Cloud Run container architecture prepared in Phase 3.0 without enabling billing, provisioning GCP resources, or deploying public services yet.

## 1. Architecture Overview

- **Backend (`backend/Dockerfile`)**: FastAPI + Uvicorn (`python:3.12-slim-bookworm`), non-root user `asteria`, listens on `$PORT` (default `8080`), health probe `/health`.
- **Frontend (`Dockerfile` + `deploy/nginx/default.conf.template`)**: Multi-stage Vite build served by `nginx:1.27-alpine`, listens on `$PORT` (default `8080`), health probe `/healthz`, and same-origin `/api/` reverse proxy to `$BACKEND_API_URL` (supporting SSE streaming, uploads, and `SameSite=Lax` HttpOnly cookies).
- **Database**: Existing Neon PostgreSQL 18 (`DATABASE_URL` injected strictly via Cloud Run / Secret Manager at runtime — never baked into images or committed).
- **Future Assets & Workers**: Binary assets (`GCS`) and dedicated GPU speech workers remain separate later phases.

## 2. Production Guardrails Enforced by Code

When `ASTERIA_ENV=production`:
- `DATABASE_URL` is **required** (`backend/services/config.py`); SQLite fallback raises `RuntimeError` at startup.
- `JWT_SECRET` (>= 32 chars, non-placeholder) is **required**.
- `CORS_ALLOWED_ORIGINS` is **required** (explicit HTTPS origins, wildcard `*` rejected) and must include the Cloud Run frontend origin (`https://<frontend-service>.run.app`).
- `COOKIE_SECURE` is forced `true`.
- `FREE_ONLY_MODE=true` remains active by default.
- Demo seed account (`user@asteria.app`) is forced disabled.

## 3. Future Deployment Commands (Run Only After Explicit Approval & Secret Setup)

1. Store secrets in Google Cloud Secret Manager (`DATABASE_URL`, `JWT_SECRET`, `GEMINI_API_KEY`, etc.) — **never pass raw secrets in command history or files**.
2. Build & deploy **Backend** Cloud Run service (`asteria-backend`) in `us-west1` (closest region to Neon `aws-us-west-2`):
   - Source/context: `backend/` (`backend/Dockerfile`)
   - Non-secret env vars: `ASTERIA_ENV=production,FREE_ONLY_MODE=true,DB_SSLMODE=require,CORS_ALLOWED_ORIGINS=https://<frontend-url>`
   - Secrets via `--set-secrets`: `DATABASE_URL`, `JWT_SECRET`, `GEMINI_API_KEY` (and optional free fallback keys)
   - Health check path: `/health`
3. Build & deploy **Frontend** Cloud Run service (`asteria-frontend`):
   - Source/context: repository root (`Dockerfile`)
   - Runtime env var: `BACKEND_API_URL=https://<backend-url>` (no trailing slash)
   - Health check path: `/healthz`
4. Update `CORS_ALLOWED_ORIGINS` on `asteria-backend` to the exact deployed `https://<frontend-url>` once provisioned.

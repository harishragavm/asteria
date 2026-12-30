# ASTERIA — Free-Only Cloud Deployment Architecture

Zero-cost deployment profile using strictly card-free services (`FREE_ONLY_MODE=true`):

1. **Frontend — Cloudflare Pages (Free):** Static React/Vite SPA (`npm ci && npm run build`, output directory `dist`), `public/_headers`, and `public/_redirects`.
2. **Backend — Render Free Web Service (Docker):** Uses [backend/Dockerfile](../backend/Dockerfile) via [render.yaml](../render.yaml) (`plan: free`, `runtime: docker`, `dockerContext: ./backend`, `dockerfilePath: ./backend/Dockerfile`, `healthCheckPath: /health`, `autoDeployTrigger: "off"`).
3. **Database — Neon PostgreSQL 18 (Free):** Connected via `DATABASE_URL` with `DB_SSLMODE=require`.
4. **LLM Chat — Google AI Studio Free Tier:** `GEMINI_API_KEY` (`GEMINI_MODEL=gemini-3.5-flash-lite`).

---

## Required Environment Variables & Secrets

### 1. Render Free Backend (`render.yaml`)
Non-secret defaults (`ASTERIA_ENV=production`, `FREE_ONLY_MODE=true`, `ALLOW_PAID_GPU=false`, `DISABLE_DEMO_SEED_USER=true`, `COOKIE_SECURE=true`, `COOKIE_SAMESITE=none`, `DB_SSLMODE=require`) are predeclared. Provide these values manually in the Render Dashboard (`sync: false`, never committed):

- `DATABASE_URL`: Pooled Neon Free PostgreSQL connection string (`?sslmode=require`).
- `JWT_SECRET`: Random cryptographic string (`>= 32` characters).
- `GEMINI_API_KEY`: Google AI Studio Free Tier API key.
- `CORS_ALLOWED_ORIGINS`: Exact deployed Cloudflare Pages HTTPS origin (e.g., your `https://<project>.pages.dev` URL; no trailing slash, never `*`).

### 2. Cloudflare Pages Frontend
- **Build command:** `npm ci && npm run build`
- **Build output directory:** `dist`
- **Environment variable (Production / Preview):**
  - `VITE_API_BASE_URL`: Exact HTTPS URL of your deployed Render backend service (no trailing slash).

---

## Operational Notes (Free Tier Behavior)

- **Render Free Sleep:** Spins down after 15 minutes with zero inbound traffic; cold starts take ~50–60 seconds (`512 MB` RAM, `5 GB/month` bandwidth, `750` instance-hours/month).
- **Neon Free Auto-Suspend:** Scales to zero after 5 minutes idle (~1–2s wake; `1 GB` storage, `100 CU-hours/month`, `5 GB` egress/month).
- **Ephemeral Backend Disk:** Render free container disk resets on sleep/redeploy; built-in `/companions/*.png` 2D assets and PostgreSQL conversations/memory remain persistent across restarts.
- **Deploy Order:** Deploy Render backend first to get its HTTPS URL -> configure `VITE_API_BASE_URL` and deploy Cloudflare Pages -> set `CORS_ALLOWED_ORIGINS` on Render to the exact Cloudflare Pages HTTPS origin.

# ASTERIA Frontend — Production Multi-Stage Google Cloud Run Container (React/Vite + Nginx)
# Build from repository root:
#   docker build -t asteria-frontend .

FROM node:24-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY index.html vite.config.js ./
COPY src ./src
COPY public ./public

# Optional direct API origin (defaults to empty string so frontend uses same-origin /api proxy)
ARG VITE_API_BASE_URL=""
ARG VITE_GOOGLE_CLIENT_ID=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL} \
    VITE_GOOGLE_CLIENT_ID=${VITE_GOOGLE_CLIENT_ID}

RUN npm run build

FROM nginx:1.27-alpine AS runtime

ENV PORT=8080 \
    BACKEND_API_URL=http://127.0.0.1:8000 \
    NGINX_ENVSUBST_FILTER="^(PORT|BACKEND_API_URL)$"

RUN rm -f /etc/nginx/conf.d/default.conf

COPY --from=builder /app/dist /usr/share/nginx/html
COPY deploy/nginx/security-headers.conf /etc/nginx/snippets/security-headers.conf
COPY deploy/nginx/default.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q -O - "http://127.0.0.1:${PORT:-8080}/healthz" >/dev/null 2>&1 || exit 1

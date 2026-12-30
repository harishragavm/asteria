"""
ASTERIA — Phase 3.0: Google Cloud Deployment Foundation Verification Tests (Offline)

Verifies backend/frontend Dockerfile, dockerignore, nginx template, PORT handling,
secret exclusion, production fail-fast configuration (no silent SQLite fallback),
and FREE_ONLY_MODE / local-dev preservation without connecting to Neon or GCP.
"""

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class TestPhase30GcpDeploymentFoundation(unittest.TestCase):
    def test_backend_dockerfile_and_dockerignore_safety(self):
        dockerfile = (BASE_DIR / "backend" / "Dockerfile").read_text(encoding="utf-8")
        dockerignore = (BASE_DIR / "backend" / ".dockerignore").read_text(encoding="utf-8")

        self.assertIn("FROM python:3.12-slim-bookworm", dockerfile)
        self.assertIn("FREE_ONLY_MODE=true", dockerfile)
        self.assertIn("USER asteria", dockerfile)
        self.assertIn("PORT:-8080", dockerfile)
        self.assertIn("uvicorn main:app --host 0.0.0.0", dockerfile)
        self.assertIn("--proxy-headers", dockerfile)
        self.assertIn("/health", dockerfile)
        self.assertNotIn("DATABASE_URL=", dockerfile)
        self.assertNotIn("JWT_SECRET=", dockerfile)
        self.assertNotIn("ASTERIA_ENV=production", dockerfile)

        for excluded in (".env", "venv/", "storage/", "*.db", "workers/", "remote_3d_worker/", "remote_rig_worker/"):
            self.assertIn(excluded, dockerignore)

    def test_frontend_dockerfile_dockerignore_and_nginx_template(self):
        dockerfile = (BASE_DIR / "Dockerfile").read_text(encoding="utf-8")
        dockerignore = (BASE_DIR / ".dockerignore").read_text(encoding="utf-8")
        nginx_conf = (BASE_DIR / "deploy" / "nginx" / "default.conf.template").read_text(encoding="utf-8")
        sec_headers = (BASE_DIR / "deploy" / "nginx" / "security-headers.conf").read_text(encoding="utf-8")

        self.assertIn("FROM node:24-alpine AS builder", dockerfile)
        self.assertIn("npm ci", dockerfile)
        self.assertIn("npm run build", dockerfile)
        self.assertIn("FROM nginx:1.27-alpine AS runtime", dockerfile)
        self.assertIn("NGINX_ENVSUBST_FILTER=\"^(PORT|BACKEND_API_URL)$\"", dockerfile)
        self.assertIn(
            "COPY deploy/nginx/security-headers.conf /etc/nginx/snippets/security-headers.conf",
            dockerfile,
        )
        self.assertIn("/healthz", dockerfile)

        for expected_hdr in (
            'add_header X-Content-Type-Options "nosniff" always;',
            'add_header X-Frame-Options "SAMEORIGIN" always;',
            'add_header Referrer-Policy "strict-origin-when-cross-origin" always;',
        ):
            self.assertIn(expected_hdr, sec_headers)

        # Verify no location defining add_header drops server-level security headers
        location_blocks = re.findall(r"location\s+[^{]+\{([^}]*)\}", nginx_conf, re.S)
        self.assertGreaterEqual(len(location_blocks), 5)
        for block in location_blocks:
            if "add_header" in block:
                self.assertIn("include /etc/nginx/snippets/security-headers.conf;", block)

        for excluded in (".env", "node_modules/", "dist/", "backend/", "*.py"):
            self.assertIn(excluded, dockerignore)

        self.assertIn("listen ${PORT};", nginx_conf)
        self.assertIn("include /etc/nginx/snippets/security-headers.conf;", nginx_conf)
        self.assertIn("location = /healthz", nginx_conf)
        self.assertIn("proxy_pass ${BACKEND_API_URL};", nginx_conf)
        self.assertIn("proxy_ssl_server_name on;", nginx_conf)
        self.assertIn("proxy_buffering off;", nginx_conf)
        self.assertIn("try_files $uri $uri/ /index.html;", nginx_conf)

    def test_production_fails_fast_without_database_url_no_sqlite_fallback(self):
        from backend.services import config

        with patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "production",
                "JWT_SECRET": "x" * 48,
                "CORS_ALLOWED_ORIGINS": "https://asteria-web.run.app",
                "DATABASE_URL": "",
                "FREE_ONLY_MODE": "true",
            },
            clear=False,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                config.validate_runtime_configuration()
            self.assertIn("DATABASE_URL is required when ASTERIA_ENV=production", str(ctx.exception))

    def test_production_runtime_validation_and_health_with_postgresql_env(self):
        from backend.services import config

        with patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "production",
                "JWT_SECRET": "A_Strong_Prod_Secret_Value_At_Least_32_Chars_Long",
                "CORS_ALLOWED_ORIGINS": "https://asteria-web.run.app",
                "DATABASE_URL": "postgresql://asteria_user:fake_pw@ep-test.us-west-2.aws.neon.tech/neondb?sslmode=require",
                "DB_SSLMODE": "require",
                "FREE_ONLY_MODE": "true",
            },
            clear=False,
        ):
            summary = config.validate_runtime_configuration()
            self.assertEqual(summary["env"], "production")
            self.assertTrue(summary["free_only_mode"])
            self.assertFalse(summary["demo_seed_user_enabled"])
            self.assertEqual(summary["database_backend"], "postgresql")
            self.assertTrue(summary["database_configured"])
            self.assertEqual(summary["database_sslmode"], "require")
            self.assertTrue(summary["cookie_secure"])

    def test_local_development_sqlite_fallback_preserved(self):
        from backend.services import config

        with patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "development",
                "DATABASE_URL": "",
                "CORS_ALLOWED_ORIGINS": "",
                "FREE_ONLY_MODE": "true",
            },
            clear=False,
        ):
            db_cfg = config.get_database_config()
            self.assertEqual(db_cfg["backend"], "sqlite")
            self.assertFalse(db_cfg["configured"])
            self.assertTrue(config.is_free_only_mode())
            self.assertTrue(any("127.0.0.1" in o or "localhost" in o for o in config.get_cors_allowed_origins()))

    def test_env_examples_contain_no_real_credentials(self):
        for rel_path in ("deploy/frontend.env.example", "backend/.env.example"):
            content = (BASE_DIR / rel_path).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"npg_[A-Za-z0-9]+", content))
            self.assertIsNone(re.search(r"AIza[A-Za-z0-9_-]{20,}", content))
            self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{15,}", content))

    def test_backend_app_cors_allows_configured_origin_and_rejects_untrusted(self):
        probe_code = """
import os, sys
sys.path.insert(0, 'backend')
from fastapi.testclient import TestClient
import backend.main as m

with TestClient(m.app) as client:
    ok_res = client.get('/health', headers={'Origin': 'https://frontend.example.com'})
    assert ok_res.status_code == 200, ok_res.text
    assert ok_res.headers.get('access-control-allow-origin') == 'https://frontend.example.com', dict(ok_res.headers)
    assert ok_res.headers.get('access-control-allow-credentials') == 'true', dict(ok_res.headers)

    opt_res = client.options(
        '/health',
        headers={
            'Origin': 'https://frontend.example.com',
            'Access-Control-Request-Method': 'GET',
        },
    )
    assert opt_res.status_code == 200, opt_res.status_code
    assert opt_res.headers.get('access-control-allow-origin') == 'https://frontend.example.com'

    bad_res = client.get('/health', headers={'Origin': 'https://untrusted.example.com'})
    assert bad_res.status_code == 200
    assert bad_res.headers.get('access-control-allow-origin') is None, dict(bad_res.headers)
"""
        env = dict(os.environ)
        env.update(
            {
                "ASTERIA_ENV": "development",
                "FREE_ONLY_MODE": "true",
                "JWT_SECRET": "Test_JWT_Secret_At_Least_32_Characters_Long",
                "CORS_ALLOWED_ORIGINS": "https://frontend.example.com",
                "DATABASE_URL": "",
            }
        )
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"CORS subprocess probe failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")


if __name__ == "__main__":
    unittest.main()

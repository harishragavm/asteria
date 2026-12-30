"""
ASTERIA — Phase 3.4: Free-Only Cloud Deployment Configuration Regression Tests (Offline)

Validates Render Blueprint (`render.yaml`), Cloudflare Pages static headers/routing
(`public/_headers`, `public/_redirects`), frontend `VITE_API_BASE_URL` normalization,
and Render + Cloudflare Pages CORS, cookie, and Neon PostgreSQL configuration contracts
without connecting to Neon, Render, or Cloudflare or exposing secrets.
"""

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import patch

import yaml

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class TestPhase34FreeOnlyCloudDeploy(unittest.TestCase):
    def test_render_blueprint_yaml_free_only_and_security(self):
        blueprint_path = BASE_DIR / "render.yaml"
        self.assertTrue(blueprint_path.is_file(), "render.yaml must exist at repo root")
        raw_text = blueprint_path.read_text(encoding="utf-8")

        # Never expose real credentials or invented deployment domains
        self.assertIsNone(re.search(r"npg_[A-Za-z0-9]+", raw_text))
        self.assertIsNone(re.search(r"AIza[A-Za-z0-9_-]{20,}", raw_text))
        self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{15,}", raw_text))
        self.assertNotIn(".onrender.com", raw_text)
        self.assertNotIn(".pages.dev", raw_text)

        data = yaml.safe_load(raw_text)
        self.assertIsInstance(data, dict)
        services = data.get("services")
        self.assertIsInstance(services, list)
        self.assertEqual(len(services), 1)
        self.assertNotIn("databases", data)

        svc = services[0]
        self.assertEqual(svc.get("type"), "web")
        self.assertEqual(svc.get("runtime"), "docker")
        self.assertEqual(svc.get("plan"), "free")
        self.assertEqual(svc.get("dockerfilePath"), "./backend/Dockerfile")
        self.assertEqual(svc.get("dockerContext"), "./backend")
        self.assertEqual(svc.get("healthCheckPath"), "/health")
        self.assertEqual(svc.get("autoDeployTrigger"), "off")

        self.assertTrue((BASE_DIR / svc["dockerfilePath"].lstrip("./")).is_file())
        self.assertTrue((BASE_DIR / svc["dockerContext"].lstrip("./")).is_dir())

        env_map = {item["key"]: item for item in svc.get("envVars", [])}
        expected_values = {
            "ASTERIA_ENV": "production",
            "FREE_ONLY_MODE": "true",
            "ALLOW_PAID_GPU": "false",
            "DISABLE_DEMO_SEED_USER": "true",
            "ENABLE_SERVER_TTS": "false",
            "RIGGING_ENABLED": "false",
            "DB_SSLMODE": "require",
            "COOKIE_SECURE": "true",
            "COOKIE_SAMESITE": "none",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
        }
        for key, expected_val in expected_values.items():
            self.assertIn(key, env_map, f"Missing envVar {key} in render.yaml")
            self.assertEqual(str(env_map[key].get("value")), expected_val)

        for secret_key in ("DATABASE_URL", "JWT_SECRET", "GEMINI_API_KEY", "CORS_ALLOWED_ORIGINS"):
            self.assertIn(secret_key, env_map, f"Missing sync:false placeholder {secret_key}")
            self.assertIs(env_map[secret_key].get("sync"), False)
            self.assertNotIn("value", env_map[secret_key])

    def test_cloudflare_pages_headers_and_spa_redirects(self):
        headers_text = (BASE_DIR / "public" / "_headers").read_text(encoding="utf-8")
        redirects_text = (BASE_DIR / "public" / "_redirects").read_text(encoding="utf-8")

        self.assertIn("X-Content-Type-Options: nosniff", headers_text)
        self.assertIn("X-Frame-Options: SAMEORIGIN", headers_text)
        self.assertIn("Referrer-Policy: strict-origin-when-cross-origin", headers_text)
        self.assertIn("/assets/*", headers_text)
        self.assertIn("immutable", headers_text)
        self.assertIn("/index.html", headers_text)
        self.assertNotIn("CORS", headers_text)

        self.assertEqual(redirects_text.strip(), "/* /index.html 200")

    def test_frontend_env_example_and_doc_no_real_secrets(self):
        for rel in ("deploy/frontend.env.example", "deploy/FREE_CLOUD_DEPLOYMENT.md"):
            content = (BASE_DIR / rel).read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"npg_[A-Za-z0-9]+", content))
            self.assertIsNone(re.search(r"AIza[A-Za-z0-9_-]{20,}", content))
            self.assertIsNone(re.search(r"hf_[A-Za-z0-9]{15,}", content))

    def test_render_plus_cloudflare_production_validation_and_cors_cookies(self):
        from backend.services import config

        prod_env = {
            "ASTERIA_ENV": "production",
            "FREE_ONLY_MODE": "true",
            "ALLOW_PAID_GPU": "false",
            "DISABLE_DEMO_SEED_USER": "true",
            "ENABLE_SERVER_TTS": "false",
            "RIGGING_ENABLED": "false",
            "DB_SSLMODE": "require",
            "DB_POOL_MIN_SIZE": "1",
            "DB_POOL_MAX_SIZE": "5",
            "COOKIE_SECURE": "true",
            "COOKIE_SAMESITE": "none",
            "CORS_ALLOWED_ORIGINS": "https://asteria-example.pages.dev",
            "JWT_SECRET": "k9XmP2vL8qR5wZ7nB4cT6yH3jD1fG0zQ9wE4rT7uI2pO5aS8",
            "DATABASE_URL": "postgresql://asteria_user:fake_pw@ep-test.us-west-2.aws.neon.tech/neondb?sslmode=require",
            "GEMINI_MODEL": "gemini-3.5-flash-lite",
        }
        with patch.dict(os.environ, prod_env, clear=False):
            summary = config.validate_runtime_configuration()
            self.assertEqual(summary["env"], "production")
            self.assertTrue(summary["free_only_mode"])
            self.assertFalse(summary["demo_seed_user_enabled"])
            self.assertEqual(summary["database_backend"], "postgresql")
            self.assertTrue(summary["cookie_secure"])
            self.assertEqual(summary["cookie_samesite"], "none")
            self.assertEqual(summary["cors_origins_count"], 1)

        # Verify FastAPI CORS + cross-site Secure/SameSite=None cookies without live DB
        probe_code = """
import os, sys
from unittest.mock import patch
from fastapi import Response
from fastapi.testclient import TestClient

sys.path.insert(0, 'backend')
with patch('services.config.is_postgres_configured', return_value=True):
    import backend.main as m

with patch.object(m, 'is_postgres_configured', return_value=False):
    with TestClient(m.app) as client:
        ok_res = client.get('/health', headers={'Origin': 'https://asteria-example.pages.dev'})
        assert ok_res.status_code == 200, ok_res.text
        assert ok_res.headers.get('access-control-allow-origin') == 'https://asteria-example.pages.dev'
        assert ok_res.headers.get('access-control-allow-credentials') == 'true'

        bad_res = client.get('/health', headers={'Origin': 'https://untrusted.example.com'})
        assert bad_res.status_code == 200
        assert bad_res.headers.get('access-control-allow-origin') is None

        resp = Response()
        m._set_auth_cookie(resp, 'dummy-jwt-token')
        set_cookie = resp.headers.get('set-cookie', '').lower()
        assert 'httponly' in set_cookie, set_cookie
        assert 'secure' in set_cookie, set_cookie
        assert 'samesite=none' in set_cookie, set_cookie
"""
        env = dict(os.environ)
        env.update(prod_env)
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(BASE_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"CORS/cookie probe failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")

    def test_frontend_api_base_url_normalization(self):
        script = (
            "import assert from 'node:assert/strict'; "
            "import { normalizeApiBaseUrl } from './src/services/apiClient.js'; "
            "assert.equal(normalizeApiBaseUrl(''), ''); "
            "assert.equal(normalizeApiBaseUrl(undefined), ''); "
            "assert.equal(normalizeApiBaseUrl('  https://api.example.com///  '), 'https://api.example.com');"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"Frontend URL normalization test failed:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()

"""
ASTERIA — Cloud Migration Step 1: Production Security & Configuration Hardening Tests

Verifies:
1. Local development CORS compatibility vs strict production CORS allowlist (no wildcard '*').
2. Authentication cookie hardening (production Secure default, SameSite=None requires Secure=true, HttpOnly + Bearer JWT preserved).
3. Production demo seed account (user@asteria.app) prevention regardless of DISABLE_DEMO_SEED_USER=false, never deleting existing users.
4. Independent REMOTE_STT_URL / REMOTE_TTS_URL resolution + legacy REMOTE_VOICE_URL fallback + secret redaction.
5. Vani orchestration status + auth + text-chat regression preservation.
"""

import io
import json
import os
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import wave

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import (
    auth_db,
    config,
    conversation_service,
    llm_providers,
    speech_recognition,
    speech_synthesis,
)
from services.fallback_manager import FallbackManager


def _make_sample_wav_bytes(frames: int = 2400, rate: int = 24000) -> bytes:
    pcm = (np.sin(np.linspace(0, 4 * np.pi, frames)) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestCloudStep1SecurityHardening(unittest.TestCase):
    def tearDown(self):
        speech_recognition.get_speech_recognizer().reset()
        speech_synthesis.get_speech_synthesizer().reset()

    def test_01_cors_dev_defaults_and_production_restrictions(self):
        # 1. Local dev compatibility
        with patch.dict(os.environ, {"ASTERIA_ENV": "development", "CORS_ALLOWED_ORIGINS": ""}, clear=False):
            dev_origins = config.get_cors_allowed_origins()
            self.assertIn("http://localhost:3000", dev_origins)
            self.assertIn("http://localhost:5173", dev_origins)
            self.assertIn("http://127.0.0.1:3000", dev_origins)

        # 2. Wildcard '*' rejected unconditionally with credentials
        for env_name in ("development", "production"):
            with patch.dict(
                os.environ,
                {"ASTERIA_ENV": env_name, "CORS_ALLOWED_ORIGINS": "*"},
                clear=False,
            ):
                with self.assertRaises(RuntimeError):
                    config.get_cors_allowed_origins()

            with patch.dict(
                os.environ,
                {"ASTERIA_ENV": env_name, "CORS_ALLOWED_ORIGINS": "https://ok.example,*"},
                clear=False,
            ):
                with self.assertRaises(RuntimeError):
                    config.get_cors_allowed_origins()

        # 3. Production requires explicit non-empty HTTPS origins
        with patch.dict(os.environ, {"ASTERIA_ENV": "production", "CORS_ALLOWED_ORIGINS": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                config.get_cors_allowed_origins()

        with patch.dict(
            os.environ,
            {"ASTERIA_ENV": "production", "CORS_ALLOWED_ORIGINS": "http://insecure.asteria.example"},
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                config.get_cors_allowed_origins()

        with patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "production",
                "CORS_ALLOWED_ORIGINS": " https://app.asteria.example/ , https://studio.asteria.example ",
            },
            clear=False,
        ):
            prod_origins = config.get_cors_allowed_origins()
            self.assertEqual(prod_origins, ["https://app.asteria.example", "https://studio.asteria.example"])
            self.assertNotIn("http://localhost:3000", prod_origins)

            # Verify CORSMiddleware allows explicit origin and blocks arbitrary origin
            probe_app = FastAPI()
            probe_app.add_middleware(
                CORSMiddleware,
                allow_origins=prod_origins,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )

            @probe_app.get("/ping")
            def _ping():
                return {"ok": True}

            probe_client = TestClient(probe_app)
            ok_cors = probe_client.get("/ping", headers={"Origin": "https://app.asteria.example"})
            self.assertEqual(ok_cors.headers.get("access-control-allow-origin"), "https://app.asteria.example")
            self.assertEqual(ok_cors.headers.get("access-control-allow-credentials"), "true")

            bad_cors = probe_client.get("/ping", headers={"Origin": "https://evil.example"})
            self.assertIsNone(bad_cors.headers.get("access-control-allow-origin"))

    def test_02_cookie_hardening_secure_samesite_and_bearer_preservation(self):
        # Dev default preserves local HTTP
        with patch.dict(
            os.environ,
            {"ASTERIA_ENV": "development", "COOKIE_SECURE": "", "COOKIE_SAMESITE": "lax"},
            clear=False,
        ):
            dev_cookie = config.get_auth_cookie_config()
            self.assertFalse(dev_cookie["secure"])
            self.assertEqual(dev_cookie["samesite"], "lax")
            self.assertTrue(dev_cookie["httponly"])

        # SameSite=None without Secure=true fails in dev
        with patch.dict(
            os.environ,
            {"ASTERIA_ENV": "development", "COOKIE_SECURE": "false", "COOKIE_SAMESITE": "none"},
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                config.get_auth_cookie_config()

        # Production forces Secure and rejects COOKIE_SECURE=false
        with patch.dict(
            os.environ,
            {"ASTERIA_ENV": "production", "COOKIE_SECURE": "false", "COOKIE_SAMESITE": "lax"},
            clear=False,
        ):
            with self.assertRaises(RuntimeError):
                config.get_auth_cookie_config()

        with patch.dict(
            os.environ,
            {"ASTERIA_ENV": "production", "COOKIE_SECURE": "", "COOKIE_SAMESITE": "none"},
            clear=False,
        ):
            prod_cookie = config.get_auth_cookie_config()
            self.assertTrue(prod_cookie["secure"])
            self.assertEqual(prod_cookie["samesite"], "none")
            self.assertTrue(prod_cookie["httponly"])

        # Live login/register route emits hardened Set-Cookie while preserving Bearer token
        with tempfile.TemporaryDirectory(prefix="asteria_c1_cookie_") as tmpdir:
            tdir = Path(tmpdir)
            db_path = tdir / "asteria.db"
            users_json = tdir / "users.json"
            with (
                patch.object(auth_db, "DB_PATH", db_path),
                patch.object(auth_db, "USERS_JSON_PATH", users_json),
                patch.dict(
                    os.environ,
                    {
                        "ASTERIA_ENV": "production",
                        "JWT_SECRET": secrets.token_urlsafe(48),
                        "CORS_ALLOWED_ORIGINS": "https://app.asteria.example",
                        "COOKIE_SECURE": "true",
                        "COOKIE_SAMESITE": "none",
                    },
                    clear=False,
                ),
            ):
                auth_db.init_db()
                client = TestClient(backend_main.app)
                reg = client.post(
                    "/api/v1/auth/register",
                    json={"name": "Cloud User", "email": "cloud@asteria.test", "password": "StrongPassword123!"},
                )
                self.assertEqual(reg.status_code, 200, reg.text)
                set_cookie = reg.headers.get("set-cookie", "").lower()
                self.assertIn("httponly", set_cookie)
                self.assertIn("secure", set_cookie)
                self.assertIn("samesite=none", set_cookie)

                token = reg.json()["access_token"]
                me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
                self.assertEqual(me.status_code, 200)
                self.assertEqual(me.json()["email"], "cloud@asteria.test")

    def test_03_demo_seed_disabled_in_production_and_preserves_existing_users(self):
        with tempfile.TemporaryDirectory(prefix="asteria_c1_seed_") as tmpdir:
            tdir = Path(tmpdir)
            db_path = tdir / "asteria.db"
            users_json = tdir / "users.json"

            with (
                patch.object(auth_db, "DB_PATH", db_path),
                patch.object(auth_db, "USERS_JSON_PATH", users_json),
            ):
                # 1. Production forces demo seeding OFF even if DISABLE_DEMO_SEED_USER=false
                with patch.dict(
                    os.environ,
                    {"ASTERIA_ENV": "production", "DISABLE_DEMO_SEED_USER": "false"},
                    clear=False,
                ):
                    self.assertFalse(config.is_demo_seed_user_enabled())
                    auth_db.init_db()
                    self.assertIsNone(auth_db.get_user_by_email("user@asteria.app"))

                # 2. Explicit DISABLE_DEMO_SEED_USER=true skips seeding in dev too
                with patch.dict(
                    os.environ,
                    {"ASTERIA_ENV": "development", "DISABLE_DEMO_SEED_USER": "true"},
                    clear=False,
                ):
                    self.assertFalse(config.is_demo_seed_user_enabled())
                    auth_db.init_db()
                    self.assertIsNone(auth_db.get_user_by_email("user@asteria.app"))

                # 3. Create a real user, then re-run init_db in production -> existing user preserved
                created = auth_db.create_user("Real User", "real@asteria.test", "StrongPass2026!")
                with patch.dict(
                    os.environ,
                    {"ASTERIA_ENV": "production", "DISABLE_DEMO_SEED_USER": "false"},
                    clear=False,
                ):
                    auth_db.init_db()
                    fetched = auth_db.get_user_by_id(created["id"])
                    self.assertIsNotNone(fetched)
                    self.assertEqual(fetched["email"], "real@asteria.test")

    def test_04_independent_stt_tts_worker_resolution_fallback_and_secret_redaction(self):
        sample_wav = _make_sample_wav_bytes()
        strong_jwt = secrets.token_urlsafe(48)
        env_independent = {
            "ASTERIA_ENV": "production",
            "JWT_SECRET": strong_jwt,
            "CORS_ALLOWED_ORIGINS": "https://app.asteria.example",
            "DATABASE_URL": "postgresql://step1_user:step1_secret_pass@db.asteria.example:5432/asteria",
            "REMOTE_VOICE_URL": "https://shared-voice.example",
            "REMOTE_VOICE_TOKEN": "shared_tok_111_xyz",
            "REMOTE_STT_URL": "https://stt-only.example",
            "REMOTE_STT_TOKEN": "stt_tok_222_xyz",
            "REMOTE_TTS_URL": "https://tts-only.example",
            "REMOTE_TTS_TOKEN": "tts_tok_333_xyz",
        }
        with patch.dict(os.environ, env_independent, clear=False):
            stt_cfg = config.get_remote_stt_worker_config()
            tts_cfg = config.get_remote_tts_worker_config()
            self.assertEqual(stt_cfg["url"], "https://stt-only.example")
            self.assertEqual(stt_cfg["token"], "stt_tok_222_xyz")
            self.assertEqual(stt_cfg["source"], "independent")
            self.assertEqual(tts_cfg["url"], "https://tts-only.example")
            self.assertEqual(tts_cfg["token"], "tts_tok_333_xyz")
            self.assertEqual(tts_cfg["source"], "independent")

            # Verify secret redaction strips both tokens and runtime config leaks nothing
            redacted = config.sanitize_sensitive_text(
                "err stt=stt_tok_222_xyz tts=tts_tok_333_xyz shared=shared_tok_111_xyz"
            )
            self.assertNotIn("stt_tok_222_xyz", redacted)
            self.assertNotIn("tts_tok_333_xyz", redacted)
            self.assertNotIn("shared_tok_111_xyz", redacted)
            self.assertIn("[REDACTED_REMOTE_STT_TOKEN]", redacted)
            self.assertIn("[REDACTED_REMOTE_TTS_TOKEN]", redacted)

            summary = json.dumps(config.validate_runtime_configuration())
            self.assertNotIn("stt_tok_222_xyz", summary)
            self.assertNotIn("tts_tok_333_xyz", summary)
            self.assertNotIn("step1_secret_pass", summary)

            # Verify adapters call respective independent URLs + tokens
            stt_resp = MagicMock(status_code=200)
            stt_resp.json.return_value = {"success": True, "text": "வணக்கம் bro", "language": "ta", "language_probability": 0.94}
            tts_resp = MagicMock(status_code=200, headers={"X-Sample-Rate": "24000"})
            tts_resp.iter_content.return_value = [sample_wav]
            tts_resp.close = MagicMock()

            with patch("services.speech_recognition.requests.post", return_value=stt_resp) as stt_post:
                out_stt = speech_recognition.FasterWhisperSpeechRecognizer().transcribe_bytes(
                    sample_wav, mime_type="audio/wav", filename="clip.wav"
                )
            self.assertEqual(out_stt["text"], "வணக்கம் bro")
            self.assertEqual(stt_post.call_args.args[0], "https://stt-only.example/voice/transcribe")
            self.assertEqual(stt_post.call_args.kwargs["headers"]["Authorization"], "Bearer stt_tok_222_xyz")

            with patch("services.speech_synthesis.requests.post", return_value=tts_resp) as tts_post:
                out_tts = speech_synthesis.IndicF5SpeechSynthesizer().synthesize(
                    text="வணக்கம்", template_id="female_friend", language="Tamil"
                )
            self.assertTrue(out_tts["wav_bytes"].startswith(b"RIFF"))
            self.assertEqual(tts_post.call_args.args[0], "https://tts-only.example/voice/synthesize")
            self.assertEqual(tts_post.call_args.kwargs["headers"]["Authorization"], "Bearer tts_tok_333_xyz")

        # Verify fallback to shared REMOTE_VOICE_URL when independent vars are unset
        env_shared = {
            "ASTERIA_ENV": "production",
            "JWT_SECRET": strong_jwt,
            "CORS_ALLOWED_ORIGINS": "https://app.asteria.example",
            "REMOTE_VOICE_URL": "https://shared-voice.example",
            "REMOTE_VOICE_TOKEN": "shared_tok_111_xyz",
            "REMOTE_STT_URL": "",
            "REMOTE_STT_TOKEN": "",
            "REMOTE_TTS_URL": "",
            "REMOTE_TTS_TOKEN": "",
        }
        with patch.dict(os.environ, env_shared, clear=False):
            self.assertEqual(config.get_remote_stt_worker_config()["url"], "https://shared-voice.example")
            self.assertEqual(config.get_remote_stt_worker_config()["source"], "shared")
            self.assertEqual(config.get_remote_tts_worker_config()["url"], "https://shared-voice.example")
            self.assertEqual(config.get_remote_tts_worker_config()["source"], "shared")

    def test_05_voice_orchestration_status_and_text_chat_regression(self):
        user = {"id": "usr_c1_chat", "name": "Harish", "email": "c1@asteria.test", "role": "Member"}
        hdr = {"Authorization": f"Bearer {auth_db.create_access_token(user)}"}

        class _FakeProvider(llm_providers.LLMProvider):
            provider_id = "gemini"
            display_name = "Fake Free Gemini"
            default_model = "gemini-test"
            free_tier_verified = True

            def get_model_name(self) -> str:
                return self.default_model

            def is_configured(self) -> bool:
                return True

            def check_eligibility(self):
                return True, "Eligible"

            def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
                _ = (messages, system_prompt, timeout_seconds, max_tokens, temperature)
                return llm_providers.LLMResult(
                    reply="[mood:happy] Ready for cloud!",
                    provider_id="gemini",
                    model="gemini-test",
                    latency_ms=6,
                )

            def generate_reply_stream(self, messages, system_prompt, timeout_seconds=20.0, max_tokens=520, temperature=0.75, cancel_event=None):
                _ = (messages, system_prompt, timeout_seconds, max_tokens, temperature, cancel_event)
                yield llm_providers.LLMStreamChunk(text="[mood:happy] Ready for cloud!", model="gemini-test", done=False)
                yield llm_providers.LLMStreamChunk(text="", model="gemini-test", done=True)

        conv_svc = conversation_service.ConversationService(
            fallback_manager=FallbackManager(providers=[_FakeProvider()], max_retries_per_provider=0)
        )
        with (
            patch.object(backend_main, "get_user_by_id", return_value=user),
            patch.object(backend_main, "get_conversation_service", return_value=conv_svc),
        ):
            client = TestClient(backend_main.app)
            st = client.get("/api/voice/orchestration/status", headers=hdr)
            self.assertEqual(st.status_code, 200)
            self.assertTrue(st.json()["free_only_mode"])
            self.assertTrue(st.json()["sarvam_blocked"])

            chat = client.post("/api/v1/ai/chat", headers=hdr, json={"message": "Hello!"})
            self.assertEqual(chat.status_code, 200, chat.text)
            self.assertEqual(chat.json()["reply"], "Ready for cloud!")


if __name__ == "__main__":
    unittest.main(verbosity=2)

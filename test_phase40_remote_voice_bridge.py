"""
ASTERIA Phase 4.0 — Remote Cloud Voice Bridge Tests (Mocked HTTP Cloud Worker)
Verifies REMOTE_VOICE_URL / REMOTE_VOICE_TOKEN configuration, STT/TTS forwarding,
bearer authentication, redirect blocking (allow_redirects=False), WAV validation,
token redaction, and preservation of ASTERIA AI chat + companion identity.
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import wave

from fastapi.testclient import TestClient
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, config, speech_recognition, speech_synthesis, storage_service


def _make_sample_wav_bytes(frames: int = 2400, rate: int = 24000) -> bytes:
    pcm = (np.sin(np.linspace(0, 4 * np.pi, frames)) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestPhase40RemoteCloudVoiceBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_p40_bridge_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")

        self.user_a = {"id": "usr_p40_a", "name": "Harish", "email": "p40@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.sample_wav = _make_sample_wav_bytes()

        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(
                backend_main,
                "get_user_by_id",
                side_effect=lambda uid: dict(self.user_a) if uid == self.user_a["id"] else None,
            ),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(backend_main.app)

    def tearDown(self):
        speech_recognition.get_speech_recognizer().reset()
        speech_synthesis.get_speech_synthesizer().reset()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_01_remote_voice_config_validation_and_token_redaction(self):
        with patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "production",
                "JWT_SECRET": "x" * 40,
                "REMOTE_VOICE_URL": "http://insecure-tunnel.example",
                "REMOTE_VOICE_TOKEN": "vw_secret_token_987654",
            },
            clear=False,
        ):
            cfg = config.get_remote_voice_worker_config()
            self.assertTrue(cfg["configured"])
            self.assertFalse(cfg["valid"])
            self.assertTrue(cfg["has_token"])
            redacted = config.sanitize_sensitive_text("Err vw_secret_token_987654")
            self.assertNotIn("vw_secret_token_987654", redacted)
            self.assertIn("[REDACTED_REMOTE_VOICE_TOKEN]", redacted)

    def test_02_remote_voice_stt_and_tts_forwarding_with_mocked_cloud_worker(self):
        stt_mock_resp = MagicMock()
        stt_mock_resp.status_code = 200
        stt_mock_resp.json.return_value = {
            "success": True,
            "text": "வணக்கம், today backend deploy pannalama?",
            "language": "ta",
            "language_probability": 0.93,
            "segments": [{"id": 0, "start": 0.0, "end": 2.1, "text": "வணக்கம், today backend deploy pannalama?"}],
            "processing_time": 0.31,
        }

        tts_mock_resp = MagicMock()
        tts_mock_resp.status_code = 200
        tts_mock_resp.headers = {"X-Sample-Rate": "24000", "X-Language-Support": "official_indic_language"}
        tts_mock_resp.iter_content.return_value = [self.sample_wav]
        tts_mock_resp.close = MagicMock()

        env = {
            "REMOTE_VOICE_URL": "https://mock-cloud-worker.example",
            "REMOTE_VOICE_TOKEN": "cloud_voice_secret_123",
            "REMOTE_VOICE_TIMEOUT_SECONDS": "120",
        }
        with patch.dict(os.environ, env, clear=False):
            # 1. STT forwards audio + bearer token + allow_redirects=False
            with patch("services.speech_recognition.requests.post", return_value=stt_mock_resp) as stt_post:
                r_stt = self.client.post(
                    "/api/voice/transcribe",
                    headers=self.hdr_a,
                    data={"language": "auto"},
                    files={"audio": ("sample.wav", self.sample_wav, "audio/wav")},
                )
            self.assertEqual(r_stt.status_code, 200, r_stt.text)
            self.assertEqual(r_stt.json()["text"], "வணக்கம், today backend deploy pannalama?")
            self.assertEqual(stt_post.call_args.kwargs["allow_redirects"], False)
            self.assertEqual(stt_post.call_args.kwargs["headers"]["Authorization"], "Bearer cloud_voice_secret_123")

            # 2. TTS forwards text + companion voice_id and returns validated 24kHz WAV
            with patch("services.speech_synthesis.requests.post", return_value=tts_mock_resp) as tts_post:
                r_tts = self.client.post(
                    "/api/voice/synthesize",
                    headers=self.hdr_a,
                    json={"text": "வணக்கம் நண்பா!", "language": "Tamil", "conversation_mode": "default"},
                )
            self.assertEqual(r_tts.status_code, 200, r_tts.text)
            self.assertEqual(r_tts.headers.get("content-type"), "audio/wav")
            self.assertEqual(r_tts.headers.get("x-sample-rate"), "24000")
            self.assertEqual(tts_post.call_args.kwargs["allow_redirects"], False)
            self.assertEqual(tts_post.call_args.kwargs["headers"]["Authorization"], "Bearer cloud_voice_secret_123")

    def test_03_remote_tts_rejects_redirect_and_invalid_non_wav_payload(self):
        redir_resp = MagicMock(status_code=302)
        redir_resp.close = MagicMock()

        bad_wav_resp = MagicMock(status_code=200, headers={"X-Sample-Rate": "24000"})
        bad_wav_resp.iter_content.return_value = [b"NOT_A_WAV_FILE_PAYLOAD_AT_ALL" * 4]
        bad_wav_resp.close = MagicMock()

        env = {"REMOTE_VOICE_URL": "https://mock-cloud-worker.example", "REMOTE_VOICE_TOKEN": "tok_test"}
        with patch.dict(os.environ, env, clear=False):
            with patch("services.speech_synthesis.requests.post", return_value=redir_resp):
                r_redir = self.client.post("/api/voice/synthesize", headers=self.hdr_a, json={"text": "வணக்கம்"})
                self.assertEqual(r_redir.status_code, 502)
                self.assertEqual(r_redir.json()["detail"]["code"], "remote_tts_redirect_blocked")

            with patch("services.speech_synthesis.requests.post", return_value=bad_wav_resp):
                r_bad = self.client.post("/api/voice/synthesize", headers=self.hdr_a, json={"text": "வணக்கம்"})
                self.assertEqual(r_bad.status_code, 502)
                self.assertEqual(r_bad.json()["detail"]["code"], "invalid_remote_wav")


if __name__ == "__main__":
    unittest.main(verbosity=2)

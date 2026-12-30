"""
ASTERIA — Phase 2.1: Faster-Whisper STT Foundation Tests (Strictly Mocked Inference)
Verifies:
1. Audio input validation (valid formats, codec params, short audio 400, >15MB 413).
2. Empty audio rejection (400 / empty_audio).
3. Unsupported audio format rejection (415 / unsupported_audio_type).
4. Missing or invalid model configuration (503) with zero download/load by default.
5. Lazy model initialization (never loads on import/startup; caches model across calls).
6. Model loading failure handling (missing package, missing path, runtime load error; no path leaks).
7. Successful transcription with mocked engine + temp file cleanup + Tamil/English/Thanglish preservation.
8. Language metadata formatting & probability clamping.
9. POST /api/voice/transcribe API response structure & sanitized HTTP error mapping.
10. Authentication enforcement (401 unauthenticated, 200 authenticated).
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, config, speech_recognition


class _MockFasterWhisperModel:
    def __init__(self, segments, info, capture=None):
        self._segments = segments
        self._info = info
        self._capture = capture if capture is not None else []

    def transcribe(self, audio_path, language=None, beam_size=5, condition_on_previous_text=True):
        exists_during_call = Path(audio_path).is_file()
        byte_len = Path(audio_path).stat().st_size if exists_during_call else 0
        self._capture.append(
            {
                "audio_path": audio_path,
                "exists_during_call": exists_during_call,
                "byte_len": byte_len,
                "language": language,
                "beam_size": beam_size,
                "condition_on_previous_text": condition_on_previous_text,
            }
        )
        # Return an actual generator to mirror upstream SYSTRAN/faster-whisper
        def _gen():
            for seg in self._segments:
                yield seg

        return _gen(), self._info


class TestFasterWhisperSTTFoundation(unittest.TestCase):
    def setUp(self):
        self.user_a = {
            "id": "usr_whisper_a",
            "name": "Harish",
            "email": "whisper_a@asteria.test",
            "role": "Member",
        }
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.sample_wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + (b"\x01\x02\x03\x04" * 32)
        self.patches = [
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
        for p in reversed(self.patches):
            p.stop()

    def test_01_default_config_and_lazy_non_loading_on_startup(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("WHISPER_")
        }
        clean_env["FREE_ONLY_MODE"] = "true"
        with patch.dict(os.environ, clean_env, clear=True):
            cfg = config.get_whisper_config()
            self.assertFalse(cfg["configured"])
            self.assertFalse(cfg["valid"])
            self.assertEqual(cfg["recommended_model"], "small")
            self.assertEqual(cfg["device"], "cpu")
            self.assertEqual(cfg["compute_type"], "int8")
            self.assertIsNone(cfg["language"])
            self.assertTrue(cfg["local_files_only"])
            self.assertTrue(cfg["free_only_mode"])

            runtime = config.validate_runtime_configuration()
            self.assertFalse(runtime["whisper_configured"])
            self.assertEqual(runtime["whisper_device"], "cpu")
            self.assertEqual(runtime["whisper_compute_type"], "int8")

        factory_calls = []
        recognizer = speech_recognition.FasterWhisperSpeechRecognizer(
            model_factory=lambda *a, **kw: factory_calls.append((a, kw))
        )
        self.assertFalse(recognizer.is_loaded)
        self.assertEqual(len(factory_calls), 0)

    def test_02_audio_validation_empty_short_oversized_and_unsupported_formats(self):
        # Empty audio -> 400
        with self.assertRaises(speech_recognition.AudioValidationError) as ctx_empty:
            speech_recognition.validate_audio_input(b"", "audio/wav", "clip.wav")
        self.assertEqual(ctx_empty.exception.status_code, 400)
        self.assertEqual(ctx_empty.exception.code, "empty_audio")

        # Too short -> 400
        with self.assertRaises(speech_recognition.AudioValidationError) as ctx_short:
            speech_recognition.validate_audio_input(b"1234", "audio/webm", "tiny.webm")
        self.assertEqual(ctx_short.exception.status_code, 400)
        self.assertEqual(ctx_short.exception.code, "audio_too_short")

        # Unsupported format -> 415
        with self.assertRaises(speech_recognition.AudioValidationError) as ctx_mime:
            speech_recognition.validate_audio_input(self.sample_wav, "text/plain", "notes.txt")
        self.assertEqual(ctx_mime.exception.status_code, 415)
        self.assertEqual(ctx_mime.exception.code, "unsupported_audio_type")

        # Codec parameter stripping works cleanly
        mime, ext = speech_recognition.validate_audio_input(self.sample_wav, "audio/webm;codecs=opus", "voice.webm")
        self.assertEqual(mime, "audio/webm")
        self.assertEqual(ext, "webm")

        # Oversized audio -> 413
        oversized = b"\x00" * (speech_recognition.MAX_AUDIO_BYTES + 1)
        with self.assertRaises(speech_recognition.AudioValidationError) as ctx_big:
            speech_recognition.validate_audio_input(oversized, "audio/wav", "big.wav")
        self.assertEqual(ctx_big.exception.status_code, 413)
        self.assertEqual(ctx_big.exception.code, "audio_too_large")

    def test_03_missing_and_invalid_model_configuration(self):
        recognizer = speech_recognition.FasterWhisperSpeechRecognizer()
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("WHISPER_")}
        with patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(speech_recognition.SpeechModelNotConfiguredError) as ctx:
                recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="a.wav")
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(ctx.exception.code, "model_not_configured")
            self.assertFalse(recognizer.is_loaded)

        # Invalid device rejected cleanly
        with patch.dict(
            os.environ,
            {"WHISPER_MODEL": "small", "WHISPER_DEVICE": "tpu_invalid", "WHISPER_COMPUTE_TYPE": "int8"},
            clear=False,
        ):
            with self.assertRaises(speech_recognition.SpeechModelNotConfiguredError) as ctx_dev:
                recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="a.wav")
            self.assertEqual(ctx_dev.exception.code, "invalid_model_config")

    def test_04_model_loading_failures_do_not_leak_internal_paths(self):
        secret_like_path = str(Path(tempfile.gettempdir()) / "asteria_nonexistent_whisper_dir_9876")
        with patch.dict(
            os.environ,
            {"WHISPER_MODEL": "small", "WHISPER_MODEL_PATH": secret_like_path},
            clear=False,
        ):
            recognizer = speech_recognition.FasterWhisperSpeechRecognizer()
            with self.assertRaises(speech_recognition.SpeechModelLoadError) as ctx_missing:
                recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="a.wav")
            self.assertEqual(ctx_missing.exception.code, "model_path_missing")
            self.assertNotIn("asteria_nonexistent_whisper_dir_9876", str(ctx_missing.exception))

        # Missing runtime package or constructor failure
        def _broken_factory(*args, **kwargs):
            raise RuntimeError("CTranslate2 internal path C:/secret/model.bin failed")

        with patch.dict(os.environ, {"WHISPER_MODEL": "small"}, clear=False):
            clean_env = {k: v for k, v in os.environ.items() if k != "WHISPER_MODEL_PATH"}
            with patch.dict(os.environ, clean_env, clear=True):
                recognizer = speech_recognition.FasterWhisperSpeechRecognizer(model_factory=_broken_factory)
                with self.assertRaises(speech_recognition.SpeechModelLoadError) as ctx_fail:
                    recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="a.wav")
                self.assertEqual(ctx_fail.exception.code, "model_load_failed")
                self.assertNotIn("C:/secret", str(ctx_fail.exception))
                self.assertFalse(recognizer.is_loaded)

        # Real default factory on a laptop without faster_whisper returns clean dependency_unavailable error
        clean_env = {k: v for k, v in os.environ.items() if k != "WHISPER_MODEL_PATH"}
        clean_env["WHISPER_MODEL"] = "small"
        with patch.dict(os.environ, clean_env, clear=True):
            real_rec = speech_recognition.FasterWhisperSpeechRecognizer()
            with patch.dict(sys.modules, {"faster_whisper": None}):
                with self.assertRaises(speech_recognition.SpeechModelLoadError) as ctx_dep:
                    real_rec.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="a.wav")
                self.assertEqual(ctx_dep.exception.code, "dependency_unavailable")

    def test_05_lazy_init_mocked_transcription_and_multilingual_preservation(self):
        factory_calls = []
        transcribe_calls = []
        segments = [
            SimpleNamespace(id=0, start=0.0, end=1.42, text="  வணக்கம்   bro!  ", avg_logprob=-0.21, no_speech_prob=0.02),
            SimpleNamespace(id=1, start=1.45, end=3.10, text="FastAPI server deploy pannalama?  ", avg_logprob=-0.18, no_speech_prob=0.01),
        ]
        info = SimpleNamespace(language="TA", language_probability=1.07)

        def _mock_factory(model_source, device, compute_type, local_files_only):
            factory_calls.append(
                {
                    "model_source": model_source,
                    "device": device,
                    "compute_type": compute_type,
                    "local_files_only": local_files_only,
                }
            )
            return _MockFasterWhisperModel(segments, info, capture=transcribe_calls)

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("WHISPER_")}
        clean_env["WHISPER_MODEL"] = "small"
        clean_env["WHISPER_DEVICE"] = "cpu"
        clean_env["WHISPER_COMPUTE_TYPE"] = "int8"
        clean_env["WHISPER_LANGUAGE"] = "auto"

        with patch.dict(os.environ, clean_env, clear=True):
            recognizer = speech_recognition.FasterWhisperSpeechRecognizer(model_factory=_mock_factory)
            self.assertFalse(recognizer.is_loaded)
            self.assertEqual(len(factory_calls), 0)

            res1 = recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/webm;codecs=opus", filename="clip.webm")
            self.assertTrue(recognizer.is_loaded)
            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(factory_calls[0]["model_source"], "small")
            self.assertEqual(factory_calls[0]["device"], "cpu")
            self.assertEqual(factory_calls[0]["compute_type"], "int8")
            self.assertTrue(factory_calls[0]["local_files_only"])

            # Verify temp file existed during transcribe() and was deleted afterwards
            self.assertTrue(transcribe_calls[0]["exists_during_call"])
            self.assertFalse(Path(transcribe_calls[0]["audio_path"]).exists())
            self.assertIsNone(transcribe_calls[0]["language"])

            # Second call reuses already-initialized model
            res2 = recognizer.transcribe_bytes(self.sample_wav, mime_type="audio/wav", filename="clip.wav")
            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(res2["text"], res1["text"])

            # Preserves Tamil script, English technical term (FastAPI), and Romanized Tamil (pannalama) verbatim
            self.assertEqual(res1["text"], "வணக்கம் bro! FastAPI server deploy pannalama?")
            self.assertEqual(res1["language"], "ta")
            self.assertEqual(res1["language_probability"], 1.0)
            self.assertEqual(len(res1["segments"]), 2)
            self.assertEqual(res1["segments"][0]["text"], "வணக்கம் bro!")
            self.assertIsInstance(res1["processing_time"], float)

    def test_06_language_metadata_formatting(self):
        lang, prob = speech_recognition.format_language_metadata(
            SimpleNamespace(language="En", language_probability=0.87654),
            requested_language=None,
        )
        self.assertEqual(lang, "en")
        self.assertEqual(prob, 0.8765)

        lang_fallback, prob_none = speech_recognition.format_language_metadata(
            SimpleNamespace(language=None, language_probability=float("nan")),
            requested_language="ta",
        )
        self.assertEqual(lang_fallback, "ta")
        self.assertIsNone(prob_none)

    def test_07_api_auth_validation_missing_config_and_success_response(self):
        # 1. Unauthenticated -> 401
        unauth = self.client.post(
            "/api/voice/transcribe",
            files={"audio": ("clip.wav", self.sample_wav, "audio/wav")},
        )
        self.assertEqual(unauth.status_code, 401)

        # 2. Empty audio -> 400
        empty_res = self.client.post(
            "/api/voice/transcribe",
            headers=self.hdr_a,
            files={"audio": ("empty.wav", b"", "audio/wav")},
        )
        self.assertEqual(empty_res.status_code, 400)
        self.assertEqual(empty_res.json()["detail"]["code"], "empty_audio")

        # 3. Unsupported format -> 415
        bad_fmt = self.client.post(
            "/api/voice/transcribe",
            headers=self.hdr_a,
            files={"audio": ("bad.txt", self.sample_wav, "text/plain")},
        )
        self.assertEqual(bad_fmt.status_code, 415)
        self.assertEqual(bad_fmt.json()["detail"]["code"], "unsupported_audio_type")

        # 4. Missing model config -> 503
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("WHISPER_")}
        with patch.dict(os.environ, clean_env, clear=True):
            speech_recognition.get_speech_recognizer().reset()
            unconf = self.client.post(
                "/api/voice/transcribe",
                headers=self.hdr_a,
                files={"audio": ("clip.wav", self.sample_wav, "audio/wav")},
            )
            self.assertEqual(unconf.status_code, 503)
            self.assertEqual(unconf.json()["detail"]["code"], "model_not_configured")

        # 5. Mocked successful transcription -> 200 with full schema
        mock_model = _MockFasterWhisperModel(
            segments=[SimpleNamespace(id=0, start=0.0, end=1.1, text="Innaiku nalla irukku", avg_logprob=-0.12, no_speech_prob=0.01)],
            info=SimpleNamespace(language="en", language_probability=0.88),
        )
        mock_rec = speech_recognition.FasterWhisperSpeechRecognizer(
            model_factory=lambda *a, **kw: mock_model
        )
        clean_env["WHISPER_MODEL"] = "small"
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.object(backend_main, "get_speech_recognizer", return_value=mock_rec):
                ok_res = self.client.post(
                    "/api/voice/transcribe",
                    headers=self.hdr_a,
                    data={"language": "auto"},
                    files={"audio": ("voice.webm", self.sample_wav, "audio/webm")},
                )
        self.assertEqual(ok_res.status_code, 200, ok_res.text)
        body = ok_res.json()
        self.assertEqual(body["success"], True)
        self.assertEqual(body["text"], "Innaiku nalla irukku")
        self.assertEqual(body["language"], "en")
        self.assertEqual(body["language_probability"], 0.88)
        self.assertEqual(len(body["segments"]), 1)
        self.assertIsInstance(body["processing_time"], float)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
ASTERIA — Speech Synthesis Adapter Tests (Mocked AI4Bharat/IndicF5)
NOTE: All model loading and audio generation tests use MOCKED engines and dummy prompt files.
Real IndicF5 inference has not been executed on the 4 GB RAM development machine.
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, config, speech_synthesis, storage_service


class TestIndicF5SpeechSynthesis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_indicf5_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")

        self.prompts_dir = self.tdir / "prompts"
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        # Dummy reference prompt WAV + text files (never real model weights)
        (self.prompts_dir / "asteria_female_friend.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        (self.prompts_dir / "asteria_female_friend.txt").write_text("Vanakkam, eppadi irukeenga?", encoding="utf-8")
        (self.prompts_dir / "asteria_cat_friend.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        (self.prompts_dir / "asteria_cat_friend.txt").write_text("Naan Milo pesuren.", encoding="utf-8")

        self.default_ref_wav = self.tdir / "default_ref.wav"
        self.default_ref_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        self.user_a = {"id": "usr_tts_a", "name": "Harish", "email": "tts_a@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_tts_b", "name": "Kavin", "email": "tts_b@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}

        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(
                backend_main,
                "get_user_by_id",
                side_effect=lambda uid: dict(self.user_a)
                if uid == self.user_a["id"]
                else (dict(self.user_b) if uid == self.user_b["id"] else None),
            ),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        speech_synthesis.get_speech_synthesizer().reset()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_01_default_config_and_lazy_non_loading(self):
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("INDICF5_")}
        clean_env["FREE_ONLY_MODE"] = "true"
        clean_env["TTS_BACKEND"] = "indicf5"
        with patch.dict(os.environ, clean_env, clear=True):
            tts_cfg = config.get_tts_config()
            self.assertTrue(tts_cfg["permitted"])
            self.assertEqual(tts_cfg["effective_backend"], "indicf5")

            ind_cfg = config.get_indicf5_config()
            self.assertFalse(ind_cfg["configured"])
            self.assertTrue(ind_cfg["local_files_only"])
            self.assertEqual(ind_cfg["recommended_model"], "ai4bharat/IndicF5")

        synthesizer = speech_synthesis.IndicF5SpeechSynthesizer()
        self.assertFalse(synthesizer.is_loaded)
        self.assertNotIn("transformers", sys.modules)

    def test_02_validation_and_wav_encoding(self):
        with self.assertRaises(speech_synthesis.TTSValidationError) as ctx_empty:
            speech_synthesis.validate_tts_text("   ")
        self.assertEqual(ctx_empty.exception.code, "empty_tts_text")

        with self.assertRaises(speech_synthesis.TTSValidationError) as ctx_long:
            speech_synthesis.validate_tts_text("a" * (speech_synthesis.MAX_TTS_TEXT_CHARS + 1))
        self.assertEqual(ctx_long.exception.code, "tts_text_too_long")

        # Float waveform encodes into standard 24 kHz mono PCM WAV
        sine = np.sin(np.linspace(0, 8 * np.pi, 1200, dtype=np.float32)) * 0.5
        wav_bytes = speech_synthesis.encode_pcm_audio_to_wav(sine, sample_rate=24000)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            self.assertEqual(wf.getnframes(), 1200)

    def test_03_missing_config_missing_reference_and_load_failures(self):
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("INDICF5_")}
        synthesizer = speech_synthesis.IndicF5SpeechSynthesizer()
        with patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(speech_synthesis.TTSNotConfiguredError) as ctx:
                synthesizer.synthesize("வணக்கம் நண்பா")
            self.assertEqual(ctx.exception.code, "tts_not_configured")

        # Configured model without reference audio/text returns structured missing_reference_prompt
        clean_env["INDICF5_MODEL"] = "ai4bharat/IndicF5"
        with patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(speech_synthesis.TTSNotConfiguredError) as ctx_ref:
                synthesizer.synthesize("வணக்கம் நண்பா")
            self.assertEqual(ctx_ref.exception.code, "missing_reference_prompt")

        # Load exception does not expose raw paths
        clean_env["INDICF5_REF_AUDIO_PATH"] = str(self.default_ref_wav)
        clean_env["INDICF5_REF_TEXT"] = "Test reference."
        broken = speech_synthesis.IndicF5SpeechSynthesizer(
            model_factory=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("C:/secret/weights.safetensors error"))
        )
        with patch.dict(os.environ, clean_env, clear=True):
            with self.assertRaises(speech_synthesis.TTSModelLoadError) as ctx_load:
                broken.synthesize("வணக்கம்")
            self.assertEqual(ctx_load.exception.code, "tts_model_load_failed")
            self.assertNotIn("C:/secret", str(ctx_load.exception))

    def test_04_lazy_synthesis_voice_profile_resolution_and_api_contract(self):
        # Create companion owned by user_a
        created = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "Milo"},
        )
        self.assertEqual(created.status_code, 200, created.text)
        cat_char = created.json()["character"]

        # Configure male Two-Character avatar -> opposite AI companion is female_friend
        self.client.put(
            "/api/v1/identity/preference",
            headers=self.hdr_a,
            json={"user_avatar": "male"},
        )

        # 1. Unauthenticated -> 401
        unauth = self.client.post("/api/voice/synthesize", json={"text": "வணக்கம்"})
        self.assertEqual(unauth.status_code, 401)

        # 2. Cross-user ownership check -> 403
        cross = self.client.post(
            "/api/voice/synthesize",
            headers=self.hdr_b,
            json={"text": "வணக்கம்", "character_id": cat_char["id"], "conversation_mode": "saved_companion"},
        )
        self.assertEqual(cross.status_code, 403)

        # 3. Mocked IndicF5 inference + voice-profile prompt resolution -> 200 audio/wav
        factory_calls = []
        model_calls = []

        def _fake_factory(model_source, device, local_files_only):
            factory_calls.append({"model_source": model_source, "device": device, "local_files_only": local_files_only})

            def _run(text, ref_audio_path, ref_text):
                model_calls.append({"text": text, "ref_audio_path": ref_audio_path, "ref_text": ref_text})
                return np.linspace(-0.4, 0.4, 2400, dtype=np.float32)

            return _run

        mock_synth = speech_synthesis.IndicF5SpeechSynthesizer(model_factory=_fake_factory)
        env = {k: v for k, v in os.environ.items() if not k.startswith("INDICF5_")}
        env["INDICF5_MODEL"] = "ai4bharat/IndicF5"
        env["INDICF5_DEVICE"] = "cpu"
        env["INDICF5_PROMPTS_DIR"] = str(self.prompts_dir)
        env["INDICF5_REF_AUDIO_PATH"] = str(self.default_ref_wav)
        env["INDICF5_REF_TEXT"] = "Default ref"

        with patch.dict(os.environ, env, clear=True):
            with patch.object(backend_main, "get_speech_synthesizer", return_value=mock_synth):
                # Saved Cat Companion uses asteria_cat_friend prompt
                r1 = self.client.post(
                    "/api/voice/synthesize",
                    headers=self.hdr_a,
                    json={
                        "text": "வணக்கம் நண்பா!",
                        "character_id": cat_char["id"],
                        "conversation_mode": "saved_companion",
                        "language": "Tamil",
                    },
                )
                self.assertEqual(r1.status_code, 200, r1.text)
                self.assertEqual(r1.headers.get("content-type"), "audio/wav")
                self.assertEqual(r1.headers.get("x-voice-id"), "asteria_cat_friend")
                self.assertEqual(r1.headers.get("x-sample-rate"), "24000")
                self.assertEqual(r1.headers.get("x-tts-provider"), "indicf5")
                self.assertEqual(r1.headers.get("x-language-support"), "official_indic_language")
                with wave.open(io.BytesIO(r1.content), "rb") as wf:
                    self.assertEqual(wf.getframerate(), 24000)
                    self.assertEqual(wf.getnframes(), 2400)

                # Two-Character Mode for Male user selects opposite Female Friend voice prompt (cached model reused!)
                r2 = self.client.post(
                    "/api/voice/synthesize",
                    headers=self.hdr_a,
                    json={
                        "text": "எப்படி இருக்கீங்க?",
                        "conversation_mode": "two_character",
                        "language": "Tamil",
                    },
                )
                self.assertEqual(r2.status_code, 200, r2.text)
                self.assertEqual(r2.headers.get("x-voice-id"), "asteria_female_friend")

        self.assertEqual(len(factory_calls), 1)
        self.assertEqual(len(model_calls), 2)
        self.assertTrue(model_calls[0]["ref_audio_path"].endswith("asteria_cat_friend.wav"))
        self.assertTrue(model_calls[1]["ref_audio_path"].endswith("asteria_female_friend.wav"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

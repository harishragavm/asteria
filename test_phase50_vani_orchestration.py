"""
ASTERIA — Phase 5.0: Vani Voice Orchestration Integration Tests (Strictly Mocked Inference)

Verifies:
1. VAM/1.0-compatible Tamil-English (`ta-en`) code-switch span annotation & raw transcript preservation.
2. Strict FREE_ONLY_MODE safety: Sarvam/paid Vani providers are blocked (403), no local weight downloads.
3. End-to-end orchestrated turn (`POST /api/voice/turn`):
   Faster-Whisper STT adapter -> ASTERIA ConversationService (personality + memory + Two-Character isolation)
   -> IndicF5 TTS adapter, emitting ordered TurnState signals (LISTENING -> THINKING -> SPEAKING -> END_OF_TURN).
4. Graceful non-fatal TTS fallback when IndicF5 weights are unconfigured (transcript + reply preserved).
5. Voice session creation, cross-user session isolation (403), barge-in interruption (INTERRUPTED -> LISTENING),
   and authentication enforcement (401).
6. Two-Character identity isolation (Male user avatar -> Female AI companion voice & memory owner).
"""

import base64
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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
from services import (
    auth_db,
    memory_service,
    speech_recognition,
    speech_synthesis,
    storage_service,
    two_character_identity,
    vani_orchestrator,
)


def _make_sample_wav_bytes(frames: int = 2400, rate: int = 24000) -> bytes:
    pcm = (np.sin(np.linspace(0, 4 * np.pi, frames)) * 8000).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _FakeWhisperModel:
    def __init__(self, text: str, language: str = "ta", prob: float = 0.94):
        self._text = text
        self._language = language
        self._prob = prob

    def transcribe(self, audio_path, language=None, beam_size=5, condition_on_previous_text=True):
        _ = (audio_path, language, beam_size, condition_on_previous_text)
        seg = SimpleNamespace(id=0, start=0.0, end=1.4, text=self._text, avg_logprob=-0.1, no_speech_prob=0.01)

        def _gen():
            yield seg

        return _gen(), SimpleNamespace(language=self._language, language_probability=self._prob)


class TestPhase50VaniOrchestration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_p50_vani_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.identity_file = self.tdir / "identity_prefs.json"
        self.identity_file.write_text("{}", encoding="utf-8")
        self.memory_db = self.tdir / "memory.db"

        self.user_a = {"id": "usr_vani_a", "name": "Harish", "email": "vani_a@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_vani_b", "name": "Kavya", "email": "vani_b@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}
        self.sample_wav = _make_sample_wav_bytes()

        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(two_character_identity, "PREFS_FILE", self.identity_file),
            patch.object(memory_service, "DB_PATH", self.memory_db),
            patch.object(
                backend_main,
                "get_user_by_id",
                side_effect=lambda uid: dict(self.user_a)
                if uid == self.user_a["id"]
                else (dict(self.user_b) if uid == self.user_b["id"] else None),
            ),
        ]
        memory_service.reset_initialized_cache()
        for p in self.patches:
            p.start()

        vani_orchestrator.get_vani_orchestrator().reset()
        self.client = TestClient(backend_main.app)

    def tearDown(self):
        vani_orchestrator.get_vani_orchestrator().reset()
        speech_recognition.get_speech_recognizer().reset()
        speech_synthesis.get_speech_synthesizer().reset()
        for p in reversed(self.patches):
            p.stop()
        memory_service.reset_initialized_cache()
        self.tmp.cleanup()

    def test_01_code_switch_span_annotation_and_raw_text_preservation(self):
        # Pure Tamil -> empty spans
        pure_ta = vani_orchestrator.annotate_code_switch_spans("இன்று வானிலை நன்றாக இருக்கிறது", "ta")
        self.assertEqual(pure_ta["primary_language_bcp47"], "ta-IN")
        self.assertEqual(pure_ta["code_switch_spans"], [])

        # VAM/1.0 conformance tanglish_1: Unicode code-point offsets [9, 16) for "meeting"
        tanglish_1_text = "நாளைக்கு meeting இருக்கு"
        res_1 = vani_orchestrator.annotate_code_switch_spans(tanglish_1_text, "ta")
        self.assertEqual(res_1["primary_language_bcp47"], "ta-IN")
        self.assertEqual(len(res_1["code_switch_spans"]), 1)
        s0 = res_1["code_switch_spans"][0]
        self.assertEqual(tanglish_1_text[s0.start_char : s0.end_char], "meeting")
        self.assertEqual((s0.start_char, s0.end_char, s0.language_bcp47), (9, 16, "en-US"))

        # Mixed Tamil + English + Thanglish: non-overlapping spans, no text alteration
        mixed_text = "வணக்கம் bro! FastAPI server deploy pannalam?"
        res_2 = vani_orchestrator.annotate_code_switch_spans(mixed_text, "ta")
        spans = res_2["code_switch_spans"]
        self.assertGreaterEqual(len(spans), 2)
        for idx in range(len(spans) - 1):
            self.assertGreaterEqual(spans[idx + 1].start_char, spans[idx].end_char)
        extracted = [mixed_text[s.start_char : s.end_char] for s in spans]
        self.assertIn("bro", extracted)
        self.assertTrue(any("FastAPI server deploy" in chunk for chunk in extracted))
        self.assertIn("pannalam", extracted)

    def test_02_free_only_blocks_sarvam_and_paid_backends(self):
        # Unauthenticated status -> 401
        self.assertEqual(self.client.get("/api/voice/orchestration/status").status_code, 401)

        # Authenticated status confirms free-only enforcement and ASTERIA brain ownership
        status_res = self.client.get("/api/voice/orchestration/status", headers=self.hdr_a)
        self.assertEqual(status_res.status_code, 200)
        status_body = status_res.json()
        self.assertTrue(status_body["free_only_mode"])
        self.assertTrue(status_body["sarvam_blocked"])
        self.assertTrue(status_body["paid_providers_blocked"])
        self.assertTrue(status_body["asteria_sole_brain_owner"])

        # Attempting to negotiate SARVAM or AZURE is blocked with 403
        for blocked in ("SARVAM", "AZURE", "OPENAI", "GOOGLE"):
            r_bad = self.client.post(
                "/api/voice/session",
                headers=self.hdr_a,
                json={"language": "Thanglish", "requested_backends": [blocked]},
            )
            self.assertEqual(r_bad.status_code, 403, f"Expected 403 for {blocked}: {r_bad.text}")
            self.assertEqual(r_bad.json()["detail"]["code"], "vani_policy_blocked")

    def test_03_transcribe_endpoint_additively_returns_code_switch_spans(self):
        fake_rec = speech_recognition.FasterWhisperSpeechRecognizer(
            model_factory=lambda *a, **kw: _FakeWhisperModel("நாளைக்கு meeting இருக்கு", "ta", 0.95)
        )
        with patch.dict(os.environ, {"WHISPER_MODEL": "small", "FREE_ONLY_MODE": "true"}, clear=False):
            with patch.object(backend_main, "get_speech_recognizer", return_value=fake_rec):
                r = self.client.post(
                    "/api/voice/transcribe",
                    headers=self.hdr_a,
                    data={"language": "auto"},
                    files={"audio": ("sample.wav", self.sample_wav, "audio/wav")},
                )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["text"], "நாளைக்கு meeting இருக்கு")
        self.assertEqual(len(body["code_switch_spans"]), 1)
        self.assertEqual(body["code_switch_spans"][0]["start_char"], 9)
        self.assertEqual(body["code_switch_spans"][0]["end_char"], 16)
        self.assertEqual(body["vani_meta"]["code_switch_profile"], "ta-en")

    def test_04_orchestrated_voice_turn_uses_asteria_brain_two_character_and_tts(self):
        # User A chooses male avatar -> AI companion must be Female Friend
        pref_res = self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        self.assertEqual(pref_res.status_code, 200, pref_res.text)

        fake_rec = speech_recognition.FasterWhisperSpeechRecognizer(
            model_factory=lambda *a, **kw: _FakeWhisperModel("வணக்கம்! Innaiku exam epdi pochu?", "ta", 0.92)
        )
        fake_synth = speech_synthesis.IndicF5SpeechSynthesizer(
            model_factory=lambda *a, **kw: (lambda text, ref_audio_path, ref_text: np.ones(2400, dtype=np.float32) * 0.25)
        )
        ref_prompt = self.tdir / "female_ref.wav"
        ref_prompt.write_bytes(self.sample_wav)

        captured_conv_calls = []
        fake_converse_result = {
            "reply": "Nalla pochu pa! Unoda prep epdi irundhuchu?",
            "language": "Thanglish",
            "expression": "happy",
            "animation_state": "happy",
            "provider": "gemini",
            "conversation_id": "conv_vani_two_char",
            "message_id": "msg_vani_1",
        }

        class _FakeConvService:
            def converse(self, **kwargs):
                captured_conv_calls.append(kwargs)
                return dict(fake_converse_result)

        orch = vani_orchestrator.AsteriaVaniOrchestrator()
        env = {
            "WHISPER_MODEL": "small",
            "INDICF5_MODEL": "ai4bharat/IndicF5",
            "INDICF5_REF_AUDIO_PATH": str(ref_prompt),
            "INDICF5_REF_TEXT": "வணக்கம் நண்பா",
            "FREE_ONLY_MODE": "true",
        }
        with patch.dict(os.environ, env, clear=False):
            with (
                patch.object(vani_orchestrator, "get_speech_recognizer", return_value=fake_rec),
                patch.object(vani_orchestrator, "get_speech_synthesizer", return_value=fake_synth),
                patch.object(vani_orchestrator, "get_conversation_service", return_value=_FakeConvService()),
                patch.object(backend_main, "get_vani_orchestrator", return_value=orch),
            ):
                # 1. Create Two-Character voice session for User A
                s_res = self.client.post(
                    "/api/voice/session",
                    headers=self.hdr_a,
                    json={"conversation_mode": "two_character", "language": "Thanglish"},
                )
                self.assertEqual(s_res.status_code, 200, s_res.text)
                sess_body = s_res.json()
                session_id = sess_body["session_id"]
                self.assertEqual(sess_body["companion_context"]["template_id"], "female_friend")
                self.assertTrue(sess_body["companion_context"]["two_character_mode"])

                # 2. Execute full STT -> ASTERIA ConversationService -> IndicF5 TTS turn
                t_res = self.client.post(
                    "/api/voice/turn",
                    headers=self.hdr_a,
                    data={"session_id": session_id, "conversation_mode": "two_character", "synthesize_audio": "true"},
                    files={"audio": ("voice.wav", self.sample_wav, "audio/wav")},
                )

        self.assertEqual(t_res.status_code, 200, t_res.text)
        turn = t_res.json()
        self.assertEqual([sig["event"] for sig in turn["turn_signals"]], ["LISTENING", "THINKING", "SPEAKING", "END_OF_TURN"])
        turn_ids = {sig["turn_id"] for sig in turn["turn_signals"]}
        self.assertEqual(len(turn_ids), 1)

        # Raw transcript preserved & forwarded directly into ASTERIA's ConversationService
        self.assertEqual(turn["transcript"]["text"], "வணக்கம்! Innaiku exam epdi pochu?")
        self.assertEqual(len(captured_conv_calls), 1)
        call_kw = captured_conv_calls[0]
        self.assertEqual(call_kw["user_id"], self.user_a["id"])
        self.assertEqual(call_kw["message"], "வணக்கம்! Innaiku exam epdi pochu?")
        self.assertEqual(call_kw["template_id"], "female_friend")
        self.assertTrue(call_kw["two_character_mode"])
        self.assertEqual(call_kw["memory_owner_id"], "__two_character__:female_friend")

        # Validated 24kHz WAV returned with immutable Female Friend voice_id
        self.assertTrue(turn["tts"]["available"])
        self.assertEqual(turn["tts"]["sample_rate"], 24000)
        self.assertEqual(turn["tts"]["voice_id"], "asteria_female_friend")
        decoded_wav = base64.b64decode(turn["tts"]["audio_base64"])
        self.assertTrue(decoded_wav.startswith(b"RIFF"))
        self.assertEqual(turn["reply"]["expression"], "happy")

    def test_05_nonfatal_tts_fallback_session_ownership_and_barge_in_interrupt(self):
        fake_rec = speech_recognition.FasterWhisperSpeechRecognizer(
            model_factory=lambda *a, **kw: _FakeWhisperModel("Hey, how was your evening?", "en", 0.96)
        )
        fake_synth = speech_synthesis.IndicF5SpeechSynthesizer()  # Unconfigured TTS model

        class _FakeConvService:
            def converse(self, **kwargs):
                return {
                    "reply": "Pretty peaceful, bro! Ready for dinner?",
                    "language": "English",
                    "expression": "calm",
                    "animation_state": "calm",
                    "provider": "gemini",
                    "conversation_id": "conv_fallback_1",
                    "message_id": "msg_fallback_1",
                }

        orch = vani_orchestrator.AsteriaVaniOrchestrator()
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("INDICF5_")}
        clean_env["WHISPER_MODEL"] = "small"
        clean_env["FREE_ONLY_MODE"] = "true"

        with patch.dict(os.environ, clean_env, clear=True):
            with (
                patch.object(vani_orchestrator, "get_speech_recognizer", return_value=fake_rec),
                patch.object(vani_orchestrator, "get_speech_synthesizer", return_value=fake_synth),
                patch.object(vani_orchestrator, "get_conversation_service", return_value=_FakeConvService()),
                patch.object(backend_main, "get_vani_orchestrator", return_value=orch),
            ):
                s_res = self.client.post("/api/voice/session", headers=self.hdr_a, json={"language": "English"})
                self.assertEqual(s_res.status_code, 200)
                sid = s_res.json()["session_id"]

                # Cross-user access blocked cleanly (User B cannot access or interrupt User A's session)
                b_int = self.client.post(f"/api/voice/session/{sid}/interrupt", headers=self.hdr_b)
                self.assertEqual(b_int.status_code, 403)
                b_turn = self.client.post(
                    "/api/voice/turn",
                    headers=self.hdr_b,
                    data={"session_id": sid},
                    files={"audio": ("voice.wav", self.sample_wav, "audio/wav")},
                )
                self.assertEqual(b_turn.status_code, 403)

                # Barge-in interrupt emits INTERRUPTED -> LISTENING
                a_int = self.client.post(f"/api/voice/session/{sid}/interrupt", headers=self.hdr_a)
                self.assertEqual(a_int.status_code, 200)
                self.assertEqual([s["event"] for s in a_int.json()["turn_signals"]], ["INTERRUPTED", "LISTENING"])

                # Even with unconfigured IndicF5 TTS, voice turn preserves STT transcript + AI reply
                t_res = self.client.post(
                    "/api/voice/turn",
                    headers=self.hdr_a,
                    data={"session_id": sid, "synthesize_audio": "true"},
                    files={"audio": ("voice.wav", self.sample_wav, "audio/wav")},
                )
                self.assertEqual(t_res.status_code, 200, t_res.text)
                turn = t_res.json()
                self.assertEqual(turn["transcript"]["text"], "Hey, how was your evening?")
                self.assertEqual(turn["reply"]["text"], "Pretty peaceful, bro! Ready for dinner?")
                self.assertFalse(turn["tts"]["available"])
                self.assertIn("TTS unavailable", turn["tts"]["notice"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
ASTERIA — Phase 4.2: Natural Multilingual Conversation Engine Tests.
Tests English, Tamil script, Thanglish, Tamil & English detection,
explicit language-switch cues, history-based continuity under Auto mode,
and live Auto override over a companion's stored default language via /api/v1/ai/chat.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import (
    auth_db,
    conversation_service,
    llm_providers,
    multilingual_engine,
    storage_service,
)


class TestMultilingualEngineUnit(unittest.TestCase):
    """Unit tests for Phase 4.2 multilingual detection, continuity, and prompt guidance."""

    def test_detects_all_four_core_modes(self):
        self.assertEqual(multilingual_engine.detect_message_language("How is your day going?"), "English")
        self.assertEqual(multilingual_engine.detect_message_language("வணக்கம் நண்பா! எப்படி இருக்கீங்க?"), "Tamil")
        self.assertEqual(multilingual_engine.detect_message_language("Innaiku python-la code pannalam!"), "Thanglish")
        self.assertEqual(multilingual_engine.detect_message_language("வணக்கம், today project ready-ஆ?"), "Tamil & English")

    def test_explicit_language_switch_intent(self):
        self.assertEqual(multilingual_engine.detect_message_language("Please speak in Tamil"), "Tamil")
        self.assertEqual(multilingual_engine.detect_message_language("Thanglish-la pesu bro"), "Thanglish")
        self.assertEqual(multilingual_engine.detect_message_language("Switch to English now", configured_language="Tamil"), "English")
        self.assertEqual(multilingual_engine.detect_message_language("Let's use both Tamil and English"), "Tamil & English")

    def test_history_continuity_for_short_turns_under_auto(self):
        thanglish_hist = [
            {"role": "user", "content": "Vanakkam macha, epdi iruka?"},
            {"role": "assistant", "content": "Super-ah iruken da!"},
        ]
        tamil_hist = [
            {"role": "user", "content": "இன்று வானிலை எப்படி இருக்கு?"},
        ]
        self.assertEqual(
            multilingual_engine.detect_message_language("ok", configured_language="Auto", history=thanglish_hist),
            "Thanglish",
        )
        self.assertEqual(
            multilingual_engine.detect_message_language("hmm", configured_language="Auto", history=tamil_hist),
            "Tamil",
        )
        # Clear multi-word English still switches cleanly even under Auto
        self.assertEqual(
            multilingual_engine.detect_message_language("Let us switch back to normal talk now", configured_language="Auto", history=thanglish_hist),
            "English",
        )

    def test_normalize_language_preference(self):
        self.assertEqual(multilingual_engine.normalize_language_preference(None), "Auto")
        self.assertEqual(multilingual_engine.normalize_language_preference("Auto"), "Auto")
        self.assertEqual(multilingual_engine.normalize_language_preference("Thanglish"), "Thanglish")
        self.assertEqual(multilingual_engine.normalize_language_preference("Tamil (தமிழ்)"), "Tamil")
        self.assertEqual(multilingual_engine.normalize_language_preference("English"), "English")


class TestMultilingualChatIntegration(unittest.TestCase):
    """Integration checks through ConversationService and /api/v1/ai/chat."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_multi_int_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")

        self.user = {"id": "usr_multi", "name": "Arjun", "email": "arjun@asteria.test", "role": "Member"}
        self.hdr = {"Authorization": f"Bearer {auth_db.create_access_token(self.user)}"}

        def fake_user_lookup(uid: str):
            return dict(self.user) if uid == self.user["id"] else None

        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(backend_main, "get_user_by_id", side_effect=fake_user_lookup),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_live_auto_override_and_thanglish_continuity_across_turns(self):
        # Companion saved with 'Tamil' preference
        char = self.client.post(
            "/api/v1/characters",
            headers=self.hdr,
            json={"template_id": "male_friend", "name": "Karthik", "language": "Tamil"},
        ).json()["character"]

        captured = []

        def fake_exec(messages, system_prompt, max_tokens=300, temperature=0.7):
            captured.append((list(messages), system_prompt))
            return llm_providers.LLMResult(
                reply="Super da! Sollu enna plan?",
                provider_id="gemini",
                model="gemini-3.5-flash-lite",
                latency_ms=11,
            )

        svc = conversation_service.get_conversation_service()
        with patch.object(svc.get_fallback_manager(), "execute_chat", side_effect=fake_exec):
            # Turn 1: User toggles language to 'Auto' for this chat & sends short 'Hi' -> Auto detects English, NOT locked Tamil
            r1 = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr,
                json={
                    "message": "Hi!",
                    "character_id": char["id"],
                    "language": "Auto",
                    "conversation_id": "conv_multi_1",
                },
            )
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertEqual(r1.json()["language"], "English")

            # Turn 2: User switches to Thanglish
            r2 = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr,
                json={
                    "message": "Dei saptiya macha?",
                    "character_id": char["id"],
                    "language": "Auto",
                    "conversation_id": "conv_multi_1",
                },
            )
            self.assertEqual(r2.status_code, 200, r2.text)
            self.assertEqual(r2.json()["language"], "Thanglish")
            self.assertIn("Thanglish", captured[-1][1])

            # Turn 3: Short acknowledgement 'ok' stays in Thanglish via session turn continuity
            r3 = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr,
                json={
                    "message": "ok",
                    "character_id": char["id"],
                    "language": "Auto",
                    "conversation_id": "conv_multi_1",
                },
            )
            self.assertEqual(r3.status_code, 200, r3.text)
            self.assertEqual(r3.json()["language"], "Thanglish")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
ASTERIA — Phase 5.0.2: Two-Character Identity Foundation Tests
Verifies:
1. Explicit Male/Female user avatar selection maps opposite-gender character as the sole AI speaker.
2. User avatar never owns AI personality, memory, or voice.
3. No inference from user name or email when preference is unset.
4. Invalid avatar values are rejected cleanly (HTTP 400 / ValueError).
5. Per-user persistence & isolation across GET/PUT /api/v1/identity/preference.
6. Default chat routing uses the opposite-gender AI companion persona, never user avatar.
7. All 5 existing templates, saved characters, and SQLite memories remain intact (no SQLite migration).
"""

import json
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
    companion_templates,
    conversation_service,
    llm_providers,
    memory_service,
    storage_service,
    two_character_identity,
)
from services.fallback_manager import FallbackManager


class _CapturePromptProvider(llm_providers.LLMProvider):
    provider_id = "gemini"
    display_name = "Capture Prompt Mock"
    default_model = "gemini-mock"
    free_tier_verified = True

    def __init__(self):
        self.captured_prompts = []

    def get_model_name(self):
        return self.default_model

    def is_configured(self):
        return True

    def check_eligibility(self):
        return True, "Eligible"

    def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
        self.captured_prompts.append(system_prompt)
        return llm_providers.LLMResult(
            reply="[mood:happy] Vanakkam friend!",
            provider_id=self.provider_id,
            model=self.default_model,
            latency_ms=10,
        )


class TestTwoCharacterIdentityFoundation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_phase502_")
        self.tdir = Path(self.tmp.name)
        self.prefs_file = self.tdir / "user_identity_preferences.json"
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.db_path = self.tdir / "asteria_memory.db"

        self.user_a = {"id": "usr_502_a", "name": "Priya", "email": "priya@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_502_b", "name": "Arjun", "email": "arjun@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}

        memory_service.reset_initialized_cache()
        self.patches = [
            patch.object(two_character_identity, "PREFS_FILE", self.prefs_file),
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(memory_service, "DB_PATH", self.db_path),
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
        for p in reversed(self.patches):
            p.stop()
        memory_service.reset_initialized_cache()
        self.tmp.cleanup()

    def test_1_role_mapping_male_and_female_strictly_opposite(self):
        male_map = two_character_identity.resolve_two_character_roles("male")
        self.assertTrue(male_map["configured"])
        self.assertEqual(male_map["ai_speaker_count"], 1)
        self.assertEqual(male_map["user_avatar"]["gender"], "male")
        self.assertEqual(male_map["user_avatar"]["template_id"], "male_friend")
        self.assertFalse(male_map["user_avatar"]["is_ai_speaker"])
        self.assertFalse(male_map["user_avatar"]["owns_personality"])
        self.assertFalse(male_map["user_avatar"]["owns_memory"])
        self.assertFalse(male_map["user_avatar"]["owns_voice"])

        self.assertEqual(male_map["ai_companion"]["gender"], "female")
        self.assertEqual(male_map["ai_companion"]["template_id"], "female_friend")
        self.assertTrue(male_map["ai_companion"]["is_ai_speaker"])
        self.assertTrue(male_map["ai_companion"]["owns_personality"])
        self.assertTrue(male_map["ai_companion"]["owns_memory"])
        self.assertTrue(male_map["ai_companion"]["owns_voice"])
        self.assertEqual(male_map["ai_companion"]["voice_profile"]["voice_id"], "asteria_female_friend")

        female_map = two_character_identity.resolve_two_character_roles("FEMALE")
        self.assertEqual(female_map["user_avatar"]["template_id"], "female_friend")
        self.assertFalse(female_map["user_avatar"]["is_ai_speaker"])
        self.assertEqual(female_map["ai_companion"]["template_id"], "male_friend")
        self.assertEqual(female_map["ai_companion"]["voice_profile"]["voice_id"], "asteria_male_friend")
        self.assertEqual(female_map["ai_speaker_count"], 1)

    def test_2_unset_preference_never_infers_from_user_name(self):
        unauth = self.client.get("/api/v1/identity/preference")
        self.assertEqual(unauth.status_code, 401)

        res_a = self.client.get("/api/v1/identity/preference", headers=self.hdr_a)
        self.assertEqual(res_a.status_code, 200)
        data = res_a.json()
        self.assertFalse(data["configured"])
        self.assertIsNone(data["user_avatar_gender"])
        self.assertIsNone(data["user_avatar"])
        self.assertIsNone(data["ai_companion"])
        self.assertEqual(data["ai_speaker_count"], 0)

    def test_3_invalid_avatar_rejected_cleanly(self):
        for bad in ("kid", "dog", "both", "", "nonexistent"):
            res = self.client.put(
                "/api/v1/identity/preference",
                headers=self.hdr_a,
                json={"user_avatar": bad},
            )
            self.assertIn(res.status_code, (400, 422), f"Expected failure for {bad!r}: {res.text}")

    def test_4_per_user_persistence_and_multi_user_isolation(self):
        put_a = self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "female"})
        self.assertEqual(put_a.status_code, 200, put_a.text)
        self.assertEqual(put_a.json()["ai_companion"]["template_id"], "male_friend")

        put_b = self.client.put("/api/v1/identity/preference", headers=self.hdr_b, json={"user_avatar": "male"})
        self.assertEqual(put_b.status_code, 200, put_b.text)
        self.assertEqual(put_b.json()["ai_companion"]["template_id"], "female_friend")

        # User A reads back User A's choice cleanly; User B stays isolated
        get_a = self.client.get("/api/v1/identity/preference", headers=self.hdr_a).json()
        get_b = self.client.get("/api/v1/identity/preference", headers=self.hdr_b).json()
        self.assertEqual(get_a["user_avatar_gender"], "female")
        self.assertEqual(get_a["ai_companion"]["template_id"], "male_friend")
        self.assertEqual(get_b["user_avatar_gender"], "male")
        self.assertEqual(get_b["ai_companion"]["template_id"], "female_friend")

        # User B updating avatar never alters User A
        self.client.put("/api/v1/identity/preference", headers=self.hdr_b, json={"user_avatar": "female"})
        get_a_after = self.client.get("/api/v1/identity/preference", headers=self.hdr_a).json()
        self.assertEqual(get_a_after["user_avatar_gender"], "female")

    def test_5_default_ai_chat_uses_opposite_gender_ai_companion_never_user_avatar(self):
        # User A explicitly selects Male avatar -> sole AI companion must be Female Friend
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})

        capture = _CapturePromptProvider()
        mgr = FallbackManager(providers=[capture], max_retries_per_provider=0)
        svc = conversation_service.ConversationService(fallback_manager=mgr)

        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            chat_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "Hey, how are you?", "character_name": "ASTERIA", "conversation_id": "conv_502"},
            )
            self.assertEqual(chat_res.status_code, 200, chat_res.text)

        self.assertEqual(len(capture.captured_prompts), 1)
        prompt = capture.captured_prompts[0]
        self.assertIn("Female Friend", prompt)
        self.assertIn("caring, cheerful", prompt.lower())
        self.assertNotIn("easygoing, loyal anime best-buddy", prompt.lower())

    def test_6_preserves_all_five_templates_saved_records_and_existing_memories(self):
        templates = companion_templates.get_companion_templates()
        self.assertEqual(len(templates), 5)

        # Create a Dog Friend companion and store a memory under it BEFORE setting user_avatar
        created = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "dog_friend", "name": "Bingo"},
        ).json()["character"]
        memory_service.record_conversation_turn(
            user_id=self.user_a["id"],
            character_id=created["id"],
            user_message="I love cricket!",
            assistant_reply="Woof! Cricket is awesome!",
            language="English",
            expression="happy",
        )

        # Selecting two-character identity preference leaves all 5 templates, records & memories intact
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        self.assertEqual(len(self.client.get("/api/v1/companions/templates").json()["templates"]), 5)
        chars = self.client.get("/api/v1/characters", headers=self.hdr_a).json()["characters"]
        self.assertEqual(len(chars), 1)
        self.assertEqual(chars[0]["template_id"], "dog_friend")
        self.assertEqual(chars[0]["voice_profile"]["voice_id"], "asteria_dog_friend")

        mem = self.client.get(f"/api/v1/companions/{created['id']}/memory", headers=self.hdr_a).json()
        self.assertEqual(len(mem["messages"]), 2)
        self.assertTrue(any("cricket" in f.lower() for f in mem["facts"]))

    def test_7_backend_distinguishes_explicit_saved_companion_from_two_character_requests(self):
        # User A configures Two-Character Mode (male avatar -> female_friend AI companion)
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        created = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "Milo", "personality": "Witty dry-humor cat"},
        ).json()["character"]

        capture = _CapturePromptProvider()
        mgr = FallbackManager(providers=[capture], max_retries_per_provider=0)
        svc = conversation_service.ConversationService(fallback_manager=mgr)

        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            # 1. Explicit Two-Character Mode request -> Female Friend, even if stale character_id was somehow attached
            two_char_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={
                    "message": "Hey there!",
                    "conversation_mode": "two_character",
                    "character_id": created["id"],
                    "character_name": "ASTERIA",
                    "conversation_id": "conv_mode_two",
                },
            )
            self.assertEqual(two_char_res.status_code, 200, two_char_res.text)

            # 2. Explicit Saved Companion request -> resolves to Milo (cat_friend), no Park Bench two-character cue
            saved_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={
                    "message": "Hey Milo!",
                    "conversation_mode": "saved_companion",
                    "character_id": created["id"],
                    "conversation_id": "conv_mode_saved",
                },
            )
            self.assertEqual(saved_res.status_code, 200, saved_res.text)

            # 3. Saved Companion mode without character_id fails cleanly with 400
            bad_saved = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "Missing id", "conversation_mode": "saved_companion"},
            )
            self.assertEqual(bad_saved.status_code, 400)

        self.assertEqual(len(capture.captured_prompts), 2)
        two_char_prompt, saved_prompt = capture.captured_prompts
        self.assertIn("Female Friend", two_char_prompt)
        self.assertIn("park stone bench", two_char_prompt)
        self.assertNotIn("Milo", two_char_prompt)

        self.assertIn("Milo", saved_prompt)
        self.assertNotIn("park stone bench", saved_prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)

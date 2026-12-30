"""
ASTERIA — Phase 4.5 Step 3.2: Immutable Companion Voice Profiles & Audio Config Tests.
Verifies:
1. All five predefined templates expose valid distinct voice profiles.
2. Voice profiles are deeply immutable (FrozenInstanceError + defensive copies).
3. Renaming a companion never alters its canonical voice profile.
4. Voice profile resolution strictly follows immutable template_id.
5. Unknown / legacy template IDs resolve to a safe fallback profile.
6. LLM provider failover never changes companion voice profile resolution.
7. Free-only mode blocks paid/unsupported audio-provider choices without exposing secrets.
8. Missing optional audio config keeps FastAPI startup & /health working cleanly.
"""

from dataclasses import FrozenInstanceError
import json
import os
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
    config,
    conversation_service,
    fallback_manager,
    llm_providers,
    memory_service,
    storage_service,
)


class _FailingPrimaryProvider(llm_providers.LLMProvider):
    provider_id = "gemini"
    display_name = "Failing Primary"
    default_model = "gemini-3.5-flash-lite"
    free_tier_verified = True

    def get_model_name(self):
        return self.default_model

    def is_configured(self):
        return True

    def check_eligibility(self):
        return True, "Eligible"

    def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
        raise llm_providers.ProviderInvocationError(
            "429 temporary quota",
            failure_kind="rate_limit",
            provider_id=self.provider_id,
            status_code=429,
        )


class _HealthyFallbackProvider(llm_providers.LLMProvider):
    provider_id = "ollama"
    display_name = "Healthy Local Fallback"
    default_model = "llama3.1:8b"
    free_tier_verified = True

    def get_model_name(self):
        return self.default_model

    def is_configured(self):
        return True

    def check_eligibility(self):
        return True, "Eligible"

    def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
        return llm_providers.LLMResult(
            reply="[mood:happy] Vanakkam macha, failover worked!",
            provider_id=self.provider_id,
            model=self.default_model,
            latency_ms=11,
        )


class TestVoiceProfilesAndAudioConfig(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_voice_32_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.db_path = self.tdir / "asteria.db"

        self.user_a = {"id": "usr_v32", "name": "Harish", "email": "v32@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}

        memory_service.reset_initialized_cache()
        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(memory_service, "DB_PATH", self.db_path),
            patch.object(backend_main, "get_user_by_id", side_effect=lambda uid: dict(self.user_a) if uid == self.user_a["id"] else None),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        memory_service.reset_initialized_cache()
        self.tmp.cleanup()

    def test_1_all_five_templates_have_valid_distinct_voice_profiles(self):
        templates = companion_templates.get_companion_templates()
        self.assertEqual(len(templates), 5)

        seen_voice_ids = set()
        for tpl in templates:
            vp = tpl.get("voice_profile")
            self.assertIsInstance(vp, dict)
            for key in (
                "voice_id",
                "gender_hint",
                "tone",
                "style",
                "speaking_rate",
                "pitch_bias",
                "locale_priority",
                "preferred_speaker_hint",
            ):
                self.assertIn(key, vp)
                self.assertTrue(vp[key], f"Missing {key} for {tpl['template_id']}")
            self.assertTrue(0.75 <= float(vp["speaking_rate"]) <= 1.35)
            self.assertTrue(0.8 <= float(vp["pitch_bias"]) <= 1.25)
            self.assertGreaterEqual(len(vp["locale_priority"]), 1)
            seen_voice_ids.add(vp["voice_id"])

        self.assertEqual(len(seen_voice_ids), 5)

        by_id = {t["template_id"]: t["voice_profile"] for t in templates}
        self.assertEqual(by_id["male_friend"]["gender_hint"], "male")
        self.assertIn("warm", by_id["male_friend"]["tone"])
        self.assertEqual(by_id["female_friend"]["gender_hint"], "female")
        self.assertIn("caring", by_id["female_friend"]["tone"])
        self.assertEqual(by_id["kid_friend"]["gender_hint"], "youthful")
        self.assertIn("playful", by_id["kid_friend"]["tone"])
        self.assertEqual(by_id["dog_friend"]["gender_hint"], "character")
        self.assertIn("energetic", by_id["dog_friend"]["tone"])
        self.assertEqual(by_id["cat_friend"]["gender_hint"], "character")
        self.assertIn("calm", by_id["cat_friend"]["tone"])

    def test_2_voice_profiles_are_immutable(self):
        # Frozen dataclass rejects direct mutation
        with self.assertRaises(FrozenInstanceError):
            companion_templates._COMPANION_TEMPLATES[0].voice_profile.voice_id = "hacked"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            companion_templates._COMPANION_TEMPLATES[0].voice_profile.pitch_bias = 2.0  # type: ignore[misc]

        # Returned dicts/lists are defensive copies
        vp = companion_templates.resolve_companion_voice_profile("female_friend")
        vp["voice_id"] = "mutated_id"
        vp["locale_priority"].append("xx-XX")

        fresh = companion_templates.resolve_companion_voice_profile("female_friend")
        self.assertEqual(fresh["voice_id"], "asteria_female_friend")
        self.assertNotIn("xx-XX", fresh["locale_priority"])

    def test_3_and_4_renaming_or_user_voice_field_never_changes_template_voice_profile(self):
        created = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "dog_friend", "name": "Spidy", "voice": "Custom Display Label"},
        )
        self.assertEqual(created.status_code, 200, created.text)
        char = created.json()["character"]

        initial_profile = companion_templates.resolve_companion_voice_profile(
            template_id=char.get("template_id"),
            companion_category=char.get("companion_category"),
        )
        self.assertEqual(initial_profile["voice_id"], "asteria_dog_friend")

        renamed = self.client.patch(
            f"/api/v1/characters/{char['id']}",
            headers=self.hdr_a,
            json={"name": "Bingo", "language": "Tamil", "voice": "High Robot Attempt"},
        )
        self.assertEqual(renamed.status_code, 200, renamed.text)
        updated = renamed.json()["character"]
        self.assertEqual(updated["name"], "Bingo")
        self.assertEqual(updated["template_id"], "dog_friend")

        # Voice profile resolution ignores custom name/voice/language and resolves strictly via template_id
        after_rename = companion_templates.resolve_companion_voice_profile(
            template_id=updated.get("template_id"),
            companion_category=updated.get("companion_category"),
        )
        self.assertEqual(after_rename, initial_profile)

    def test_5_unknown_or_legacy_templates_receive_safe_fallback(self):
        legacy_cat = companion_templates.resolve_companion_voice_profile(
            template_id="legacy_v1_import",
            companion_category="cat",
        )
        self.assertEqual(legacy_cat["voice_id"], "asteria_cat_friend")

        completely_unknown = companion_templates.resolve_companion_voice_profile(
            template_id="unknown_custom_model",
            companion_category="dragon",
        )
        self.assertEqual(completely_unknown["voice_id"], "asteria_default_companion")
        self.assertEqual(completely_unknown["gender_hint"], "neutral")
        self.assertEqual(completely_unknown["speaking_rate"], 1.0)
        self.assertEqual(completely_unknown["pitch_bias"], 1.0)

    def test_6_llm_failover_never_alters_voice_profile_resolution(self):
        char = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "male_friend", "name": "Arjun"},
        ).json()["character"]

        expected_voice = companion_templates.resolve_companion_voice_profile(char["template_id"])
        mgr = fallback_manager.FallbackManager(
            providers=[_FailingPrimaryProvider(), _HealthyFallbackProvider()],
            max_retries_per_provider=0,
        )
        svc = conversation_service.ConversationService(fallback_manager=mgr)

        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            chat_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "Innaiku enna pannalam?", "character_id": char["id"], "conversation_id": "failover_v1"},
            )
            self.assertEqual(chat_res.status_code, 200, chat_res.text)
            payload = chat_res.json()
            self.assertEqual(payload["provider"], "ollama")
            self.assertTrue(payload["fallback_used"])

        persisted = storage_service.get_character_by_id(char["id"])
        resolved_after = companion_templates.resolve_companion_voice_profile(
            persisted.get("template_id"),
            persisted.get("companion_category"),
        )
        self.assertEqual(resolved_after, expected_voice)

    def test_7_free_only_audio_config_blocks_paid_choices_and_redacts_secrets(self):
        for paid_tts in ("openai_tts", "elevenlabs", "azure_tts", "google_cloud_tts", "edge_tts", "unknown_tts"):
            with patch.dict(
                os.environ,
                {"FREE_ONLY_MODE": "true", "TTS_BACKEND": paid_tts, "ELEVENLABS_API_KEY": "el_secret_key_987654"},
                clear=False,
            ):
                tts = config.get_tts_config()
                self.assertFalse(tts["permitted"])
                self.assertTrue(tts["blocked"])
                self.assertEqual(tts["effective_backend"], config.DEFAULT_TTS_BACKEND)
                self.assertNotIn("el_secret_key_987654", json.dumps(tts))

        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_super_secret_key_12345", "AZURE_SPEECH_KEY": "az_key_abcdef123"},
            clear=False,
        ):
            sanitized = config.sanitize_sensitive_text("Failed with gsk_super_secret_key_12345 and az_key_abcdef123")
            self.assertNotIn("gsk_super_secret_key_12345", sanitized)
            self.assertNotIn("az_key_abcdef123", sanitized)
            self.assertIn("[REDACTED_GROQ_API_KEY]", sanitized)
            self.assertIn("[REDACTED_AZURE_SPEECH_KEY]", sanitized)

    def test_8_missing_optional_audio_config_preserves_startup_and_health(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("TTS_BACKEND", "ENABLE_SERVER_TTS", "GROQ_API_KEY")
        }
        clean_env["FREE_ONLY_MODE"] = "true"
        with patch.dict(os.environ, clean_env, clear=True):
            runtime = config.validate_runtime_configuration()
            self.assertTrue(runtime["free_only_mode"])
            self.assertEqual(runtime["tts_backend"], config.DEFAULT_TTS_BACKEND)

            audio_cfg = config.get_audio_config()
            self.assertTrue(audio_cfg["free_only_mode"])
            self.assertTrue(audio_cfg["tts"]["permitted"])
            self.assertFalse(audio_cfg["tts"]["server_tts_enabled"])

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200, health.text)

    def test_9_character_endpoints_hydrate_immutable_voice_profile_without_persisting_it(self):
        created = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "Milo", "language": "English", "voice": "Custom Display"},
        )
        self.assertEqual(created.status_code, 200, created.text)
        char = created.json()["character"]
        self.assertEqual(char["voice_profile"]["voice_id"], "asteria_cat_friend")

        # Raw characters.json on disk must not store mutable voice_profile blobs
        stored_raw = json.loads(self.chars_file.read_text(encoding="utf-8"))
        self.assertEqual(len(stored_raw), 1)
        self.assertNotIn("voice_profile", stored_raw[0])

        # GET /api/v1/characters hydrates immutable voice_profile cleanly even after rename
        renamed = self.client.patch(
            f"/api/v1/characters/{char['id']}",
            headers=self.hdr_a,
            json={"name": "Shadow", "language": "Tamil", "voice": "High Robot"},
        )
        self.assertEqual(renamed.status_code, 200, renamed.text)
        self.assertEqual(renamed.json()["character"]["voice_profile"]["voice_id"], "asteria_cat_friend")

        listed = self.client.get("/api/v1/characters", headers=self.hdr_a)
        self.assertEqual(listed.status_code, 200, listed.text)
        chars = listed.json()["characters"]
        self.assertEqual(chars[0]["voice_profile"]["voice_id"], "asteria_cat_friend")

        # Legacy 2D uploaded record without template_id gets safe default profile on read
        legacy_stored = stored_raw + [
            {
                "id": "legacy_2d_char",
                "name": "LegacyChibi",
                "user_id": self.user_a["id"],
                "character_type": "2d",
                "companion_category": "chibi",
                "image_filename": "legacy_test.png",
            }
        ]
        self.chars_file.write_text(json.dumps(legacy_stored), encoding="utf-8")
        listed_with_legacy = self.client.get("/api/v1/characters", headers=self.hdr_a).json()["characters"]
        legacy_out = next(c for c in listed_with_legacy if c["id"] == "legacy_2d_char")
        self.assertEqual(legacy_out["voice_profile"]["voice_id"], "asteria_default_companion")


if __name__ == "__main__":
    unittest.main(verbosity=2)

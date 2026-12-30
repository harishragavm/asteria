"""
ASTERIA — Phase 3: Server-Allowlisted Template Companion Creation & Multi-User Isolation Tests.
Tests creating companions from template_id, ignoring untrusted client image paths,
enforcing per-user ownership and independent naming (Spidy vs Bingo on dog_friend),
renaming via PATCH, protecting shared static assets on delete, and AI chat companion naming.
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
from services import auth_db, conversation_service, llm_providers, storage_service


class TestTemplateCompanionCreation(unittest.TestCase):
    """Tests Phase 3 template-based companion CRUD, multi-user isolation, and AI chat naming."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_tpl_create_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.uploads_dir = self.tdir / "uploads"
        self.models_dir = self.tdir / "models"
        self.concepts_dir = self.tdir / "concepts"
        self.concepts_file = self.tdir / "concepts.json"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.concepts_dir.mkdir(parents=True, exist_ok=True)
        self.chars_file.write_text("[]", encoding="utf-8")
        self.concepts_file.write_text("{}", encoding="utf-8")

        self.user_a = {"id": "usr_harish", "name": "Harish", "email": "harish@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_kavin", "name": "Kavin", "email": "kavin@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}

        def fake_get_user_by_id(uid: str):
            if uid == self.user_a["id"]:
                return dict(self.user_a)
            if uid == self.user_b["id"]:
                return dict(self.user_b)
            return None

        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(storage_service, "UPLOADS_DIR", self.uploads_dir),
            patch.object(storage_service, "MODELS_DIR", self.models_dir),
            patch.object(storage_service, "CONCEPTS_DIR", self.concepts_dir),
            patch.object(storage_service, "CONCEPT_RECORDS_FILE", self.concepts_file),
            patch.object(backend_main, "get_user_by_id", side_effect=fake_get_user_by_id),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_create_companion_from_template_resolves_server_fields_and_ignores_spoofed_paths(self):
        res = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={
                "template_id": "dog_friend",
                "name": "  Spidy  ",
                "image_url": "/evil/spoofed.png",
                "image_filename": "../../secret.png",
                "model_url": "/evil/model.glb",
                "character_type": "3d",
                "language": "Auto",
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        char = res.json()["character"]
        self.assertEqual(char["template_id"], "dog_friend")
        self.assertEqual(char["name"], "Spidy")
        self.assertEqual(char["companion_category"], "dog")
        self.assertEqual(char["character_type"], "2d")
        self.assertEqual(char["image_url"], "/companions/dog_friend.png")
        self.assertIsNone(char.get("image_filename"))
        self.assertIsNone(char["model_url"])
        self.assertIn("loyal", char["personality"].lower())
        self.assertEqual(char["user_id"], self.user_a["id"])

    def test_rejects_unknown_template_and_invalid_names(self):
        r_bad_tpl = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "unknown_villain", "name": "Test"},
        )
        self.assertEqual(r_bad_tpl.status_code, 400)

        r_empty = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "   "},
        )
        self.assertEqual(r_empty.status_code, 400)

        r_long = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "A" * 61},
        )
        self.assertEqual(r_long.status_code, 400)

    def test_multi_user_isolation_and_independent_renaming(self):
        # User A creates Dog Friend named "Spidy", plus a second companion Cat Friend named "Milo"
        res_a1 = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "dog_friend", "name": "Spidy"},
        )
        res_a2 = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "Milo"},
        )
        # User B creates same Dog Friend named "Bingo"
        res_b1 = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_b,
            json={"template_id": "dog_friend", "name": "Bingo"},
        )
        self.assertEqual(res_a1.status_code, 200)
        self.assertEqual(res_a2.status_code, 200)
        self.assertEqual(res_b1.status_code, 200)

        char_a = res_a1.json()["character"]
        char_b = res_b1.json()["character"]
        self.assertNotEqual(char_a["id"], char_b["id"])
        self.assertEqual(char_a["image_url"], "/companions/dog_friend.png")
        self.assertEqual(char_b["image_url"], "/companions/dog_friend.png")

        # User A sees only Spidy & Milo; User B sees only Bingo
        list_a = self.client.get("/api/v1/characters", headers=self.hdr_a).json()["characters"]
        list_b = self.client.get("/api/v1/characters", headers=self.hdr_b).json()["characters"]
        self.assertEqual({c["name"] for c in list_a}, {"Spidy", "Milo"})
        self.assertEqual({c["name"] for c in list_b}, {"Bingo"})

        # User A renames Spidy -> Buddy; Bingo must remain untouched
        patch_a = self.client.patch(
            f"/api/v1/characters/{char_a['id']}",
            headers=self.hdr_a,
            json={"name": "  Buddy  "},
        )
        self.assertEqual(patch_a.status_code, 200)
        self.assertEqual(patch_a.json()["character"]["name"], "Buddy")

        # User B cannot rename or delete User A's companion
        self.assertEqual(
            self.client.patch(f"/api/v1/characters/{char_a['id']}", headers=self.hdr_b, json={"name": "Hack"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.delete(f"/api/v1/characters/{char_a['id']}", headers=self.hdr_b).status_code,
            403,
        )

        # User B's Bingo is still named Bingo
        list_b_after = self.client.get("/api/v1/characters", headers=self.hdr_b).json()["characters"]
        self.assertEqual(list_b_after[0]["name"], "Bingo")

        # Deleting User A's companion preserves shared public asset file on disk
        shared_asset = BASE_DIR / "public" / "companions" / "dog_friend.png"
        existed_before = shared_asset.is_file()
        del_a = self.client.delete(f"/api/v1/characters/{char_a['id']}", headers=self.hdr_a)
        self.assertEqual(del_a.status_code, 200)
        if existed_before:
            self.assertTrue(shared_asset.is_file())

    def test_chat_uses_companion_custom_name_and_personality(self):
        char = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "dog_friend", "name": "Spidy"},
        ).json()["character"]

        captured = {}

        def fake_execute_chat(messages, system_prompt, max_tokens=300, temperature=0.7):
            captured["system_prompt"] = system_prompt
            return llm_providers.LLMResult(
                reply="Woof! Hey Harish, I am Spidy!",
                provider_id="gemini",
                model="gemini-3.5-flash-lite",
                latency_ms=10,
            )

        svc = conversation_service.get_conversation_service()
        with patch.object(svc.get_fallback_manager(), "execute_chat", side_effect=fake_execute_chat):
            chat_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "Hey!", "character_id": char["id"]},
            )
            self.assertEqual(chat_res.status_code, 200, chat_res.text)
            self.assertIn("You are Spidy,", captured["system_prompt"])
            self.assertIn("Loyal", captured["system_prompt"])
            self.assertIn("You are talking with your friend Harish", captured["system_prompt"])

            # Cross-user chat with another user's companion must be forbidden
            cross_res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_b,
                json={"message": "Hey!", "character_id": char["id"]},
            )
            self.assertEqual(cross_res.status_code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
ASTERIA — Phase 4.3: Persistent Companion Memory Tests.
Tests SQLite-backed per-(user_id, character_id) conversation & fact persistence,
hydration across simulated service restarts, cross-user/cross-companion isolation,
explicit clear API, and automatic purge on character deletion.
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
    memory_service,
    storage_service,
)


class TestPersistentMemory(unittest.TestCase):
    """Tests Phase 4.3 companion memory storage, isolation, recall, clear, and delete purge."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_mem_43_")
        self.tdir = Path(self.tmp.name)
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.db_path = self.tdir / "asteria.db"

        self.user_a = {"id": "usr_a", "name": "Harish", "email": "harish@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_b", "name": "Kavin", "email": "kavin@asteria.test", "role": "Member"}
        self.hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        self.hdr_b = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_b)}"}

        def fake_user_lookup(uid: str):
            if uid == self.user_a["id"]:
                return dict(self.user_a)
            if uid == self.user_b["id"]:
                return dict(self.user_b)
            return None

        memory_service.reset_initialized_cache()
        self.patches = [
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(memory_service, "DB_PATH", self.db_path),
            patch.object(backend_main, "get_user_by_id", side_effect=fake_user_lookup),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        memory_service.reset_initialized_cache()
        self.tmp.cleanup()

    def test_memory_persists_across_restart_and_stays_isolated_per_companion_and_user(self):
        dog = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "dog_friend", "name": "Spidy"},
        ).json()["character"]
        cat = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "cat_friend", "name": "Milo"},
        ).json()["character"]

        captured = []

        def fake_exec(messages, system_prompt, max_tokens=300, temperature=0.7):
            captured.append((list(messages), system_prompt))
            return llm_providers.LLMResult(
                reply="[mood:happy] Got it! Cricket is awesome!",
                provider_id="gemini",
                model="gemini-3.5-flash-lite",
                latency_ms=9,
            )

        svc1 = conversation_service.ConversationService()
        with patch.object(backend_main, "get_conversation_service", return_value=svc1):
            with patch.object(svc1.get_fallback_manager(), "execute_chat", side_effect=fake_exec):
                r1 = self.client.post(
                    "/api/v1/ai/chat",
                    headers=self.hdr_a,
                    json={
                        "message": "I love cricket and my name is Harish.",
                        "character_id": dog["id"],
                        "conversation_id": "sess_before_restart",
                    },
                )
                self.assertEqual(r1.status_code, 200, r1.text)

        # GET memory endpoint returns persisted turns + extracted facts for owner only
        mem_res = self.client.get(f"/api/v1/companions/{dog['id']}/memory", headers=self.hdr_a)
        self.assertEqual(mem_res.status_code, 200, mem_res.text)
        mem_data = mem_res.json()
        self.assertEqual(len(mem_data["messages"]), 2)
        self.assertEqual(mem_data["messages"][0]["role"], "user")
        self.assertEqual(mem_data["messages"][1]["role"], "assistant")
        self.assertTrue(any("cricket" in f.lower() for f in mem_data["facts"]))
        self.assertTrue(any("harish" in f.lower() for f in mem_data["facts"]))

        # Another user cannot read or clear User A's companion memory
        self.assertEqual(self.client.get(f"/api/v1/companions/{dog['id']}/memory", headers=self.hdr_b).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/v1/companions/{dog['id']}/memory", headers=self.hdr_b).status_code, 403)

        # Another companion owned by User A has separate empty memory
        cat_mem = self.client.get(f"/api/v1/companions/{cat['id']}/memory", headers=self.hdr_a).json()
        self.assertEqual(cat_mem["messages"], [])
        self.assertEqual(cat_mem["facts"], [])

        # Simulated backend restart: brand-new ConversationService with empty RAM _sessions
        svc2 = conversation_service.ConversationService()
        captured.clear()
        with patch.object(backend_main, "get_conversation_service", return_value=svc2):
            with patch.object(svc2.get_fallback_manager(), "execute_chat", side_effect=fake_exec):
                r2 = self.client.post(
                    "/api/v1/ai/chat",
                    headers=self.hdr_a,
                    json={
                        "message": "What sport do I like?",
                        "character_id": dog["id"],
                        "conversation_id": "sess_after_restart",
                    },
                )
                self.assertEqual(r2.status_code, 200, r2.text)

        # Hydrated prior 2 messages + current question = 3 turns, and facts injected into system prompt
        hydrated_msgs, next_prompt = captured[0]
        self.assertEqual(len(hydrated_msgs), 3)
        self.assertIn("cricket", next_prompt.lower())

    def test_clear_memory_and_delete_character_purge_disk_data(self):
        comp = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "female_friend", "name": "Mia"},
        ).json()["character"]

        memory_service.record_conversation_turn(
            user_id=self.user_a["id"],
            character_id=comp["id"],
            user_message="I study computer science",
            assistant_reply="That sounds exciting!",
            language="English",
            expression="happy",
        )
        self.assertEqual(len(memory_service.get_recent_messages(self.user_a["id"], comp["id"])), 2)
        self.assertEqual(len(memory_service.get_memory_facts(self.user_a["id"], comp["id"])), 1)

        # Explicit DELETE /memory clears everything
        clr = self.client.delete(f"/api/v1/companions/{comp['id']}/memory", headers=self.hdr_a)
        self.assertEqual(clr.status_code, 200, clr.text)
        self.assertEqual(clr.json()["messages_deleted"], 2)
        self.assertEqual(clr.json()["facts_deleted"], 1)
        self.assertEqual(memory_service.get_recent_messages(self.user_a["id"], comp["id"]), [])
        self.assertEqual(memory_service.get_memory_facts(self.user_a["id"], comp["id"]), [])

        # Add another turn and verify DELETE /characters/{id} also purges memory cleanly
        memory_service.record_conversation_turn(
            user_id=self.user_a["id"],
            character_id=comp["id"],
            user_message="Enakku dosa romba pidikkum",
            assistant_reply="Dosa is super tasty!",
            language="Thanglish",
            expression="happy",
        )
        del_char = self.client.delete(f"/api/v1/characters/{comp['id']}", headers=self.hdr_a)
        self.assertEqual(del_char.status_code, 200)
        self.assertEqual(memory_service.get_recent_messages(self.user_a["id"], comp["id"]), [])
        self.assertEqual(memory_service.get_memory_facts(self.user_a["id"], comp["id"]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

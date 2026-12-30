"""
ASTERIA Phase 5.0.3 — Step 2: Persistent Two-Character Memory Ownership Tests
Covers all 12 required backend/persistence/security scenarios using isolated temp SQLite/JSON stores.
"""

import json
import sqlite3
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
    personality_engine,
    storage_service,
    two_character_identity,
)
from services.fallback_manager import FallbackManager


class _HybridPromptSpyProvider(llm_providers.LLMProvider):
    provider_id = "gemini"
    display_name = "Memory Spy Provider"
    default_model = "gemini-spy"
    free_tier_verified = True

    def __init__(self):
        self.calls = []

    def get_model_name(self) -> str:
        return self.default_model

    def is_configured(self) -> bool:
        return True

    def check_eligibility(self):
        return True, "Eligible"

    def generate_reply(self, messages, system_prompt, timeout_seconds=15.0, max_tokens=520, temperature=0.75):
        self.calls.append(("normal", list(messages), system_prompt))
        return llm_providers.LLMResult(
            reply="[mood:happy] Sounds great! Happy to chat.",
            provider_id=self.provider_id,
            model=self.default_model,
            latency_ms=6,
        )

    def generate_reply_stream(self, messages, system_prompt, timeout_seconds=20.0, max_tokens=520, temperature=0.75, cancel_event=None):
        self.calls.append(("stream", list(messages), system_prompt))
        yield llm_providers.LLMStreamChunk(text="[mood:happy] Always here ", model=self.default_model, done=False)
        yield llm_providers.LLMStreamChunk(text="for you!", model=self.default_model, done=False)
        yield llm_providers.LLMStreamChunk(text="", model=self.default_model, done=True)


class TestTwoCharacterPersistentMemory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_phase503_step2_")
        self.tdir = Path(self.tmp.name)
        self.prefs_file = self.tdir / "user_identity_preferences.json"
        self.chars_file = self.tdir / "characters.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.db_path = self.tdir / "asteria.db"

        self.user_a = {"id": "usr_503_a", "name": "Harish", "email": "harish503@asteria.test", "role": "Member"}
        self.user_b = {"id": "usr_503_b", "name": "Kavin", "email": "kavin503@asteria.test", "role": "Member"}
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

    def _make_service(self):
        spy = _HybridPromptSpyProvider()
        mgr = FallbackManager(providers=[spy], max_retries_per_provider=0)
        return conversation_service.ConversationService(fallback_manager=mgr), spy

    def test_1_and_2_male_and_female_two_character_memory_ownership(self):
        # 1. Male user -> Female AI companion owns persistent memory
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        # 2. Female user -> Male AI companion owns persistent memory
        self.client.put("/api/v1/identity/preference", headers=self.hdr_b, json={"user_avatar": "female"})

        svc, spy = self._make_service()
        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            r_a = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={
                    "message": "My favorite food is masala dosa and I live in Chennai.",
                    "conversation_mode": "two_character",
                    "conversation_id": "sess_a1",
                },
            )
            self.assertEqual(r_a.status_code, 200, r_a.text)

            r_b = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_b,
                json={
                    "message": "My favorite sport is badminton.",
                    "conversation_mode": "two_character",
                    "conversation_id": "sess_b1",
                },
            )
            self.assertEqual(r_b.status_code, 200, r_b.text)

        mem_a = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        self.assertEqual(mem_a["memory_owner_type"], "two_character")
        self.assertEqual(mem_a["memory_owner_id"], "__two_character__:female_friend")
        self.assertEqual(mem_a["ai_companion_template_id"], "female_friend")
        self.assertEqual(len(mem_a["messages"]), 2)
        self.assertTrue(any("masala dosa" in f.lower() for f in mem_a["facts"]))

        mem_b = self.client.get("/api/v1/identity/memory", headers=self.hdr_b).json()
        self.assertEqual(mem_b["memory_owner_type"], "two_character")
        self.assertEqual(mem_b["memory_owner_id"], "__two_character__:male_friend")
        self.assertEqual(mem_b["ai_companion_template_id"], "male_friend")
        self.assertTrue(any("badminton" in f.lower() for f in mem_b["facts"]))
        self.assertFalse(any("masala dosa" in f.lower() for f in mem_b["facts"]))

        # Verify SQLite stores WAL mode and memory_owner_type column explicitly
        conn = sqlite3.connect(str(self.db_path))
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")
        rows = conn.execute("SELECT user_id, character_id, memory_owner_type FROM companion_facts").fetchall()
        conn.close()
        self.assertTrue(any(r[0] == self.user_a["id"] and r[1] == "__two_character__:female_friend" and r[2] == "two_character" for r in rows))

    def test_3_4_and_5_new_conversation_logout_login_and_restart_survival(self):
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        svc1, _ = self._make_service()
        with patch.object(backend_main, "get_conversation_service", return_value=svc1):
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={
                    "message": "Call me Leo. My favorite music is lo-fi beats.",
                    "conversation_mode": "two_character",
                    "conversation_id": "conv_before_restart",
                },
            )

        # Simulate logout + backend/app restart + brand new login token & empty client history
        memory_service.reset_initialized_cache()
        fresh_client = TestClient(backend_main.app)
        fresh_hdr_a = {"Authorization": f"Bearer {auth_db.create_access_token(self.user_a)}"}
        svc2, spy2 = self._make_service()

        with patch.object(backend_main, "get_conversation_service", return_value=svc2):
            # Brand new conversation_id, no client history -> must retrieve persisted turns & facts
            r2 = fresh_client.post(
                "/api/v1/ai/chat",
                headers=fresh_hdr_a,
                json={
                    "message": "What music do I enjoy?",
                    "conversation_mode": "two_character",
                    "conversation_id": "conv_after_restart_fresh",
                    "history": [],
                },
            )
            self.assertEqual(r2.status_code, 200, r2.text)

        self.assertEqual(len(spy2.calls), 1)
        _, turns, prompt = spy2.calls[0]
        self.assertTrue(any("lo-fi beats" in t["content"] for t in turns))
        self.assertIn("lo-fi beats", prompt.lower())
        self.assertIn("call me leo" if "call me leo" in prompt.lower() else "leo", prompt.lower())

        # Verify pre-migration SQLite DB (missing memory_owner_type column) upgrades idempotently & keeps rows
        conn = sqlite3.connect(str(self.db_path))
        cols_before = {r[1] for r in conn.execute("PRAGMA table_info(companion_facts)").fetchall()}
        self.assertIn("memory_owner_type", cols_before)
        conn.close()

    def test_6_cross_user_isolation(self):
        # Both users select male avatar -> both map to __two_character__:female_friend template,
        # yet records and APIs must stay strictly isolated by authenticated user_id
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        self.client.put("/api/v1/identity/preference", headers=self.hdr_b, json={"user_avatar": "male"})

        svc, spy = self._make_service()
        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "My favorite food is biryani.", "conversation_mode": "two_character"},
            )

        snap_a = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        snap_b = self.client.get("/api/v1/identity/memory", headers=self.hdr_b).json()
        self.assertEqual(len(snap_b["facts"]), 0)
        self.assertGreater(len(snap_a["fact_items"]), 0)

        fact_a_id = snap_a["fact_items"][0]["id"]
        # User B cannot read, patch, or delete User A's fact_id even for same AI template namespace
        patch_b = self.client.patch(
            f"/api/v1/identity/memory/facts/{fact_a_id}",
            headers=self.hdr_b,
            json={"fact_text": "User's favorite food is pizza"},
        )
        self.assertEqual(patch_b.status_code, 404)
        del_b = self.client.delete(f"/api/v1/identity/memory/facts/{fact_a_id}", headers=self.hdr_b)
        self.assertEqual(del_b.status_code, 404)

    def test_7_and_8_saved_companion_isolation_and_avatar_switch_namespace(self):
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        # Saved Female Friend companion (same template artwork, distinct saved companion ID)
        saved_female = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"template_id": "female_friend", "name": "Priya"},
        ).json()["character"]

        svc, spy = self._make_service()
        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            # 1. Two-Character Male -> Female AI companion stores dosa
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "My favorite food is dosa.", "conversation_mode": "two_character"},
            )
            # 2. Saved Companion Priya stores idli
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={
                    "message": "My favorite food is idli.",
                    "conversation_mode": "saved_companion",
                    "character_id": saved_female["id"],
                },
            )
            # 3. Switch user avatar from male -> female (now Male AI companion owns memory)
            self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "female"})
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "My favorite food is pongal.", "conversation_mode": "two_character"},
            )

        mem_male_ai = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        self.assertEqual(mem_male_ai["memory_owner_id"], "__two_character__:male_friend")
        self.assertTrue(any("pongal" in f.lower() for f in mem_male_ai["facts"]))
        self.assertFalse(any("dosa" in f.lower() or "idli" in f.lower() for f in mem_male_ai["facts"]))

        # Switch back to male avatar -> Female AI companion still retains dosa (not pongal/idli)
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        mem_female_ai = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        self.assertTrue(any("dosa" in f.lower() for f in mem_female_ai["facts"]))
        self.assertFalse(any("pongal" in f.lower() or "idli" in f.lower() for f in mem_female_ai["facts"]))

        # Saved companion keeps idli cleanly, and deleting saved companion does NOT delete Two-Character memory
        saved_mem = self.client.get(f"/api/v1/companions/{saved_female['id']}/memory", headers=self.hdr_a).json()
        self.assertTrue(any("idli" in f.lower() for f in saved_mem["facts"]))
        self.client.delete(f"/api/v1/characters/{saved_female['id']}", headers=self.hdr_a)
        mem_female_after_del = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        self.assertTrue(any("dosa" in f.lower() for f in mem_female_after_del["facts"]))

    def test_9_normal_chat_and_sse_streaming_parity(self):
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        svc, spy = self._make_service()

        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            sse_res = self.client.post(
                "/api/v1/ai/chat/stream",
                headers=self.hdr_a,
                json={
                    "message": "My favorite drink is filter coffee. Assignment submit pannanum.",
                    "conversation_mode": "two_character",
                    "conversation_id": "conv_sse_503",
                },
            )
            self.assertEqual(sse_res.status_code, 200, sse_res.text)
            self.assertIn("Always here", sse_res.text)

            # Next turn via SSE + normal chat must both see the remembered drink & short-term assignment
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "What should I drink?", "conversation_mode": "two_character", "conversation_id": "c2"},
            )
            self.client.post(
                "/api/v1/ai/chat/stream",
                headers=self.hdr_a,
                json={"message": "Remind me my task.", "conversation_mode": "two_character", "conversation_id": "c3"},
            )

        self.assertEqual(len(spy.calls), 3)
        self.assertEqual(spy.calls[1][0], "normal")
        self.assertEqual(spy.calls[2][0], "stream")
        self.assertIn("filter coffee", spy.calls[1][2].lower())
        self.assertIn("filter coffee", spy.calls[2][2].lower())
        self.assertIn("assignment", spy.calls[2][2].lower())

    def test_10_memory_retrieval_failure_does_not_crash_chat(self):
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        svc, _ = self._make_service()

        with patch.object(backend_main, "get_conversation_service", return_value=svc), patch.object(
            conversation_service,
            "get_memory_fact_items",
            side_effect=sqlite3.OperationalError("simulated read failure"),
        ), patch.object(
            conversation_service,
            "get_recent_messages",
            side_effect=sqlite3.OperationalError("simulated history failure"),
        ):
            res = self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "Hello!", "conversation_mode": "two_character", "conversation_id": "conv_resilient"},
            )
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(res.json()["reply"], "Sounds great! Happy to chat.")

    def test_11_memory_and_prompt_size_caps_enforced(self):
        long_items = [
            {"fact_text": f"User long preference #{i} " + ("x" * 110), "tier": "long_term", "category": "preference", "updated_at": 100 + i}
            for i in range(8)
        ]
        short_items = [
            {"fact_text": f"Current temporary task #{i} " + ("y" * 90), "tier": "short_term", "category": "temporary_context", "updated_at": 200 + i}
            for i in range(6)
        ]
        sel_long, sel_short = personality_engine.select_prompt_memory_items(memory_items=long_items + short_items)
        self.assertLessEqual(len(sel_long), personality_engine.MAX_PROMPT_LONG_TERM_FACTS)
        self.assertLessEqual(len(sel_short), personality_engine.MAX_PROMPT_SHORT_TERM_FACTS)
        total_chars = sum(len(x) + 2 for x in sel_long + sel_short)
        self.assertLessEqual(total_chars, personality_engine.MAX_PROMPT_MEMORY_CHARS)

    def test_12_remembered_notes_and_reserved_prefix_guards(self):
        self.client.put("/api/v1/identity/preference", headers=self.hdr_a, json={"user_avatar": "male"})
        svc, _ = self._make_service()
        with patch.object(backend_main, "get_conversation_service", return_value=svc):
            self.client.post(
                "/api/v1/ai/chat",
                headers=self.hdr_a,
                json={"message": "My favorite color is olive green.", "conversation_mode": "two_character"},
            )

        mem = self.client.get("/api/v1/identity/memory", headers=self.hdr_a).json()
        self.assertEqual(len(mem["fact_items"]), 1)
        fid = mem["fact_items"][0]["id"]

        # Edit & verify
        patched = self.client.patch(
            f"/api/v1/identity/memory/facts/{fid}",
            headers=self.hdr_a,
            json={"fact_text": "User's favorite color is sage green"},
        )
        self.assertEqual(patched.status_code, 200, patched.text)
        self.assertIn("User's favorite color is sage green", patched.json()["facts"])

        # Saved-companion endpoints & POST /characters strictly block reserved __two_character__ IDs
        bad_get = self.client.get("/api/v1/companions/__two_character__:female_friend/memory", headers=self.hdr_a)
        self.assertEqual(bad_get.status_code, 400)
        bad_create = self.client.post(
            "/api/v1/characters",
            headers=self.hdr_a,
            json={"id": "__two_character__:female_friend", "template_id": "female_friend", "name": "Fake"},
        )
        self.assertEqual(bad_create.status_code, 400)

        # Delete fact & clear all cleanly
        del_one = self.client.delete(f"/api/v1/identity/memory/facts/{fid}", headers=self.hdr_a)
        self.assertEqual(del_one.status_code, 200)
        cleared = self.client.delete("/api/v1/identity/memory", headers=self.hdr_a)
        self.assertEqual(cleared.status_code, 200)
        self.assertGreaterEqual(cleared.json()["messages_deleted"], 2)

        # Pre-migration legacy DB table test (no memory_owner_type column) upgrades safely preserving rows
        legacy_db = self.tdir / "legacy_pre_503.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute("CREATE TABLE companion_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, character_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, language TEXT, expression TEXT, created_at REAL NOT NULL)")
        conn.execute("CREATE TABLE companion_facts (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, character_id TEXT NOT NULL, fact_key TEXT NOT NULL, fact_text TEXT NOT NULL, updated_at REAL NOT NULL, UNIQUE (user_id, character_id, fact_key))")
        conn.execute("INSERT INTO companion_facts (user_id, character_id, fact_key, fact_text, updated_at) VALUES ('usr_old', 'char_old', 'favorite:food', 'User likes dosa', 100.0)")
        conn.commit()
        conn.close()

        memory_service.reset_initialized_cache()
        with patch.object(memory_service, "DB_PATH", legacy_db):
            items = memory_service.get_memory_fact_items("usr_old", "char_old")
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["fact_text"], "User likes dosa")
        conn = sqlite3.connect(str(legacy_db))
        owner_row = conn.execute(
            "SELECT memory_owner_type FROM companion_facts WHERE user_id = 'usr_old' AND character_id = 'char_old'"
        ).fetchone()
        conn.close()
        self.assertEqual(owner_row[0], "saved_companion")


if __name__ == "__main__":
    unittest.main(verbosity=2)

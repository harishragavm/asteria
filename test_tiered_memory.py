import os
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import memory_service


class TestTieredMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_asteria_memory.db"
        memory_service.reset_initialized_cache()

    def tearDown(self):
        memory_service.reset_initialized_cache()
        self.temp_dir.cleanup()

    # ------------------------------------------------------------------
    # Category A: Schema Migration & Legacy Compatibility
    # ------------------------------------------------------------------

    def test_fresh_schema_and_legacy_db_migration_preserve_records(self):
        # 1. Create a pre-Step-2B SQLite database manually with legacy rows
        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(
            """
            CREATE TABLE companion_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                character_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                language TEXT,
                expression TEXT,
                created_at REAL NOT NULL
            );
            CREATE TABLE companion_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                character_id TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                updated_at REAL NOT NULL,
                UNIQUE (user_id, character_id, fact_key)
            );
            """
        )
        conn.execute(
            """
            INSERT INTO companion_messages (user_id, character_id, role, content, language, expression, created_at)
            VALUES ('user-1', 'char-1', 'user', 'Vanakkam macha', 'thanglish', 'happy', 1000.0)
            """
        )
        conn.execute(
            """
            INSERT INTO companion_facts (id, user_id, character_id, fact_key, fact_text, updated_at)
            VALUES (7, 'user-1', 'char-1', 'favorite:food', 'User''s favorite food is dosa', 1000.0)
            """
        )
        conn.commit()
        conn.close()

        with patch.object(memory_service, "DB_PATH", self.db_path):
            # Trigger migration twice to prove idempotency
            items = memory_service.get_memory_fact_items("user-1", "char-1")
            memory_service.reset_initialized_cache()
            items_repeat = memory_service.get_memory_fact_items("user-1", "char-1")

            self.assertEqual(len(items), 1)
            self.assertEqual(len(items_repeat), 1)
            self.assertEqual(items[0]["id"], 7)
            self.assertEqual(items[0]["fact_key"], "favorite:food")
            self.assertEqual(items[0]["fact_text"], "User's favorite food is dosa")
            self.assertEqual(items[0]["tier"], "long_term")
            self.assertEqual(items[0]["category"], "preference")
            self.assertEqual(items[0]["source"], "extracted")
            self.assertIsNone(items[0]["expires_at"])

            messages = memory_service.get_recent_messages("user-1", "char-1")
            self.assertEqual(len(messages), 1)
            self.assertEqual(messages[0]["content"], "Vanakkam macha")

            # Verify PRAGMA table_info columns & expiry index exist
            check_conn = sqlite3.connect(str(self.db_path))
            cols = {
                row[1]
                for row in check_conn.execute("PRAGMA table_info(companion_facts)").fetchall()
            }
            indexes = {
                row[1]
                for row in check_conn.execute("PRAGMA index_list(companion_facts)").fetchall()
            }
            check_conn.close()

            self.assertTrue(
                {"tier", "category", "source", "expires_at"}.issubset(cols)
            )
            self.assertIn("idx_companion_facts_expiry", indexes)

    # ------------------------------------------------------------------
    # Category B: Privacy & Sensitive Data Rejection
    # ------------------------------------------------------------------

    def test_sensitive_information_is_rejected_without_deleting_safe_facts(self):
        sensitive_inputs = [
            ("email", "My email is test.user+1@example.com."),
            ("email_pref", "I love test.user+1@example.com."),
            ("phone", "Call me at +91 98765 43210 anytime."),
            ("address", "I live in 42 Anna Nagar Door No 5 Chennai."),
            ("aadhaar", "My Aadhaar number is 1234 5678 9012."),
            ("financial", "My bank account password is secret123 and OTP is 458912."),
            ("medical", "I was diagnosed with clinical depression last year."),
            ("religion_politics", "I am Hindu and I vote for BJP in every election."),
            ("personality_label", "User is an anxious neurotic introvert."),
        ]

        for label, sample in sensitive_inputs:
            ok, reason = memory_service.validate_memory_fact_text(sample)
            self.assertFalse(ok, f"Expected sensitive sample '{label}' to be rejected")
            self.assertIsNotNone(reason)

        with patch.object(memory_service, "DB_PATH", self.db_path):
            # Seed a safe long-term preference first
            memory_service.record_conversation_turn(
                user_id="user-sec",
                character_id="char-sec",
                user_message="My favorite sport is cricket.",
                assistant_reply="Nice choice bro!",
            )

            # Submit turns packed with sensitive data; ensure nothing leaks into companion_facts
            # and safe fact remains untouched.
            for _, sample in sensitive_inputs:
                memory_service.record_conversation_turn(
                    user_id="user-sec",
                    character_id="char-sec",
                    user_message=sample,
                    assistant_reply="Okay noted.",
                )

            facts = memory_service.get_memory_facts("user-sec", "char-sec")
            self.assertEqual(facts, ["User's favorite sport is cricket"])

            # Explicit edit rejection check too
            items = memory_service.get_memory_fact_items("user-sec", "char-sec")
            self.assertEqual(len(items), 1)
            with self.assertRaises(ValueError):
                memory_service.update_companion_fact(
                    "user-sec",
                    "char-sec",
                    items[0]["id"],
                    "My phone is 9876543210",
                )
            self.assertEqual(
                memory_service.get_memory_facts("user-sec", "char-sec"),
                ["User's favorite sport is cricket"],
            )

    # ------------------------------------------------------------------
    # Category C: Tiered Extraction, TTL Refresh & Lazy Expiry Cleanup
    # ------------------------------------------------------------------

    def test_short_term_vs_long_term_ttl_refresh_and_expiry_cleanup(self):
        with patch.object(memory_service, "DB_PATH", self.db_path):
            base_time = 1_700_000_000.0
            with patch("services.memory_service.time.time", return_value=base_time):
                memory_service.record_conversation_turn(
                    user_id="user-tier",
                    character_id="char-tier",
                    user_message=(
                        "My name is Aravind. "
                        "Innaiku college la romba tired ah iruku. "
                        "Assignment submit pannanum."
                    ),
                    assistant_reply="Take some rest da, then finish your assignment.",
                )

            items = memory_service.get_memory_fact_items(
                "user-tier", "char-tier", now=base_time + 10
            )
            by_key = {item["fact_key"]: item for item in items}

            self.assertIn("preferred_name", by_key)
            self.assertEqual(by_key["preferred_name"]["tier"], "long_term")
            self.assertEqual(by_key["preferred_name"]["category"], "identity")
            self.assertIsNone(by_key["preferred_name"]["expires_at"])

            self.assertIn("temp:state", by_key)
            self.assertEqual(by_key["temp:state"]["tier"], "short_term")
            self.assertEqual(by_key["temp:state"]["category"], "temporary_context")
            self.assertAlmostEqual(
                by_key["temp:state"]["expires_at"],
                base_time + memory_service.SHORT_TERM_DEFAULT_TTL_SECONDS,
                delta=1.0,
            )

            self.assertIn("temp:assignment", by_key)
            self.assertEqual(by_key["temp:assignment"]["tier"], "short_term")
            self.assertEqual(by_key["temp:assignment"]["category"], "study_work")
            self.assertAlmostEqual(
                by_key["temp:assignment"]["expires_at"],
                base_time + memory_service.SHORT_TERM_EXTENDED_TTL_SECONDS,
                delta=1.0,
            )

            # Repeated mention before expiry refreshes TTL
            refresh_time = base_time + 3600.0
            with patch("services.memory_service.time.time", return_value=refresh_time):
                memory_service.record_conversation_turn(
                    user_id="user-tier",
                    character_id="char-tier",
                    user_message="Innaiku romba tired ah iruku",
                    assistant_reply="Drink water and rest well.",
                )

            refreshed_items = memory_service.get_memory_fact_items(
                "user-tier", "char-tier", now=refresh_time + 1
            )
            refreshed_by_key = {item["fact_key"]: item for item in refreshed_items}
            self.assertAlmostEqual(
                refreshed_by_key["temp:state"]["expires_at"],
                refresh_time + memory_service.SHORT_TERM_DEFAULT_TTL_SECONDS,
                delta=1.0,
            )

            # Advance past 48h default TTL (but before 5d assignment TTL)
            mid_time = refresh_time + memory_service.SHORT_TERM_DEFAULT_TTL_SECONDS + 100.0
            mid_items = memory_service.get_memory_fact_items(
                "user-tier", "char-tier", now=mid_time
            )
            mid_keys = {item["fact_key"] for item in mid_items}
            self.assertIn("preferred_name", mid_keys)
            self.assertNotIn("temp:state", mid_keys)
            self.assertIn("temp:assignment", mid_keys)

            # Advance past 7 days: all short-term facts excluded and cleaned up
            far_future = refresh_time + memory_service.SHORT_TERM_MAX_TTL_SECONDS + 100.0
            final_items = memory_service.get_memory_fact_items(
                "user-tier", "char-tier", now=far_future
            )
            self.assertEqual(
                [item["fact_key"] for item in final_items],
                ["preferred_name"],
            )

            # Verify lazy expiry cleanup physically removed expired rows from SQLite
            conn = sqlite3.connect(str(self.db_path))
            remaining_count = conn.execute(
                "SELECT COUNT(*) FROM companion_facts WHERE user_id = ? AND character_id = ?",
                ("user-tier", "char-tier"),
            ).fetchone()[0]
            conn.close()
            self.assertEqual(remaining_count, 1)

    # ------------------------------------------------------------------
    # Category D: Corrections, Updates, Targeted Negations & Thanglish
    # ------------------------------------------------------------------

    def test_corrections_and_targeted_negation_only_affect_matching_facts(self):
        with patch.object(memory_service, "DB_PATH", self.db_path):
            memory_service.record_conversation_turn(
                user_id="user-corr",
                character_id="char-corr",
                user_message="My favorite sport is cricket and my favorite food is dosa.",
                assistant_reply="Awesome!",
            )
            facts = memory_service.get_memory_facts("user-corr", "char-corr")
            self.assertIn("User's favorite sport is cricket", facts)
            self.assertIn("User's favorite food is dosa", facts)

            # Replacement / correction updates favorite:sport in place
            memory_service.record_conversation_turn(
                user_id="user-corr",
                character_id="char-corr",
                user_message="Actually, my favorite sport is football.",
                assistant_reply="Got it, football!",
            )
            facts_after_update = memory_service.get_memory_facts("user-corr", "char-corr")
            self.assertIn("User's favorite sport is football", facts_after_update)
            self.assertNotIn("User's favorite sport is cricket", facts_after_update)
            self.assertIn("User's favorite food is dosa", facts_after_update)

            # Targeted negation removes ONLY football, keeping dosa
            memory_service.record_conversation_turn(
                user_id="user-corr",
                character_id="char-corr",
                user_message="I don't like football anymore.",
                assistant_reply="Okay, I'll forget football.",
            )
            facts_after_delete = memory_service.get_memory_facts("user-corr", "char-corr")
            self.assertNotIn("User's favorite sport is football", facts_after_delete)
            self.assertIn("User's favorite food is dosa", facts_after_delete)

            # Tamil / Thanglish preference -> negation and task assignment -> completion
            memory_service.record_conversation_turn(
                user_id="user-corr",
                character_id="char-corr",
                user_message="Enakku coffee pidikkum. Assignment submit pannanum.",
                assistant_reply="Super da!",
            )
            items_mid = memory_service.get_memory_fact_items("user-corr", "char-corr")
            keys_mid = {item["fact_key"] for item in items_mid}
            self.assertIn("pref:coffee", keys_mid)
            self.assertIn("temp:assignment", keys_mid)

            memory_service.record_conversation_turn(
                user_id="user-corr",
                character_id="char-corr",
                user_message="Enakku coffee pidikkadhu. Assignment mudichiten.",
                assistant_reply="Nice job finishing it!",
            )
            items_end = memory_service.get_memory_fact_items("user-corr", "char-corr")
            keys_end = {item["fact_key"] for item in items_end}
            self.assertNotIn("pref:coffee", keys_end)
            self.assertNotIn("temp:assignment", keys_end)
            self.assertIn("favorite:food", keys_end)

    def test_manual_fact_edit_and_delete_helpers_enforce_scope_and_long_term(self):
        with patch.object(memory_service, "DB_PATH", self.db_path):
            memory_service.record_conversation_turn(
                user_id="owner-1",
                character_id="char-1",
                user_message="Assignment submit pannanum.",
                assistant_reply="Finish soon!",
            )
            items = memory_service.get_memory_fact_items("owner-1", "char-1")
            self.assertEqual(len(items), 1)
            fact_id = items[0]["id"]

            # Another user cannot edit or delete owner-1's fact
            self.assertIsNone(
                memory_service.update_companion_fact(
                    "other-user", "char-1", fact_id, "Preparing for final exams"
                )
            )
            self.assertFalse(
                memory_service.delete_companion_fact("other-user", "char-1", fact_id)
            )

            # Owner edit promotes source to user_edited, tier to long_term, clears expires_at
            updated = memory_service.update_companion_fact(
                "owner-1", "char-1", fact_id, "Preparing for semester final exams"
            )
            self.assertIsNotNone(updated)
            self.assertEqual(updated["fact_text"], "Preparing for semester final exams")
            self.assertEqual(updated["source"], "user_edited")
            self.assertEqual(updated["tier"], "long_term")
            self.assertIsNone(updated["expires_at"])

            self.assertTrue(
                memory_service.delete_companion_fact("owner-1", "char-1", fact_id)
            )
            self.assertEqual(
                memory_service.get_memory_fact_items("owner-1", "char-1"), []
            )

    # ------------------------------------------------------------------
    # Category E: Concurrency & Per-Companion Isolation
    # ------------------------------------------------------------------

    def test_concurrent_turns_across_same_and_separate_companions(self):
        errors = []
        barrier = threading.Barrier(6)

        def worker(user_id, character_id, iterations):
            try:
                barrier.wait(timeout=5)
                for idx in range(iterations):
                    sport = ["cricket", "football", "chess", "badminton"][idx % 4]
                    memory_service.record_conversation_turn(
                        user_id=user_id,
                        character_id=character_id,
                        user_message=f"My favorite sport is {sport}.",
                        assistant_reply=f"Got {sport}!",
                    )
                    memory_service.get_memory_facts(user_id, character_id)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        with patch.object(memory_service, "DB_PATH", self.db_path):
            threads = [
                threading.Thread(target=worker, args=("u1", "c1", 8)),
                threading.Thread(target=worker, args=("u1", "c1", 8)),
                threading.Thread(target=worker, args=("u1", "c1", 8)),
                threading.Thread(target=worker, args=("u1", "c2", 6)),
                threading.Thread(target=worker, args=("u2", "c1", 6)),
                threading.Thread(target=worker, args=("u2", "c2", 6)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

            self.assertEqual(errors, [])

            # Exactly one favorite:sport fact per (user, character) scope — no duplicates, no leaks
            for uid, cid in [("u1", "c1"), ("u1", "c2"), ("u2", "c1"), ("u2", "c2")]:
                items = memory_service.get_memory_fact_items(uid, cid)
                keys = [item["fact_key"] for item in items]
                self.assertEqual(keys.count("favorite:sport"), 1)
                self.assertEqual(len(keys), len(set(keys)))

            snap_u1_c1 = memory_service.get_companion_memory_snapshot("u1", "c1")
            snap_u2_c1 = memory_service.get_companion_memory_snapshot("u2", "c1")
            self.assertEqual(len(snap_u1_c1["fact_items"]), 1)
            self.assertEqual(len(snap_u2_c1["fact_items"]), 1)
            self.assertLessEqual(
                len(snap_u1_c1["messages"]),
                memory_service.MAX_STORED_MESSAGES_PER_COMPANION,
            )


if __name__ == "__main__":
    unittest.main()

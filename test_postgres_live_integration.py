"""
ASTERIA — Phase 2.3 Step 2 & Step 4: Hardened PostgreSQL 18 Integration Test Runner (Scope 1)

Targets ONLY an explicitly verified disposable non-production PostgreSQL branch via Linux/CI.
Does NOT import backend.main and does NOT touch local backend/storage/ SQLite or JSON data.

Mandatory Safety Gates (fail closed for live tests):
1. ASTERIA_LIVE_PG_INTEGRATION_TEST=true
2. ASTERIA_CONFIRM_DISPOSABLE_TEST_DB=true
3. NEON_DEV_DATABASE_URL set (never falls back to DATABASE_URL)
4. NEON_DEV_EXPECTED_ENDPOINT and NEON_DEV_EXPECTED_DATABASE explicitly specified and matching
   the normalized target of NEON_DEV_DATABASE_URL (after stripping '-pooler' suffix)
5. Normalized target host must differ from any configured DATABASE_URL host (even across pooled/direct URLs)
6. Rejects protected branch labels (prod/production/main/master) and ASTERIA_ENV=production.
   Note: Caller-supplied branch env vars are defensive hints only and NEVER prove disposability alone.
7. Live pre-DDL check verifies SELECT current_database() and server identity before any DDL or migration.
"""

import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import tempfile
import time
import unittest
from typing import Any, Optional
from urllib.parse import urlsplit
import uuid
import warnings

BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR / "backend"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


_PROTECTED_BRANCH_TOKENS = frozenset({"prod", "production", "main", "master"})
_LOCALHOST_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_MISSING = object()
_SQLITE_AND_PG_MAX_SIGNED_INT64 = (1 << 63) - 1


def normalize_pg_host(host: Optional[str]) -> str:
    """Normalizes a PostgreSQL hostname and strips Neon's '-pooler' first-label suffix."""
    clean = (host or "").strip().lower().rstrip(".")
    if not clean:
        return ""
    parts = clean.split(".")
    if parts[0].endswith("-pooler") and len(parts[0]) > len("-pooler"):
        parts[0] = parts[0][: -len("-pooler")]
    return ".".join(parts)


def extract_pg_target_identity(url: str) -> tuple[str, str]:
    """
    Parses a PostgreSQL URL into (normalized_host, database_name) without exposing credentials.
    Raises RuntimeError if URL scheme, host, or database name is missing/invalid.
    """
    try:
        parsed = urlsplit((url or "").strip())
    except Exception as exc:
        raise RuntimeError("PostgreSQL connection URL could not be parsed.") from exc

    if (parsed.scheme or "").lower() not in {"postgresql", "postgres"}:
        raise RuntimeError("PostgreSQL connection URL must use the 'postgresql://' or 'postgres://' scheme.")

    norm_host = normalize_pg_host(parsed.hostname)
    if not norm_host:
        raise RuntimeError("PostgreSQL connection URL must include a valid hostname.")

    db_name = (parsed.path or "").lstrip("/").strip()
    if not db_name or "/" in db_name:
        raise RuntimeError("PostgreSQL connection URL must include a valid single database name.")

    return norm_host, db_name


def _redact_url_text(message: str) -> str:
    return re.sub(
        r"postgres(?:ql)?://[^\s'\"]+",
        "[REDACTED_POSTGRES_URL]",
        str(message),
        flags=re.IGNORECASE,
    )


def _generate_unique_bigint_id(slot: int = 0) -> int:
    """Generates a unique positive BIGINT primary key safe for PostgreSQL BIGINT and SQLite INTEGER."""
    # Timestamp in milliseconds (~1.8e12) * 65536 (~1.2e17) fits comfortably below INT64 max (9.22e18).
    ms = time.time_ns() // 1_000_000
    candidate = ms * 65536 + (int(slot) * 16384) + secrets.randbelow(16384)
    if candidate <= 0 or candidate > _SQLITE_AND_PG_MAX_SIGNED_INT64:
        raise RuntimeError("Generated migration primary key exceeded signed 64-bit integer bounds.")
    return candidate


def validate_live_pg_safety_gates(env: dict[str, str] | None = None) -> tuple[bool, str, str]:
    """
    Pure, side-effect-free validation of mandatory safety gates before any live PostgreSQL operation.
    Returns (is_enabled, dev_database_url, reason_if_disabled).
    Raises RuntimeError (fail closed) if live mode is enabled without verified non-production safeguards.
    """
    environ = os.environ if env is None else env
    live_flag = (environ.get("ASTERIA_LIVE_PG_INTEGRATION_TEST") or "").strip().lower()
    if live_flag != "true":
        return False, "", "ASTERIA_LIVE_PG_INTEGRATION_TEST is not set to 'true'."

    app_env = (environ.get("ASTERIA_ENV") or "").strip().lower()
    if app_env == "production":
        raise RuntimeError(
            "Refusing live PostgreSQL integration tests while ASTERIA_ENV=production."
        )

    confirm_flag = (environ.get("ASTERIA_CONFIRM_DISPOSABLE_TEST_DB") or "").strip().lower()
    if confirm_flag != "true":
        raise RuntimeError(
            "Refusing live PostgreSQL integration tests: ASTERIA_CONFIRM_DISPOSABLE_TEST_DB must be 'true'."
        )

    dev_url = (environ.get("NEON_DEV_DATABASE_URL") or "").strip()
    if not dev_url:
        raise RuntimeError(
            "Refusing live PostgreSQL integration tests: NEON_DEV_DATABASE_URL is required (never falls back to DATABASE_URL)."
        )

    dev_norm_host, dev_db_name = extract_pg_target_identity(dev_url)

    raw_expected_endpoint = (environ.get("NEON_DEV_EXPECTED_ENDPOINT") or "").strip()
    raw_expected_db = (environ.get("NEON_DEV_EXPECTED_DATABASE") or "").strip()
    if not raw_expected_endpoint or not raw_expected_db:
        raise RuntimeError(
            "Refusing live PostgreSQL integration tests: NEON_DEV_EXPECTED_ENDPOINT and "
            "NEON_DEV_EXPECTED_DATABASE must both be set explicitly to verify disposable target identity."
        )

    expected_norm_host = normalize_pg_host(raw_expected_endpoint)
    if not expected_norm_host:
        raise RuntimeError("NEON_DEV_EXPECTED_ENDPOINT is invalid.")

    if dev_norm_host != expected_norm_host or dev_db_name != raw_expected_db:
        raise RuntimeError(
            "Refusing live PostgreSQL integration tests: NEON_DEV_DATABASE_URL target "
            f"({dev_norm_host}/{dev_db_name}) does not match explicit expected disposable identity "
            f"({expected_norm_host}/{raw_expected_db})."
        )

    prod_url = (environ.get("DATABASE_URL") or "").strip()
    if prod_url:
        if prod_url == dev_url:
            raise RuntimeError(
                "Refusing live PostgreSQL integration tests: NEON_DEV_DATABASE_URL matches DATABASE_URL."
            )
        try:
            prod_norm_host, prod_db_name = extract_pg_target_identity(prod_url)
        except RuntimeError:
            prod_norm_host, prod_db_name = "", ""
        if prod_norm_host and prod_norm_host == dev_norm_host:
            raise RuntimeError(
                "Refusing live PostgreSQL integration tests: NEON_DEV_DATABASE_URL normalized endpoint "
                f"'{dev_norm_host}' matches DATABASE_URL normalized endpoint (db='{prod_db_name}')."
            )

    # Branch env hints are checked defensively, though a branch label alone never proves disposability.
    branch_hint = (
        environ.get("NEON_DEV_BRANCH")
        or environ.get("NEON_BRANCH")
        or ""
    ).strip().lower()
    if branch_hint:
        branch_tokens = [tok for tok in re.split(r"[-_/.:\s]+", branch_hint) if tok]
        if branch_hint in _PROTECTED_BRANCH_TOKENS or any(
            tok in _PROTECTED_BRANCH_TOKENS for tok in branch_tokens
        ):
            raise RuntimeError(
                f"Refusing live PostgreSQL integration tests against protected branch hint '{branch_hint}'."
            )

    return True, dev_url, "OK"


def verify_connected_target_identity(
    conn: Any,
    expected_endpoint: str,
    expected_database: str,
) -> dict[str, Any]:
    """
    Verifies live PostgreSQL server database & network identity BEFORE any DDL or migration runs.
    Fails closed if expected identity cannot be confirmed.
    """
    expected_norm_host = normalize_pg_host(expected_endpoint)
    clean_expected_db = (expected_database or "").strip()
    if not expected_norm_host or not clean_expected_db:
        raise RuntimeError("Cannot verify live PostgreSQL identity without expected endpoint and database.")

    with conn.cursor() as cur:
        cur.execute(
            "SELECT current_database() AS db_name, "
            "COALESCE(inet_server_addr()::text, '') AS server_addr, "
            "inet_server_port() AS server_port, "
            "version() AS pg_version;"
        )
        row = cur.fetchone()

    if not row:
        raise RuntimeError("Fail-closed identity check failed: PostgreSQL returned no server identity row.")

    actual_db = str(row["db_name"] if isinstance(row, dict) else row[0] or "").strip()
    server_addr = str(row["server_addr"] if isinstance(row, dict) else row[1] or "").strip()
    server_port = row["server_port"] if isinstance(row, dict) else row[2]
    pg_version = str(row["pg_version"] if isinstance(row, dict) else row[3] or "").strip()

    if actual_db != clean_expected_db:
        raise RuntimeError(
            f"Fail-closed identity mismatch: current_database()='{actual_db}' != expected '{clean_expected_db}'."
        )

    if "postgresql" not in pg_version.lower():
        raise RuntimeError("Fail-closed identity check failed: server version did not identify as PostgreSQL.")

    if expected_norm_host not in _LOCALHOST_NAMES:
        if not server_addr:
            raise RuntimeError(
                "Fail-closed identity check failed: expected remote endpoint has empty inet_server_addr()."
            )
        bare_addr = server_addr.split("/", 1)[0].strip().lower()
        if bare_addr in _LOCALHOST_NAMES or bare_addr.startswith("127."):
            raise RuntimeError(
                "Fail-closed identity mismatch: expected remote endpoint resolved to a loopback server address."
            )

    return {
        "database": actual_db,
        "normalized_endpoint": expected_norm_host,
        "server_addr": server_addr,
        "server_port": server_port,
        "pg_version": pg_version.split(",", 1)[0],
    }


_LIVE_ENABLED = False
_LIVE_SKIP_REASON = "ASTERIA_LIVE_PG_INTEGRATION_TEST is not set to 'true'."

if (os.environ.get("ASTERIA_LIVE_PG_INTEGRATION_TEST") or "").strip().lower() == "true":
    # Pure gate validation only (does not mutate os.environ or dotenv at import time).
    _LIVE_ENABLED, _, _LIVE_SKIP_REASON = validate_live_pg_safety_gates(os.environ)


class TestLivePgSafetyGatesUnit(unittest.TestCase):
    """Offline safety-gate and identity-helper unit tests (always runnable without Neon)."""

    def test_disabled_unless_flag_is_true(self):
        enabled, url, _ = validate_live_pg_safety_gates({})
        self.assertFalse(enabled)
        self.assertEqual(url, "")

    def test_rejects_missing_confirmation(self):
        with self.assertRaises(RuntimeError) as ctx:
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "NEON_DEV_DATABASE_URL": "postgresql://dev:pass@ep-dev.neon.tech/neondb?sslmode=require",
                    "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev.neon.tech",
                    "NEON_DEV_EXPECTED_DATABASE": "neondb",
                }
            )
        self.assertIn("ASTERIA_CONFIRM_DISPOSABLE_TEST_DB", str(ctx.exception))

    def test_never_falls_back_to_database_url(self):
        with self.assertRaises(RuntimeError) as ctx:
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                    "DATABASE_URL": "postgresql://prod:secret@ep-prod.neon.tech/neondb?sslmode=require",
                    "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev.neon.tech",
                    "NEON_DEV_EXPECTED_DATABASE": "neondb",
                }
            )
        self.assertIn("NEON_DEV_DATABASE_URL", str(ctx.exception))
        self.assertNotIn("secret", str(ctx.exception))

    def test_rejects_missing_or_mismatched_expected_identity(self):
        dev_url = "postgresql://u:secret@ep-dev-123-pooler.ap-southeast-1.aws.neon.tech/neondb_test?sslmode=require"
        with self.assertRaises(RuntimeError) as missing_ctx:
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                    "NEON_DEV_DATABASE_URL": dev_url,
                    "NEON_DEV_BRANCH": "dev/test",
                }
            )
        self.assertIn("NEON_DEV_EXPECTED_ENDPOINT", str(missing_ctx.exception))

        with self.assertRaises(RuntimeError) as wrong_db_ctx:
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                    "NEON_DEV_DATABASE_URL": dev_url,
                    "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev-123.ap-southeast-1.aws.neon.tech",
                    "NEON_DEV_EXPECTED_DATABASE": "other_db",
                }
            )
        self.assertNotIn("secret", str(wrong_db_ctx.exception))
        self.assertIn("does not match", str(wrong_db_ctx.exception))

    def test_rejects_matching_database_url_across_pooler_and_query_variants(self):
        prod_pooled = "postgresql://prod_user:pw1@ep-prod-999-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require"
        dev_direct_same_endpoint = "postgresql://dev_user:pw2@ep-prod-999.us-east-1.aws.neon.tech/neondb_dev?channel_binding=require"
        with self.assertRaises(RuntimeError) as ctx:
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                    "DATABASE_URL": prod_pooled,
                    "NEON_DEV_DATABASE_URL": dev_direct_same_endpoint,
                    "NEON_DEV_EXPECTED_ENDPOINT": "ep-prod-999.us-east-1.aws.neon.tech",
                    "NEON_DEV_EXPECTED_DATABASE": "neondb_dev",
                }
            )
        self.assertIn("normalized endpoint", str(ctx.exception))
        self.assertNotIn("pw1", str(ctx.exception))
        self.assertNotIn("pw2", str(ctx.exception))

    def test_rejects_protected_branch_hints_and_production_env(self):
        dev_url = "postgresql://u:p@ep-dev.neon.tech/neondb?sslmode=require"
        for branch_name in ("production", "main", "prod-backup", "master"):
            with self.assertRaises(RuntimeError):
                validate_live_pg_safety_gates(
                    {
                        "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                        "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                        "NEON_DEV_DATABASE_URL": dev_url,
                        "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev.neon.tech",
                        "NEON_DEV_EXPECTED_DATABASE": "neondb",
                        "NEON_BRANCH": branch_name,
                    }
                )
        with self.assertRaises(RuntimeError):
            validate_live_pg_safety_gates(
                {
                    "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                    "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                    "NEON_DEV_DATABASE_URL": dev_url,
                    "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev.neon.tech",
                    "NEON_DEV_EXPECTED_DATABASE": "neondb",
                    "ASTERIA_ENV": "production",
                }
            )

    def test_accepts_explicit_disposable_dev_branch_config_and_pooler_normalization(self):
        self.assertEqual(
            normalize_pg_host("EP-DEV-42-POOLER.us-east-2.aws.neon.tech"),
            "ep-dev-42.us-east-2.aws.neon.tech",
        )
        self.assertEqual(
            normalize_pg_host("ep-dev-42.us-east-2.aws.neon.tech"),
            "ep-dev-42.us-east-2.aws.neon.tech",
        )
        dev_url = "postgresql://u:p@ep-dev-42-pooler.us-east-2.aws.neon.tech/neondb?sslmode=require"
        enabled, resolved_url, reason = validate_live_pg_safety_gates(
            {
                "ASTERIA_LIVE_PG_INTEGRATION_TEST": "true",
                "ASTERIA_CONFIRM_DISPOSABLE_TEST_DB": "true",
                "DATABASE_URL": "postgresql://u:p@ep-prod-1.us-east-2.aws.neon.tech/neondb?sslmode=require",
                "NEON_DEV_DATABASE_URL": dev_url,
                "NEON_DEV_EXPECTED_ENDPOINT": "ep-dev-42.us-east-2.aws.neon.tech",
                "NEON_DEV_EXPECTED_DATABASE": "neondb",
                "NEON_DEV_BRANCH": "dev/pg-integration-test",
                "ASTERIA_ENV": "test",
            }
        )
        self.assertTrue(enabled)
        self.assertEqual(resolved_url, dev_url)
        self.assertEqual(reason, "OK")

    def test_verify_connected_target_identity_fail_closed(self):
        class _FakeCursor:
            def __init__(self, row):
                self._row = row

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, _sql):
                return None

            def fetchone(self):
                return self._row

        class _FakeConn:
            def __init__(self, row):
                self._row = row

            def cursor(self):
                return _FakeCursor(self._row)

        good = verify_connected_target_identity(
            _FakeConn(
                {
                    "db_name": "neondb_dev",
                    "server_addr": "52.20.10.5/32",
                    "server_port": 5432,
                    "pg_version": "PostgreSQL 18.0 on x86_64-pc-linux-gnu",
                }
            ),
            expected_endpoint="ep-dev-42-pooler.us-east-2.aws.neon.tech",
            expected_database="neondb_dev",
        )
        self.assertEqual(good["database"], "neondb_dev")

        # Wrong current_database() fails closed
        with self.assertRaises(RuntimeError):
            verify_connected_target_identity(
                _FakeConn(
                    {
                        "db_name": "neondb",
                        "server_addr": "52.20.10.5/32",
                        "server_port": 5432,
                        "pg_version": "PostgreSQL 18.0",
                    }
                ),
                expected_endpoint="ep-dev-42.us-east-2.aws.neon.tech",
                expected_database="neondb_dev",
            )

        # Remote endpoint unexpectedly routed to loopback fails closed
        with self.assertRaises(RuntimeError):
            verify_connected_target_identity(
                _FakeConn(
                    {
                        "db_name": "neondb_dev",
                        "server_addr": "127.0.0.1/32",
                        "server_port": 5432,
                        "pg_version": "PostgreSQL 18.0",
                    }
                ),
                expected_endpoint="ep-dev-42.us-east-2.aws.neon.tech",
                expected_database="neondb_dev",
            )

        # Remote endpoint without inet_server_addr fails closed
        with self.assertRaises(RuntimeError):
            verify_connected_target_identity(
                _FakeConn(
                    {
                        "db_name": "neondb_dev",
                        "server_addr": "",
                        "server_port": None,
                        "pg_version": "PostgreSQL 18.0",
                    }
                ),
                expected_endpoint="ep-dev-42.us-east-2.aws.neon.tech",
                expected_database="neondb_dev",
            )

    def test_unique_per_run_migration_pk_generation(self):
        id_a = _generate_unique_bigint_id(0)
        id_b = _generate_unique_bigint_id(1)
        self.assertGreater(id_a, 1_000_000)
        self.assertNotEqual(id_a, id_b)
        self.assertLessEqual(id_a, _SQLITE_AND_PG_MAX_SIGNED_INT64)
        self.assertLessEqual(id_b, _SQLITE_AND_PG_MAX_SIGNED_INT64)

    def test_restore_env_and_dotenv_and_sanitized_cleanup_warning(self):
        class _FakeDotenv:
            def load_dotenv(self):
                return True

        fake_dotenv = _FakeDotenv()
        orig_fn = fake_dotenv.load_dotenv
        temp_key = f"ASTERIA_TEMP_TEST_ENV_{uuid.uuid4().hex[:8]}"
        orig_env = {temp_key: _MISSING, "ASTERIA_ENV": os.environ.get("ASTERIA_ENV", _MISSING)}
        try:
            fake_dotenv.load_dotenv = lambda *args, **kwargs: False
            os.environ[temp_key] = "temporary-value"
            os.environ["ASTERIA_ENV"] = "test"
        finally:
            TestLivePostgres18Integration._restore_env_and_dotenv(fake_dotenv, orig_fn, orig_env)

        self.assertIs(fake_dotenv.load_dotenv, orig_fn)
        self.assertNotIn(temp_key, os.environ)
        if orig_env["ASTERIA_ENV"] is _MISSING:
            self.assertNotIn("ASTERIA_ENV", os.environ)
        else:
            self.assertEqual(os.environ["ASTERIA_ENV"], orig_env["ASTERIA_ENV"])

        class _FailingDB:
            @staticmethod
            def pg_transaction(**_kwargs):
                raise RuntimeError("boom connecting to postgresql://user:supersecret@ep-x.neon.tech/neondb")

        prev_db = getattr(TestLivePostgres18Integration, "database", None)
        prev_ids = getattr(TestLivePostgres18Integration, "created_user_ids", set())
        try:
            TestLivePostgres18Integration.database = _FailingDB()
            TestLivePostgres18Integration.created_user_ids = {"usr_temp_diag"}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                TestLivePostgres18Integration._cleanup_live_database_rows()
            self.assertEqual(len(caught), 1)
            msg = str(caught[0].message)
            self.assertIn("[REDACTED_POSTGRES_URL]", msg)
            self.assertNotIn("supersecret", msg)
        finally:
            TestLivePostgres18Integration.database = prev_db
            TestLivePostgres18Integration.created_user_ids = prev_ids


@unittest.skipUnless(_LIVE_ENABLED, _LIVE_SKIP_REASON)
class TestLivePostgres18Integration(unittest.TestCase):
    """Real PostgreSQL 18 integration tests across persistence services and migrator."""

    created_user_ids: set[str]
    created_char_ids: set[str]
    created_message_ids: set[int]
    created_fact_ids: set[int]
    created_consent_ids: set[str]
    created_concept_ids: set[str]
    created_usage_ids: set[str]

    @classmethod
    def _restore_env_and_dotenv(cls, dotenv_mod: Any, orig_load_dotenv: Any, orig_env: dict[str, Any]) -> None:
        dotenv_mod.load_dotenv = orig_load_dotenv
        for key, prev_val in orig_env.items():
            if prev_val is _MISSING:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(prev_val)

    @classmethod
    def _cleanup_temp_dir(cls) -> None:
        temp_dir = getattr(cls, "_temp_dir", None)
        if temp_dir is not None:
            try:
                temp_dir.cleanup()
            except Exception as exc:
                warnings.warn(f"[PG Integration Cleanup] TemporaryDirectory cleanup warning: {_redact_url_text(str(exc))}")

    @classmethod
    def _restore_module_paths(cls) -> None:
        orig = getattr(cls, "_orig_paths", None)
        if not orig:
            return
        ss = getattr(cls, "storage_service", None)
        if ss is not None:
            ss.STORAGE_DIR = orig["STORAGE_DIR"]
            ss.UPLOADS_DIR = orig["UPLOADS_DIR"]
            ss.MODELS_DIR = orig["MODELS_DIR"]
            ss.CONCEPTS_DIR = orig["CONCEPTS_DIR"]
            ss.CHARACTERS_FILE = orig["CHARACTERS_FILE"]
            ss.CONSENT_FILE = orig["CONSENT_FILE"]
            ss.CONCEPT_RECORDS_FILE = orig["CONCEPT_RECORDS_FILE"]
            ss.GPU_USAGE_FILE = orig["GPU_USAGE_FILE"]
        auth_db_mod = getattr(cls, "auth_db", None)
        if auth_db_mod is not None:
            auth_db_mod.DB_PATH = orig["AUTH_DB_PATH"]
            auth_db_mod.USERS_JSON_PATH = orig["AUTH_USERS_JSON"]
        ident_mod = getattr(cls, "two_character_identity", None)
        if ident_mod is not None:
            ident_mod.PREFS_FILE = orig["PREFS_FILE"]
        mem_mod = getattr(cls, "memory_service", None)
        if mem_mod is not None:
            mem_mod.DB_PATH = orig["MEM_DB_PATH"]

    @classmethod
    def _cleanup_pool_safe(cls) -> None:
        db_mod = getattr(cls, "database", None)
        if db_mod is not None:
            try:
                db_mod.close_database_pool()
            except Exception as exc:
                warnings.warn(f"[PG Integration Cleanup] Pool close warning: {_redact_url_text(str(exc))}")

    @classmethod
    def _cleanup_live_database_rows(cls) -> None:
        has_tracked = any(
            (
                getattr(cls, "created_user_ids", set()),
                getattr(cls, "created_char_ids", set()),
                getattr(cls, "created_message_ids", set()),
                getattr(cls, "created_fact_ids", set()),
                getattr(cls, "created_consent_ids", set()),
                getattr(cls, "created_concept_ids", set()),
                getattr(cls, "created_usage_ids", set()),
            )
        )
        if not has_tracked:
            return
        db_mod = getattr(cls, "database", None)
        cfg_mod = getattr(cls, "config", None)
        if db_mod is None:
            return

        def _sanitize(msg: str) -> str:
            text = cfg_mod.sanitize_sensitive_text(msg) if cfg_mod is not None else msg
            return _redact_url_text(text)

        try:
            with db_mod.pg_transaction(ensure_schema=False) as conn:
                with conn.cursor() as cur:
                    for mid in cls.created_message_ids:
                        cur.execute("DELETE FROM companion_messages WHERE id = %s;", (mid,))
                    for fid in cls.created_fact_ids:
                        cur.execute("DELETE FROM companion_facts WHERE id = %s;", (fid,))
                    for uid in cls.created_user_ids:
                        cur.execute("DELETE FROM companion_messages WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM companion_facts WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM identity_preferences WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM characters WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM consent_records WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM concepts WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM gpu_usage WHERE user_id = %s;", (uid,))
                        cur.execute("DELETE FROM users WHERE id = %s;", (uid,))
                    for cid in cls.created_char_ids:
                        cur.execute("DELETE FROM companion_messages WHERE character_id = %s;", (cid,))
                        cur.execute("DELETE FROM companion_facts WHERE character_id = %s;", (cid,))
                        cur.execute("DELETE FROM characters WHERE id = %s;", (cid,))
                    for cstid in cls.created_consent_ids:
                        cur.execute("DELETE FROM consent_records WHERE consent_id = %s;", (cstid,))
                    for conid in cls.created_concept_ids:
                        cur.execute("DELETE FROM concepts WHERE concept_id = %s;", (conid,))
                    for usgid in cls.created_usage_ids:
                        cur.execute("DELETE FROM gpu_usage WHERE usage_id = %s;", (usgid,))
        except Exception as exc:
            warnings.warn(
                f"[PG Integration Cleanup] Failed to remove all synthetic PostgreSQL rows: {_sanitize(str(exc))}"
            )

    @classmethod
    def setUpClass(cls):
        # 1. Fail closed before mutating any state or loading backend modules.
        enabled, dev_pg_url, skip_reason = validate_live_pg_safety_gates(os.environ)
        if not enabled:
            raise unittest.SkipTest(skip_reason)

        if "backend.main" in sys.modules:
            raise RuntimeError("Live integration runner must not run alongside imported backend.main.")
        if "services.config" in sys.modules:
            raise RuntimeError(
                "services.config was already imported before TestLivePostgres18Integration.setUpClass; "
                "run live PostgreSQL integration tests in an isolated Python process so backend/.env cannot pre-load."
            )

        cls.created_user_ids = set()
        cls.created_char_ids = set()
        cls.created_message_ids = set()
        cls.created_fact_ids = set()
        cls.created_consent_ids = set()
        cls.created_concept_ids = set()
        cls.created_usage_ids = set()

        # 2. Isolate dotenv and environment variables, registering LIFO restoration BEFORE mutating them.
        import dotenv

        orig_load_dotenv = dotenv.load_dotenv
        managed_env_keys = (
            "DATABASE_URL",
            "ASTERIA_ENV",
            "DB_SSLMODE",
            "DISABLE_DEMO_SEED_USER",
            "JWT_SECRET",
            "REQUIRE_JWT_SECRET",
        )
        orig_env = {k: os.environ.get(k, _MISSING) for k in managed_env_keys}
        cls.addClassCleanup(cls._restore_env_and_dotenv, dotenv, orig_load_dotenv, orig_env)

        dotenv.load_dotenv = lambda *args, **kwargs: False  # type: ignore[assignment]
        os.environ["DATABASE_URL"] = dev_pg_url
        os.environ["ASTERIA_ENV"] = "test"
        os.environ["DB_SSLMODE"] = "require"
        os.environ["DISABLE_DEMO_SEED_USER"] = "true"
        if not os.environ.get("JWT_SECRET"):
            os.environ["JWT_SECRET"] = secrets.token_urlsafe(48)

        # 3. Create temp directory and immediately register cleanup.
        cls.run_id = uuid.uuid4().hex[:10]
        cls._temp_dir = tempfile.TemporaryDirectory()
        cls._temp_path = Path(cls._temp_dir.name)
        cls.addClassCleanup(cls._cleanup_temp_dir)

        # 4. Import persistence modules (never backend.main) and register pool cleanup immediately.
        from services import (
            auth_db,
            companion_templates,
            config,
            database,
            memory_service,
            storage_service,
            two_character_identity,
        )
        import migrate_to_postgres

        cls.auth_db = auth_db
        cls.companion_templates = companion_templates
        cls.config = config
        cls.database = database
        cls.memory_service = memory_service
        cls.storage_service = storage_service
        cls.two_character_identity = two_character_identity
        cls.migrate_to_postgres = migrate_to_postgres
        cls.addClassCleanup(cls._cleanup_pool_safe)

        # 5. Snapshot and redirect all local storage paths inside TemporaryDirectory, registering restore BEFORE mutation.
        cls._orig_paths = {
            "STORAGE_DIR": storage_service.STORAGE_DIR,
            "UPLOADS_DIR": storage_service.UPLOADS_DIR,
            "MODELS_DIR": storage_service.MODELS_DIR,
            "CONCEPTS_DIR": storage_service.CONCEPTS_DIR,
            "CHARACTERS_FILE": storage_service.CHARACTERS_FILE,
            "CONSENT_FILE": storage_service.CONSENT_FILE,
            "CONCEPT_RECORDS_FILE": storage_service.CONCEPT_RECORDS_FILE,
            "GPU_USAGE_FILE": storage_service.GPU_USAGE_FILE,
            "AUTH_DB_PATH": auth_db.DB_PATH,
            "AUTH_USERS_JSON": auth_db.USERS_JSON_PATH,
            "PREFS_FILE": two_character_identity.PREFS_FILE,
            "MEM_DB_PATH": memory_service.DB_PATH,
        }
        cls.addClassCleanup(cls._restore_module_paths)

        storage_service.STORAGE_DIR = cls._temp_path
        storage_service.UPLOADS_DIR = cls._temp_path / "uploads"
        storage_service.MODELS_DIR = cls._temp_path / "models"
        storage_service.CONCEPTS_DIR = cls._temp_path / "concepts"
        storage_service.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        storage_service.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        storage_service.CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
        storage_service.CHARACTERS_FILE = cls._temp_path / "characters.json"
        storage_service.CONSENT_FILE = cls._temp_path / "consent_records.json"
        storage_service.CONCEPT_RECORDS_FILE = cls._temp_path / "concepts.json"
        storage_service.GPU_USAGE_FILE = cls._temp_path / "gpu_usage.json"
        auth_db.DB_PATH = cls._temp_path / "asteria.db"
        auth_db.USERS_JSON_PATH = cls._temp_path / "users.json"
        two_character_identity.PREFS_FILE = cls._temp_path / "user_identity_preferences.json"
        memory_service.DB_PATH = cls._temp_path / "asteria_memory.db"

        # 6. Register live DB row cleanup last so LIFO runs it FIRST (while pool & DATABASE_URL are still active).
        cls.addClassCleanup(cls._cleanup_live_database_rows)

        assert "backend.main" not in sys.modules, "Live integration runner must not import backend.main."
        assert config.is_postgres_configured() is True
        assert database.is_postgres_driver_available() is True

        # 7. Verify live PostgreSQL database & endpoint identity BEFORE any schema DDL or migration runs.
        expected_endpoint = os.environ["NEON_DEV_EXPECTED_ENDPOINT"]
        expected_database = os.environ["NEON_DEV_EXPECTED_DATABASE"]
        with database.pg_connection(ensure_schema=False) as conn:
            cls.verified_server_identity = verify_connected_target_identity(
                conn,
                expected_endpoint=expected_endpoint,
                expected_database=expected_database,
            )

    def test_01_schema_creation_and_idempotency(self):
        with self.database.pg_transaction(ensure_schema=False) as conn:
            self.database.ensure_postgres_schema(conn)
            # Re-run schema creation to verify idempotency.
            self.database.ensure_postgres_schema(conn)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema();"
                )
                tables = {r["table_name"] for r in cur.fetchall()}
                for expected in (
                    "users",
                    "companion_messages",
                    "companion_facts",
                    "characters",
                    "consent_records",
                    "concepts",
                    "gpu_usage",
                    "identity_preferences",
                ):
                    self.assertIn(expected, tables)

                cur.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema() AND indexname = 'idx_users_lower_email';"
                )
                self.assertIsNotNone(cur.fetchone())

    def test_02_auth_crud_and_case_insensitive_email_uniqueness(self):
        email_mixed = f"Alice_{self.run_id}@Example.Test"
        email_lower = email_mixed.lower()
        created = self.auth_db.create_user("Alice PG", email_mixed, "PgStrongPass123!")
        self.created_user_ids.add(created["id"])
        self.assertEqual(created["email"], email_lower)
        self.assertFalse(self.auth_db.USERS_JSON_PATH.exists())

        by_id = self.auth_db.get_user_by_id(created["id"])
        self.assertIsNotNone(by_id)
        self.assertEqual(by_id["name"], "Alice PG")

        by_email = self.auth_db.get_user_by_email(email_mixed)
        self.assertIsNotNone(by_email)
        self.assertEqual(by_email["id"], created["id"])

        authed = self.auth_db.authenticate_user(email_mixed, "PgStrongPass123!")
        self.assertIsNotNone(authed)
        self.assertIsNone(self.auth_db.authenticate_user(email_lower, "WrongPass"))

        # App-level duplicate check
        with self.assertRaises(ValueError):
            self.auth_db.create_user("Alice Dup", email_mixed, "AnotherPass123!")

        # Database-level unique index idx_users_lower_email enforcement via savepoint rollback
        dup_id = f"usr_dup_{self.run_id}"
        self.created_user_ids.add(dup_id)
        with self.database.pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute("SAVEPOINT sp_lower_email;")
                caught_unique = False
                try:
                    cur.execute(
                        """
                        INSERT INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, 'Member', 'email', '2026-01-01', '2026-01-01');
                        """,
                        (dup_id, "Dup Raw", f"ALICE_{self.run_id}@EXAMPLE.TEST", "raw_hash"),
                    )
                except Exception as exc:
                    caught_unique = getattr(exc, "sqlstate", None) == "23505"
                    cur.execute("ROLLBACK TO SAVEPOINT sp_lower_email;")
                self.assertTrue(caught_unique, "idx_users_lower_email should raise PostgreSQL 23505")

    def test_03_companion_messages_and_tiered_memory(self):
        uid = f"usr_mem_{self.run_id}"
        saved_cid = f"char_mem_{self.run_id}"
        two_cid = "__two_character__:female_friend"
        self.created_user_ids.add(uid)
        self.created_char_ids.add(saved_cid)

        self.memory_service.record_conversation_turn(
            uid,
            saved_cid,
            "My favorite color is teal. I have an exam tomorrow.",
            "Teal is lovely! Good luck on your exam.",
            language="English",
            expression="happy",
        )
        self.memory_service.record_conversation_turn(
            uid,
            two_cid,
            "I enjoy filter coffee.",
            "Filter coffee is awesome!",
            language="English",
            expression="warm",
        )

        msgs = self.memory_service.get_recent_messages(uid, saved_cid)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertEqual(msgs[1]["role"], "assistant")

        items = self.memory_service.get_memory_fact_items(uid, saved_cid)
        tiers = {it["tier"] for it in items}
        self.assertIn("long_term", tiers)
        self.assertIn("short_term", tiers)

        # Short-term TTL expiration pruning when clock advances beyond 7 days
        future_ts = time.time() + (8 * 24 * 3600)
        after_expiry = self.memory_service.get_memory_fact_items(uid, saved_cid, now=future_ts)
        self.assertTrue(all(it["tier"] == "long_term" for it in after_expiry))
        self.assertGreaterEqual(len(after_expiry), 1)

        # User fact edit promotes to user_edited long_term
        target_fact = after_expiry[0]
        edited = self.memory_service.update_companion_fact(uid, saved_cid, target_fact["id"], "User loves deep teal")
        self.assertIsNotNone(edited)
        self.assertEqual(edited["source"], "user_edited")
        self.assertEqual(edited["tier"], "long_term")
        self.assertIsNone(edited["expires_at"])

        # Delete single fact
        self.assertTrue(self.memory_service.delete_companion_fact(uid, saved_cid, edited["id"]))
        self.assertEqual(self.memory_service.get_memory_fact_items(uid, saved_cid), [])

        # Two-character memory survives saved-companion purge
        self.memory_service.purge_memory_for_deleted_character(two_cid)
        self.assertEqual(len(self.memory_service.get_recent_messages(uid, two_cid)), 2)

        self.memory_service.purge_memory_for_deleted_character(saved_cid)
        self.assertEqual(self.memory_service.get_recent_messages(uid, saved_cid), [])
        self.assertEqual(len(self.memory_service.get_recent_messages(uid, two_cid)), 2)

        cleared = self.memory_service.clear_companion_memory(uid, two_cid)
        self.assertEqual(cleared["messages_deleted"], 2)

    def test_04_two_character_identity_persistence(self):
        uid = f"usr_id_{self.run_id}"
        self.created_user_ids.add(uid)

        pref_male = self.two_character_identity.set_user_identity_preference(uid, "male")
        self.assertTrue(pref_male["configured"])
        self.assertEqual(pref_male["ai_companion"]["template_id"], "female_friend")

        # Update existing preference via ON CONFLICT (user_id) DO UPDATE
        pref_female = self.two_character_identity.set_user_identity_preference(uid, "female")
        self.assertEqual(pref_female["ai_companion"]["template_id"], "male_friend")

        loaded = self.two_character_identity.get_user_identity_preference(uid)
        self.assertEqual(loaded["user_avatar_gender"], "female")
        self.assertEqual(loaded["ai_companion"]["template_id"], "male_friend")

    def test_05_jsonb_and_storage_entities_persistence(self):
        uid = f"usr_st_{self.run_id}"
        self.created_user_ids.add(uid)

        consent_id = self.storage_service.record_consent(
            {
                "user_id": uid,
                "has_permission": True,
                "is_ai_representation_acknowledged": True,
                "no_impersonation_confirmed": True,
                "nested_meta": {"locale": "ta-IN", "tags": ["தமிழ்", "Thanglish"]},
            }
        )
        self.created_consent_ids.add(consent_id)
        loaded_consent = self.storage_service.get_consent_record(consent_id)
        self.assertIsNotNone(loaded_consent)
        self.assertEqual(loaded_consent["nested_meta"]["tags"], ["தமிழ்", "Thanglish"])

        char = self.storage_service.save_character(
            {
                "user_id": uid,
                "name": f"Nila_{self.run_id}",
                "template_id": "female_friend",
                "personality": "Warm & supportive",
                "language": "Thanglish",
                "custom_meta": {"traits": ["friendly", "empathetic"], "level": 2},
            }
        )
        self.created_char_ids.add(char["id"])
        self.assertEqual(char["voice_profile"]["gender_hint"], "female")

        # Verify PostgreSQL stores real JSONB without persisted mutable voice_profile
        with self.database.pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_typeof(payload)::text AS col_type, payload FROM characters WHERE id = %s;",
                    (char["id"],),
                )
                row = cur.fetchone()
                self.assertEqual(row["col_type"], "jsonb")
                self.assertIsInstance(row["payload"], dict)
                self.assertNotIn("voice_profile", row["payload"])
                self.assertEqual(row["payload"]["custom_meta"]["traits"], ["friendly", "empathetic"])

        owned = self.storage_service.get_characters_for_user({"id": uid, "email": f"{uid}@test.local"})
        self.assertEqual(len(owned), 1)
        self.assertEqual(owned[0]["custom_meta"]["level"], 2)

        concept_id = f"con_{self.run_id}"
        self.created_concept_ids.add(concept_id)
        self.storage_service.save_concept_record(
            {
                "concept_id": concept_id,
                "user_id": uid,
                "reference_image_id": f"img_{self.run_id}",
                "generated_filename": f"concept_{self.run_id}.png",
                "updated_at": 12345.5,
                "inferred_regions": ["hair", "outfit"],
            }
        )
        loaded_concept = self.storage_service.get_concept_record(concept_id)
        self.assertEqual(loaded_concept["inferred_regions"], ["hair", "outfit"])
        self.assertEqual(
            self.storage_service.list_concept_records(user_id=uid)[0]["concept_id"],
            concept_id,
        )

        usage = self.storage_service.record_gpu_usage(
            {
                "user_id": uid,
                "job_id": f"job_{self.run_id}",
                "provider_id": "kaggle_free",
                "billing_tier": "free",
                "model_backend": "triposr",
                "duration_seconds": 4.25,
                "outcome": "succeeded",
            }
        )
        self.assertIsNotNone(usage)
        self.created_usage_ids.add(usage["usage_id"])
        gpu_rows = self.storage_service.get_gpu_usage_records(user_id=uid)
        self.assertEqual(len(gpu_rows), 1)
        self.assertEqual(gpu_rows[0]["usage_id"], usage["usage_id"])

        self.assertTrue(self.storage_service.delete_character(char["id"]))
        self.assertIsNone(self.storage_service.get_character_by_id(char["id"]))

    def test_06_migration_dry_run_live_sequence_sync_and_idempotency(self):
        # Ensure schema exists cleanly before migration test
        with self.database.pg_transaction(ensure_schema=False) as conn:
            self.database.ensure_postgres_schema(conn)

        mig_dir = self._temp_path / f"mig_{self.run_id}"
        mig_dir.mkdir(parents=True, exist_ok=True)
        sqlite_path = mig_dir / "asteria.db"

        mig_uid = f"usr_mig_{self.run_id}"
        mig_email = f"mig_{self.run_id}@example.test"
        mig_cid = f"char_mig_{self.run_id}"
        mig_cst = f"cst_mig_{self.run_id}"
        mig_con = f"con_mig_{self.run_id}"
        mig_gpu = f"gpu_mig_{self.run_id}"
        msg_id_1 = _generate_unique_bigint_id(0)
        fact_id_1 = _generate_unique_bigint_id(1)

        self.created_user_ids.add(mig_uid)
        self.created_char_ids.add(mig_cid)
        self.created_message_ids.add(msg_id_1)
        self.created_fact_ids.add(fact_id_1)
        self.created_consent_ids.add(mig_cst)
        self.created_concept_ids.add(mig_con)
        self.created_usage_ids.add(mig_gpu)

        pwd_hash = self.auth_db.hash_password("MigLivePass123!")
        sconn = sqlite3.connect(str(sqlite_path))
        sconn.execute(
            "CREATE TABLE users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, hashed_password TEXT NOT NULL, role TEXT, auth_provider TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        sconn.execute(
            "INSERT INTO users VALUES (?, ?, ?, ?, 'Member', 'email', '2026-01-01', '2026-01-01')",
            (mig_uid, "Migrated Friend", mig_email, pwd_hash),
        )
        sconn.execute(
            "CREATE TABLE companion_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, character_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, language TEXT, expression TEXT, created_at REAL NOT NULL, memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion')"
        )
        sconn.execute(
            "INSERT INTO companion_messages VALUES (?, ?, '__two_character__:female_friend', 'user', 'Vanakkam PG18', 'Thanglish', NULL, 1700000000.0, 'two_character')",
            (msg_id_1, mig_uid),
        )
        sconn.execute(
            "CREATE TABLE companion_facts (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, character_id TEXT NOT NULL, fact_key TEXT NOT NULL, fact_text TEXT NOT NULL, updated_at REAL NOT NULL, tier TEXT NOT NULL DEFAULT 'long_term', category TEXT NOT NULL DEFAULT 'preference', source TEXT NOT NULL DEFAULT 'extracted', expires_at REAL, memory_owner_type TEXT NOT NULL DEFAULT 'saved_companion', UNIQUE (user_id, character_id, fact_key))"
        )
        sconn.execute(
            "INSERT INTO companion_facts VALUES (?, ?, '__two_character__:female_friend', 'lang:pref', 'User speaks Thanglish', 1700000005.0, 'long_term', 'communication', 'extracted', NULL, 'two_character')",
            (fact_id_1, mig_uid),
        )
        sconn.commit()
        sconn.close()

        (mig_dir / "characters.json").write_text(
            json.dumps([{"id": mig_cid, "user_id": mig_uid, "name": "MigChar", "template_id": "female_friend", "character_type": "2d"}]),
            encoding="utf-8",
        )
        (mig_dir / "consent_records.json").write_text(
            json.dumps({mig_cst: {"consent_id": mig_cst, "user_id": mig_uid, "recorded_at": 1700000000}}),
            encoding="utf-8",
        )
        (mig_dir / "concepts.json").write_text(
            json.dumps({mig_con: {"concept_id": mig_con, "user_id": mig_uid, "updated_at": 1700000001.0}}),
            encoding="utf-8",
        )
        (mig_dir / "gpu_usage.json").write_text(
            json.dumps([{"usage_id": mig_gpu, "user_id": mig_uid, "timestamp": 1700000002.0}]),
            encoding="utf-8",
        )
        (mig_dir / "user_identity_preferences.json").write_text(
            json.dumps({mig_uid: {"user_avatar": "male", "updated_at": 1700000003.0}}),
            encoding="utf-8",
        )

        # 1. Dry-run against existing schema: zero DDL, zero persisted rows
        dry = self.migrate_to_postgres.migrate_local_storage_to_postgres(
            storage_dir=mig_dir,
            sqlite_db_path=sqlite_path,
            dry_run=True,
        )
        self.assertTrue(dry["schema_ready"])
        self.assertFalse(dry["ddl_executed"])
        self.assertEqual(dry["dry_run_mode"], "transactional_rollback_against_existing_schema")
        self.assertEqual(dry["tables"]["users"]["inserted"], 1)
        self.assertIsNone(self.auth_db.get_user_by_id(mig_uid))

        # 2. Live migration run
        live = self.migrate_to_postgres.migrate_local_storage_to_postgres(
            storage_dir=mig_dir,
            sqlite_db_path=sqlite_path,
            dry_run=False,
        )
        self.assertEqual(live["errors"], [])
        for table in (
            "users",
            "companion_messages",
            "companion_facts",
            "characters",
            "consent_records",
            "concepts",
            "gpu_usage",
            "identity_preferences",
        ):
            self.assertEqual(live["tables"][table]["inserted"], 1, table)

        self.assertIsNotNone(self.auth_db.authenticate_user(mig_email, "MigLivePass123!"))
        snap = self.memory_service.get_companion_memory_snapshot(mig_uid, "__two_character__:female_friend")
        self.assertEqual(snap["messages"][0]["content"], "Vanakkam PG18")
        self.assertEqual(snap["facts"], ["User speaks Thanglish"])

        # 3. Identity sequence synchronization check: inserting new messages & facts must NOT collide on explicit PKs
        self.memory_service.record_conversation_turn(
            mig_uid,
            "__two_character__:female_friend",
            "My favorite drink is filter coffee.",
            "Nice choice!",
            language="English",
            expression="happy",
        )
        with self.database.pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM companion_messages WHERE user_id = %s ORDER BY id DESC;",
                    (mig_uid,),
                )
                msg_ids = [int(r["id"]) for r in cur.fetchall()]
                self.assertIn(msg_id_1, msg_ids)
                self.assertGreater(max(msg_ids), msg_id_1)

                cur.execute(
                    "SELECT id FROM companion_facts WHERE user_id = %s ORDER BY id DESC;",
                    (mig_uid,),
                )
                fact_ids = [int(r["id"]) for r in cur.fetchall()]
                self.assertIn(fact_id_1, fact_ids)
                self.assertGreater(max(fact_ids), fact_id_1)

        # 4. Repeated migration idempotency check
        repeat = self.migrate_to_postgres.migrate_local_storage_to_postgres(
            storage_dir=mig_dir,
            sqlite_db_path=sqlite_path,
            dry_run=False,
        )
        self.assertEqual(repeat["errors"], [])
        for table, counts in repeat["tables"].items():
            self.assertEqual(counts["inserted"], 0, table)
            self.assertEqual(counts["skipped_duplicate"], 1, table)


if __name__ == "__main__":
    unittest.main()

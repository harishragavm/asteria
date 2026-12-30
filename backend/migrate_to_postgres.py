"""
ASTERIA — Cloud Migration Step 2: Standalone Idempotent Local-to-PostgreSQL Migrator

Reads existing local SQLite (`asteria.db`) and JSON storage files (`users.json`,
`characters.json`, `consent_records.json`, `concepts.json`, `gpu_usage.json`,
`user_identity_preferences.json`) in strictly read-only mode and loads them into
PostgreSQL idempotently.

Safety guarantees:
- Never runs automatically during FastAPI startup.
- Never modifies or deletes source SQLite/JSON files or uploaded binary assets.
- Supports `--dry-run` (executes validation/conflict checks inside a rolled-back transaction).
- Never logs database credentials or passwords.
"""

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.config import get_database_config, is_postgres_configured, sanitize_sensitive_text
from services.database import ensure_postgres_schema, json_dumps_param, pg_connection
from services.storage_service import STORAGE_DIR, contains_base64_image_data
from services.two_character_identity import normalize_user_avatar


REQUIRED_POSTGRES_TABLES: Tuple[str, ...] = (
    "users",
    "companion_messages",
    "companion_facts",
    "characters",
    "consent_records",
    "concepts",
    "gpu_usage",
    "identity_preferences",
)


def _open_sqlite_readonly(db_path: Path) -> Optional[sqlite3.Connection]:
    if not db_path.is_file():
        return None
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _read_json_file(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _sqlite_table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {str(r["name"]) for r in rows}


def _load_typed_json(
    path: Path,
    expected_type: type,
    table_name: str,
    stats: Dict[str, Dict[str, int]],
    errors: List[str],
) -> Any:
    """Loads a JSON storage file and validates its root container type without exposing contents."""
    if not path.is_file():
        return expected_type()
    raw = _read_json_file(path, None)
    if not isinstance(raw, expected_type):
        expected_label = "JSON array (list)" if expected_type is list else "JSON object (dict)"
        stats[table_name]["errors"] += 1
        errors.append(
            f"Invalid root JSON type in {path.name}: expected {expected_label}, got {type(raw).__name__}."
        )
        return None
    return raw


def _collect_local_users(
    sqlite_conn: Optional[sqlite3.Connection], storage_dir: Path
) -> Tuple[List[Dict[str, Any]], List[str], set[str]]:
    errors: List[str] = []
    by_email: Dict[str, Dict[str, Any]] = {}
    by_id: Dict[str, Dict[str, Any]] = {}
    blocked_user_ids: set[str] = set()
    rows_out: List[Dict[str, Any]] = []

    if sqlite_conn is not None and _sqlite_table_columns(sqlite_conn, "users"):
        for row in sqlite_conn.execute(
            "SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at FROM users;"
        ).fetchall():
            rec = dict(row)
            email = str(rec.get("email") or "").lower().strip()
            uid = str(rec.get("id") or "").strip()
            if not uid or not email or not rec.get("hashed_password"):
                errors.append(f"Skipped invalid SQLite user record id='{uid or '<missing>'}'")
                continue
            if email in by_email and by_email[email]["id"] != uid:
                blocked_user_ids.add(uid)
                errors.append(
                    f"Source email collision for user_id='{uid}': matches earlier source user_id='{by_email[email]['id']}'. "
                    f"Blocked dependent records for '{uid}'."
                )
                continue
            if uid in by_id and by_id[uid]["email"] != email:
                blocked_user_ids.add(uid)
                errors.append(
                    f"Source user_id collision for user_id='{uid}': reused with a different email. "
                    f"Blocked source user and dependent records for '{uid}'."
                )
                continue
            rec["email"] = email
            by_email[email] = rec
            by_id[uid] = rec
            rows_out.append(rec)

    users_json_path = storage_dir / "users.json"
    if users_json_path.is_file():
        try:
            loaded = _read_json_file(users_json_path, [])
            if not isinstance(loaded, list):
                errors.append(
                    f"Invalid root JSON type in users.json: expected JSON array (list), got {type(loaded).__name__}."
                )
            else:
                for item in loaded:
                    if not isinstance(item, dict):
                        errors.append("Skipped malformed non-object entry in users.json.")
                        continue
                    uid = str(item.get("id") or "").strip()
                    email = str(item.get("email") or "").lower().strip()
                    if not uid or not email or not item.get("hashed_password"):
                        continue
                    if email in by_email:
                        if by_email[email]["id"] != uid:
                            blocked_user_ids.add(uid)
                            errors.append(
                                f"users.json email collision for user_id='{uid}': matches existing source "
                                f"user_id='{by_email[email]['id']}'. Blocked dependent records for '{uid}'."
                            )
                        continue
                    if uid in by_id:
                        blocked_user_ids.add(uid)
                        errors.append(
                            f"users.json user_id collision for user_id='{uid}': source ID already exists with a "
                            f"different email. Blocked source user and dependent records for '{uid}'."
                        )
                        continue
                    rec = {
                        "id": uid,
                        "name": str(item.get("name") or "User"),
                        "email": email,
                        "hashed_password": str(item["hashed_password"]),
                        "role": str(item.get("role") or "Member"),
                        "auth_provider": str(item.get("auth_provider") or "email"),
                        "created_at": str(item.get("created_at") or ""),
                        "updated_at": str(item.get("updated_at") or item.get("created_at") or ""),
                    }
                    by_email[email] = rec
                    by_id[uid] = rec
                    rows_out.append(rec)
        except Exception as exc:
            errors.append(f"Failed to read users.json: {sanitize_sensitive_text(str(exc))}")

    if blocked_user_ids:
        rows_out = [r for r in rows_out if r["id"] not in blocked_user_ids]

    return rows_out, errors, blocked_user_ids


def _collect_sqlite_messages(sqlite_conn: Optional[sqlite3.Connection]) -> List[Dict[str, Any]]:
    if sqlite_conn is None:
        return []
    cols = _sqlite_table_columns(sqlite_conn, "companion_messages")
    if not cols:
        return []
    owner_expr = "memory_owner_type" if "memory_owner_type" in cols else "'saved_companion' AS memory_owner_type"
    lang_expr = "language" if "language" in cols else "NULL AS language"
    expr_expr = "expression" if "expression" in cols else "NULL AS expression"
    rows = sqlite_conn.execute(
        f"SELECT id, user_id, character_id, role, content, {lang_expr}, {expr_expr}, created_at, {owner_expr} "
        f"FROM companion_messages ORDER BY id ASC;"
    ).fetchall()
    return [dict(r) for r in rows]


def _collect_sqlite_facts(sqlite_conn: Optional[sqlite3.Connection]) -> List[Dict[str, Any]]:
    if sqlite_conn is None:
        return []
    cols = _sqlite_table_columns(sqlite_conn, "companion_facts")
    if not cols:
        return []
    tier_expr = "tier" if "tier" in cols else "'long_term' AS tier"
    cat_expr = "category" if "category" in cols else "'preference' AS category"
    src_expr = "source" if "source" in cols else "'extracted' AS source"
    exp_expr = "expires_at" if "expires_at" in cols else "NULL AS expires_at"
    owner_expr = "memory_owner_type" if "memory_owner_type" in cols else "'saved_companion' AS memory_owner_type"
    rows = sqlite_conn.execute(
        f"SELECT id, user_id, character_id, fact_key, fact_text, updated_at, "
        f"{tier_expr}, {cat_expr}, {src_expr}, {exp_expr}, {owner_expr} "
        f"FROM companion_facts ORDER BY id ASC;"
    ).fetchall()
    return [dict(r) for r in rows]


def _infer_owner_type(character_id: str, raw_owner_type: Any) -> str:
    if isinstance(raw_owner_type, str) and raw_owner_type in {"saved_companion", "two_character"}:
        return raw_owner_type
    if str(character_id).strip().lower().startswith("__two_character__"):
        return "two_character"
    return "saved_companion"


def _sync_identity_sequences(cur: Any) -> None:
    for table_name in ("companion_messages", "companion_facts"):
        cur.execute(
            f"SELECT setval(pg_get_serial_sequence('{table_name}', 'id'), "
            f"COALESCE((SELECT MAX(id) FROM {table_name}), 0) + 1, false);"
        )


def _get_existing_postgres_tables(cur: Any) -> set[str]:
    cur.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema();"
    )
    rows = cur.fetchall()
    out: set[str] = set()
    for row in rows:
        name = row.get("table_name") if isinstance(row, dict) else row[0]
        if name:
            out.add(str(name))
    return out


def migrate_local_storage_to_postgres(
    *,
    storage_dir: Optional[Path] = None,
    sqlite_db_path: Optional[Path] = None,
    dry_run: bool = False,
    apply_schema: Optional[bool] = None,
    conn: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Migrates ASTERIA local SQLite & JSON persistence records into PostgreSQL.
    Idempotent across repeated runs via primary/unique ON CONFLICT DO NOTHING semantics.
    - When dry_run=True and apply_schema is None (default): does NOT run schema DDL;
      if all required tables exist, runs validation + PostgreSQL conflict/collision checks
      inside a rolled-back transaction; if tables do not exist yet, runs data-only validation
      and skips DDL cleanly.
    - Detects same-email / different-user_id collisions and blocks dependent records for those IDs.
    """
    src_dir = Path(storage_dir) if storage_dir is not None else Path(STORAGE_DIR)
    db_file = Path(sqlite_db_path) if sqlite_db_path is not None else (src_dir / "asteria.db")
    effective_apply_schema = bool(apply_schema) if apply_schema is not None else (not bool(dry_run))

    target_label = "injected-connection"
    if conn is None:
        if not is_postgres_configured():
            raise RuntimeError("DATABASE_URL must be configured to run PostgreSQL migration.")
        target_label = get_database_config()["redacted_url"]

    stats: Dict[str, Dict[str, int]] = {
        "users": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "companion_messages": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "companion_facts": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "characters": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "consent_records": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "concepts": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "gpu_usage": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
        "identity_preferences": {"read": 0, "inserted": 0, "skipped_duplicate": 0, "errors": 0},
    }
    errors: List[str] = []

    sqlite_conn = _open_sqlite_readonly(db_file)
    try:
        users, user_errs, blocked_user_ids = _collect_local_users(sqlite_conn, src_dir)
        errors.extend(user_errs)
        stats["users"]["errors"] += len(user_errs)
        messages = _collect_sqlite_messages(sqlite_conn)
        facts = _collect_sqlite_facts(sqlite_conn)
    finally:
        if sqlite_conn is not None:
            sqlite_conn.close()

    raw_characters = _load_typed_json(src_dir / "characters.json", list, "characters", stats, errors)
    characters: List[Dict[str, Any]] = raw_characters if raw_characters is not None else []

    raw_consents = _load_typed_json(src_dir / "consent_records.json", dict, "consent_records", stats, errors)
    consents: Dict[str, Any] = raw_consents if raw_consents is not None else {}

    raw_concepts = _load_typed_json(src_dir / "concepts.json", dict, "concepts", stats, errors)
    concepts: Dict[str, Any] = raw_concepts if raw_concepts is not None else {}

    raw_gpu = _load_typed_json(src_dir / "gpu_usage.json", list, "gpu_usage", stats, errors)
    gpu_records: List[Dict[str, Any]] = raw_gpu if raw_gpu is not None else []

    raw_prefs = _load_typed_json(
        src_dir / "user_identity_preferences.json", dict, "identity_preferences", stats, errors
    )
    prefs: Dict[str, Any] = raw_prefs if raw_prefs is not None else {}

    run_meta: Dict[str, Any] = {
        "schema_ready": False,
        "ddl_executed": False,
        "dry_run_mode": "not_applicable",
    }

    def _run_on_connection(pg_conn: Any) -> None:
        with pg_conn.cursor() as check_cur:
            existing_tables = _get_existing_postgres_tables(check_cur)
        schema_ready = set(REQUIRED_POSTGRES_TABLES).issubset(existing_tables)

        if not schema_ready:
            if effective_apply_schema:
                ensure_postgres_schema(pg_conn)
                run_meta["ddl_executed"] = True
                schema_ready = True
            else:
                run_meta["ddl_executed"] = False

        run_meta["schema_ready"] = schema_ready
        if dry_run:
            run_meta["dry_run_mode"] = (
                "transactional_rollback_against_existing_schema"
                if schema_ready
                else "validation_only_no_schema"
            )

        with pg_conn.cursor() as cur:
            # 1. Users & bidirectional Email/ID collision pre-check
            stats["users"]["read"] = len(users) + len(blocked_user_ids)
            for u in users:
                if schema_ready:
                    cur.execute(
                        "SELECT id, LOWER(email) AS normalized_email FROM users WHERE LOWER(email) = LOWER(%s) OR id = %s;",
                        (u["email"], u["id"]),
                    )
                    existing_matches = cur.fetchall()
                    collision_reason: Optional[str] = None
                    for existing_row in existing_matches:
                        existing_id = str(existing_row["id"] if isinstance(existing_row, dict) else existing_row[0])
                        existing_email = str(
                            (existing_row["normalized_email"] if isinstance(existing_row, dict) else existing_row[1])
                            or ""
                        ).lower().strip()
                        src_email = str(u["email"]).lower().strip()
                        if existing_id != str(u["id"]) and existing_email == src_email:
                            collision_reason = (
                                f"Email/ID collision for source user_id='{u['id']}': PostgreSQL already has "
                                f"user_id='{existing_id}' for this email. Blocked dependent records for '{u['id']}'."
                            )
                            break
                        if existing_id == str(u["id"]) and existing_email != src_email:
                            collision_reason = (
                                f"User ID/email collision for source user_id='{u['id']}': PostgreSQL user_id='{existing_id}' "
                                f"is already registered to a different email. Blocked dependent records for '{u['id']}'."
                            )
                            break
                    if collision_reason:
                        blocked_user_ids.add(str(u["id"]))
                        stats["users"]["errors"] += 1
                        errors.append(collision_reason)
                        continue
                    cur.execute(
                        """
                        INSERT INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING;
                        """,
                        (
                            u["id"],
                            u["name"],
                            u["email"],
                            u["hashed_password"],
                            u.get("role") or "Member",
                            u.get("auth_provider") or "email",
                            str(u.get("created_at") or ""),
                            str(u.get("updated_at") or u.get("created_at") or ""),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["users"]["inserted"] += 1
                    else:
                        stats["users"]["skipped_duplicate"] += 1
                else:
                    stats["users"]["inserted"] += 1

            # 2. Companion Messages
            stats["companion_messages"]["read"] = len(messages)
            for m in messages:
                uid = str(m.get("user_id") or "").strip()
                cid = str(m.get("character_id") or "").strip()
                role = str(m.get("role") or "").strip()
                content = str(m.get("content") or "")
                if uid in blocked_user_ids:
                    stats["companion_messages"]["errors"] += 1
                    errors.append(
                        f"Blocked companion_message id={m.get('id')} owned by colliding user_id='{uid}'."
                    )
                    continue
                if not uid or not cid or role not in {"user", "assistant"} or not content:
                    stats["companion_messages"]["errors"] += 1
                    errors.append(f"Skipped invalid companion_message id={m.get('id')}")
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO companion_messages (
                            id, user_id, character_id, role, content, language, expression, created_at, memory_owner_type
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO NOTHING;
                        """,
                        (
                            int(m["id"]),
                            uid,
                            cid,
                            role,
                            content,
                            m.get("language"),
                            m.get("expression"),
                            float(m.get("created_at") or time.time()),
                            _infer_owner_type(cid, m.get("memory_owner_type")),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["companion_messages"]["inserted"] += 1
                    else:
                        stats["companion_messages"]["skipped_duplicate"] += 1
                else:
                    stats["companion_messages"]["inserted"] += 1

            # 3. Companion Facts
            stats["companion_facts"]["read"] = len(facts)
            for f in facts:
                uid = str(f.get("user_id") or "").strip()
                cid = str(f.get("character_id") or "").strip()
                fkey = str(f.get("fact_key") or "").strip()
                ftext = str(f.get("fact_text") or "").strip()
                if uid in blocked_user_ids:
                    stats["companion_facts"]["errors"] += 1
                    errors.append(
                        f"Blocked companion_fact id={f.get('id')} owned by colliding user_id='{uid}'."
                    )
                    continue
                if not uid or not cid or not fkey or not ftext:
                    stats["companion_facts"]["errors"] += 1
                    errors.append(f"Skipped invalid companion_fact id={f.get('id')}")
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO companion_facts (
                            id, user_id, character_id, fact_key, fact_text, updated_at,
                            tier, category, source, expires_at, memory_owner_type
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT DO NOTHING;
                        """,
                        (
                            int(f["id"]),
                            uid,
                            cid,
                            fkey,
                            ftext,
                            float(f.get("updated_at") or time.time()),
                            str(f.get("tier") or "long_term"),
                            str(f.get("category") or "preference"),
                            str(f.get("source") or "extracted"),
                            float(f["expires_at"]) if f.get("expires_at") is not None else None,
                            _infer_owner_type(cid, f.get("memory_owner_type")),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["companion_facts"]["inserted"] += 1
                    else:
                        stats["companion_facts"]["skipped_duplicate"] += 1
                else:
                    stats["companion_facts"]["inserted"] += 1

            # 4. Characters (preserve original newest-first JSON list order via reversed created_order)
            stats["characters"]["read"] = len(characters)
            for rec in reversed(characters):
                if not isinstance(rec, dict) or not rec.get("id"):
                    stats["characters"]["errors"] += 1
                    errors.append("Skipped malformed character record without 'id'.")
                    continue
                uid = str(rec.get("user_id") or "").strip()
                if uid and uid in blocked_user_ids:
                    stats["characters"]["errors"] += 1
                    errors.append(
                        f"Blocked character '{rec['id']}' owned by colliding user_id='{uid}'."
                    )
                    continue
                clean_rec = dict(rec)
                clean_rec.pop("voice_profile", None)
                if contains_base64_image_data(clean_rec):
                    stats["characters"]["errors"] += 1
                    errors.append(f"Skipped character '{clean_rec['id']}' containing forbidden inline base64 image data.")
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO characters (
                            id, user_id, concept_id, model_filename, image_filename,
                            template_id, character_type, created_at, payload
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO NOTHING;
                        """,
                        (
                            str(clean_rec["id"]),
                            uid,
                            clean_rec.get("concept_id"),
                            clean_rec.get("model_filename"),
                            clean_rec.get("image_filename"),
                            clean_rec.get("template_id"),
                            clean_rec.get("character_type"),
                            str(clean_rec.get("created_at") or ""),
                            json_dumps_param(clean_rec),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["characters"]["inserted"] += 1
                    else:
                        stats["characters"]["skipped_duplicate"] += 1
                else:
                    stats["characters"]["inserted"] += 1

            # 5. Consent Records
            stats["consent_records"]["read"] = len(consents)
            for key_cid, rec in consents.items():
                if not isinstance(rec, dict):
                    stats["consent_records"]["errors"] += 1
                    errors.append(f"Skipped malformed consent_record key='{key_cid}': expected JSON object.")
                    continue
                cid = str(rec["consent_id"] or "").strip() if "consent_id" in rec else str(key_cid or "").strip()
                if not cid:
                    stats["consent_records"]["errors"] += 1
                    errors.append(f"Skipped malformed consent_record key='{key_cid}': missing consent_id.")
                    continue
                uid = str(rec.get("user_id") or "").strip()
                if uid and uid in blocked_user_ids:
                    stats["consent_records"]["errors"] += 1
                    errors.append(
                        f"Blocked consent_record '{cid}' owned by colliding user_id='{uid}'."
                    )
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO consent_records (consent_id, user_id, recorded_at, payload)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (consent_id) DO NOTHING;
                        """,
                        (
                            cid,
                            uid,
                            str(rec.get("recorded_at") or ""),
                            json_dumps_param(rec),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["consent_records"]["inserted"] += 1
                    else:
                        stats["consent_records"]["skipped_duplicate"] += 1
                else:
                    stats["consent_records"]["inserted"] += 1

            # 6. Concepts
            stats["concepts"]["read"] = len(concepts)
            for key_id, rec in concepts.items():
                if not isinstance(rec, dict):
                    stats["concepts"]["errors"] += 1
                    errors.append(f"Skipped malformed concept record key='{key_id}': expected JSON object.")
                    continue
                concept_id = str(rec["concept_id"] or "").strip() if "concept_id" in rec else str(key_id or "").strip()
                if not concept_id:
                    stats["concepts"]["errors"] += 1
                    errors.append(f"Skipped malformed concept record key='{key_id}': missing concept_id.")
                    continue
                uid = str(rec.get("user_id") or "").strip()
                if uid and uid in blocked_user_ids:
                    stats["concepts"]["errors"] += 1
                    errors.append(
                        f"Blocked concept '{concept_id}' owned by colliding user_id='{uid}'."
                    )
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO concepts (
                            concept_id, user_id, reference_image_id, generated_filename, updated_at, payload
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (concept_id) DO NOTHING;
                        """,
                        (
                            concept_id,
                            uid,
                            rec.get("reference_image_id"),
                            rec.get("generated_filename"),
                            float(rec.get("updated_at") or 0.0),
                            json_dumps_param(rec),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["concepts"]["inserted"] += 1
                    else:
                        stats["concepts"]["skipped_duplicate"] += 1
                else:
                    stats["concepts"]["inserted"] += 1

            # 7. GPU Usage
            stats["gpu_usage"]["read"] = len(gpu_records)
            for idx, rec in enumerate(gpu_records):
                if not isinstance(rec, dict) or not str(rec.get("usage_id") or "").strip():
                    stats["gpu_usage"]["errors"] += 1
                    errors.append(
                        f"Skipped malformed gpu_usage record at index {idx}: missing or invalid usage_id."
                    )
                    continue
                uid = str(rec.get("user_id") or "").strip()
                if uid and uid in blocked_user_ids:
                    stats["gpu_usage"]["errors"] += 1
                    errors.append(
                        f"Blocked gpu_usage '{rec.get('usage_id')}' owned by colliding user_id='{uid}'."
                    )
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO gpu_usage (
                            usage_id, user_id, job_id, provider_id, billing_tier,
                            model_backend, duration_seconds, estimated_cost_usd, outcome, timestamp, payload
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (usage_id) DO NOTHING;
                        """,
                        (
                            str(rec["usage_id"]),
                            rec.get("user_id"),
                            rec.get("job_id"),
                            rec.get("provider_id"),
                            rec.get("billing_tier"),
                            rec.get("model_backend"),
                            rec.get("duration_seconds"),
                            rec.get("estimated_cost_usd"),
                            rec.get("outcome"),
                            float(rec.get("timestamp") or 0.0),
                            json_dumps_param(rec),
                        ),
                    )
                    if cur.rowcount == 1:
                        stats["gpu_usage"]["inserted"] += 1
                    else:
                        stats["gpu_usage"]["skipped_duplicate"] += 1
                else:
                    stats["gpu_usage"]["inserted"] += 1

            # 8. Two-Character Identity Preferences
            stats["identity_preferences"]["read"] = len(prefs)
            for uid, entry in prefs.items():
                if not isinstance(entry, dict):
                    stats["identity_preferences"]["errors"] += 1
                    errors.append(f"Skipped malformed identity_preference for user_id='{uid}': expected JSON object.")
                    continue
                avatar = normalize_user_avatar(entry.get("user_avatar"))
                clean_uid = str(uid or "").strip()
                if not clean_uid or avatar is None:
                    stats["identity_preferences"]["errors"] += 1
                    errors.append(f"Skipped invalid identity preference for user_id='{clean_uid}'")
                    continue
                if clean_uid in blocked_user_ids:
                    stats["identity_preferences"]["errors"] += 1
                    errors.append(
                        f"Blocked identity_preference for colliding user_id='{clean_uid}'."
                    )
                    continue
                if schema_ready:
                    cur.execute(
                        """
                        INSERT INTO identity_preferences (user_id, user_avatar, updated_at)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (user_id) DO NOTHING;
                        """,
                        (clean_uid, avatar, float(entry.get("updated_at") or time.time())),
                    )
                    if cur.rowcount == 1:
                        stats["identity_preferences"]["inserted"] += 1
                    else:
                        stats["identity_preferences"]["skipped_duplicate"] += 1
                else:
                    stats["identity_preferences"]["inserted"] += 1

            if schema_ready and not dry_run:
                _sync_identity_sequences(cur)

        if dry_run:
            pg_conn.rollback()
        else:
            pg_conn.commit()

    if conn is not None:
        try:
            _run_on_connection(conn)
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
    else:
        with pg_connection(ensure_schema=False) as live_conn:
            try:
                _run_on_connection(live_conn)
            except Exception:
                try:
                    live_conn.rollback()
                except Exception:
                    pass
                raise

    return {
        "dry_run": bool(dry_run),
        "schema_ready": run_meta["schema_ready"],
        "ddl_executed": run_meta["ddl_executed"],
        "dry_run_mode": run_meta["dry_run_mode"],
        "target": target_label,
        "source_dir": str(src_dir),
        "blocked_user_ids": sorted(blocked_user_ids),
        "tables": stats,
        "errors": [sanitize_sensitive_text(e) for e in errors],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Migrate ASTERIA local SQLite & JSON persistence records to PostgreSQL (idempotent)."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate records without committing PostgreSQL writes (never runs DDL unless --apply-schema is also set).",
    )
    parser.add_argument(
        "--apply-schema",
        action="store_true",
        help="Explicitly allow creating missing PostgreSQL tables/indexes if not already present (always rolled back under --dry-run).",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=Path(STORAGE_DIR),
        help="Path to local ASTERIA storage directory (default: backend/storage).",
    )
    parser.add_argument(
        "--sqlite-db",
        type=Path,
        default=None,
        help="Optional explicit path to asteria.db (default: <storage-dir>/asteria.db).",
    )
    args = parser.parse_args(argv)

    try:
        report = migrate_local_storage_to_postgres(
            storage_dir=args.storage_dir,
            sqlite_db_path=args.sqlite_db,
            dry_run=args.dry_run,
            apply_schema=True if args.apply_schema else None,
        )
    except Exception as exc:
        print(f"[ASTERIA Migration] ERROR: {sanitize_sensitive_text(str(exc))}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0 if not report["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

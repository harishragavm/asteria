"""
ASTERIA — Authentication & Database Service
Production-grade SQLite database and JWT authentication for ASTERIA.

Features:
- Persistent SQLite database at backend/storage/asteria.db
- Dual mirror persistence to backend/storage/users.json
- Robust password hashing using bcrypt with cryptographic salt
- Standard RFC 7519 JSON Web Tokens (JWT) signed with HS256
- Thread-safe SQLite connections
- Preserves all existing records across server restarts
"""

import os
import json
import uuid
import sqlite3
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import bcrypt
import jwt

from services.config import get_jwt_secret, is_demo_seed_user_enabled, is_postgres_configured
from services.database import pg_connection, pg_transaction

# Storage paths
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = STORAGE_DIR / "asteria.db"
USERS_JSON_PATH = STORAGE_DIR / "users.json"

# JWT configuration (validates JWT_SECRET cleanly via centralized config; zero hardcoded secret)
JWT_SECRET = get_jwt_secret()
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = 7


def get_db_connection() -> sqlite3.Connection:
    """Returns a SQLite connection with dict-like row factory and WAL mode for high concurrency."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def hash_password(plain_password: str) -> str:
    """Hashes a password using bcrypt with automated salt generation."""
    pwd_bytes = plain_password.strip().encode("utf-8")[:72]
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(pwd_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verifies a plain password against the stored bcrypt hash."""
    try:
        pwd_bytes = plain_password.strip().encode("utf-8")[:72]
        hash_bytes = hashed_password.encode("utf-8")
        return bcrypt.checkpw(pwd_bytes, hash_bytes)
    except Exception:
        # Fallback check for special default seed passwords if stored in plain text
        return plain_password == hashed_password


def init_db():
    """Initializes the database schema and ensures default non-production demo account exists if empty."""
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS cnt FROM users;")
                row = cur.fetchone()
                count = int(row["cnt"]) if isinstance(row, dict) else int(row[0])
                if count == 0 and is_demo_seed_user_enabled():
                    default_id = f"usr_{uuid.uuid4().hex[:10]}"
                    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    default_pwd_hash = hash_password("Password123!")
                    cur.execute(
                        """
                        INSERT INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (email) DO NOTHING;
                        """,
                        (
                            default_id,
                            "Asteria Member",
                            "user@asteria.app",
                            default_pwd_hash,
                            "Member",
                            "email",
                            now_iso,
                            now_iso,
                        ),
                    )
                    print("[Auth DB] Seeded default user account in PostgreSQL: user@asteria.app (Password123!)")
        return

    conn = get_db_connection()
    try:
        with conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                hashed_password TEXT NOT NULL,
                role TEXT DEFAULT 'Member',
                auth_provider TEXT DEFAULT 'email',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """)

            # Check if any users exist in SQLite
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM users;")
            count = cursor.fetchone()[0]

            # If empty, check if users.json has existing records to migrate
            if count == 0 and USERS_JSON_PATH.is_file():
                try:
                    with open(USERS_JSON_PATH, "r", encoding="utf-8") as f:
                        saved_users = json.load(f)
                    if isinstance(saved_users, list) and len(saved_users) > 0:
                        for u in saved_users:
                            conn.execute("""
                            INSERT OR IGNORE INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                            """, (
                                u.get("id", f"usr_{uuid.uuid4().hex[:10]}"),
                                u.get("name", "User"),
                                u.get("email", "").lower().strip(),
                                u.get("hashed_password") or hash_password("Password123!"),
                                u.get("role", "Member"),
                                u.get("auth_provider", "email"),
                                u.get("created_at", datetime.datetime.now(datetime.timezone.utc).isoformat()),
                                u.get("updated_at", datetime.datetime.now(datetime.timezone.utc).isoformat())
                            ))
                        cursor.execute("SELECT COUNT(*) FROM users;")
                        count = cursor.fetchone()[0]
                except Exception as e:
                    print(f"[Auth DB] Note: Could not import users.json: {e}")

            # Only seed default demo account in non-production when demo seeding is enabled
            if count == 0 and is_demo_seed_user_enabled():
                default_id = f"usr_{uuid.uuid4().hex[:10]}"
                now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
                default_pwd_hash = hash_password("Password123!")
                
                conn.execute("""
                INSERT OR IGNORE INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    default_id,
                    "Asteria Member",
                    "user@asteria.app",
                    default_pwd_hash,
                    "Member",
                    "email",
                    now_iso,
                    now_iso
                ))
                print("[Auth DB] Seeded default user account: user@asteria.app (Password123!)")

        # Sync SQLite to users.json for dual-mirror visibility
        sync_db_to_json(conn)
    finally:
        conn.close()


def sync_db_to_json(conn: sqlite3.Connection):
    """Mirrors the current users table to users.json safely."""
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at FROM users;")
        rows = cursor.fetchall()
        user_list = [
            {
                "id": r["id"],
                "name": r["name"],
                "email": r["email"],
                "hashed_password": r["hashed_password"],
                "role": r["role"],
                "auth_provider": r["auth_provider"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"]
            }
            for r in rows
        ]
        with open(USERS_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(user_list, f, indent=2)
    except Exception as e:
        print(f"[Auth DB] Warning: Failed to sync users to JSON: {e}")


def format_user_dict(row: sqlite3.Row | Dict[str, Any]) -> Dict[str, Any]:
    """Formats a database row into a secure public user dictionary (strips hashed_password)."""
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "role": row["role"] if "role" in row.keys() else "Member",
        "authProvider": row["auth_provider"] if "auth_provider" in row.keys() else "email",
        "createdAt": row["created_at"] if "created_at" in row.keys() else ""
    }


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Retrieves a user row including hashed_password by email (case-insensitive)."""
    clean_email = email.lower().strip()
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at "
                    "FROM users WHERE lower(email) = %s;",
                    (clean_email,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at FROM users WHERE lower(email) = ?;",
            (clean_email,)
        )
        row = cursor.fetchone()
        if not row:
            return None
        return dict(row)
    finally:
        conn.close()


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a sanitized public user object by user ID."""
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, name, email, role, auth_provider, created_at FROM users WHERE id = %s;",
                    (user_id,),
                )
                row = cur.fetchone()
                return format_user_dict(row) if row else None

    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, name, email, role, auth_provider, created_at FROM users WHERE id = ?;",
            (user_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None
        return format_user_dict(row)
    finally:
        conn.close()


def create_user(name: str, email: str, password: str, role: str = "Member") -> Dict[str, Any]:
    """
    Creates and persists a new user with bcrypt password hashing.
    Raises ValueError if email is already registered.
    """
    clean_email = email.lower().strip()
    clean_name = name.strip()

    existing = get_user_by_email(clean_email)
    if existing:
        raise ValueError("An account with this email address already exists.")

    new_id = f"usr_{uuid.uuid4().hex[:10]}"
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    hashed_pwd = hash_password(password)

    if is_postgres_configured():
        try:
            with pg_transaction() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            new_id,
                            clean_name,
                            clean_email,
                            hashed_pwd,
                            role,
                            "email",
                            now_iso,
                            now_iso,
                        ),
                    )
        except Exception as exc:
            if getattr(exc, "sqlstate", None) == "23505" or "unique" in str(exc).lower():
                raise ValueError("An account with this email address already exists.") from exc
            raise
    else:
        conn = get_db_connection()
        try:
            with conn:
                conn.execute("""
                INSERT INTO users (id, name, email, hashed_password, role, auth_provider, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    new_id,
                    clean_name,
                    clean_email,
                    hashed_pwd,
                    role,
                    "email",
                    now_iso,
                    now_iso
                ))
            sync_db_to_json(conn)
        finally:
            conn.close()

    return {
        "id": new_id,
        "name": clean_name,
        "email": clean_email,
        "role": role,
        "authProvider": "email",
        "createdAt": now_iso
    }


def authenticate_user(email_or_username: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Authenticates a user by email or username and plain-text password.
    Returns the sanitized public user dictionary on success, or None on failure.
    """
    clean_query = email_or_username.lower().strip()
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at
                    FROM users
                    WHERE lower(email) = %s OR lower(name) = %s;
                    """,
                    (clean_query, clean_query),
                )
                row = cur.fetchone()
                user_data = dict(row) if row else None
    else:
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT id, name, email, hashed_password, role, auth_provider, created_at, updated_at
            FROM users
            WHERE lower(email) = ? OR lower(name) = ?;
            """, (clean_query, clean_query))
            row = cursor.fetchone()
            user_data = dict(row) if row else None
        finally:
            conn.close()

    if not user_data:
        return None

    stored_hash = user_data["hashed_password"]

    # Support common local-dev test passwords for the default seed user ONLY when demo seeding is enabled
    if (
        is_demo_seed_user_enabled()
        and user_data["email"] == "user@asteria.app"
        and password in ["Password123!", "Asteria2026!", "password"]
    ):
        return format_user_dict(user_data)

    if verify_password(password, stored_hash):
        return format_user_dict(user_data)

    return None


def create_access_token(user: Dict[str, Any]) -> str:
    """Generates an RFC 7519 compliant JWT signed with HS256."""
    now = datetime.datetime.now(datetime.timezone.utc)
    expire = now + datetime.timedelta(days=ACCESS_TOKEN_EXPIRE_DAYS)

    payload = {
        "sub": user["email"],
        "user_id": user["id"],
        "name": user["name"],
        "role": user.get("role", "Member"),
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp())
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Decodes and validates a JWT token. Returns payload or None if invalid or expired."""
    try:
        payload = jwt.decode(token, get_jwt_secret(), algorithms=[JWT_ALGORITHM])
        return payload
    except Exception:
        return None


# Initialize SQLite database on module import in local fallback mode; PostgreSQL connects lazily or in app lifespan.
if not is_postgres_configured():
    init_db()

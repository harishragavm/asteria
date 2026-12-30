"""
ASTERIA — Phase 5.0.2: Two-Character Identity Foundation
Provides per-user avatar identity persistence ('male' or 'female') and deterministic
two-character role mapping:
- The user explicitly chooses 'male' or 'female' as their visual avatar.
- The opposite-gender template becomes the AI companion and the sole AI speaker.
- AI personality, memory ownership, and voice identity always belong strictly to the
  AI companion, never to the user's visual avatar.
- All five existing companion templates, saved character records, and SQLite memories
  remain completely preserved without schema migrations or storage refactoring.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from services.companion_templates import (
    get_companion_template,
    resolve_companion_voice_profile,
)
from services.config import is_postgres_configured
from services.database import pg_connection, pg_transaction
from services.storage_service import STORAGE_DIR

PREFS_FILE = STORAGE_DIR / "user_identity_preferences.json"
_PREFS_LOCK = threading.Lock()

VALID_USER_AVATARS = ("male", "female")

TWO_CHARACTER_MEMORY_OWNER_TYPE = "two_character"
SAVED_COMPANION_MEMORY_OWNER_TYPE = "saved_companion"
TWO_CHARACTER_MEMORY_PREFIX = "__two_character__:"

_OPPOSITE_GENDER_MAP: Dict[str, str] = {
    "male": "female",
    "female": "male",
}

_AVATAR_TEMPLATE_MAP: Dict[str, str] = {
    "male": "male_friend",
    "female": "female_friend",
}


def is_reserved_two_character_memory_id(value: Any) -> bool:
    """Returns True when an identifier uses the internal Two-Character memory namespace."""
    if not isinstance(value, str):
        return False
    return value.strip().lower().startswith("__two_character__")


def normalize_user_avatar(value: Any) -> Optional[str]:
    """Validates an explicit user avatar choice ('male' | 'female'). Never infers from name."""
    if not isinstance(value, str):
        return None
    clean = value.strip().lower()
    if clean in VALID_USER_AVATARS:
        return clean
    return None


def resolve_two_character_roles(user_avatar: Any) -> Dict[str, Any]:
    """
    Maps an explicit user avatar ('male' | 'female') to strict two-character roles:
    - user_avatar: visual representation for the human user (non-AI, non-speaking).
    - ai_companion: opposite-gender character who owns AI personality, memory, and voice.
    """
    avatar_gender = normalize_user_avatar(user_avatar)
    if avatar_gender is None:
        return {
            "configured": False,
            "user_avatar_gender": None,
            "user_avatar": None,
            "ai_companion": None,
            "ai_speaker_count": 0,
        }

    companion_gender = _OPPOSITE_GENDER_MAP[avatar_gender]
    avatar_template_id = _AVATAR_TEMPLATE_MAP[avatar_gender]
    companion_template_id = _AVATAR_TEMPLATE_MAP[companion_gender]

    avatar_tpl = get_companion_template(avatar_template_id) or {}
    companion_tpl = get_companion_template(companion_template_id) or {}
    companion_voice = resolve_companion_voice_profile(
        template_id=companion_template_id,
        companion_category=companion_gender,
    )

    user_avatar_role = {
        "role": "user_avatar",
        "gender": avatar_gender,
        "template_id": avatar_template_id,
        "label": "Male Avatar" if avatar_gender == "male" else "Female Avatar",
        "image_url": avatar_tpl.get("image_url") or f"/companions/{avatar_template_id}.png",
        "is_ai_speaker": False,
        "owns_personality": False,
        "owns_memory": False,
        "owns_voice": False,
    }

    ai_companion_role = {
        "role": "ai_companion",
        "gender": companion_gender,
        "template_id": companion_template_id,
        "companion_category": companion_gender,
        "label": companion_tpl.get("label") or ("Female Friend" if companion_gender == "female" else "Male Friend"),
        "image_url": companion_tpl.get("image_url") or f"/companions/{companion_template_id}.png",
        "default_personality": companion_tpl.get("default_personality") or "",
        "is_ai_speaker": True,
        "owns_personality": True,
        "owns_memory": True,
        "owns_voice": True,
        "voice_profile": companion_voice,
    }

    return {
        "configured": True,
        "user_avatar_gender": avatar_gender,
        "user_avatar": user_avatar_role,
        "ai_companion": ai_companion_role,
        "ai_speaker_count": 1,
    }


def _load_all_preferences() -> Dict[str, Dict[str, Any]]:
    path = Path(PREFS_FILE)
    if not path.is_file():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_all_preferences(data: Dict[str, Dict[str, Any]]) -> None:
    path = Path(PREFS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_user_identity_preference(user_id: Optional[str]) -> Dict[str, Any]:
    """Retrieves persisted per-user two-character identity mapping cleanly."""
    clean_uid = str(user_id or "").strip()
    if not clean_uid:
        return {**resolve_two_character_roles(None), "updated_at": None}

    if is_postgres_configured():
        entry: Optional[Dict[str, Any]] = None
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT user_avatar, updated_at FROM identity_preferences WHERE user_id = %s;",
                    (clean_uid,),
                )
                row = cur.fetchone()
                if row:
                    entry = dict(row)
    else:
        with _PREFS_LOCK:
            all_prefs = _load_all_preferences()
            entry = all_prefs.get(clean_uid) if isinstance(all_prefs.get(clean_uid), dict) else None

    avatar_gender = normalize_user_avatar(entry.get("user_avatar")) if entry else None
    resolved = resolve_two_character_roles(avatar_gender)
    resolved["updated_at"] = entry.get("updated_at") if (entry and avatar_gender) else None
    return resolved


def set_user_identity_preference(user_id: str, user_avatar: Any) -> Dict[str, Any]:
    """
    Validates and persists an explicit user avatar choice ('male' | 'female') per user_id.
    Raises ValueError on invalid input.
    """
    clean_uid = str(user_id or "").strip()
    if not clean_uid:
        raise ValueError("User ID is required.")

    avatar_gender = normalize_user_avatar(user_avatar)
    if avatar_gender is None:
        raise ValueError("user_avatar must be explicitly set to 'male' or 'female'.")

    now_ts = time.time()
    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO identity_preferences (user_id, user_avatar, updated_at)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET
                        user_avatar = EXCLUDED.user_avatar,
                        updated_at = EXCLUDED.updated_at;
                    """,
                    (clean_uid, avatar_gender, now_ts),
                )
    else:
        with _PREFS_LOCK:
            all_prefs = _load_all_preferences()
            all_prefs[clean_uid] = {
                "user_avatar": avatar_gender,
                "updated_at": now_ts,
            }
            _write_all_preferences(all_prefs)

    resolved = resolve_two_character_roles(avatar_gender)
    resolved["updated_at"] = now_ts
    return resolved


def resolve_two_character_memory_owner(
    user_id: Optional[str],
    identity_pref: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolves the stable SQLite memory-owner identity for configured Two-Character Mode.
    Memory is scoped strictly to `(user_id, __two_character__:<ai_template_id>)`:
    - Male user avatar -> AI companion `female_friend` owns memory (`__two_character__:female_friend`)
    - Female user avatar -> AI companion `male_friend` owns memory (`__two_character__:male_friend`)
    - Never depends on ephemeral browser session/conversation IDs or saved character IDs.
    """
    clean_uid = str(user_id or "").strip()
    if not clean_uid:
        return {
            "configured": False,
            "user_id": None,
            "memory_owner_type": None,
            "memory_owner_id": None,
            "ai_template_id": None,
        }

    pref = identity_pref if isinstance(identity_pref, dict) else get_user_identity_preference(clean_uid)
    ai_companion = pref.get("ai_companion") if pref.get("configured") else None
    ai_tpl = str((ai_companion or {}).get("template_id") or "").strip().lower()
    if ai_tpl not in ("male_friend", "female_friend"):
        return {
            "configured": False,
            "user_id": clean_uid,
            "memory_owner_type": None,
            "memory_owner_id": None,
            "ai_template_id": None,
        }

    return {
        "configured": True,
        "user_id": clean_uid,
        "memory_owner_type": TWO_CHARACTER_MEMORY_OWNER_TYPE,
        "memory_owner_id": f"{TWO_CHARACTER_MEMORY_PREFIX}{ai_tpl}",
        "ai_template_id": ai_tpl,
    }

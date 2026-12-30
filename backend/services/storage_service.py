"""
ASTERIA — Storage Service
Secure storage and asset retrieval for:
- User-uploaded reference portrait photographs
- Generated binary glTF (.glb) 3D digital human models
- Character metadata and configuration records
- Privacy-compliant image retention and deletion
"""

import os
import re
import json
import hashlib
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional

from services.config import is_postgres_configured
from services.database import json_dumps_param, pg_connection, pg_transaction

ALLOWED_CHARACTER_TYPES = {"2d", "3d"}
ALLOWED_COMPANION_CATEGORIES = {"pet", "anime", "chibi", "male", "female", "kid", "dog", "cat"}
_SAFE_IMAGE_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}\.(?:png|jpg|jpeg|webp)$",
    re.IGNORECASE,
)
_TRANSIENT_IMAGE_KEYS = ("image_data", "data_url", "avatar_data_url", "base64_image")

# Base storage directory
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
MODELS_DIR = STORAGE_DIR / "models"
CONCEPTS_DIR = STORAGE_DIR / "concepts"
CHARACTERS_FILE = STORAGE_DIR / "characters.json"
CONSENT_FILE = STORAGE_DIR / "consent_records.json"
CONCEPT_RECORDS_FILE = STORAGE_DIR / "concepts.json"
GPU_USAGE_FILE = STORAGE_DIR / "gpu_usage.json"
_STORAGE_LOCK = threading.Lock()

# Ensure directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)


def init_storage():
    """Initializes persistent storage files if not present."""
    if not CHARACTERS_FILE.is_file():
        with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)
            
    if not CONSENT_FILE.is_file():
        with open(CONSENT_FILE, "w", encoding="utf-8") as f:
            json.dump({}, f)

    if not CONCEPT_RECORDS_FILE.is_file():
        with open(CONCEPT_RECORDS_FILE, "w", encoding="utf-8") as f:
            json.dump({}, f)

    if not GPU_USAGE_FILE.is_file():
        with open(GPU_USAGE_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)


if not is_postgres_configured():
    init_storage()


def _extract_jsonb_payload(row: Any) -> Dict[str, Any]:
    if not row:
        return {}
    raw = row["payload"] if isinstance(row, dict) else row[0]
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    return {}


def save_upload_image(
    file_bytes: bytes,
    original_filename: str,
    mime_type: str = "image/jpeg",
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves an uploaded reference photo securely with content-addressed hash."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    timestamp = int(time.time())
    
    mime_l = (mime_type or "").lower()
    fname_l = (original_filename or "").lower()
    if "png" in mime_l:
        ext = ".png"
    elif "webp" in mime_l:
        ext = ".webp"
    elif "jpeg" in mime_l or "jpg" in mime_l:
        ext = ".jpg"
    elif fname_l.endswith(".png"):
        ext = ".png"
    elif fname_l.endswith(".webp"):
        ext = ".webp"
    else:
        ext = ".jpg"
        
    safe_filename = f"ref_{timestamp}_{file_hash}{ext}"
    target_path = UPLOADS_DIR / safe_filename
    
    with open(target_path, "wb") as f:
        f.write(file_bytes)
        
    meta = {
        "image_id": f"img_{file_hash}",
        "filename": safe_filename,
        "size_bytes": len(file_bytes),
        "mime_type": mime_type,
        "created_at": timestamp
    }
    if user_id:
        meta["user_id"] = user_id
    return meta


def is_safe_image_filename(filename: Any) -> bool:
    """Validates that an uploaded 2D image filename is a plain safe basename with an allowed image extension."""
    if not isinstance(filename, str):
        return False
    clean = filename.strip()
    if not clean or clean != filename:
        return False
    if ".." in clean or "/" in clean or "\\" in clean or "\x00" in clean:
        return False
    if os.path.basename(clean) != clean:
        return False
    return bool(_SAFE_IMAGE_FILENAME_RE.match(clean))


def contains_base64_image_data(value: Any) -> bool:
    """Detects inline base64 image data URIs so they are never persisted in characters.json."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        return lowered.startswith("data:image/") or ";base64," in lowered
    if isinstance(value, dict):
        return any(contains_base64_image_data(v) for v in value.values())
    if isinstance(value, list):
        return any(contains_base64_image_data(item) for item in value)
    return False


def get_upload_image_path(filename: Any) -> Optional[Path]:
    """Resolves an uploaded image filename safely inside UPLOADS_DIR without directory traversal."""
    if not is_safe_image_filename(filename):
        return None
    uploads_root = UPLOADS_DIR.resolve()
    candidate = (uploads_root / filename).resolve()
    if candidate.parent != uploads_root or not candidate.is_file():
        return None
    return candidate


def is_upload_filename_in_use_by_other_user(
    filename: str,
    current_user: Dict[str, Any],
    exclude_character_id: Optional[str] = None,
) -> bool:
    """Checks whether another user's character already owns the referenced uploaded filename."""
    if not filename:
        return False
    for char in get_all_characters():
        if exclude_character_id and char.get("id") == exclude_character_id:
            continue
        if char.get("image_filename") == filename or char.get("reference_photo") == filename:
            if not is_record_owned_by(char, current_user):
                return True
    return False


def save_3d_model(model_bytes: bytes, character_id: str) -> str:
    """Saves a binary .glb 3D digital human character model."""
    safe_filename = f"human_3d_{character_id}.glb"
    target_path = MODELS_DIR / safe_filename
    
    with open(target_path, "wb") as f:
        f.write(model_bytes)
        
    return safe_filename


def get_3d_model_path(filename: str) -> Optional[Path]:
    """Retrieves the absolute path of a stored 3D model asset."""
    # Prevent directory traversal
    clean_name = os.path.basename(filename)
    path = MODELS_DIR / clean_name
    return path if path.is_file() else None


def record_consent(record: Dict[str, Any]) -> str:
    """Records privacy confirmation and consent token."""
    consent_id = f"cst_{int(time.time())}_{hashlib.sha256(str(record).encode()).hexdigest()[:12]}"
    record["consent_id"] = consent_id
    record["recorded_at"] = int(time.time())

    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO consent_records (consent_id, user_id, recorded_at, payload)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (consent_id) DO UPDATE SET
                        user_id = EXCLUDED.user_id,
                        recorded_at = EXCLUDED.recorded_at,
                        payload = EXCLUDED.payload;
                    """,
                    (
                        consent_id,
                        str(record.get("user_id") or ""),
                        str(record["recorded_at"]),
                        json_dumps_param(record),
                    ),
                )
        return consent_id

    try:
        with open(CONSENT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}

    data[consent_id] = record

    with open(CONSENT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    return consent_id


def attach_resolved_voice_profile(character: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Returns a fresh character dict copy with the immutable server-resolved voice_profile
    derived strictly from template_id (or legacy category). Never mutates input or reads
    user-supplied name/language/voice display labels.
    """
    if not isinstance(character, dict):
        return character
    try:
        from services.companion_templates import resolve_companion_voice_profile
    except ImportError:
        from backend.services.companion_templates import resolve_companion_voice_profile

    enriched = dict(character)
    enriched["voice_profile"] = resolve_companion_voice_profile(
        template_id=enriched.get("template_id"),
        companion_category=enriched.get("companion_category"),
    )
    return enriched


def get_all_characters() -> List[Dict[str, Any]]:
    """Retrieves all user-created 3D digital human and 2D companion characters."""
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload FROM characters ORDER BY created_order DESC;")
                return [_extract_jsonb_payload(row) for row in cur.fetchall()]

    try:
        with open(CHARACTERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _prepare_character_record_for_save(character_data: Dict[str, Any]) -> tuple[Dict[str, Any], Optional[str]]:
    record = dict(character_data)
    # Never persist mutable client voice_profile blobs into persistent storage; resolved fresh on read.
    record.pop("voice_profile", None)

    for key in _TRANSIENT_IMAGE_KEYS:
        if key in record:
            if contains_base64_image_data(record[key]):
                raise ValueError("Inline base64 image data cannot be stored in character records.")
            record.pop(key, None)

    for img_key in ("image_filename", "image_url", "concept_preview_url", "reference_photo"):
        if img_key in record and contains_base64_image_data(record[img_key]):
            raise ValueError("Inline base64 image data cannot be stored in character records.")

    raw_image_filename = record.get("image_filename")
    if raw_image_filename is not None:
        if not str(raw_image_filename).strip():
            record.pop("image_filename", None)
            raw_image_filename = None
        elif not is_safe_image_filename(raw_image_filename):
            raise ValueError("Invalid character image filename.")

    char_id = record.get("id")
    if char_id:
        if isinstance(char_id, str) and char_id.strip().lower().startswith("__two_character__"):
            raise ValueError("Reserved character ID prefix is not permitted.")
    else:
        char_id = f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        record["id"] = char_id

    if record.get("template_id"):
        record["character_type"] = "2d"
        record.pop("image_filename", None)
        raw_image_filename = None
    elif raw_image_filename:
        record["image_url"] = f"/api/v1/characters/{char_id}/image"
        if not record.get("character_type") and not record.get("model_url"):
            record["character_type"] = "2d"

    if "created_at" not in record:
        record["created_at"] = time.strftime("%Y-%m-%d %H:%M")

    return record, str(raw_image_filename) if raw_image_filename else None


def save_character(character_data: Dict[str, Any]) -> Dict[str, Any]:
    """Persists a new or updated user-created character record safely under concurrency control."""
    record, raw_image_filename = _prepare_character_record_for_save(character_data)
    char_id = record["id"]

    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO characters (
                        id, user_id, concept_id, model_filename, image_filename,
                        template_id, character_type, created_at, payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        user_id = EXCLUDED.user_id,
                        concept_id = EXCLUDED.concept_id,
                        model_filename = EXCLUDED.model_filename,
                        image_filename = EXCLUDED.image_filename,
                        template_id = EXCLUDED.template_id,
                        character_type = EXCLUDED.character_type,
                        created_at = EXCLUDED.created_at,
                        payload = EXCLUDED.payload;
                    """,
                    (
                        char_id,
                        str(record.get("user_id") or ""),
                        record.get("concept_id"),
                        record.get("model_filename"),
                        raw_image_filename,
                        record.get("template_id"),
                        record.get("character_type"),
                        str(record.get("created_at") or ""),
                        json_dumps_param(record),
                    ),
                )
        return attach_resolved_voice_profile(record)

    with _STORAGE_LOCK:
        chars = get_all_characters()
        chars = [c for c in chars if c.get("id") != char_id]
        chars.insert(0, record)

        with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
            json.dump(chars, f, indent=2)

        return attach_resolved_voice_profile(record)


def _cleanup_deleted_character_assets(target: Dict[str, Any], image_still_referenced: bool) -> None:
    model_filename = target.get("model_filename")
    if model_filename:
        clean_model_name = os.path.basename(model_filename)
        model_path = MODELS_DIR / clean_model_name
        if model_path.is_file():
            try:
                os.remove(model_path)
            except Exception:
                pass
        mirrored_path = BASE_DIR.parent / "public" / "models" / clean_model_name
        if mirrored_path.is_file():
            try:
                os.remove(mirrored_path)
            except Exception:
                pass

    image_filename = target.get("image_filename")
    is_shared_template = bool(target.get("template_id")) or str(target.get("image_url") or "").startswith("/companions/")
    if not is_shared_template and is_safe_image_filename(image_filename) and not image_still_referenced:
        upload_path = get_upload_image_path(image_filename)
        if upload_path is not None:
            try:
                os.remove(upload_path)
            except OSError:
                pass


def delete_character(char_id: str) -> bool:
    """Deletes a character record and removes associated 3D models or unshared 2D images securely."""
    if is_postgres_configured():
        target: Optional[Dict[str, Any]] = None
        image_still_referenced = True
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload FROM characters WHERE id = %s FOR UPDATE;", (char_id,))
                row = cur.fetchone()
                if not row:
                    return False
                target = _extract_jsonb_payload(row)
                cur.execute("DELETE FROM characters WHERE id = %s;", (char_id,))

                image_filename = target.get("image_filename")
                if is_safe_image_filename(image_filename):
                    cur.execute(
                        """
                        SELECT 1 FROM characters
                        WHERE image_filename = %s OR payload->>'reference_photo' = %s
                        LIMIT 1;
                        """,
                        (image_filename, image_filename),
                    )
                    in_chars = cur.fetchone() is not None
                    cur.execute(
                        "SELECT 1 FROM concepts WHERE payload->>'reference_filename' = %s LIMIT 1;",
                        (image_filename,),
                    )
                    in_concepts = cur.fetchone() is not None
                    image_still_referenced = in_chars or in_concepts

        if target is not None:
            _cleanup_deleted_character_assets(target, image_still_referenced)
            try:
                from services import memory_service
                memory_service.purge_memory_for_deleted_character(char_id)
            except Exception:
                pass
        return True

    with _STORAGE_LOCK:
        chars = get_all_characters()
        target = next((c for c in chars if c.get("id") == char_id), None)

        if not target:
            return False

        remaining = [c for c in chars if c.get("id") != char_id]
        with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
            json.dump(remaining, f, indent=2)

        image_filename = target.get("image_filename")
        still_referenced = False
        if is_safe_image_filename(image_filename):
            still_referenced = any(
                c.get("image_filename") == image_filename or c.get("reference_photo") == image_filename
                for c in remaining
            ) or any(
                rec.get("reference_filename") == image_filename
                for rec in _load_concept_records().values()
            )
        _cleanup_deleted_character_assets(target, still_referenced)

        try:
            from services import memory_service
            memory_service.purge_memory_for_deleted_character(char_id)
        except Exception:
            pass

        return True


def save_concept_image(image_bytes: bytes, concept_id: str, ext: str = ".png") -> Dict[str, Any]:
    """Saves a generated 2D concept image separately from uploaded reference photographs."""
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    if clean_ext.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        clean_ext = ".png"
    image_hash = hashlib.sha256(image_bytes).hexdigest()[:12]
    safe_filename = f"concept_{concept_id}_{image_hash}{clean_ext.lower()}"
    target_path = CONCEPTS_DIR / safe_filename

    with open(target_path, "wb") as f:
        f.write(image_bytes)

    return {
        "generated_image_id": f"cimg_{image_hash}",
        "filename": safe_filename,
        "size_bytes": len(image_bytes),
    }


def get_concept_image_path(filename: str) -> Optional[Path]:
    """Retrieves the path of a stored generated concept image (prevents path traversal)."""
    clean_name = os.path.basename(filename)
    path = CONCEPTS_DIR / clean_name
    return path if path.is_file() else None


def _load_concept_records() -> Dict[str, Dict[str, Any]]:
    try:
        with open(CONCEPT_RECORDS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_concept_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Persists or updates a Phase 3 concept metadata and approval record."""
    concept_id = record.get("concept_id")
    if not concept_id:
        raise ValueError("concept_id is required when persisting a concept record.")

    if is_postgres_configured():
        with pg_transaction() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO concepts (
                        concept_id, user_id, reference_image_id, generated_filename, updated_at, payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (concept_id) DO UPDATE SET
                        user_id = EXCLUDED.user_id,
                        reference_image_id = EXCLUDED.reference_image_id,
                        generated_filename = EXCLUDED.generated_filename,
                        updated_at = EXCLUDED.updated_at,
                        payload = EXCLUDED.payload;
                    """,
                    (
                        str(concept_id),
                        str(record.get("user_id") or ""),
                        record.get("reference_image_id"),
                        record.get("generated_filename"),
                        _safe_sort_ts(record),
                        json_dumps_param(record),
                    ),
                )
        return record

    data = _load_concept_records()
    data[concept_id] = record
    with open(CONCEPT_RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return record


def get_concept_record(concept_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a persisted concept record by ID."""
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload FROM concepts WHERE concept_id = %s;", (concept_id,))
                row = cur.fetchone()
                return _extract_jsonb_payload(row) if row else None

    return _load_concept_records().get(concept_id)


def _safe_sort_ts(rec: Dict[str, Any]) -> float:
    val = rec.get("updated_at")
    if isinstance(val, (int, float)):
        return float(val)
    return 0.0


def list_concept_records(
    reference_image_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists stored concept records, optionally filtered by reference image ID and user owner."""
    if is_postgres_configured():
        clauses: List[str] = []
        params: List[Any] = []
        if reference_image_id:
            clauses.append("reference_image_id = %s")
            params.append(reference_image_id)
        if user_id:
            clauses.append("user_id = %s")
            params.append(user_id)
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT payload FROM concepts {where_sql}ORDER BY updated_at DESC;", tuple(params))
                return [_extract_jsonb_payload(row) for row in cur.fetchall()]

    records = list(_load_concept_records().values())
    if reference_image_id:
        records = [r for r in records if r.get("reference_image_id") == reference_image_id]
    if user_id:
        records = [r for r in records if r.get("user_id") == user_id]
    records.sort(key=_safe_sort_ts, reverse=True)
    return records


def is_record_owned_by(record: Dict[str, Any], current_user: Dict[str, Any]) -> bool:
    """
    Verifies whether a persisted resource belongs to current_user.
    Pre-Phase-1 legacy records without user_id are restricted to the default seed account (user@asteria.app).
    """
    owner_id = record.get("user_id")
    if owner_id:
        return owner_id == current_user.get("id")
    return (current_user.get("email") or "").lower().strip() == "user@asteria.app"


def get_characters_for_user(current_user: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Returns only character records owned by current_user, enriched with immutable server voice profiles."""
    if is_postgres_configured():
        user_id = current_user.get("id")
        is_demo_email = (current_user.get("email") or "").lower().strip() == "user@asteria.app"
        with pg_connection() as conn:
            with conn.cursor() as cur:
                if is_demo_email and user_id:
                    cur.execute(
                        "SELECT payload FROM characters WHERE user_id = %s OR user_id = '' OR user_id IS NULL ORDER BY created_order DESC;",
                        (user_id,),
                    )
                elif user_id:
                    cur.execute(
                        "SELECT payload FROM characters WHERE user_id = %s ORDER BY created_order DESC;",
                        (user_id,),
                    )
                elif is_demo_email:
                    cur.execute(
                        "SELECT payload FROM characters WHERE user_id = '' OR user_id IS NULL ORDER BY created_order DESC;"
                    )
                else:
                    return []
                chars = [_extract_jsonb_payload(row) for row in cur.fetchall()]
                return [attach_resolved_voice_profile(c) for c in chars if is_record_owned_by(c, current_user)]

    return [
        attach_resolved_voice_profile(c)
        for c in get_all_characters()
        if is_record_owned_by(c, current_user)
    ]


def get_character_by_id(char_id: str) -> Optional[Dict[str, Any]]:
    """Looks up a persisted character record by ID and enriches immutable voice_profile."""
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload FROM characters WHERE id = %s;", (char_id,))
                row = cur.fetchone()
                return attach_resolved_voice_profile(_extract_jsonb_payload(row)) if row else None

    found = next((c for c in get_all_characters() if c.get("id") == char_id), None)
    return attach_resolved_voice_profile(found) if found else None


def get_character_by_concept_id(concept_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    """Looks up a character record created from a specific Phase 3 concept for a specific owner."""
    if not concept_id or not user_id:
        return None
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT payload FROM characters WHERE concept_id = %s AND user_id = %s ORDER BY created_order DESC LIMIT 1;",
                    (concept_id, user_id),
                )
                row = cur.fetchone()
                return attach_resolved_voice_profile(_extract_jsonb_payload(row)) if row else None

    return next(
        (c for c in get_all_characters() if c.get("concept_id") == concept_id and c.get("user_id") == user_id),
        None,
    )


def get_character_by_model_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Looks up a character record by its stored .glb filename."""
    clean_name = os.path.basename(filename)
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT payload FROM characters WHERE model_filename = %s ORDER BY created_order DESC LIMIT 1;",
                    (clean_name,),
                )
                row = cur.fetchone()
                return _extract_jsonb_payload(row) if row else None

    return next((c for c in get_all_characters() if c.get("model_filename") == clean_name), None)


def get_concept_by_image_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Looks up a concept record by its stored generated preview filename."""
    clean_name = os.path.basename(filename)
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT payload FROM concepts WHERE generated_filename = %s LIMIT 1;",
                    (clean_name,),
                )
                row = cur.fetchone()
                return _extract_jsonb_payload(row) if row else None

    for rec in _load_concept_records().values():
        if rec.get("generated_filename") == clean_name:
            return rec
    return None


def extract_rig_metadata(rig_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Builds backward-compatible character rig metadata from a rig_service result."""
    res = rig_result if isinstance(rig_result, dict) else {}
    rigged = bool(res.get("rigged", False))
    caps = res.get("rig_capabilities") if isinstance(res.get("rig_capabilities"), dict) else {}
    notice: Optional[str] = None
    if not rigged:
        raw_notice = str(res.get("error") or res.get("message") or "").strip()
        notice = raw_notice[:300] if raw_notice else None
    return {
        "rigged": rigged,
        "rig_status": str(res.get("rig_status") or ("rigged" if rigged else "unrigged")),
        "rig_backend": res.get("backend_used"),
        "rig_fallback_applied": bool(res.get("fallback_applied", not rigged)),
        "rig_capabilities": caps,
        "rig_notice": notice,
    }


def get_consent_record(consent_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a persisted consent confirmation record by ID."""
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT payload FROM consent_records WHERE consent_id = %s;", (consent_id,))
                row = cur.fetchone()
                return _extract_jsonb_payload(row) if row else None

    try:
        with open(CONSENT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get(consent_id) if isinstance(data, dict) else None
    except Exception:
        return None


def record_gpu_usage(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Appends a sanitized GPU generation usage record to PostgreSQL or backend/storage/gpu_usage.json.
    Never stores secrets or fabricated billing figures.
    """
    try:
        from services.config import sanitize_sensitive_text
    except Exception:
        sanitize_sensitive_text = lambda s: str(s)

    raw_cost = entry.get("estimated_cost_usd")
    est_cost: Optional[float] = None
    if raw_cost is not None:
        try:
            f_cost = float(raw_cost)
            if f_cost == f_cost and f_cost >= 0.0:
                est_cost = round(f_cost, 4)
        except (TypeError, ValueError):
            est_cost = None

    record = {
        "usage_id": f"gpu_{int(time.time())}_{uuid.uuid4().hex[:8]}",
        "job_id": entry.get("job_id"),
        "user_id": entry.get("user_id"),
        "provider_id": sanitize_sensitive_text(str(entry.get("provider_id") or "unknown"))[:64],
        "billing_tier": str(entry.get("billing_tier") or "free")[:24],
        "model_backend": sanitize_sensitive_text(str(entry.get("model_backend") or "unknown"))[:48],
        "duration_seconds": round(max(0.0, float(entry.get("duration_seconds") or 0.0)), 3),
        "estimated_cost_usd": est_cost,
        "outcome": sanitize_sensitive_text(str(entry.get("outcome") or "unknown"))[:48],
        "timestamp": float(entry.get("timestamp") or time.time()),
    }

    try:
        if is_postgres_configured():
            with pg_transaction() as conn:
                with conn.cursor() as cur:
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
                            record["usage_id"],
                            record["user_id"],
                            record["job_id"],
                            record["provider_id"],
                            record["billing_tier"],
                            record["model_backend"],
                            record["duration_seconds"],
                            record["estimated_cost_usd"],
                            record["outcome"],
                            record["timestamp"],
                            json_dumps_param(record),
                        ),
                    )
            return record

        with _STORAGE_LOCK:
            GPU_USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
            records: List[Dict[str, Any]] = []
            if GPU_USAGE_FILE.is_file():
                try:
                    with open(GPU_USAGE_FILE, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                        if isinstance(loaded, list):
                            records = loaded
                except Exception:
                    records = []
            records.append(record)
            with open(GPU_USAGE_FILE, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
        return record
    except Exception:
        return None


def get_gpu_usage_records(
    user_id: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Queries recorded GPU usage entries safely."""
    safe_limit = max(1, min(1000, int(limit)))
    if is_postgres_configured():
        with pg_connection() as conn:
            with conn.cursor() as cur:
                if user_id:
                    cur.execute(
                        "SELECT payload FROM gpu_usage WHERE user_id = %s ORDER BY timestamp DESC LIMIT %s;",
                        (user_id, safe_limit),
                    )
                else:
                    cur.execute(
                        "SELECT payload FROM gpu_usage ORDER BY timestamp DESC LIMIT %s;",
                        (safe_limit,),
                    )
                return [_extract_jsonb_payload(row) for row in cur.fetchall()]

    with _STORAGE_LOCK:
        if not GPU_USAGE_FILE.is_file():
            return []
        try:
            with open(GPU_USAGE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                records = loaded if isinstance(loaded, list) else []
        except Exception:
            return []

    if user_id:
        records = [r for r in records if isinstance(r, dict) and r.get("user_id") == user_id]
    else:
        records = [r for r in records if isinstance(r, dict)]
    return list(reversed(records[-safe_limit:]))

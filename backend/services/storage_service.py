"""
ASTERIA — Storage Service
Secure storage and asset retrieval for:
- User-uploaded reference portrait photographs
- Generated binary glTF (.glb) 3D digital human models
- Character metadata and configuration records
- Privacy-compliant image retention and deletion
"""

import os
import json
import hashlib
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional

# Base storage directory
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
MODELS_DIR = STORAGE_DIR / "models"
CONCEPTS_DIR = STORAGE_DIR / "concepts"
CHARACTERS_FILE = STORAGE_DIR / "characters.json"
CONSENT_FILE = STORAGE_DIR / "consent_records.json"
CONCEPT_RECORDS_FILE = STORAGE_DIR / "concepts.json"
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


init_storage()


def save_upload_image(
    file_bytes: bytes,
    original_filename: str,
    mime_type: str = "image/jpeg",
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves an uploaded reference photo securely with content-addressed hash."""
    file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    timestamp = int(time.time())
    
    ext = ".jpg"
    if "png" in mime_type.lower() or original_filename.lower().endswith(".png"):
        ext = ".png"
    elif "webp" in mime_type.lower() or original_filename.lower().endswith(".webp"):
        ext = ".webp"
        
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
    
    try:
        with open(CONSENT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
        
    data[consent_id] = record
    
    with open(CONSENT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        
    return consent_id


def get_all_characters() -> List[Dict[str, Any]]:
    """Retrieves all user-created 3D digital human characters."""
    try:
        with open(CHARACTERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_character(character_data: Dict[str, Any]) -> Dict[str, Any]:
    """Persists a new or updated user-created character record safely under a lock."""
    with _STORAGE_LOCK:
        chars = get_all_characters()

        # Check if updating existing
        char_id = character_data.get("id")
        if char_id:
            chars = [c for c in chars if c.get("id") != char_id]
        else:
            char_id = f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"
            character_data["id"] = char_id

        if "created_at" not in character_data:
            character_data["created_at"] = time.strftime("%Y-%m-%d %H:%M")

        chars.insert(0, character_data)

        with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
            json.dump(chars, f, indent=2)

        return character_data


def delete_character(char_id: str) -> bool:
    """Deletes a character record and removes associated 3D models securely."""
    with _STORAGE_LOCK:
        chars = get_all_characters()
        target = next((c for c in chars if c.get("id") == char_id), None)

        if not target:
            return False

        # Remove associated model file if present
        model_filename = target.get("model_filename")
        if model_filename:
            model_path = MODELS_DIR / model_filename
            if model_path.is_file():
                try:
                    os.remove(model_path)
                except Exception:
                    pass

        remaining = [c for c in chars if c.get("id") != char_id]
        with open(CHARACTERS_FILE, "w", encoding="utf-8") as f:
            json.dump(remaining, f, indent=2)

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
    data = _load_concept_records()
    concept_id = record.get("concept_id")
    if not concept_id:
        raise ValueError("concept_id is required when persisting a concept record.")
    data[concept_id] = record
    with open(CONCEPT_RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return record


def get_concept_record(concept_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a persisted concept record by ID."""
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
    """Returns only character records owned by current_user."""
    return [c for c in get_all_characters() if is_record_owned_by(c, current_user)]


def get_character_by_id(char_id: str) -> Optional[Dict[str, Any]]:
    """Looks up a persisted character record by ID."""
    return next((c for c in get_all_characters() if c.get("id") == char_id), None)


def get_character_by_concept_id(concept_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    """Looks up a character record created from a specific Phase 3 concept for a specific owner."""
    if not concept_id or not user_id:
        return None
    return next(
        (c for c in get_all_characters() if c.get("concept_id") == concept_id and c.get("user_id") == user_id),
        None,
    )


def get_character_by_model_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Looks up a character record by its stored .glb filename."""
    clean_name = os.path.basename(filename)
    return next((c for c in get_all_characters() if c.get("model_filename") == clean_name), None)


def get_concept_by_image_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Looks up a concept record by its stored generated preview filename."""
    clean_name = os.path.basename(filename)
    for rec in _load_concept_records().values():
        if rec.get("generated_filename") == clean_name:
            return rec
    return None


def get_consent_record(consent_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a persisted consent confirmation record by ID."""
    try:
        with open(CONSENT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get(consent_id) if isinstance(data, dict) else None
    except Exception:
        return None

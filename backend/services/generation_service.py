"""
ASTERIA — Asynchronous 3D Character Generation Service
Orchestrates genuine subject-specific neural 3D character reconstruction:
- Job queue management
- Sequential progress milestones (validating, preparing_data, generating_geometry, applying_textures, preparing_rig, rigging, validating_rig, completed)
- Remote GPU Neural Reconstruction (zero predefined templates or fallback mannequins)
- Optional post-reconstruction humanoid rigging via rig_service with guaranteed static-GLB fallback
- Persistent glTF 2.0 binary asset (.glb) storage and character cataloging
- Transparent error reporting (if neural generation fails, the job explicitly fails)
"""

import base64
import io
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from PIL import Image

from services import rig_service
from services.config import get_app_env, sanitize_sensitive_text
from services.reconstruction_engine import (
    analyze_subject,
    generate_character_3d,
    reconstruction_usage_context,
)
from services.storage_service import (
    UPLOADS_DIR,
    extract_rig_metadata,
    get_character_by_concept_id,
    get_character_by_id,
    get_concept_image_path,
    get_concept_record,
    save_3d_model,
    save_character,
)

logger = logging.getLogger("asteria.generation")

# In-memory job registry
_JOBS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()

ACTIVE_3D_JOB_STATUSES = (
    "pending",
    "validating",
    "preparing_data",
    "generating_geometry",
    "applying_textures",
    "preparing_rig",
    "rigging",
    "validating_rig",
)


def create_generation_job(
    character_name: str,
    images: List[Dict[str, Any]],
    mode: str = "quick",
    style: str = "stylized",
    category_override: Optional[str] = None,
    language: str = "English",
    voice_style: str = "Warm & Lifelike",
    personality: str = "Friendly & Conversational",
    consent_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Creates a new generation job and initiates asynchronous processing."""
    job_id = f"job_{uuid.uuid4().hex[:12]}"

    job_record = {
        "job_id": job_id,
        "user_id": user_id,
        "status": "pending",
        "stage": "Job queued for neural 3D reconstruction...",
        "stage_index": 0,
        "total_stages": 8,
        "mode": mode,
        "style": style,
        "category_override": category_override,
        "character_name": character_name,
        "language": language,
        "voice_style": voice_style,
        "personality": personality,
        "consent_id": consent_id,
        "model_url": None,
        "model_filename": None,
        "character_id": None,
        "rigged": False,
        "rig_status": None,
        "rig_backend": None,
        "rig_fallback_applied": None,
        "rig_capabilities": None,
        "rig_notice": None,
        "error": None,
        "created_at": time.time(),
        "updated_at": time.time(),
    }

    with _LOCK:
        _JOBS[job_id] = job_record

    thread = threading.Thread(
        target=_process_generation_job,
        args=(job_id, images),
        daemon=True,
    )
    thread.start()

    return job_id


def _validate_concept_image_bytes(image_bytes: bytes) -> None:
    if not image_bytes or len(image_bytes) < 100:
        raise ValueError("Stored concept image is empty or corrupted.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
            if w < 64 or h < 64:
                raise ValueError(f"Stored concept image dimensions ({w}x{h}) are too small for 3D generation.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Stored concept image is invalid or corrupted.") from exc


def create_concept_3d_generation_job(
    concept_id: str,
    user_id: str,
    character_name: Optional[str] = None,
    category_override: Optional[str] = None,
    language: Optional[str] = None,
    voice_style: Optional[str] = None,
    personality: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates ownership, approval state, and stored concept image integrity on the server,
    prevents duplicate active 3D jobs for the same (user_id, concept_id), and launches
    asynchronous 3D reconstruction + rigging via the standard generation pipeline.
    """
    if not user_id:
        raise PermissionError("Authentication is required to generate a 3D character.")

    clean_cid = (concept_id or "").strip()
    if not clean_cid or "/" in clean_cid or "\\" in clean_cid or ".." in clean_cid:
        raise ValueError("Invalid concept_id.")

    record = get_concept_record(clean_cid)
    if not record:
        raise LookupError(f"Concept '{clean_cid}' not found.")

    owner_id = record.get("user_id")
    if not owner_id or owner_id != user_id:
        raise PermissionError("You do not have permission to generate 3D for another user's concept.")

    if not record.get("approved_for_phase4") or record.get("approval_status") != "approved":
        raise ValueError("Concept must be approved before generating a 3D character.")

    gen_fn = record.get("generated_filename") or ""
    concept_path = get_concept_image_path(gen_fn) if gen_fn else None
    if not concept_path or not concept_path.is_file():
        raise FileNotFoundError(f"Approved concept image for '{clean_cid}' is missing from storage.")

    _validate_concept_image_bytes(concept_path.read_bytes())

    existing_char = get_character_by_concept_id(clean_cid, user_id)
    resolved_name = (
        (character_name or "").strip()
        or (existing_char.get("name") if existing_char else None)
        or (record.get("character_name") or "").strip()
        or f"{record.get('style_label') or 'Asteria'} Character"
    )
    resolved_lang = (language or "").strip() or (existing_char.get("language") if existing_char else None) or "English"
    resolved_voice = (voice_style or "").strip() or (existing_char.get("voice") if existing_char else None) or "Warm & Lifelike"
    resolved_pers = (personality or "").strip() or (existing_char.get("personality") if existing_char else None) or "Friendly & Conversational"
    resolved_style = (record.get("style") or "realistic_3d").strip()

    with _LOCK:
        for existing_job in _JOBS.values():
            if (
                existing_job.get("user_id") == user_id
                and existing_job.get("concept_id") == clean_cid
                and existing_job.get("status") in ACTIVE_3D_JOB_STATUSES
            ):
                return {
                    "job_id": existing_job["job_id"],
                    "status": existing_job["status"],
                    "concept_id": clean_cid,
                    "character_id": existing_job.get("character_id"),
                    "deduplicated": True,
                    "message": "A 3D generation job is already in progress for this approved concept.",
                }

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_record = {
            "job_id": job_id,
            "user_id": user_id,
            "concept_id": clean_cid,
            "concept_filename": concept_path.name,
            "concept_preview_url": record.get("preview_url"),
            "reference_photo": record.get("reference_filename"),
            "existing_character_id": existing_char.get("id") if existing_char else None,
            "status": "pending",
            "stage": "Approved concept validated. Queuing 3D reconstruction...",
            "stage_index": 0,
            "total_stages": 8,
            "mode": "approved_concept",
            "style": resolved_style,
            "category_override": category_override,
            "character_name": resolved_name,
            "language": resolved_lang,
            "voice_style": resolved_voice,
            "personality": resolved_pers,
            "consent_id": record.get("consent_id"),
            "model_url": None,
            "model_filename": None,
            "character_id": existing_char.get("id") if existing_char else None,
            "rigged": False,
            "rig_status": None,
            "rig_backend": None,
            "rig_fallback_applied": None,
            "rig_capabilities": None,
            "rig_notice": None,
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        _JOBS[job_id] = job_record

    thread = threading.Thread(
        target=_process_generation_job,
        args=(job_id, []),
        daemon=True,
    )
    thread.start()

    return {
        "job_id": job_id,
        "status": "pending",
        "concept_id": clean_cid,
        "character_id": existing_char.get("id") if existing_char else None,
        "deduplicated": False,
        "message": "3D character generation started from approved concept.",
    }


def get_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves real-time status and diagnostics for a generation job."""
    with _LOCK:
        return _JOBS.get(job_id)


def get_model_job_owner(model_filename: str) -> Optional[str]:
    """Finds the owning user_id for an active or recently completed 3D job's .glb file."""
    with _LOCK:
        for job in _JOBS.values():
            if job.get("model_filename") == model_filename and job.get("user_id"):
                return job.get("user_id")
    return None


def _update_job_stage(job_id: str, status: str, stage: str, stage_index: int, **kwargs):
    with _LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update({
                "status": status,
                "stage": stage,
                "stage_index": stage_index,
                "updated_at": time.time(),
                **kwargs,
            })


def _extract_single_photo(img_obj: Dict[str, Any]) -> Tuple[Optional[bytes], Optional[str]]:
    """Extracts raw image bytes and filename from one uploaded image payload."""
    upload_data = img_obj.get("upload_data") or {}
    target_fn = upload_data.get("filename") or img_obj.get("filename")

    if target_fn:
        disk_path = UPLOADS_DIR / target_fn
        if disk_path.is_file():
            try:
                with open(disk_path, "rb") as f:
                    return f.read(), target_fn
            except Exception as e:
                logger.warning(f"Could not read upload from disk: {e}")

    data_url = img_obj.get("dataUrl") or img_obj.get("data_url")
    if data_url and "base64," in data_url:
        try:
            b64_str = data_url.split("base64,")[1]
            raw = base64.b64decode(b64_str)
            return raw, img_obj.get("name", "portrait.jpg")
        except Exception as e:
            logger.warning(f"Could not decode base64 dataUrl: {e}")

    return None, None


def _extract_all_photos(images: List[Dict[str, Any]]) -> Tuple[Optional[bytes], Optional[str], List[bytes]]:
    """Retrieves the primary reference image plus any additional multi-view images."""
    if not images:
        return None, None, []

    primary_bytes, primary_fn = _extract_single_photo(images[0])
    extras: List[bytes] = []
    for img_obj in images[1:]:
        b, _ = _extract_single_photo(img_obj)
        if b and len(b) > 100:
            extras.append(b)
    return primary_bytes, primary_fn, extras


def _process_generation_job(job_id: str, images: List[Dict[str, Any]]):
    """Executes the 6-stage subject-specific neural 3D character reconstruction pipeline."""
    try:
        job = get_job_status(job_id)
        if not job:
            return

        char_name = job.get("character_name", "Character")
        existing_char_id = job.get("existing_character_id")
        concept_id = job.get("concept_id")
        char_id = existing_char_id or f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        # Stage 1: Validating reference bytes (server-side concept image or uploaded reference)
        _update_job_stage(job_id, "validating", "Validating reference image(s) and reading pixel data...", 1)
        concept_fn = job.get("concept_filename")
        if concept_fn:
            concept_path = get_concept_image_path(concept_fn)
            if not concept_path or not concept_path.is_file():
                raise FileNotFoundError("Approved concept image is missing from storage.")
            photo_bytes = concept_path.read_bytes()
            _validate_concept_image_bytes(photo_bytes)
            photo_fn = job.get("reference_photo")
            extra_images = []
        else:
            photo_bytes, photo_fn, extra_images = _extract_all_photos(images)
            if not photo_bytes or len(photo_bytes) < 100:
                raise ValueError("Uploaded reference image is missing or invalid. Please re-upload your image.")

        # Stage 2: Subject detection & foreground analysis
        classification = analyze_subject(photo_bytes)
        category_override = job.get("category_override")
        selected_category = category_override or classification.get("category", "human")
        selected_style = job.get("style", "stylized")
        subj_display = classification.get("category_display", "3D Character")

        _update_job_stage(
            job_id,
            "preparing_data",
            f"Subject detected: {subj_display}. Preparing {selected_style} 360° neural 3D synthesis...",
            2,
        )

        # Stage 3: Neural 3D Shape & 360° PBR Texture Generation (Remote GPU)
        _update_job_stage(
            job_id,
            "generating_geometry",
            "Generating genuine 3D mascot geometry & 360° AI-painted PBR textures...",
            3,
        )

        # Stage 4: Executing neural 3D reconstruction
        with reconstruction_usage_context(job_id=job_id, user_id=job.get("user_id")):
            glb_data, diagnostics = generate_character_3d(
                character_name=char_name,
                photo_bytes=photo_bytes,
                style=selected_style,
                category_override=category_override,
                extra_images=extra_images,
            )

        _update_job_stage(
            job_id,
            "applying_textures",
            f"Generated 3D PBR textures ({diagnostics.get('texture_mode', 'ai_multiview_pbr')})...",
            4,
        )

        # Stage 5-7: Optional humanoid rigging stage with guaranteed static-GLB fallback
        _update_job_stage(
            job_id,
            "preparing_rig",
            f"Validated {diagnostics.get('num_vertices', 0):,} vertices via {diagnostics.get('engine_used', 'neural')}. Preparing optional 3D rigging...",
            5,
        )

        def _on_rig_stage(stage_key: str, stage_msg: str) -> None:
            stage_map = {
                "preparing_rig": ("preparing_rig", 5),
                "rigging": ("rigging", 6),
                "validating_rig": ("validating_rig", 7),
            }
            st_name, st_idx = stage_map.get(stage_key, ("preparing_rig", 5))
            _update_job_stage(job_id, st_name, stage_msg, st_idx)

        try:
            rig_result = rig_service.process_rig_stage(
                glb_bytes=glb_data,
                character_name=char_name,
                category=diagnostics.get("category", selected_category),
                style=selected_style,
                is_fullbody=bool(diagnostics.get("is_fullbody", True)),
                landmarks=classification,
                require_geometry_validation=True,
                stage_callback=_on_rig_stage,
            )
        except Exception as rig_exc:
            safe_err = sanitize_sensitive_text(str(rig_exc))
            logger.warning("Unexpected rig stage error for job %s; preserving static GLB: %s", job_id, safe_err)
            rig_result = {
                "glb_bytes": glb_data,
                "rigged": False,
                "rig_status": rig_service.RIG_STATUS_FAILED,
                "rig_capabilities": rig_service.inspect_rig_capabilities(glb_data),
                "backend_used": None,
                "fallback_applied": True,
                "message": "Rigging failed safely; original static GLB preserved.",
                "error": safe_err,
            }

        final_glb_bytes = rig_result.get("glb_bytes") or glb_data
        rig_meta = extract_rig_metadata(rig_result)
        diagnostics["file_size_bytes"] = len(final_glb_bytes)
        diagnostics.update(rig_meta)

        # Save final validated GLB asset (rigged or exact original static GLB) to persistent backend storage
        model_filename = save_3d_model(final_glb_bytes, char_id)
        model_url = f"/api/v1/studio/models/{model_filename}"

        # Narrow safeguard: never expose private user GLBs in unauthenticated public/models in production
        mirror_flag = (os.getenv("MIRROR_MODELS_TO_PUBLIC") or "true").strip().lower() not in ("0", "false", "no", "off")
        if get_app_env() != "production" and mirror_flag:
            public_models_dir = Path(__file__).resolve().parent.parent.parent / "public" / "models"
            if public_models_dir.is_dir():
                try:
                    with open(public_models_dir / model_filename, "wb") as pf:
                        pf.write(final_glb_bytes)
                except Exception as pe:
                    logger.warning(f"Could not mirror GLB to public/models: {pe}")

        avatar_color = "#D8DFD2"
        if classification.get("dominant_palette"):
            avatar_color = classification["dominant_palette"][0]

        existing_rec = get_character_by_id(char_id) if existing_char_id else None
        base_record = dict(existing_rec) if isinstance(existing_rec, dict) else {}

        character_record = {
            **base_record,
            "id": char_id,
            "user_id": job.get("user_id"),
            "name": char_name,
            "language": job.get("language", base_record.get("language", "English")),
            "voice": job.get("voice_style", base_record.get("voice", "Warm & Lifelike")),
            "personality": job.get("personality", base_record.get("personality", "Friendly & Conversational")),
            "expression": "Rigged 3D Character" if rig_meta["rigged"] else "Neural 3D Character",
            "status": "model_ready",
            "model_url": model_url,
            "model_filename": model_filename,
            "reference_photo": photo_fn or base_record.get("reference_photo"),
            "avatar_color": base_record.get("avatar_color") or avatar_color,
            "category": diagnostics.get("category", selected_category),
            "category_display": diagnostics.get("category_display", subj_display),
            "style": selected_style,
            "engine_used": diagnostics.get("engine_used", "neural_trellis_360_pbr"),
            "texture_mode": diagnostics.get("texture_mode", "ai_multiview_pbr"),
            "num_vertices": diagnostics.get("num_vertices"),
            "num_triangles": diagnostics.get("num_triangles"),
            "tag": f"{diagnostics.get('category_display', subj_display)} ({selected_style.capitalize()})",
            "generation_mode": job.get("mode", "quick"),
            "reference_images_count": 1 if concept_fn else (len(images) if images else 0),
            **rig_meta,
        }
        if concept_id:
            character_record["concept_id"] = concept_id
        if job.get("concept_preview_url") or base_record.get("concept_preview_url"):
            character_record["concept_preview_url"] = job.get("concept_preview_url") or base_record.get("concept_preview_url")

        saved_char = save_character(character_record)

        # Stage 8: Completed
        completion_msg = (
            "Subject-specific 3D character reconstructed, rigged, and exported successfully!"
            if rig_meta["rigged"]
            else "Subject-specific 3D character reconstructed and exported successfully!"
        )
        _update_job_stage(
            job_id,
            "completed",
            completion_msg,
            8,
            model_url=model_url,
            model_filename=model_filename,
            character_id=char_id,
            character=saved_char,
            diagnostics=diagnostics,
            **rig_meta,
        )

    except Exception as e:
        safe_err = sanitize_sensitive_text(str(e))
        logger.error("Generation job %s failed: %s", job_id, safe_err, exc_info=True)
        _update_job_stage(
            job_id,
            "failed",
            f"Generation failed: {safe_err}",
            0,
            error=safe_err,
        )

"""
ASTERIA — Asynchronous 3D Character Generation Service
Orchestrates genuine subject-specific neural 3D character reconstruction:
- Job queue management
- Sequential progress milestones (validating, preparing_data, generating_geometry, applying_textures, preparing_rig, completed)
- Remote GPU Neural Reconstruction (zero predefined templates or fallback mannequins)
- Persistent glTF 2.0 binary asset (.glb) storage and character cataloging
- Transparent error reporting (if neural generation fails, the job explicitly fails)
"""

import time
import uuid
import base64
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from services.reconstruction_engine import generate_character_3d, analyze_subject
from services.storage_service import save_3d_model, save_character, UPLOADS_DIR

logger = logging.getLogger("asteria.generation")

# In-memory job registry
_JOBS: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()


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
        "total_stages": 6,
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
        char_id = f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        # Stage 1: Validating uploaded image bytes
        _update_job_stage(job_id, "validating", "Validating uploaded image(s) and reading pixel data...", 1)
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

        # Stage 5: Validated binary glTF export
        _update_job_stage(
            job_id,
            "preparing_rig",
            f"Validated {diagnostics.get('num_vertices', 0):,} vertices via {diagnostics.get('engine_used', 'neural')}. Finalizing GLB...",
            5,
        )

        # Save model asset to persistent backend storage
        model_filename = save_3d_model(glb_data, char_id)
        model_url = f"/api/v1/studio/models/{model_filename}"

        # Mirror copy to public/models for dual-channel availability
        public_models_dir = Path(__file__).resolve().parent.parent.parent / "public" / "models"
        if public_models_dir.is_dir():
            try:
                with open(public_models_dir / model_filename, "wb") as pf:
                    pf.write(glb_data)
            except Exception as pe:
                logger.warning(f"Could not mirror GLB to public/models: {pe}")

        avatar_color = "#D8DFD2"
        if classification.get("dominant_palette"):
            avatar_color = classification["dominant_palette"][0]

        character_record = {
            "id": char_id,
            "user_id": job.get("user_id"),
            "name": char_name,
            "language": job.get("language", "English"),
            "voice": job.get("voice_style", "Warm & Lifelike"),
            "personality": job.get("personality", "Friendly & Conversational"),
            "expression": "Neural 3D Character",
            "model_url": model_url,
            "model_filename": model_filename,
            "reference_photo": photo_fn,
            "avatar_color": avatar_color,
            "category": diagnostics.get("category", selected_category),
            "category_display": diagnostics.get("category_display", subj_display),
            "style": selected_style,
            "engine_used": diagnostics.get("engine_used", "neural_trellis_360_pbr"),
            "texture_mode": diagnostics.get("texture_mode", "ai_multiview_pbr"),
            "num_vertices": diagnostics.get("num_vertices"),
            "num_triangles": diagnostics.get("num_triangles"),
            "tag": f"{diagnostics.get('category_display', subj_display)} ({selected_style.capitalize()})",
            "generation_mode": job.get("mode", "quick"),
            "reference_images_count": len(images) if images else 0,
        }
        saved_char = save_character(character_record)

        # Stage 6: Completed
        _update_job_stage(
            job_id,
            "completed",
            "Subject-specific 3D character reconstructed and exported successfully!",
            6,
            model_url=model_url,
            model_filename=model_filename,
            character_id=char_id,
            character=saved_char,
            diagnostics=diagnostics,
        )

    except Exception as e:
        logger.error(f"Generation job {job_id} failed: {e}", exc_info=True)
        _update_job_stage(
            job_id,
            "failed",
            f"Generation failed: {str(e)}",
            0,
            error=str(e),
        )

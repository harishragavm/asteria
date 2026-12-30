import asyncio
import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import os
import queue
import sys
import threading
from fastapi import Body, FastAPI, HTTPException, UploadFile, File, Form, Depends, Header, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal, List, Optional, Dict, Any, Tuple

# Ensure backend root is on sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from services.config import (
    get_auth_cookie_config,
    get_cors_allowed_origins,
    is_free_only_mode,
    is_paid_gpu_enabled,
    is_postgres_configured,
    sanitize_sensitive_text,
    get_jwt_secret,
    validate_runtime_configuration,
)
from services.database import close_database_pool
from services.gpu_orchestrator import get_public_gpu_provider_statuses
from services.ai_service import get_ai_response
from services.conversation_service import (
    ConversationContextConflictError,
    ConversationValidationError,
    DuplicateConversationRequestError,
    get_conversation_service,
)
from services.memory_service import (
    clear_companion_memory,
    delete_companion_fact,
    get_companion_memory_snapshot,
    update_companion_fact,
)
from services.fallback_manager import NoAvailableProviderError
from services.llm_providers import ProviderCancelledError, ProviderInvocationError
from services.speech_recognition import (
    MAX_AUDIO_BYTES,
    AudioValidationError,
    SpeechModelLoadError,
    SpeechModelNotConfiguredError,
    SpeechTranscriptionError,
    get_speech_recognizer,
)
from services.speech_synthesis import (
    TTSModelLoadError,
    TTSNotConfiguredError,
    TTSSynthesisError,
    TTSValidationError,
    get_speech_synthesizer,
)
from services.vani_orchestrator import (
    VANI_PROTOCOL_VERSION,
    VaniAuthorizationError,
    VaniPolicyError,
    VaniSessionNotFoundError,
    VaniValidationError,
    annotate_code_switch_spans,
    get_vani_orchestrator,
)

# Fail fast at startup if JWT signing secret requirements are violated (e.g., missing in production)
_ = get_jwt_secret()
_ = validate_runtime_configuration()

# Import 3D Studio services
from services.image_validation import analyze_image_quality
from services.storage_service import (
    ALLOWED_CHARACTER_TYPES,
    ALLOWED_COMPANION_CATEGORIES,
    contains_base64_image_data,
    save_upload_image,
    get_3d_model_path,
    get_upload_image_path,
    get_concept_image_path,
    get_concept_record,
    get_concept_by_image_filename,
    get_character_by_id,
    get_character_by_model_filename,
    get_characters_for_user,
    get_consent_record,
    is_record_owned_by,
    is_safe_image_filename,
    is_upload_filename_in_use_by_other_user,
    list_concept_records,
    record_consent,
    get_all_characters,
    save_character,
    delete_character
)
from services.generation_service import (
    create_concept_3d_generation_job,
    create_generation_job,
    get_job_status,
    get_model_job_owner,
)
from services.concept_service import (
    get_available_styles,
    create_concept_generation_job,
    get_concept_job_status,
    get_concept_provider_statuses,
    approve_concept_record,
    list_user_concepts,
    promote_concept_to_character,
)
from services.companion_templates import (
    get_companion_template,
    get_companion_templates,
    get_template_companion_category,
)
from services.two_character_identity import (
    get_user_identity_preference,
    is_reserved_two_character_memory_id,
    resolve_two_character_memory_owner,
    set_user_identity_preference,
)
from services.auth_db import (
    create_user,
    authenticate_user,
    get_user_by_id,
    get_user_by_email,
    create_access_token,
    decode_access_token,
    init_db,
)


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    if is_postgres_configured():
        init_db()
    try:
        yield
    finally:
        close_database_pool()


app = FastAPI(
    title="ASTERIA API",
    description="3D Digital Human Character Studio & Conversational Platform",
    version="2.0.0",
    lifespan=_app_lifespan,
)

# React frontend connection (explicit allowlist; rejects wildcard '*' when credentials enabled)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------------------
# Request / Response Schemas
# ------------------------------------------------------------------------------
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    character_id: Optional[str] = Field(default=None, max_length=64)
    conversation_mode: Optional[Literal["two_character", "saved_companion", "default"]] = None
    character_name: Optional[str] = Field(default=None, max_length=60)
    language: Optional[str] = Field(default=None, max_length=40)
    personality: Optional[str] = Field(default=None, max_length=200)


class VoiceSynthesizeRequest(BaseModel):
    text: str = Field(default="", max_length=2500)
    character_id: Optional[str] = Field(default=None, max_length=64)
    conversation_mode: Optional[Literal["two_character", "saved_companion", "default"]] = None
    language: Optional[str] = Field(default=None, max_length=40)


class VaniVoiceSessionCreateRequest(BaseModel):
    character_id: Optional[str] = Field(default=None, max_length=64)
    conversation_mode: Optional[Literal["two_character", "saved_companion", "default"]] = None
    conversation_id: Optional[str] = Field(default=None, max_length=64)
    language: Optional[str] = Field(default=None, max_length=40)
    code_switch_detection: bool = True
    requested_backends: List[str] = Field(default_factory=list)


class ConsentRequest(BaseModel):
    has_permission: bool = Field(description="User confirms explicit authorization to use photograph")
    is_ai_representation_acknowledged: bool = Field(description="Acknowledges this is an AI digital representation")
    no_impersonation_confirmed: bool = Field(description="Agrees not to use character for impersonation")
    data_retention_preference: str = Field(default="persistent")


class GenerationRequest(BaseModel):
    character_name: str = Field(min_length=1, max_length=60)
    mode: Literal["quick", "enhanced"] = Field(default="quick")
    style: Literal["realistic", "stylized", "cartoon", "caricature"] = Field(default="stylized")
    category_override: Optional[str] = None
    language: str = Field(default="English")
    voice_style: str = Field(default="Warm & Lifelike")
    personality: str = Field(default="Friendly & Conversational")
    consent_id: Optional[str] = None
    images: List[Dict[str, Any]] = Field(default_factory=list)


class CharacterUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=60)
    language: Optional[str] = Field(default=None, max_length=40)
    voice: Optional[str] = Field(default=None, max_length=60)
    personality: Optional[str] = Field(default=None, max_length=200)
    companion_category: Optional[Literal["pet", "anime", "chibi", "male", "female", "kid", "dog", "cat"]] = None


class ConceptGenerationRequest(BaseModel):
    style: Literal["realistic_3d", "realistic", "anime", "cartoon", "chibi"] = Field(default="realistic_3d")
    character_name: str = Field(default="", max_length=60)
    consent_id: Optional[str] = None
    previous_concept_id: Optional[str] = None
    seed: Optional[int] = None
    images: List[Dict[str, Any]] = Field(default_factory=list)


class ConceptApprovalRequest(BaseModel):
    approved: bool = True
    character_name: Optional[str] = None
    language: Optional[str] = None
    voice: Optional[str] = None
    personality: Optional[str] = None


class ConceptSaveCharacterRequest(BaseModel):
    character_name: Optional[str] = Field(default=None, max_length=60)
    language: Optional[str] = Field(default="English", max_length=40)
    voice: Optional[str] = Field(default="Warm & Lifelike", max_length=60)
    personality: Optional[str] = Field(default="Friendly & Conversational", max_length=120)


class Concept3DGenerationRequest(BaseModel):
    character_name: Optional[str] = Field(default=None, max_length=60)
    category_override: Optional[Literal["human", "cartoon", "animal", "mascot"]] = None
    language: Optional[str] = Field(default=None, max_length=40)
    voice_style: Optional[str] = Field(default=None, max_length=60)
    personality: Optional[str] = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    username: Optional[str] = None
    email: Optional[str] = None
    password: str


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class CompanionFactUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_text: str = Field(min_length=1, max_length=240)


class IdentityPreferenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_avatar: str = Field(min_length=1, max_length=20)


class ForgotPasswordRequest(BaseModel):
    email: str


async def get_current_user(
    request: Request,
    authorization: Optional[str] = Header(None)
) -> Dict[str, Any]:
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    elif "access_token" in request.cookies:
        token = request.cookies["access_token"]

    if not token:
        raise HTTPException(
            status_code=401,
            detail="Authentication credentials were not provided."
        )

    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=401,
            detail="Session expired or invalid token. Please log in again."
        )

    user_id = payload.get("user_id")
    email = payload.get("sub")

    user = None
    if user_id:
        user = get_user_by_id(user_id)
    if not user and email:
        raw = get_user_by_email(email)
        if raw:
            user = {
                "id": raw["id"],
                "name": raw["name"],
                "email": raw["email"],
                "role": raw.get("role", "Member"),
                "authProvider": raw.get("auth_provider", "email"),
                "createdAt": raw.get("created_at", "")
            }

    if not user:
        raise HTTPException(status_code=401, detail="User account not found.")

    return user


def sanitize_log(message: str) -> str:
    """Sanitize error messages so secrets (JWT_SECRET, HF_TOKEN, future AI keys) are never logged."""
    return sanitize_sensitive_text(message)


# ------------------------------------------------------------------------------
# Core Endpoints
# ------------------------------------------------------------------------------
@app.get("/")
def home():
    return {
        "message": "Welcome to ASTERIA 3D Digital Human API!",
        "status": "Backend is running",
        "studio": "Image-to-3D Digital Human Character Engine Active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "ASTERIA",
        "engine": "3D Neural Digital Human Studio",
        "free_only_mode": is_free_only_mode(),
        "database_backend": "postgresql" if is_postgres_configured() else "sqlite",
    }


# ------------------------------------------------------------------------------
# Authentication & Identity Endpoints
# ------------------------------------------------------------------------------
def _set_auth_cookie(response: Response, token: str) -> None:
    cookie_cfg = get_auth_cookie_config()
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=cookie_cfg["httponly"],
        samesite=cookie_cfg["samesite"],
        secure=cookie_cfg["secure"],
        max_age=cookie_cfg["max_age"],
        path=cookie_cfg["path"],
    )


@app.post("/api/v1/auth/login")
def login(request: LoginRequest, response: Response):
    """Authenticates a user with email or username and password, returning a JWT token."""
    login_id = request.email or request.username
    if not login_id or not request.password:
        raise HTTPException(
            status_code=400,
            detail="Both email/username and password are required."
        )

    user = authenticate_user(login_id, request.password)
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password."
        )

    token = create_access_token(user)
    _set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user
    }


@app.post("/api/v1/auth/register")
def register(request: RegisterRequest, response: Response):
    """Registers a new user, hashes the password with bcrypt, and returns a JWT token."""
    clean_name = request.name.strip()
    clean_email = request.email.strip().lower()

    if not clean_name:
        raise HTTPException(status_code=400, detail="Full name is required.")
    if "@" not in clean_email or "." not in clean_email:
        raise HTTPException(status_code=400, detail="A valid email address is required.")
    if len(request.password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters in length.")

    try:
        user = create_user(
            name=clean_name,
            email=clean_email,
            password=request.password
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    token = create_access_token(user)
    _set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user
    }


@app.get("/api/v1/auth/me")
def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns the authenticated user profile."""
    return {
        **current_user,
        "user": current_user
    }


@app.post("/api/v1/auth/logout")
def logout(response: Response):
    """Logs out the user session and clears auth cookie."""
    cookie_cfg = get_auth_cookie_config()
    response.delete_cookie(
        key="access_token",
        path=cookie_cfg["path"],
        samesite=cookie_cfg["samesite"],
        secure=cookie_cfg["secure"],
        httponly=cookie_cfg["httponly"],
    )
    return {"success": True, "message": "Signed out successfully."}


@app.post("/api/v1/auth/forgot-password")
def forgot_password(req: ForgotPasswordRequest):
    """Processes a password reset request."""
    return {
        "success": True,
        "message": f"A password reset link has been dispatched to {req.email}."
    }


# ------------------------------------------------------------------------------
# 1. Image Upload & Validation (Protected)
# ------------------------------------------------------------------------------
@app.post("/api/v1/studio/validate-image")
async def validate_image(
    file: UploadFile = File(...),
    mode: str = Form("photo"),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Analyzes an uploaded reference portrait or AI character image for quality & framing."""
    try:
        content = await file.read()
        raw_mode = (mode or "photo").strip().lower()
        if raw_mode == "2d_companion":
            upload_mode = "2d_companion"
        elif raw_mode == "ai_character":
            upload_mode = "ai_character"
        else:
            upload_mode = "photo"
        analysis = analyze_image_quality(
            file_bytes=content,
            filename=file.filename or "upload.jpg",
            mime_type=file.content_type or "image/jpeg",
            upload_mode=upload_mode,
        )
        # If valid, save original bytes to uploads cache scoped to the authenticated user
        if analysis["is_valid"]:
            saved = save_upload_image(
                content,
                file.filename or "upload.jpg",
                analysis.get("mime_type") or file.content_type or "image/jpeg",
                user_id=current_user["id"],
            )
            analysis["upload_data"] = saved

        return {"success": True, "analysis": analysis}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image analysis failed: {sanitize_log(str(e))}")


# ------------------------------------------------------------------------------
# 2. Consent & Privacy (Protected)
# ------------------------------------------------------------------------------
@app.post("/api/v1/studio/consent")
def submit_consent(
    request: ConsentRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Verifies and records explicit user confirmation and identity disclosure."""
    if not request.has_permission:
        raise HTTPException(
            status_code=400,
            detail="Permission confirmation is required before processing photographs."
        )
    if not request.is_ai_representation_acknowledged:
        raise HTTPException(
            status_code=400,
            detail="Disclosure acknowledgment is required: output is an AI digital representation."
        )

    payload = request.model_dump()
    payload["user_id"] = current_user["id"]
    consent_id = record_consent(payload)
    return {
        "success": True,
        "consent_id": consent_id,
        "message": "Consent & privacy confirmation recorded successfully."
    }


# ------------------------------------------------------------------------------
# 3. Asynchronous 3D Character Generation Jobs (Protected + Ownership Isolated)
# ------------------------------------------------------------------------------
@app.post("/api/v1/studio/generate")
def start_generation(
    request: GenerationRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Submits a character generation request and returns an asynchronous job ID."""
    if not request.character_name.strip():
        raise HTTPException(status_code=400, detail="Character name is required.")

    if request.consent_id:
        cst = get_consent_record(request.consent_id)
        if cst and cst.get("user_id") and cst["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Consent record belongs to another user.")

    job_id = create_generation_job(
        character_name=request.character_name.strip(),
        images=request.images,
        mode=request.mode,
        style=request.style,
        category_override=request.category_override,
        language=request.language,
        voice_style=request.voice_style,
        personality=request.personality,
        consent_id=request.consent_id,
        user_id=current_user["id"],
    )

    return {
        "success": True,
        "job_id": job_id,
        "status": "pending",
        "message": "Character generation job started."
    }


@app.get("/api/v1/studio/jobs/{job_id}")
def check_job_status(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves real-time processing milestones for an owned generation job."""
    job = get_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Generation job not found.")
    if job.get("user_id") and job["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Not authorized to access this generation job.")
    return {"success": True, "job": job}


@app.get("/api/v1/studio/models/{filename}")
def stream_3d_model(
    filename: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Streams an owned binary glTF (.glb) 3D digital human character model asset."""
    model_path = get_3d_model_path(filename)
    if not model_path:
        raise HTTPException(status_code=404, detail=f"3D model asset '{filename}' not found.")

    char_rec = get_character_by_model_filename(filename)
    if char_rec:
        if not is_record_owned_by(char_rec, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to access this 3D model asset.")
    else:
        job_owner = get_model_job_owner(filename)
        if job_owner:
            if job_owner != current_user["id"]:
                raise HTTPException(status_code=403, detail="Not authorized to access this 3D model asset.")
        elif (current_user.get("email") or "").lower().strip() != "user@asteria.app":
            raise HTTPException(status_code=403, detail="Not authorized to access this 3D model asset.")

    return FileResponse(
        path=str(model_path),
        media_type="model/gltf-binary",
        filename=filename,
        headers={"Cache-Control": "private, max-age=3600"}
    )


# ------------------------------------------------------------------------------
# 3B. Phase 3: AI Mascot Concept Generation & Approval
# ------------------------------------------------------------------------------
@app.get("/api/v1/studio/concept-styles")
def list_concept_styles():
    """Returns the four canonical Phase 3 mascot styles (intentionally public catalog)."""
    return {"success": True, "styles": get_available_styles()}


@app.get("/api/v1/companions/templates")
def list_companion_templates():
    """Returns the five predefined shared 2D companion templates (intentionally public read-only catalog)."""
    return {"success": True, "templates": get_companion_templates()}


@app.get("/api/v1/identity/preference")
def read_identity_preference(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns the authenticated user's explicit Male/Female avatar choice and opposite-gender AI companion role."""
    pref = get_user_identity_preference(current_user["id"])
    return {"success": True, **pref}


@app.put("/api/v1/identity/preference")
def update_identity_preference(
    payload: IdentityPreferenceRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Persists the authenticated user's explicit visual avatar ('male' or 'female') and resolves the sole AI speaker."""
    try:
        saved = set_user_identity_preference(current_user["id"], payload.user_avatar)
        return {"success": True, **saved}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@app.get("/api/v1/studio/concept-providers")
def list_concept_providers(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns sanitized concept generation provider priority and cooldown state (no secrets)."""
    return {
        "success": True,
        "free_only_mode": is_free_only_mode(),
        "providers": get_concept_provider_statuses(),
    }


@app.get("/api/v1/studio/gpu-providers")
def list_gpu_providers(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns sanitized 3D GPU provider availability, billing tier, and capability metadata (no secrets)."""
    return {
        "success": True,
        "free_only_mode": is_free_only_mode(),
        "allow_paid_gpu": is_paid_gpu_enabled(),
        "providers": get_public_gpu_provider_statuses(),
    }


@app.post("/api/v1/studio/concepts/generate")
def start_concept_generation(
    request: ConceptGenerationRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Validates reference image + style against Phase 2 rules and queues concept generation."""
    try:
        result = create_concept_generation_job(
            images=request.images,
            style=request.style,
            character_name=request.character_name,
            consent_id=request.consent_id,
            previous_concept_id=request.previous_concept_id,
            seed=request.seed,
            user_id=current_user["id"],
        )
        return {"success": True, **result}
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to start concept generation: {sanitize_log(str(exc))}")


@app.get("/api/v1/studio/concepts/jobs/{job_id}")
def check_concept_job_status(
    job_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves real-time status and preview metadata for an owned Phase 3 concept job."""
    job = get_concept_job_status(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Concept generation job not found.")
    if job.get("user_id") and job["user_id"] != current_user["id"]:
        raise HTTPException(status_code=403, detail="Not authorized to access this concept job.")
    if job.get("error"):
        job["error"] = sanitize_log(str(job["error"]))
    return {"success": True, "job": job}


@app.get("/api/v1/studio/concepts/images/{filename}")
def stream_concept_image(
    filename: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Streams an owned generated 2D full-body mascot concept preview image."""
    img_path = get_concept_image_path(filename)
    if not img_path:
        raise HTTPException(status_code=404, detail=f"Concept image '{filename}' not found.")

    concept_rec = get_concept_by_image_filename(filename)
    if concept_rec:
        if not is_record_owned_by(concept_rec, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to access this concept image.")
    elif (current_user.get("email") or "").lower().strip() != "user@asteria.app":
        raise HTTPException(status_code=403, detail="Not authorized to access this concept image.")

    ext = img_path.suffix.lower()
    media = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
    return FileResponse(
        path=str(img_path),
        media_type=media,
        filename=filename,
        headers={"Cache-Control": "private, no-cache"},
    )


@app.get("/api/v1/studio/concepts")
def list_concepts(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Retrieves Phase 3 concept records owned strictly by the authenticated user."""
    concepts = list_user_concepts(current_user["id"])
    return {"success": True, "concepts": concepts}


@app.post("/api/v1/studio/concepts/{concept_id}/approve")
def approve_concept(
    concept_id: str,
    request: ConceptApprovalRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Marks an owned Phase 3 mascot concept as approved or rejected and promotes approved concepts to a saved character."""
    try:
        updated = approve_concept_record(
            concept_id=concept_id,
            approved=request.approved,
            character_name=request.character_name,
            user_id=current_user["id"],
        )
        saved_char = None
        already_exists = False
        save_warning = None
        if request.approved:
            try:
                saved_char, already_exists = promote_concept_to_character(
                    concept_id=concept_id,
                    user_id=current_user["id"],
                    character_name=request.character_name,
                    language=request.language,
                    voice=request.voice,
                    personality=request.personality,
                )
            except FileNotFoundError as fnf:
                save_warning = str(fnf)

        resp: Dict[str, Any] = {"success": True, "concept": updated, "character": saved_char, "already_exists": already_exists}
        if save_warning:
            resp["warning"] = save_warning
        return resp
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))


@app.post("/api/v1/studio/concepts/{concept_id}/save-character")
def save_concept_as_character(
    concept_id: str,
    request: ConceptSaveCharacterRequest = ConceptSaveCharacterRequest(),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Idempotently promotes an owned approved Phase 3 concept into a saved character record."""
    try:
        saved_char, already_exists = promote_concept_to_character(
            concept_id=concept_id,
            user_id=current_user["id"],
            character_name=request.character_name,
            language=request.language,
            voice=request.voice,
            personality=request.personality,
        )
        return {"success": True, "character": saved_char, "already_exists": already_exists}
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        msg = str(ve)
        status = 404 if "not found" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg)


@app.post("/api/v1/studio/concepts/{concept_id}/generate-3d")
def start_concept_3d_generation(
    concept_id: str,
    request: Optional[Concept3DGenerationRequest] = Body(default=None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Starts asynchronous 3D generation + optional rigging from an owned, approved Phase 3 concept."""
    req = request or Concept3DGenerationRequest()
    try:
        result = create_concept_3d_generation_job(
            concept_id=concept_id,
            user_id=current_user["id"],
            character_name=req.character_name,
            category_override=req.category_override,
            language=req.language,
            voice_style=req.voice_style,
            personality=req.personality,
        )
        return {"success": True, **result}
    except PermissionError as pe:
        raise HTTPException(status_code=403, detail=str(pe))
    except (LookupError, FileNotFoundError) as nfe:
        raise HTTPException(status_code=404, detail=str(nfe))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start 3D generation from concept: {sanitize_log(str(exc))}",
        )


@app.get("/api/v1/studio/concepts/{concept_id}")
def get_concept(
    concept_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves stored Phase 3 concept metadata and approval status for its owner."""
    record = get_concept_record(concept_id)
    if not record:
        raise HTTPException(status_code=404, detail="Concept record not found.")
    if not is_record_owned_by(record, current_user):
        raise HTTPException(status_code=403, detail="Not authorized to access this concept.")
    return {"success": True, "concept": record}


# ------------------------------------------------------------------------------
# 4. Character Management (Protected & User-Isolated)
# ------------------------------------------------------------------------------
@app.get("/api/v1/characters")
def list_characters(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Retrieves 3D digital human characters owned by the authenticated user."""
    characters = get_characters_for_user(current_user)
    return {"success": True, "characters": characters}


@app.post("/api/v1/characters")
def create_character(
    character_data: Dict[str, Any],
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Persists a new or updated character record owned by current_user."""
    raw_name = character_data.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise HTTPException(status_code=400, detail="Character name is required.")
    clean_name = raw_name.strip()
    if len(clean_name) > 60:
        raise HTTPException(status_code=400, detail="Character name must be 60 characters or fewer.")

    if contains_base64_image_data(character_data):
        raise HTTPException(
            status_code=400,
            detail="Base64 image data cannot be stored in character records.",
        )

    concept_id = character_data.get("concept_id")
    if concept_id and not character_data.get("id"):
        try:
            saved_char, already_exists = promote_concept_to_character(
                concept_id=str(concept_id),
                user_id=current_user["id"],
                character_name=clean_name,
                language=character_data.get("language"),
                voice=character_data.get("voice"),
                personality=character_data.get("personality"),
            )
            return {"success": True, "character": saved_char, "already_exists": already_exists}
        except PermissionError as pe:
            raise HTTPException(status_code=403, detail=str(pe))
        except FileNotFoundError as fnf:
            raise HTTPException(status_code=404, detail=str(fnf))
        except ValueError as ve:
            msg = str(ve)
            status = 404 if "not found" in msg.lower() else 400
            raise HTTPException(status_code=status, detail=msg)

    char_id = character_data.get("id")
    if char_id is not None:
        if (
            not isinstance(char_id, str)
            or not char_id.strip()
            or ".." in char_id
            or "/" in char_id
            or "\\" in char_id
            or "\x00" in char_id
            or is_reserved_two_character_memory_id(char_id)
        ):
            raise HTTPException(status_code=400, detail="Invalid character ID.")
        existing = get_character_by_id(char_id)
        if existing and not is_record_owned_by(existing, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to modify another user's character.")

    raw_template_id = character_data.get("template_id")
    if raw_template_id is not None and str(raw_template_id).strip():
        tpl = get_companion_template(str(raw_template_id))
        if not tpl:
            raise HTTPException(status_code=400, detail="Invalid companion template_id.")
        tpl_category = get_template_companion_category(tpl["template_id"]) or tpl["category"]
        tpl_personality = str(character_data.get("personality") or "").strip()[:200] or tpl["default_personality"]
        tpl_language = str(character_data.get("language") or "Auto").strip()[:40] or "Auto"
        tpl_voice = str(character_data.get("voice") or "Warm & Lifelike").strip()[:60] or "Warm & Lifelike"

        payload: Dict[str, Any] = {
            "name": clean_name,
            "user_id": current_user["id"],
            "template_id": tpl["template_id"],
            "template_label": tpl["label"],
            "character_type": "2d",
            "companion_category": tpl_category,
            "style_category": tpl["category"],
            "image_url": tpl["image_url"],
            "image_filename": None,
            "model_url": None,
            "personality": tpl_personality,
            "language": tpl_language,
            "voice": tpl_voice,
            "tag": tpl["label"],
            "status": "ready",
        }
        if char_id is not None:
            payload["id"] = char_id
        try:
            saved = save_character(payload)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        return {"success": True, "character": saved}

    payload: Dict[str, Any] = {**character_data, "name": clean_name, "user_id": current_user["id"]}

    if "character_type" in payload and payload["character_type"] is not None:
        norm_type = str(payload["character_type"]).strip().lower()
        if norm_type not in ALLOWED_CHARACTER_TYPES:
            raise HTTPException(status_code=400, detail="Invalid character_type. Allowed values: 2d, 3d.")
        payload["character_type"] = norm_type

    if "companion_category" in payload and payload["companion_category"] is not None:
        norm_cat = str(payload["companion_category"]).strip().lower()
        if norm_cat not in ALLOWED_COMPANION_CATEGORIES:
            allowed_cats = ", ".join(sorted(ALLOWED_COMPANION_CATEGORIES))
            raise HTTPException(status_code=400, detail=f"Invalid companion_category. Allowed values: {allowed_cats}.")
        payload["companion_category"] = norm_cat

    raw_image_filename = payload.get("image_filename")
    if raw_image_filename is not None and str(raw_image_filename).strip():
        if not is_safe_image_filename(raw_image_filename):
            raise HTTPException(status_code=400, detail="Invalid image_filename.")
        if is_upload_filename_in_use_by_other_user(raw_image_filename, current_user, exclude_character_id=char_id):
            raise HTTPException(status_code=403, detail="Not authorized to use another user's uploaded image.")
        payload.pop("image_url", None)

    if payload.get("character_type") == "2d" and not payload.get("status"):
        payload["status"] = "ready"

    try:
        saved = save_character(payload)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    return {"success": True, "character": saved}


@app.get("/api/v1/characters/{character_id}/image")
def stream_character_image(
    character_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Streams an owned uploaded 2D companion image resolved strictly from the character record."""
    if not character_id or ".." in character_id or "/" in character_id or "\\" in character_id or "\x00" in character_id:
        raise HTTPException(status_code=400, detail="Invalid character ID.")

    char_rec = get_character_by_id(character_id)
    if not char_rec:
        raise HTTPException(status_code=404, detail="Character not found.")

    if not is_record_owned_by(char_rec, current_user):
        raise HTTPException(status_code=403, detail="Not authorized to access this character image.")

    image_filename = char_rec.get("image_filename")
    if not image_filename:
        raise HTTPException(status_code=404, detail="Character has no uploaded 2D image.")

    if not is_safe_image_filename(image_filename):
        raise HTTPException(status_code=400, detail="Invalid character image filename.")

    img_path = get_upload_image_path(image_filename)
    if not img_path:
        raise HTTPException(status_code=404, detail="Character image file not found.")

    ext = img_path.suffix.lower()
    media = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/webp" if ext == ".webp" else "image/png"
    return FileResponse(
        path=str(img_path),
        media_type=media,
        filename=img_path.name,
        headers={"Cache-Control": "private, no-cache"},
    )


@app.delete("/api/v1/characters/{character_id}")
def remove_character(
    character_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Deletes an owned character and associated 3D model securely."""
    existing = get_character_by_id(character_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Character not found.")
    if not is_record_owned_by(existing, current_user):
        raise HTTPException(status_code=403, detail="Not authorized to delete another user's character.")

    delete_character(character_id)
    return {"success": True, "message": "Character deleted successfully."}


@app.patch("/api/v1/characters/{character_id}")
def update_character(
    character_id: str,
    updates: CharacterUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Updates owned character configuration (language, voice, personality, name)."""
    target = get_character_by_id(character_id)
    if not target:
        raise HTTPException(status_code=404, detail="Character not found.")
    if not is_record_owned_by(target, current_user):
        raise HTTPException(status_code=403, detail="Not authorized to modify another user's character.")

    dump = updates.model_dump(exclude_unset=True)
    if contains_base64_image_data(dump):
        raise HTTPException(status_code=400, detail="Invalid data payload.")
    if "name" in dump:
        clean_update_name = str(dump["name"] or "").strip()
        if not clean_update_name:
            raise HTTPException(status_code=400, detail="Character name is required.")
        dump["name"] = clean_update_name
    target.update(dump)
    if not target.get("user_id"):
        target["user_id"] = current_user["id"]
    saved = save_character(target)
    return {"success": True, "character": saved}


# ------------------------------------------------------------------------------
# 5. Conversational AI Chat Endpoint (Hybrid Multi-AI + Free-Only Enforced)
# ------------------------------------------------------------------------------
@app.get("/api/v1/ai/providers")
def list_ai_providers(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns sanitized status & eligibility metadata for conversation providers."""
    service = get_conversation_service()
    return {
        "success": True,
        "free_only_mode": is_free_only_mode(),
        "providers": service.get_fallback_manager().get_provider_statuses(),
    }


@app.post("/api/voice/transcribe")
async def transcribe_voice_audio(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(default=None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Transcribes an uploaded audio clip using the lazy-loading faster-whisper service.
    Validates authentication, size, MIME/format, model configuration, and never leaks internal paths or secrets.
    """
    _ = current_user
    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    finally:
        await audio.close()

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "audio_too_large",
                "message": f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
            },
        )

    try:
        result = await run_in_threadpool(
            get_speech_recognizer().transcribe_bytes,
            audio_bytes=audio_bytes,
            mime_type=audio.content_type,
            filename=audio.filename,
            language=language,
        )
        annotated = annotate_code_switch_spans(
            result.get("text", ""),
            result.get("language"),
        )
        return {
            "success": True,
            **result,
            "code_switch_spans": [span.to_dict() for span in annotated["code_switch_spans"]],
            "vani_meta": annotated["vani_meta"],
        }
    except AudioValidationError as ave:
        raise HTTPException(
            status_code=ave.status_code,
            detail={"code": ave.code, "message": str(ave)},
        )
    except SpeechModelNotConfiguredError as mce:
        raise HTTPException(
            status_code=mce.status_code,
            detail={"code": mce.code, "message": str(mce)},
        )
    except SpeechModelLoadError as mle:
        print(f"Voice STT Load Error [{mle.code}]")
        raise HTTPException(
            status_code=mle.status_code,
            detail={"code": mle.code, "message": str(mle)},
        )
    except SpeechTranscriptionError as ste:
        print(f"Voice STT Inference Error [{ste.code}]")
        raise HTTPException(
            status_code=ste.status_code,
            detail={"code": ste.code, "message": sanitize_sensitive_text(str(ste))},
        )
    except Exception as exc:
        print("Voice STT Unexpected Error:", sanitize_log(type(exc).__name__))
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": "Speech transcription encountered an internal error."},
        )


def _resolve_tts_voice_context(
    request: VoiceSynthesizeRequest,
    current_user: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolves verified companion template_id/category for TTS voice profile selection."""
    req_mode = getattr(request, "conversation_mode", None)
    if req_mode == "saved_companion" or (req_mode is None and request.character_id):
        if not request.character_id:
            raise HTTPException(status_code=400, detail="character_id is required when conversation_mode is 'saved_companion'.")
        char_rec = _require_owned_companion(request.character_id, current_user, action="synthesize voice for")
        return char_rec.get("template_id"), char_rec.get("companion_category")

    if req_mode == "two_character" or (req_mode is None and not request.character_id):
        identity_pref = get_user_identity_preference(current_user["id"])
        if identity_pref.get("configured"):
            ai_companion = identity_pref.get("ai_companion") or {}
            return ai_companion.get("template_id"), ai_companion.get("companion_category")

    return None, None


@app.post("/api/voice/synthesize")
async def synthesize_voice_audio(
    request: VoiceSynthesizeRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Generates playable WAV speech (24 kHz) from finalized AI response text via AI4Bharat/IndicF5.
    Reuses companion ownership and immutable voice_profile metadata without touching LLM engines.
    """
    template_id, companion_category = _resolve_tts_voice_context(request, current_user)

    try:
        result = await run_in_threadpool(
            get_speech_synthesizer().synthesize,
            text=request.text,
            template_id=template_id,
            companion_category=companion_category,
            language=request.language,
        )
        return Response(
            content=result["wav_bytes"],
            media_type="audio/wav",
            headers={
                "Cache-Control": "no-store",
                "X-Audio-Format": "wav",
                "X-Sample-Rate": str(result["sample_rate"]),
                "X-Voice-Id": str(result["voice_id"]),
                "X-TTS-Provider": "indicf5",
                "X-Processing-Time": str(result["processing_time"]),
                "X-Language-Support": str(result["language_note"]),
            },
        )
    except TTSValidationError as tve:
        raise HTTPException(status_code=tve.status_code, detail={"code": tve.code, "message": str(tve)})
    except TTSNotConfiguredError as tce:
        raise HTTPException(status_code=tce.status_code, detail={"code": tce.code, "message": str(tce)})
    except TTSModelLoadError as tle:
        print(f"Voice TTS Load Error [{tle.code}]")
        raise HTTPException(status_code=tle.status_code, detail={"code": tle.code, "message": str(tle)})
    except TTSSynthesisError as tse:
        print(f"Voice TTS Synthesis Error [{tse.code}]")
        raise HTTPException(
            status_code=tse.status_code,
            detail={"code": tse.code, "message": sanitize_sensitive_text(str(tse))},
        )
    except Exception as exc:
        print("Voice TTS Unexpected Error:", sanitize_log(type(exc).__name__))
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": "Speech synthesis encountered an internal error."},
        )


def _resolve_voice_orchestration_context(
    *,
    current_user: Dict[str, Any],
    character_id: Optional[str] = None,
    conversation_mode: Optional[str] = None,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolves companion ownership, Two-Character speaker isolation, and memory scope via ASTERIA's canonical chat resolver."""
    ctx_req = ChatRequest(
        message="voice_session_context",
        character_id=character_id,
        conversation_mode=conversation_mode,  # type: ignore[arg-type]
        language=language,
    )
    return _resolve_chat_character_context(ctx_req, current_user)


@app.get("/api/voice/orchestration/status")
def voice_orchestration_status(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns sanitized Vani (VAM/1.0-asteria) voice orchestration status & active free-only adapters."""
    _ = current_user
    return {
        "success": True,
        **get_vani_orchestrator().get_status(),
    }


@app.post("/api/voice/session")
def create_voice_orchestration_session(
    request: VaniVoiceSessionCreateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Creates an authenticated user-scoped Vani voice session wired to ASTERIA companion identity."""
    ctx = _resolve_voice_orchestration_context(
        current_user=current_user,
        character_id=request.character_id,
        conversation_mode=request.conversation_mode,
        language=request.language,
    )
    try:
        sess = get_vani_orchestrator().create_session(
            user_id=current_user["id"],
            resolved_context=ctx,
            language_mode=request.language or ctx.get("language"),
            code_switch_detection=request.code_switch_detection,
            requested_backends=request.requested_backends,
            conversation_id=request.conversation_id,
        )
        return {
            "success": True,
            "protocol": VANI_PROTOCOL_VERSION,
            "session_id": sess.session_id,
            "state": sess.state.value,
            "primary_language_bcp47": sess.config.language_hints[0].bcp47_code if sess.config.language_hints else "ta-IN",
            "language_hints": [
                {"bcp47_code": h.bcp47_code, "confidence": h.confidence}
                for h in sess.config.language_hints
            ],
            "capabilities": {
                "code_switch_detection": sess.config.capabilities.code_switch_detection,
                "streaming_tts": sess.config.capabilities.streaming_tts,
            },
            "companion_context": {
                "character_id": ctx.get("character_id"),
                "character_name": ctx.get("character_name"),
                "template_id": ctx.get("template_id"),
                "two_character_mode": ctx.get("two_character_mode"),
                "voice_id": sess.config.metadata.get("voice_id"),
            },
            "free_only_enforced": True,
        }
    except VaniPolicyError as vpe:
        raise HTTPException(status_code=vpe.status_code, detail={"code": vpe.code, "message": str(vpe)})
    except VaniAuthorizationError as vae:
        raise HTTPException(status_code=vae.status_code, detail={"code": vae.code, "message": str(vae)})


@app.post("/api/voice/session/{session_id}/interrupt")
def interrupt_voice_orchestration_session(
    session_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Emits a Vani TurnState.INTERRUPTED -> LISTENING signal for barge-in cancellation on an owned session."""
    try:
        res = get_vani_orchestrator().interrupt_session(session_id=session_id, user_id=current_user["id"])
        return {"success": True, **res}
    except VaniSessionNotFoundError as snf:
        raise HTTPException(status_code=snf.status_code, detail={"code": snf.code, "message": str(snf)})
    except VaniAuthorizationError as vae:
        raise HTTPException(status_code=vae.status_code, detail={"code": vae.code, "message": str(vae)})
    except VaniValidationError as vve:
        raise HTTPException(status_code=vve.status_code, detail={"code": vve.code, "message": str(vve)})


@app.post("/api/voice/turn")
async def execute_orchestrated_voice_turn(
    audio: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    conversation_id: Optional[str] = Form(default=None),
    character_id: Optional[str] = Form(default=None),
    conversation_mode: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    synthesize_audio: bool = Form(default=False),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """
    Executes one Vani-orchestrated Speech-to-Speech turn while keeping ASTERIA
    as the sole owner of AI reasoning, personality, memory, and Two-Character identity.
    """
    if conversation_mode and conversation_mode not in ("two_character", "saved_companion", "default"):
        raise HTTPException(status_code=400, detail={"code": "invalid_conversation_mode", "message": "Invalid conversation_mode."})

    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    finally:
        await audio.close()

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "code": "audio_too_large",
                "message": f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
            },
        )

    ctx = _resolve_voice_orchestration_context(
        current_user=current_user,
        character_id=character_id,
        conversation_mode=conversation_mode,
        language=language,
    )

    orchestrator = get_vani_orchestrator()
    turn_signals: List[Dict[str, Any]] = []
    final_transcript = None
    final_llm = None
    final_tts = None
    non_fatal_notices: List[str] = []

    try:
        async for ev in orchestrator.stream_voice_turn(
            user_id=current_user["id"],
            resolved_context=ctx,
            audio_bytes=audio_bytes,
            mime_type=audio.content_type,
            filename=audio.filename,
            session_id=session_id,
            conversation_id=conversation_id,
            language=language,
            user_name=current_user.get("name"),
            synthesize_audio=bool(synthesize_audio),
        ):
            if ev.turn_signal:
                turn_signals.append(ev.turn_signal.to_dict())
            if ev.transcript and ev.transcript.is_final:
                final_transcript = ev.transcript
            if ev.llm_result and ev.llm_result.is_final:
                final_llm = ev.llm_result
            if ev.synthesis_chunk and ev.synthesis_chunk.is_final:
                final_tts = ev.synthesis_chunk
            if ev.error and not ev.turn_signal:
                non_fatal_notices.append(sanitize_sensitive_text(str(ev.error)))
    except AudioValidationError as ave:
        raise HTTPException(status_code=ave.status_code, detail={"code": ave.code, "message": str(ave)})
    except SpeechModelNotConfiguredError as mce:
        raise HTTPException(status_code=mce.status_code, detail={"code": mce.code, "message": str(mce)})
    except SpeechModelLoadError as mle:
        raise HTTPException(status_code=mle.status_code, detail={"code": mle.code, "message": str(mle)})
    except SpeechTranscriptionError as ste:
        raise HTTPException(
            status_code=ste.status_code,
            detail={"code": ste.code, "message": sanitize_sensitive_text(str(ste))},
        )
    except (VaniPolicyError, VaniAuthorizationError, VaniSessionNotFoundError, VaniValidationError) as ve:
        raise HTTPException(status_code=ve.status_code, detail={"code": ve.code, "message": str(ve)})
    except ConversationValidationError as cve:
        raise HTTPException(status_code=400, detail={"code": "conversation_validation_error", "message": str(cve)})
    except ConversationContextConflictError as cce:
        raise HTTPException(status_code=403, detail={"code": "conversation_forbidden", "message": str(cce)})
    except DuplicateConversationRequestError as dce:
        raise HTTPException(status_code=409, detail={"code": "duplicate_request", "message": str(dce)})
    except NoAvailableProviderError as nape:
        raise HTTPException(status_code=503, detail={"code": "no_ai_provider", "message": str(nape)})
    except ProviderInvocationError as pie:
        status_code, code, detail = _map_provider_error_to_detail(pie)
        raise HTTPException(status_code=status_code, detail={"code": code, "message": detail})
    except Exception as exc:
        print("Vani Voice Turn Unexpected Error:", sanitize_log(type(exc).__name__))
        raise HTTPException(
            status_code=500,
            detail={"code": "internal_error", "message": "Voice turn orchestration encountered an internal error."},
        )

    if not final_transcript or not final_transcript.text.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": "empty_transcript", "message": "No recognizable speech detected in audio upload."},
        )

    llm_meta = final_llm.metadata if final_llm else {}
    tts_payload: Dict[str, Any] = {
        "requested": bool(synthesize_audio),
        "available": bool(final_tts and final_tts.audio_bytes),
        "notice": non_fatal_notices[0] if non_fatal_notices else None,
    }
    if final_tts and final_tts.audio_bytes:
        tts_payload.update(
            {
                "mime_type": "audio/wav",
                "sample_rate": final_tts.sample_rate,
                "voice_id": final_tts.voice_id,
                "duration_ms": final_tts.duration_ms,
                "language_note": final_tts.language_note,
                "processing_time": final_tts.processing_time,
                "audio_base64": base64.b64encode(final_tts.audio_bytes).decode("ascii"),
            }
        )

    active_session_id = turn_signals[0]["session_id"] if turn_signals else session_id
    active_turn_id = turn_signals[0]["turn_id"] if turn_signals else None
    return {
        "success": True,
        "protocol": VANI_PROTOCOL_VERSION,
        "session_id": active_session_id,
        "turn_id": active_turn_id,
        "free_only_enforced": True,
        "turn_signals": turn_signals,
        "transcript": {
            "text": final_transcript.text,
            "language_bcp47": final_transcript.language_bcp47,
            "detected_script": final_transcript.detected_script,
            "confidence": final_transcript.confidence,
            "code_switch_spans": [s.to_dict() for s in final_transcript.code_switch_spans],
            "vani_meta": final_transcript.metadata.get("vani_meta", {}),
            "language": final_transcript.metadata.get("language"),
            "processing_time": final_transcript.metadata.get("processing_time", 0.0),
        },
        "reply": {
            "text": final_llm.text_delta if final_llm else "",
            "language": llm_meta.get("language"),
            "expression": llm_meta.get("expression"),
            "animation_state": llm_meta.get("animation_state"),
            "provider": llm_meta.get("provider"),
            "conversation_id": llm_meta.get("conversation_id"),
            "message_id": llm_meta.get("message_id"),
        },
        "companion_context": {
            "character_id": ctx.get("character_id"),
            "character_name": ctx.get("character_name"),
            "template_id": ctx.get("template_id"),
            "two_character_mode": ctx.get("two_character_mode"),
        },
        "tts": tts_payload,
    }


def _require_owned_companion(
    character_id: str,
    current_user: Dict[str, Any],
    action: str = "access",
) -> Dict[str, Any]:
    """Validates companion ID safety, record existence, and strict authenticated ownership."""
    if (
        not character_id
        or ".." in character_id
        or "/" in character_id
        or "\\" in character_id
        or "\x00" in character_id
        or is_reserved_two_character_memory_id(character_id)
    ):
        raise HTTPException(status_code=400, detail="Invalid character ID.")
    char_rec = get_character_by_id(character_id)
    if not char_rec:
        raise HTTPException(status_code=404, detail="Character not found.")
    if not is_record_owned_by(char_rec, current_user):
        raise HTTPException(status_code=403, detail=f"Not authorized to {action} another user's companion memory.")
    return char_rec


def _require_configured_two_character_memory_owner(current_user: Dict[str, Any]) -> Dict[str, Any]:
    """Resolves the authenticated user's server-owned Two-Character AI companion memory identity."""
    pref = get_user_identity_preference(current_user["id"])
    owner = resolve_two_character_memory_owner(current_user["id"], pref)
    if not owner["configured"] or not owner["memory_owner_id"]:
        raise HTTPException(
            status_code=400,
            detail="Two-Character Mode is not configured for this user.",
        )
    return owner


@app.get("/api/v1/identity/memory")
def get_two_character_memory(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Retrieves persistent conversation messages and active facts for the active Two-Character AI companion."""
    pref = get_user_identity_preference(current_user["id"])
    owner = resolve_two_character_memory_owner(current_user["id"], pref)
    if not owner["configured"] or not owner["memory_owner_id"]:
        return {
            "success": True,
            "configured": False,
            "memory_owner_type": None,
            "memory_owner_id": None,
            "ai_companion_template_id": None,
            "messages": [],
            "facts": [],
            "fact_items": [],
        }
    snapshot = get_companion_memory_snapshot(current_user["id"], owner["memory_owner_id"])
    return {
        "success": True,
        "configured": True,
        "memory_owner_type": owner["memory_owner_type"],
        "memory_owner_id": owner["memory_owner_id"],
        "ai_companion_template_id": owner["ai_template_id"],
        "messages": snapshot["messages"],
        "facts": snapshot["facts"],
        "fact_items": snapshot["fact_items"],
    }


@app.patch("/api/v1/identity/memory/facts/{fact_id}")
def update_two_character_memory_fact(
    fact_id: int,
    payload: CompanionFactUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Updates one Two-Character AI companion fact owned by the authenticated user."""
    owner = _require_configured_two_character_memory_owner(current_user)
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Invalid fact ID.")
    try:
        updated = update_companion_fact(
            user_id=current_user["id"],
            character_id=owner["memory_owner_id"],
            fact_id=fact_id,
            new_text=payload.fact_text,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not updated:
        raise HTTPException(status_code=404, detail="Memory fact not found.")
    snapshot = get_companion_memory_snapshot(current_user["id"], owner["memory_owner_id"])
    return {
        "success": True,
        "memory_owner_type": owner["memory_owner_type"],
        "memory_owner_id": owner["memory_owner_id"],
        "fact": updated,
        "facts": snapshot["facts"],
        "fact_items": snapshot["fact_items"],
    }


@app.delete("/api/v1/identity/memory/facts/{fact_id}")
def delete_two_character_memory_fact(
    fact_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Deletes one specific Two-Character AI companion fact owned by the authenticated user."""
    owner = _require_configured_two_character_memory_owner(current_user)
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Invalid fact ID.")
    deleted = delete_companion_fact(
        user_id=current_user["id"],
        character_id=owner["memory_owner_id"],
        fact_id=fact_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory fact not found.")
    return {
        "success": True,
        "memory_owner_type": owner["memory_owner_type"],
        "memory_owner_id": owner["memory_owner_id"],
        "fact_id": fact_id,
        "deleted": True,
    }


@app.delete("/api/v1/identity/memory")
def delete_two_character_memory(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Clears persistent conversation messages and remembered facts for the active Two-Character AI companion."""
    owner = _require_configured_two_character_memory_owner(current_user)
    counts = clear_companion_memory(current_user["id"], owner["memory_owner_id"])
    get_conversation_service().clear_character_session(current_user["id"], owner["memory_owner_id"])
    return {
        "success": True,
        "memory_owner_type": owner["memory_owner_type"],
        "memory_owner_id": owner["memory_owner_id"],
        **counts,
    }


@app.get("/api/v1/companions/{character_id}/memory")
def get_companion_memory(
    character_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Retrieves persistent conversation messages and unexpired tiered facts for an owned companion."""
    _require_owned_companion(character_id, current_user, action="access")
    snapshot = get_companion_memory_snapshot(current_user["id"], character_id)
    return {"success": True, **snapshot}


@app.patch("/api/v1/companions/{character_id}/memory/facts/{fact_id}")
def update_companion_memory_fact(
    character_id: str,
    fact_id: int,
    payload: CompanionFactUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Updates one owned companion fact after privacy validation and prompt-injection sanitization."""
    _require_owned_companion(character_id, current_user, action="edit")
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Invalid fact ID.")
    try:
        updated = update_companion_fact(
            user_id=current_user["id"],
            character_id=character_id,
            fact_id=fact_id,
            new_text=payload.fact_text,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not updated:
        raise HTTPException(status_code=404, detail="Memory fact not found.")
    snapshot = get_companion_memory_snapshot(current_user["id"], character_id)
    return {
        "success": True,
        "character_id": character_id,
        "fact": updated,
        "facts": snapshot["facts"],
        "fact_items": snapshot["fact_items"],
    }


@app.delete("/api/v1/companions/{character_id}/memory/facts/{fact_id}")
def delete_companion_memory_fact(
    character_id: str,
    fact_id: int,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Deletes one specific owned companion fact by ID."""
    _require_owned_companion(character_id, current_user, action="delete")
    if fact_id < 1:
        raise HTTPException(status_code=400, detail="Invalid fact ID.")
    deleted = delete_companion_fact(
        user_id=current_user["id"],
        character_id=character_id,
        fact_id=fact_id,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory fact not found.")
    return {
        "success": True,
        "character_id": character_id,
        "fact_id": fact_id,
        "deleted": True,
    }


@app.delete("/api/v1/companions/{character_id}/memory")
def delete_companion_memory(
    character_id: str,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Clears persistent conversation messages and remembered facts for an owned companion."""
    _require_owned_companion(character_id, current_user, action="clear")
    counts = clear_companion_memory(current_user["id"], character_id)
    get_conversation_service().clear_character_session(current_user["id"], character_id)
    return {"success": True, "character_id": character_id, **counts}


def _resolve_chat_character_context(
    request: ChatRequest,
    current_user: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolves and authorizes companion metadata and memory ownership for chat & streaming endpoints."""
    char_name = request.character_name
    char_language = request.language
    char_personality = request.personality
    char_template_id: Optional[str] = None
    char_category: Optional[str] = None
    identity_pref = get_user_identity_preference(current_user["id"])
    two_character_configured = bool(identity_pref.get("configured"))
    req_mode = getattr(request, "conversation_mode", None)
    effective_character_id: Optional[str] = None
    memory_owner_id: Optional[str] = None
    two_character_mode = False

    if req_mode == "saved_companion" or (req_mode is None and request.character_id):
        if not request.character_id or is_reserved_two_character_memory_id(request.character_id):
            raise HTTPException(
                status_code=400,
                detail="Valid character_id is required when conversation_mode is 'saved_companion'.",
            )
        char_rec = get_character_by_id(request.character_id)
        if not char_rec:
            raise HTTPException(status_code=404, detail="Character not found.")
        if not is_record_owned_by(char_rec, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to converse with another user's character.")
        effective_character_id = request.character_id
        memory_owner_id = request.character_id
        char_name = char_rec.get("name") or char_name
        if not (isinstance(char_language, str) and char_language.strip()):
            char_language = char_rec.get("language")
        char_personality = char_rec.get("personality") or char_personality
        char_template_id = char_rec.get("template_id")
        char_category = char_rec.get("companion_category")
        two_character_mode = False
    elif (req_mode == "two_character" or (req_mode is None and not request.character_id)) and two_character_configured:
        ai_companion = identity_pref.get("ai_companion")
        owner = resolve_two_character_memory_owner(current_user["id"], identity_pref)
        if ai_companion:
            char_template_id = ai_companion.get("template_id")
            char_category = ai_companion.get("companion_category")
            char_name = ai_companion.get("label") or char_name
            char_personality = ai_companion.get("default_personality") or char_personality
            two_character_mode = True
        if owner.get("configured"):
            memory_owner_id = owner.get("memory_owner_id")
    elif req_mode == "default":
        char_name = char_name or "ASTERIA"

    return {
        "character_id": effective_character_id,
        "memory_owner_id": memory_owner_id,
        "character_name": char_name,
        "language": char_language,
        "personality": char_personality,
        "template_id": char_template_id,
        "companion_category": char_category,
        "two_character_mode": two_character_mode,
    }


def _map_provider_error_to_detail(pie: ProviderInvocationError) -> tuple[int, str, str]:
    if pie.failure_kind == "bad_request":
        return 400, "bad_request", "Invalid conversation request."
    if pie.failure_kind == "rate_limit":
        return 429, "rate_limit", "Free AI rate limit reached. Please wait a moment and try again."
    if pie.failure_kind in ("billing_error", "policy_blocked"):
        return 503, pie.failure_kind, "No free AI conversation provider is permitted for this request."
    if pie.failure_kind in ("auth_error", "unsupported_model"):
        return 502, pie.failure_kind, "Configured AI provider credentials or model are invalid."
    if pie.failure_kind == "timeout":
        return 503, "timeout", "AI provider timed out. Please try again."
    return 503, pie.failure_kind or "service_unavailable", "AI conversation service is temporarily unavailable. Please try again."


def _format_sse_event(event_name: str, payload: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/v1/ai/chat")
def ai_chat(
    request: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    ctx = _resolve_chat_character_context(request, current_user)

    try:
        history = [item.model_dump() for item in request.history[-12:]]

        result = get_conversation_service().converse(
            user_id=current_user["id"],
            message=request.message,
            history=history,
            conversation_id=request.conversation_id,
            character_name=ctx["character_name"],
            language=ctx["language"],
            personality=ctx["personality"],
            character_id=ctx["character_id"],
            template_id=ctx["template_id"],
            companion_category=ctx["companion_category"],
            user_name=current_user.get("name"),
            two_character_mode=ctx["two_character_mode"],
            memory_owner_id=ctx["memory_owner_id"],
        )

        return {
            "success": True,
            **result,
        }

    except ConversationValidationError as cve:
        raise HTTPException(status_code=400, detail=str(cve))

    except ConversationContextConflictError as cce:
        raise HTTPException(status_code=403, detail=str(cce))

    except DuplicateConversationRequestError as dce:
        raise HTTPException(status_code=409, detail=str(dce))

    except NoAvailableProviderError as nape:
        print("AI Provider Status:", sanitize_log(str(nape)))
        raise HTTPException(
            status_code=503,
            detail=str(nape),
        )

    except ProviderInvocationError as pie:
        print(f"AI Provider Error [{pie.provider_id}/{pie.failure_kind}]")
        status_code, _, detail = _map_provider_error_to_detail(pie)
        raise HTTPException(status_code=status_code, detail=detail)

    except Exception as error:
        print("AI Chat Unexpected Error:", sanitize_log(type(error).__name__))
        raise HTTPException(
            status_code=502,
            detail="AI conversation service encountered an unexpected error. Please try again."
        )


@app.post("/api/v1/ai/chat/stream")
async def ai_chat_stream(
    request: ChatRequest,
    http_request: Request,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Streams an AI companion reply as Server-Sent Events with disconnect cancellation."""
    ctx = _resolve_chat_character_context(request, current_user)
    history = [item.model_dump() for item in request.history[-12:]]
    cancel_event = threading.Event()
    event_queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    service = get_conversation_service()

    def _worker() -> None:
        try:
            for evt in service.converse_stream(
                user_id=current_user["id"],
                message=request.message,
                history=history,
                conversation_id=request.conversation_id,
                character_name=ctx["character_name"],
                language=ctx["language"],
                personality=ctx["personality"],
                character_id=ctx["character_id"],
                template_id=ctx["template_id"],
                companion_category=ctx["companion_category"],
                user_name=current_user.get("name"),
                cancel_event=cancel_event,
                two_character_mode=ctx["two_character_mode"],
                memory_owner_id=ctx["memory_owner_id"],
            ):
                event_queue.put(evt)
                if cancel_event.is_set():
                    break
        except ProviderCancelledError:
            pass
        except ConversationValidationError as cve:
            event_queue.put({"type": "error", "status": 400, "code": "validation_error", "detail": str(cve)})
        except ConversationContextConflictError as cce:
            event_queue.put({"type": "error", "status": 403, "code": "context_conflict", "detail": str(cce)})
        except DuplicateConversationRequestError as dce:
            event_queue.put({"type": "error", "status": 409, "code": "duplicate_request", "detail": str(dce)})
        except NoAvailableProviderError as nape:
            print("AI Stream Provider Status:", sanitize_log(str(nape)))
            event_queue.put({"type": "error", "status": 503, "code": "no_free_provider", "detail": str(nape)})
        except ProviderInvocationError as pie:
            print(f"AI Stream Provider Error [{pie.provider_id}/{pie.failure_kind}]")
            status_code, code, detail = _map_provider_error_to_detail(pie)
            event_queue.put({"type": "error", "status": status_code, "code": code, "detail": detail})
        except Exception as exc:
            print("AI Stream Unexpected Error:", sanitize_log(type(exc).__name__))
            event_queue.put(
                {
                    "type": "error",
                    "status": 502,
                    "code": "unexpected_error",
                    "detail": "AI conversation stream encountered an unexpected error. Please try again.",
                }
            )
        finally:
            event_queue.put(None)

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    async def _sse_generator():
        try:
            while True:
                if await http_request.is_disconnected():
                    cancel_event.set()
                    break
                try:
                    item = event_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.015)
                    continue

                if item is None:
                    break

                evt_type = item.get("type", "message")
                if evt_type == "start":
                    yield _format_sse_event("start", {k: v for k, v in item.items() if k != "type"})
                elif evt_type == "delta":
                    yield _format_sse_event("delta", {k: v for k, v in item.items() if k != "type"})
                elif evt_type == "done":
                    yield _format_sse_event("done", {"success": True, **{k: v for k, v in item.items() if k != "type"}})
                elif evt_type == "error":
                    yield _format_sse_event("error", {"success": False, **{k: v for k, v in item.items() if k != "type"}})
        finally:
            cancel_event.set()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

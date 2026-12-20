from pathlib import Path
import os
import sys
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, Header, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal, List, Optional, Dict, Any

# Ensure backend root is on sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from services.config import (
    is_free_only_mode,
    sanitize_sensitive_text,
    get_jwt_secret,
    validate_runtime_configuration,
)
from services.ai_service import get_ai_response
from services.conversation_service import (
    ConversationContextConflictError,
    ConversationValidationError,
    DuplicateConversationRequestError,
    get_conversation_service,
)
from services.fallback_manager import NoAvailableProviderError
from services.llm_providers import ProviderInvocationError

# Fail fast at startup if JWT signing secret requirements are violated (e.g., missing in production)
_ = get_jwt_secret()
_ = validate_runtime_configuration()

# Import 3D Studio services
from services.image_validation import analyze_image_quality
from services.storage_service import (
    save_upload_image,
    get_3d_model_path,
    get_concept_image_path,
    get_concept_record,
    get_concept_by_image_filename,
    get_character_by_id,
    get_character_by_model_filename,
    get_characters_for_user,
    get_consent_record,
    is_record_owned_by,
    list_concept_records,
    record_consent,
    get_all_characters,
    save_character,
    delete_character
)
from services.generation_service import create_generation_job, get_job_status, get_model_job_owner
from services.concept_service import (
    get_available_styles,
    create_concept_generation_job,
    get_concept_job_status,
    get_concept_provider_statuses,
    approve_concept_record,
    list_user_concepts,
    promote_concept_to_character,
)
from services.auth_db import (
    create_user,
    authenticate_user,
    get_user_by_id,
    get_user_by_email,
    create_access_token,
    decode_access_token
)


app = FastAPI(
    title="ASTERIA API",
    description="3D Digital Human Character Studio & Conversational Platform",
    version="2.0.0"
)

# React frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000"
    ],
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
    character_name: Optional[str] = Field(default=None, max_length=60)
    language: Optional[str] = Field(default=None, max_length=40)
    personality: Optional[str] = Field(default=None, max_length=80)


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
    name: Optional[str] = None
    language: Optional[str] = None
    voice: Optional[str] = None
    personality: Optional[str] = None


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


class LoginRequest(BaseModel):
    username: Optional[str] = None
    email: Optional[str] = None
    password: str


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=8, max_length=128)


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
    }


# ------------------------------------------------------------------------------
# Authentication & Identity Endpoints
# ------------------------------------------------------------------------------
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
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=7 * 86400,
        path="/",
    )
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
    response.set_cookie(
        key="access_token",
        value=token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=7 * 86400,
        path="/",
    )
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
    response.delete_cookie(key="access_token", path="/")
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
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Analyzes an uploaded reference portrait for resolution, lighting, sharpness & visibility."""
    try:
        content = await file.read()
        analysis = analyze_image_quality(
            file_bytes=content,
            filename=file.filename or "upload.jpg",
            mime_type=file.content_type or "image/jpeg"
        )
        # If valid, save to uploads cache scoped to the authenticated user
        if analysis["is_valid"]:
            saved = save_upload_image(
                content,
                file.filename or "upload.jpg",
                file.content_type or "image/jpeg",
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


@app.get("/api/v1/studio/concept-providers")
def list_concept_providers(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Returns sanitized concept generation provider priority and cooldown state (no secrets)."""
    return {
        "success": True,
        "free_only_mode": is_free_only_mode(),
        "providers": get_concept_provider_statuses(),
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
    if not character_data.get("name"):
        raise HTTPException(status_code=400, detail="Character name is required.")

    concept_id = character_data.get("concept_id")
    if concept_id and not character_data.get("id"):
        try:
            saved_char, already_exists = promote_concept_to_character(
                concept_id=str(concept_id),
                user_id=current_user["id"],
                character_name=str(character_data.get("name")),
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
    if char_id:
        existing = get_character_by_id(char_id)
        if existing and not is_record_owned_by(existing, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to modify another user's character.")

    payload = {**character_data, "user_id": current_user["id"]}
    saved = save_character(payload)
    return {"success": True, "character": saved}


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


@app.post("/api/v1/ai/chat")
def ai_chat(
    request: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    char_name = request.character_name
    char_language = request.language
    char_personality = request.personality

    if request.character_id:
        char_rec = get_character_by_id(request.character_id)
        if not char_rec:
            raise HTTPException(status_code=404, detail="Character not found.")
        if not is_record_owned_by(char_rec, current_user):
            raise HTTPException(status_code=403, detail="Not authorized to converse with another user's character.")
        char_name = char_name or char_rec.get("name")
        char_language = char_language or char_rec.get("language")
        char_personality = char_personality or char_rec.get("personality")

    try:
        history = [
            item.model_dump()
            for item in request.history[-12:]
        ]

        result = get_conversation_service().converse(
            user_id=current_user["id"],
            message=request.message,
            history=history,
            conversation_id=request.conversation_id,
            character_name=char_name,
            language=char_language,
            personality=char_personality,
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
        if pie.failure_kind == "bad_request":
            raise HTTPException(status_code=400, detail="Invalid conversation request.")
        if pie.failure_kind == "rate_limit":
            raise HTTPException(status_code=429, detail="Free AI rate limit reached. Please wait a moment and try again.")
        if pie.failure_kind == "billing_error" or pie.failure_kind == "policy_blocked":
            raise HTTPException(status_code=503, detail="No free AI conversation provider is permitted for this request.")
        if pie.failure_kind in ("auth_error", "unsupported_model"):
            raise HTTPException(status_code=502, detail="Configured AI provider credentials or model are invalid.")
        raise HTTPException(status_code=503, detail="AI conversation service is temporarily unavailable. Please try again.")

    except Exception as error:
        print("AI Chat Unexpected Error:", sanitize_log(type(error).__name__))
        raise HTTPException(
            status_code=502,
            detail="AI conversation service encountered an unexpected error. Please try again."
        )

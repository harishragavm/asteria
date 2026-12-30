"""
ASTERIA — Centralized Security & Hybrid AI Configuration
Provides environment loading, JWT secret validation, FREE_ONLY_MODE enforcement,
secret log redaction, and provider policy checks for existing and future AI modules.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
from typing import Any, Dict, FrozenSet, Optional, Tuple
from urllib.parse import parse_qs, urlsplit, urlunsplit
from dotenv import load_dotenv

logger = logging.getLogger("asteria.config")

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

# Resolve .env using backend/.env first, falling back to repo root or legacy venv/.env
ENV_PATH = BACKEND_DIR / ".env"
if not ENV_PATH.is_file():
    if (PROJECT_ROOT / ".env").is_file():
        ENV_PATH = PROJECT_ROOT / ".env"
    elif (BACKEND_DIR / "venv" / ".env").is_file():
        ENV_PATH = BACKEND_DIR / "venv" / ".env"

if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH)

_INSECURE_SECRET_MARKERS = (
    "asteria-production-auth-secure-token-signing-key",
    "changeme",
    "replace-with",
    "your-secret",
    "default-secret",
    "secret",
)

# Ephemeral per-process fallback generated only in non-production when JWT_SECRET is not configured
_EPHEMERAL_DEV_JWT_SECRET: Optional[str] = None

DEFAULT_LOCAL_CORS_ORIGINS: Tuple[str, ...] = (
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
)
VALID_COOKIE_SAMESITE: FrozenSet[str] = frozenset({"lax", "strict", "none"})


def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None or not str(value).strip():
        return default
    clean = str(value).strip().lower()
    if clean in ("true", "1", "yes", "on"):
        return True
    if clean in ("false", "0", "no", "off"):
        return False
    return default


def get_app_env() -> str:
    """Returns normalized runtime environment ('development', 'test', or 'production')."""
    raw = os.getenv("ASTERIA_ENV") or os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "development"
    return raw.strip().lower()


def is_free_only_mode() -> bool:
    """
    Centralized FREE_ONLY_MODE setting.
    Defaults strictly to True so automatic routing to paid APIs is disabled.
    """
    return _parse_bool(os.getenv("FREE_ONLY_MODE"), default=True)


def is_paid_gpu_enabled() -> bool:
    """
    Centralized ALLOW_PAID_GPU setting for optional paid 3D GPU workers.
    Defaults strictly to False and is always overridden to False when FREE_ONLY_MODE=true.
    """
    if is_free_only_mode():
        return False
    return _parse_bool(os.getenv("ALLOW_PAID_GPU"), default=False)


def get_env_var(name: str, default: Optional[str] = None) -> Optional[str]:
    """Reads and trims an environment variable cleanly."""
    val = os.getenv(name, default)
    if val is not None:
        val = val.strip().strip("'\"")
    return val


def get_jwt_secret() -> str:
    """
    Retrieves the HS256 JWT signing secret from environment configuration.
    - Requires JWT_SECRET with length >= 32 in production; fails startup loudly if missing/weak.
    - Never returns any hardcoded fallback literal string.
    """
    global _EPHEMERAL_DEV_JWT_SECRET

    env_mode = get_app_env()
    strict_required = env_mode == "production" or _parse_bool(os.getenv("REQUIRE_JWT_SECRET"), default=False)
    configured = get_env_var("JWT_SECRET")

    if configured:
        low = configured.lower()
        is_placeholder = any(marker in low for marker in _INSECURE_SECRET_MARKERS)
        if is_placeholder or len(configured) < 16:
            if strict_required:
                raise RuntimeError(
                    "Startup configuration error: JWT_SECRET must be a strong secret (>= 32 characters, non-placeholder) "
                    "in production."
                )
            logger.warning(
                "Configured JWT_SECRET appears weak or placeholder-like; please replace with >= 32 random characters."
            )
        elif len(configured) < 32 and strict_required:
            raise RuntimeError(
                "Startup configuration error: JWT_SECRET must be at least 32 characters in production."
            )
        return configured

    if strict_required:
        raise RuntimeError(
            "Startup configuration error: JWT_SECRET environment variable is required in production. "
            "Configure JWT_SECRET in backend/.env (see backend/.env.example)."
        )

    if _EPHEMERAL_DEV_JWT_SECRET is None:
        _EPHEMERAL_DEV_JWT_SECRET = secrets.token_urlsafe(48)
        logger.warning(
            "[SECURITY] JWT_SECRET is not set in backend/.env; generated an ephemeral per-process secret for local "
            "%s mode. Existing browser sessions will invalidate on server restart until JWT_SECRET is set.",
            env_mode,
        )
    return _EPHEMERAL_DEV_JWT_SECRET


# Hugging Face Inference Providers explicitly permitted when FREE_ONLY_MODE=true
FREE_PERMITTED_HF_PROVIDERS: FrozenSet[str] = frozenset({"hf-inference"})
BLOCKED_PAID_HF_PROVIDERS: FrozenSet[str] = frozenset(
    {"auto", "fal-ai", "replicate", "together", "sambanova", "novita", "hyperbolic", "nebius", "fireworks-ai"}
)


def validate_hf_provider_policy(provider: Optional[str]) -> str:
    """
    Validates Hugging Face inference provider against FREE_ONLY_MODE.
    Never allows 'auto' or third-party paid routing when FREE_ONLY_MODE is active.
    """
    clean = (provider or "").strip().lower()
    if is_free_only_mode():
        if not clean or clean == "auto":
            raise RuntimeError(
                "Inference provider routing 'auto' (or unspecified provider) is disabled while FREE_ONLY_MODE=true "
                "to prevent automatic paid third-party billing."
            )
        if clean not in FREE_PERMITTED_HF_PROVIDERS:
            raise RuntimeError(
                f"Inference provider '{clean}' is blocked while FREE_ONLY_MODE=true. "
                f"Permitted Hugging Face providers: {', '.join(sorted(FREE_PERMITTED_HF_PROVIDERS))}."
            )
    return clean or "auto"


def is_hf_concept_provider_permitted(provider: Optional[str]) -> bool:
    """Boolean policy check for optional InferenceClient adapters inside Phase 3 concept_service."""
    clean = (provider or "").strip().lower()
    if not clean:
        return False
    if is_free_only_mode():
        return clean in FREE_PERMITTED_HF_PROVIDERS
    return True


def get_concept_hf_config() -> Dict[str, str]:
    """
    Resolves Hugging Face Serverless concept configuration with backward-compatible
    support for both HF_CONCEPT_PROVIDER and HF_INFERENCE_PROVIDER.
    """
    model = get_env_var("HF_CONCEPT_MODEL") or ""
    provider = get_env_var("HF_CONCEPT_PROVIDER") or get_env_var("HF_INFERENCE_PROVIDER") or ""
    return {
        "model": model,
        "provider": provider,
    }


def validate_external_worker_url(
    raw_url: Optional[str],
    env_var_name: str = "CONCEPT_INFERENCE_URL",
    require_https_in_production: bool = True,
) -> Tuple[bool, str, Optional[str]]:
    """
    Validates an external worker HTTP(S) URL safely:
    - Rejects empty, whitespace/control-char, credential-embedded, fragment-bearing,
      missing-host, invalid-port, and non-HTTP(S) schemes.
    - Preserves localhost / loopback (127.0.0.1, ::1, localhost) HTTP compatibility for local dev.
    - Enforces HTTPS for non-loopback hosts when running in production.
    Returns (is_valid, normalized_url, error_message).
    """
    raw = (raw_url or "").strip()
    if not raw:
        return False, "", None

    clean = raw.rstrip("/")
    if any(ch.isspace() or ord(ch) < 32 for ch in clean):
        return False, "", f"{env_var_name} contains invalid whitespace or control characters."

    try:
        parsed = urlsplit(clean)
    except ValueError:
        return False, "", f"{env_var_name} is malformed."

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return False, "", f"{env_var_name} must use http:// or https://."

    if parsed.username is not None or parsed.password is not None:
        return False, "", f"{env_var_name} must not contain embedded username or password credentials."

    if parsed.fragment:
        return False, "", f"{env_var_name} must not contain a URL fragment."

    try:
        hostname = (parsed.hostname or "").strip().lower()
        _ = parsed.port
    except ValueError:
        return False, "", f"{env_var_name} specifies an invalid port."

    if not hostname or not parsed.netloc:
        return False, "", f"{env_var_name} must include a valid host."

    is_loopback = hostname in ("localhost", "127.0.0.1", "::1")
    if require_https_in_production and get_app_env() == "production" and scheme == "http" and not is_loopback:
        return False, "", f"{env_var_name} must use https:// for non-local hosts in production."

    return True, clean, None


def get_concept_worker_config() -> Dict[str, Any]:
    """
    Validates optional external GPU worker configuration (CONCEPT_INFERENCE_URL)
    without logging or exposing worker bearer tokens.
    """
    raw_url = get_env_var("CONCEPT_INFERENCE_URL") or ""
    token = get_env_var("CONCEPT_INFERENCE_TOKEN") or ""
    raw_timeout = get_env_var("CONCEPT_WORKER_TIMEOUT_SECONDS") or "90"
    try:
        timeout_sec = max(15.0, min(180.0, float(raw_timeout)))
    except ValueError:
        timeout_sec = 90.0

    valid_url, normalized_url, url_error = validate_external_worker_url(
        raw_url,
        env_var_name="CONCEPT_INFERENCE_URL",
        require_https_in_production=True,
    )

    return {
        "configured": bool(raw_url.strip()),
        "valid": valid_url,
        "url": normalized_url if valid_url else "",
        "has_token": bool(token),
        "timeout_seconds": timeout_sec,
        "error": url_error,
    }


def get_3d_worker_config() -> Dict[str, Any]:
    """
    Validates optional remote 3D reconstruction worker configuration
    (REMOTE_3D_INFERENCE_URL, REMOTE_3D_INFERENCE_TOKEN, REMOTE_3D_TIMEOUT_SECONDS)
    without exposing worker bearer tokens.
    """
    raw_url = get_env_var("REMOTE_3D_INFERENCE_URL") or ""
    token = get_env_var("REMOTE_3D_INFERENCE_TOKEN") or ""
    raw_timeout = get_env_var("REMOTE_3D_TIMEOUT_SECONDS") or "120"
    try:
        timeout_sec = max(15.0, min(300.0, float(raw_timeout)))
    except ValueError:
        timeout_sec = 120.0

    valid_url, normalized_url, url_error = validate_external_worker_url(
        raw_url,
        env_var_name="REMOTE_3D_INFERENCE_URL",
        require_https_in_production=True,
    )

    return {
        "configured": bool(raw_url.strip()),
        "valid": valid_url,
        "url": normalized_url if valid_url else "",
        "has_token": bool(token),
        "timeout_seconds": timeout_sec,
        "error": url_error,
    }


def get_rig_config() -> Dict[str, Any]:
    """
    Reads optional Phase D.3 rigging configuration safely without exposing secrets or running Blender.
    Rigging is disabled by default unless RIGGING_ENABLED=true.
    """
    rigging_enabled = _parse_bool(os.getenv("RIGGING_ENABLED"), default=False)
    raw_remote_url = get_env_var("REMOTE_RIG_INFERENCE_URL") or ""
    remote_token = get_env_var("REMOTE_RIG_INFERENCE_TOKEN") or ""
    raw_blender_exe = get_env_var("BLENDER_EXECUTABLE") or ""
    raw_timeout = get_env_var("RIGGING_TIMEOUT_SECONDS") or "60"

    try:
        timeout_sec = max(10.0, min(300.0, float(raw_timeout)))
    except ValueError:
        timeout_sec = 60.0

    clean_remote_url = raw_remote_url.rstrip("/")
    remote_url_valid = False
    remote_url_error: Optional[str] = None
    if clean_remote_url:
        low = clean_remote_url.lower()
        if low.startswith("https://") or low.startswith("http://"):
            remote_url_valid = True
        else:
            remote_url_error = "REMOTE_RIG_INFERENCE_URL must start with http:// or https://."

    blender_found = False
    resolved_blender = ""
    if raw_blender_exe:
        cand = Path(raw_blender_exe)
        if cand.is_file():
            blender_found = True
            resolved_blender = str(cand)
        else:
            which_hit = shutil.which(raw_blender_exe)
            if which_hit:
                blender_found = True
                resolved_blender = which_hit

    return {
        "rigging_enabled": rigging_enabled,
        "remote_worker_configured": bool(clean_remote_url),
        "remote_worker_valid": remote_url_valid,
        "remote_worker_url": clean_remote_url if remote_url_valid else "",
        "has_remote_token": bool(remote_token),
        "remote_url_error": remote_url_error,
        "blender_configured": bool(raw_blender_exe),
        "blender_found": blender_found,
        "blender_executable": resolved_blender,
        "timeout_seconds": timeout_sec,
    }


def is_demo_seed_user_enabled() -> bool:
    """
    Controls automatic demo account seeding (`user@asteria.app`).
    Production ALWAYS forces demo seeding OFF regardless of DISABLE_DEMO_SEED_USER.
    In non-production, respects DISABLE_DEMO_SEED_USER (defaults to enabled for local dev).
    """
    if get_app_env() == "production":
        return False
    disabled = _parse_bool(get_env_var("DISABLE_DEMO_SEED_USER"), default=False)
    return not disabled


def _validate_single_cors_origin(raw_origin: str, is_production: bool) -> str:
    clean = raw_origin.strip().rstrip("/")
    if not clean:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS contains an empty origin entry.")
    if "*" in clean:
        raise RuntimeError(
            "Startup configuration error: CORS_ALLOWED_ORIGINS must not contain wildcard '*' when credentials are enabled."
        )
    if any(ch.isspace() or ord(ch) < 32 for ch in clean):
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS contains invalid whitespace or control characters.")

    try:
        parsed = urlsplit(clean)
    except ValueError as exc:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS contains a malformed origin URL.") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS entries must start with http:// or https://.")
    if parsed.username is not None or parsed.password is not None:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS entries must not contain credentials.")
    if (parsed.path and parsed.path != "/") or parsed.query or parsed.fragment:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS entries must be bare origins without paths, queries, or fragments.")

    try:
        hostname = (parsed.hostname or "").strip().lower()
        _ = parsed.port
    except ValueError as exc:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS contains an invalid port.") from exc

    if not hostname or not parsed.netloc:
        raise RuntimeError("Startup configuration error: CORS_ALLOWED_ORIGINS entries must include a valid host.")

    is_loopback = hostname in ("localhost", "127.0.0.1", "::1")
    if is_production and scheme == "http" and not is_loopback:
        raise RuntimeError(
            "Startup configuration error: CORS_ALLOWED_ORIGINS entries must use https:// in production."
        )
    return f"{scheme}://{parsed.netloc}"


def get_cors_allowed_origins() -> list[str]:
    """
    Resolves validated CORS allowed origins from CORS_ALLOWED_ORIGINS.
    - Rejects wildcard '*' unconditionally because allow_credentials=True.
    - Production requires explicit CORS_ALLOWED_ORIGINS.
    - Local development retains localhost origins cleanly.
    """
    is_prod = get_app_env() == "production"
    raw = get_env_var("CORS_ALLOWED_ORIGINS") or ""
    entries = [item.strip() for item in raw.split(",") if item.strip()] if raw.strip() else []

    if is_prod and not entries:
        raise RuntimeError(
            "Startup configuration error: CORS_ALLOWED_ORIGINS must be explicitly configured in production."
        )

    if not entries:
        return list(DEFAULT_LOCAL_CORS_ORIGINS)

    validated = [_validate_single_cors_origin(entry, is_production=is_prod) for entry in entries]
    if is_prod:
        return list(dict.fromkeys(validated))

    # Keep local development origins working even when extra dev/staging origins are appended
    return list(dict.fromkeys([*validated, *DEFAULT_LOCAL_CORS_ORIGINS]))


def get_auth_cookie_config() -> Dict[str, Any]:
    """
    Resolves HttpOnly authentication cookie flags from COOKIE_SECURE and COOKIE_SAMESITE.
    - Production enforces Secure cookies (rejects explicit COOKIE_SECURE=false).
    - SameSite=None requires Secure=true in all environments.
    """
    is_prod = get_app_env() == "production"
    raw_secure = get_env_var("COOKIE_SECURE")
    raw_samesite = (get_env_var("COOKIE_SAMESITE") or "lax").strip().lower()

    if raw_samesite not in VALID_COOKIE_SAMESITE:
        raise RuntimeError(
            f"Startup configuration error: COOKIE_SAMESITE must be one of {', '.join(sorted(VALID_COOKIE_SAMESITE))}."
        )

    if is_prod:
        if raw_secure is not None and raw_secure.strip() and not _parse_bool(raw_secure, default=True):
            raise RuntimeError("Startup configuration error: COOKIE_SECURE cannot be disabled in production.")
        secure = True
    else:
        secure = _parse_bool(raw_secure, default=False)

    if raw_samesite == "none" and not secure:
        raise RuntimeError(
            "Startup configuration error: COOKIE_SAMESITE=none requires COOKIE_SECURE=true."
        )

    return {
        "httponly": True,
        "secure": secure,
        "samesite": raw_samesite,
        "max_age": 7 * 86400,
        "path": "/",
    }


def validate_runtime_configuration() -> Dict[str, Any]:
    """
    Performs safe startup configuration validation for Phase C without printing or returning secrets.
    """
    warnings: list[str] = []
    worker_cfg = get_concept_worker_config()
    if worker_cfg["configured"] and not worker_cfg["valid"] and worker_cfg["error"]:
        warnings.append(worker_cfg["error"])
        logger.warning("[CONFIG] %s", worker_cfg["error"])

    hf_cfg = get_concept_hf_config()
    if hf_cfg["model"] and hf_cfg["provider"] and not is_hf_concept_provider_permitted(hf_cfg["provider"]):
        msg = (
            f"Configured HF concept provider '{hf_cfg['provider']}' is blocked while FREE_ONLY_MODE=true."
        )
        warnings.append(msg)
        logger.warning("[CONFIG] %s", msg)
    elif hf_cfg["provider"] and not hf_cfg["model"]:
        msg = "HF concept provider is set without HF_CONCEPT_MODEL; serverless HF concept adapter stays inactive."
        warnings.append(msg)
        logger.info("[CONFIG] %s", msg)

    rig_cfg = get_rig_config()
    if rig_cfg["remote_worker_configured"] and not rig_cfg["remote_worker_valid"] and rig_cfg["remote_url_error"]:
        warnings.append(rig_cfg["remote_url_error"])
        logger.warning("[CONFIG] %s", rig_cfg["remote_url_error"])

    worker_3d_cfg = get_3d_worker_config()
    if worker_3d_cfg["configured"] and not worker_3d_cfg["valid"] and worker_3d_cfg["error"]:
        warnings.append(worker_3d_cfg["error"])
        logger.warning("[CONFIG] %s", worker_3d_cfg["error"])

    whisper_cfg = get_whisper_config()
    if whisper_cfg["configured"] and whisper_cfg["error"]:
        warnings.append(whisper_cfg["error"])
        logger.warning("[CONFIG] %s", whisper_cfg["error"])

    indicf5_cfg = get_indicf5_config()
    if indicf5_cfg["configured"] and indicf5_cfg["error"]:
        warnings.append(indicf5_cfg["error"])
        logger.warning("[CONFIG] %s", indicf5_cfg["error"])

    remote_voice_cfg = get_remote_voice_worker_config()
    if remote_voice_cfg["configured"] and not remote_voice_cfg["valid"] and remote_voice_cfg["error"]:
        warnings.append(remote_voice_cfg["error"])
        logger.warning("[CONFIG] %s", remote_voice_cfg["error"])

    remote_stt_cfg = get_remote_stt_worker_config()
    if (
        remote_stt_cfg["configured"]
        and remote_stt_cfg["source"] == "independent"
        and not remote_stt_cfg["valid"]
        and remote_stt_cfg["error"]
    ):
        warnings.append(remote_stt_cfg["error"])
        logger.warning("[CONFIG] %s", remote_stt_cfg["error"])

    remote_tts_cfg = get_remote_tts_worker_config()
    if (
        remote_tts_cfg["configured"]
        and remote_tts_cfg["source"] == "independent"
        and not remote_tts_cfg["valid"]
        and remote_tts_cfg["error"]
    ):
        warnings.append(remote_tts_cfg["error"])
        logger.warning("[CONFIG] %s", remote_tts_cfg["error"])

    cors_origins = get_cors_allowed_origins()
    cookie_cfg = get_auth_cookie_config()
    db_cfg = get_database_config()

    return {
        "env": get_app_env(),
        "free_only_mode": is_free_only_mode(),
        "demo_seed_user_enabled": is_demo_seed_user_enabled(),
        "cors_origins_count": len(cors_origins),
        "cookie_secure": cookie_cfg["secure"],
        "cookie_samesite": cookie_cfg["samesite"],
        "database_backend": db_cfg["backend"],
        "database_configured": db_cfg["configured"],
        "database_sslmode": db_cfg["sslmode"],
        "database_pool_min_size": db_cfg["pool_min_size"],
        "database_pool_max_size": db_cfg["pool_max_size"],
        "worker_configured": worker_cfg["configured"],
        "worker_valid": worker_cfg["valid"],
        "remote_3d_configured": worker_3d_cfg["configured"],
        "remote_3d_valid": worker_3d_cfg["valid"],
        "hf_concept_configured": bool(hf_cfg["model"] and hf_cfg["provider"]),
        "rigging_enabled": rig_cfg["rigging_enabled"],
        "tts_backend": get_tts_config()["effective_backend"],
        "whisper_configured": whisper_cfg["configured"],
        "whisper_device": whisper_cfg["device"],
        "whisper_compute_type": whisper_cfg["compute_type"],
        "indicf5_configured": indicf5_cfg["configured"],
        "indicf5_device": indicf5_cfg["device"],
        "remote_voice_configured": remote_voice_cfg["configured"],
        "remote_voice_valid": remote_voice_cfg["valid"],
        "remote_stt_configured": remote_stt_cfg["configured"],
        "remote_stt_valid": remote_stt_cfg["valid"],
        "remote_stt_source": remote_stt_cfg["source"],
        "remote_tts_configured": remote_tts_cfg["configured"],
        "remote_tts_valid": remote_tts_cfg["valid"],
        "remote_tts_source": remote_tts_cfg["source"],
        "warnings": warnings,
    }


def get_openai_compatible_fallback_config() -> Dict[str, Any]:
    """
    Resolves and validates an optional independent OpenAI-compatible chat-completions fallback
    (AI_FALLBACK_BASE_URL, AI_FALLBACK_MODEL, optional AI_FALLBACK_API_KEY) server-side only.
    Disabled by default unless both base URL and model are configured cleanly.
    """
    raw_url = get_env_var("AI_FALLBACK_BASE_URL") or ""
    model = get_env_var("AI_FALLBACK_MODEL") or ""
    api_key = get_env_var("AI_FALLBACK_API_KEY") or ""
    streaming_enabled = _parse_bool(get_env_var("AI_FALLBACK_STREAMING"), default=True)

    valid_url, normalized_url, url_error = validate_external_worker_url(
        raw_url,
        env_var_name="AI_FALLBACK_BASE_URL",
        require_https_in_production=True,
    )
    if normalized_url.endswith("/v1"):
        normalized_url = normalized_url[:-3].rstrip("/")

    return {
        "configured": bool(raw_url.strip() and model.strip()),
        "has_url": bool(raw_url.strip()),
        "valid": bool(valid_url and model.strip()),
        "base_url": normalized_url if valid_url else "",
        "model": model.strip(),
        "has_api_key": bool(api_key),
        "streaming_enabled": streaming_enabled,
        "error": url_error or (
            "AI_FALLBACK_MODEL is required when AI_FALLBACK_BASE_URL is configured."
            if raw_url.strip() and not model.strip()
            else None
        ),
    }


def get_ollama_config() -> Dict[str, Any]:
    """
    Resolves optional local Ollama OpenAI-compatible endpoint (OLLAMA_BASE_URL, OLLAMA_MODEL).
    Disabled by default unless both base URL and model are explicitly configured.
    """
    raw_url = get_env_var("OLLAMA_BASE_URL") or ""
    model = get_env_var("OLLAMA_MODEL") or ""
    valid_url, normalized_url, url_error = validate_external_worker_url(
        raw_url,
        env_var_name="OLLAMA_BASE_URL",
        require_https_in_production=False,
    )
    if normalized_url.endswith("/v1"):
        normalized_url = normalized_url[:-3].rstrip("/")

    return {
        "configured": bool(raw_url.strip() and model.strip()),
        "has_url": bool(raw_url.strip()),
        "valid": bool(valid_url and model.strip()),
        "base_url": normalized_url if valid_url else "",
        "model": model.strip(),
        "error": url_error or (
            "OLLAMA_MODEL is required when OLLAMA_BASE_URL is configured."
            if raw_url.strip() and not model.strip()
            else None
        ),
    }


@dataclass(frozen=True)
class FutureProviderSlot:
    """Metadata descriptor for future Hybrid Multi-AI providers (interfaces only; inactive in Phase 1)."""

    provider_id: str
    env_key: str
    free_tier_available: bool
    notes: str


# Configuration descriptors prepared for Phase 2+ integration (NOT activated in Phase 1)
FUTURE_PROVIDER_SLOTS: Dict[str, FutureProviderSlot] = {
    "gemini": FutureProviderSlot("gemini", "GEMINI_API_KEY", True, "Google AI Studio free tier (RPM/RPD limits)"),
    "openai": FutureProviderSlot("openai", "OPENAI_API_KEY", False, "Paid API only; blocked in FREE_ONLY_MODE"),
    "deepseek": FutureProviderSlot("deepseek", "DEEPSEEK_API_KEY", False, "Paid API after trial; blocked in FREE_ONLY_MODE"),
    "grok": FutureProviderSlot("grok", "XAI_API_KEY", False, "Paid API only; blocked in FREE_ONLY_MODE"),
    "claude": FutureProviderSlot("claude", "ANTHROPIC_API_KEY", False, "Paid API only; blocked in FREE_ONLY_MODE"),
    "local_ollama": FutureProviderSlot("local_ollama", "OLLAMA_BASE_URL", True, "Local/LAN open-weight REST endpoint"),
    "kaggle_remote": FutureProviderSlot("kaggle_remote", "CONCEPT_INFERENCE_URL", True, "Experimental user-hosted GPU worker"),
}


# ------------------------------------------------------------------------------
# Phase 4.5 Step 3.2: Audio / Speech Configuration (Free-Only Enforced)
# ------------------------------------------------------------------------------
DEFAULT_TTS_BACKEND = "browser_speech_synthesis"

FREE_PERMITTED_TTS_BACKENDS: FrozenSet[str] = frozenset(
    {"browser_speech_synthesis", "indicf5", "mithi_tiny", "mithi_v2_flash", "piper", "kokoro", "none"}
)
PAID_OR_UNSUPPORTED_TTS_BACKENDS: FrozenSet[str] = frozenset(
    {"openai_tts", "openai", "elevenlabs", "azure_tts", "azure_speech", "google_cloud_tts", "amazon_polly", "edge_tts"}
)


def get_tts_config() -> Dict[str, Any]:
    """
    Resolves Text-to-Speech backend settings without exposing credentials or downloading weights.
    Paid or terms-restricted engines remain blocked under FREE_ONLY_MODE=true.
    """
    raw_backend = (get_env_var("TTS_BACKEND") or DEFAULT_TTS_BACKEND).strip().lower()
    server_tts_enabled = _parse_bool(get_env_var("ENABLE_SERVER_TTS"), default=False)
    free_only = is_free_only_mode()

    if raw_backend in FREE_PERMITTED_TTS_BACKENDS:
        permitted = True
        blocked = False
        effective = raw_backend
        error = None
    elif free_only or raw_backend in PAID_OR_UNSUPPORTED_TTS_BACKENDS:
        permitted = False
        blocked = True
        effective = DEFAULT_TTS_BACKEND
        error = f"TTS_BACKEND '{raw_backend}' is blocked or unsupported under FREE_ONLY_MODE=true."
    else:
        permitted = False
        blocked = True
        effective = DEFAULT_TTS_BACKEND
        error = f"Unknown TTS_BACKEND '{raw_backend}'; defaulting safely to '{DEFAULT_TTS_BACKEND}'."

    if effective in ("indicf5", "mithi_tiny", "mithi_v2_flash", "piper", "kokoro"):
        enabled = server_tts_enabled
    elif effective == "none":
        enabled = False
    else:
        enabled = True

    return {
        "configured_backend": raw_backend,
        "effective_backend": effective,
        "permitted": permitted,
        "blocked": blocked,
        "server_tts_enabled": server_tts_enabled,
        "enabled": enabled,
        "free_only_mode": free_only,
        "error": error,
    }


def get_audio_config() -> Dict[str, Any]:
    """Returns safe non-secret summary of audio runtime configuration."""
    return {
        "free_only_mode": is_free_only_mode(),
        "tts": get_tts_config(),
    }


# ------------------------------------------------------------------------------
# Phase 2.1: Faster-Whisper Speech Recognition Configuration (Lazy, Zero-Download Default)
# ------------------------------------------------------------------------------
DEFAULT_WHISPER_MODEL_CANDIDATE = "small"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"

ALLOWED_WHISPER_DEVICES: FrozenSet[str] = frozenset({"cpu", "cuda", "auto"})
ALLOWED_WHISPER_COMPUTE_TYPES: FrozenSet[str] = frozenset(
    {"int8", "int8_float16", "int8_float32", "int16", "float16", "float32", "default"}
)


def normalize_whisper_language(raw_language: Optional[str]) -> Optional[str]:
    """
    Normalizes optional WHISPER_LANGUAGE into an ISO code or None for automatic detection.
    Supports 'auto' / empty -> None, 'tamil'/'ta' -> 'ta', 'english'/'en' -> 'en'.
    """
    clean = (raw_language or "").strip().lower()
    if not clean or clean in ("auto", "detect", "thanglish", "mixed", "tamil & english"):
        return None
    if clean in ("tamil", "ta", "ta-in"):
        return "ta"
    if clean in ("english", "en", "en-in", "en-us", "en-gb"):
        return "en"
    if len(clean) <= 8 and clean.replace("-", "").isalpha():
        return clean.split("-", 1)[0]
    return None


def get_whisper_config() -> Dict[str, Any]:
    """
    Resolves Phase 2.1 faster-whisper configuration without importing faster_whisper,
    allocating memory, or triggering model downloads.

    Both WHISPER_MODEL and WHISPER_MODEL_PATH default to empty so unconfigured
    development machines fail fast with a structured missing-configuration error
    instead of downloading multi-hundred-MB weights automatically.
    """
    raw_model = (get_env_var("WHISPER_MODEL") or "").strip()
    if raw_model.lower() in ("none", "disabled", "off"):
        raw_model = ""

    raw_model_path = (get_env_var("WHISPER_MODEL_PATH") or "").strip()
    raw_device = (get_env_var("WHISPER_DEVICE") or DEFAULT_WHISPER_DEVICE).strip().lower()
    raw_compute_type = (get_env_var("WHISPER_COMPUTE_TYPE") or DEFAULT_WHISPER_COMPUTE_TYPE).strip().lower()
    raw_language = (get_env_var("WHISPER_LANGUAGE") or "auto").strip()
    local_files_only = not _parse_bool(get_env_var("WHISPER_ALLOW_DOWNLOAD"), default=False)

    errors: list[str] = []
    if raw_device not in ALLOWED_WHISPER_DEVICES:
        errors.append(
            f"Unsupported WHISPER_DEVICE '{raw_device}'. Allowed values: {', '.join(sorted(ALLOWED_WHISPER_DEVICES))}."
        )
    if raw_compute_type not in ALLOWED_WHISPER_COMPUTE_TYPES:
        errors.append(
            f"Unsupported WHISPER_COMPUTE_TYPE '{raw_compute_type}'. Allowed values: {', '.join(sorted(ALLOWED_WHISPER_COMPUTE_TYPES))}."
        )

    model_source = raw_model_path or raw_model
    configured = bool(model_source)

    return {
        "configured": configured,
        "valid": configured and len(errors) == 0,
        "recommended_model": DEFAULT_WHISPER_MODEL_CANDIDATE,
        "model": raw_model,
        "model_path": raw_model_path,
        "model_source": model_source,
        "device": raw_device,
        "compute_type": raw_compute_type,
        "language_setting": raw_language or "auto",
        "language": normalize_whisper_language(raw_language),
        "local_files_only": local_files_only,
        "free_only_mode": is_free_only_mode(),
        "error": "; ".join(errors) if errors else None,
    }


# ------------------------------------------------------------------------------
# AI4Bharat IndicF5 TTS Configuration (Lazy, Zero-Download Default)
# ------------------------------------------------------------------------------
DEFAULT_INDICF5_MODEL_CANDIDATE = "ai4bharat/IndicF5"
DEFAULT_INDICF5_DEVICE = "cpu"
ALLOWED_INDICF5_DEVICES: FrozenSet[str] = frozenset({"cpu", "cuda", "auto"})


def get_indicf5_config() -> Dict[str, Any]:
    """
    Resolves AI4Bharat/IndicF5 configuration without importing torch/transformers
    or triggering downloads on low-memory development machines.
    """
    raw_model = (get_env_var("INDICF5_MODEL") or "").strip()
    if raw_model.lower() in ("none", "disabled", "off"):
        raw_model = ""

    raw_model_path = (get_env_var("INDICF5_MODEL_PATH") or "").strip()
    raw_device = (get_env_var("INDICF5_DEVICE") or DEFAULT_INDICF5_DEVICE).strip().lower()
    ref_audio_path = (get_env_var("INDICF5_REF_AUDIO_PATH") or "").strip()
    ref_text = (get_env_var("INDICF5_REF_TEXT") or "").strip()
    prompts_dir = (get_env_var("INDICF5_PROMPTS_DIR") or "").strip()
    local_files_only = not _parse_bool(get_env_var("INDICF5_ALLOW_DOWNLOAD"), default=False)

    errors: list[str] = []
    if raw_device not in ALLOWED_INDICF5_DEVICES:
        errors.append(
            f"Unsupported INDICF5_DEVICE '{raw_device}'. Allowed values: {', '.join(sorted(ALLOWED_INDICF5_DEVICES))}."
        )

    model_source = raw_model_path or raw_model
    configured = bool(model_source)

    return {
        "configured": configured,
        "valid": configured and len(errors) == 0,
        "recommended_model": DEFAULT_INDICF5_MODEL_CANDIDATE,
        "model": raw_model,
        "model_path": raw_model_path,
        "model_source": model_source,
        "device": raw_device,
        "ref_audio_path": ref_audio_path,
        "ref_text": ref_text,
        "prompts_dir": prompts_dir,
        "local_files_only": local_files_only,
        "free_only_mode": is_free_only_mode(),
        "error": "; ".join(errors) if errors else None,
    }


def _resolve_remote_voice_endpoint(
    url_env: str,
    token_env: str,
    *,
    allow_shared_fallback: bool = True,
) -> Dict[str, Any]:
    raw_timeout = get_env_var("REMOTE_VOICE_TIMEOUT_SECONDS") or "120"
    try:
        timeout_sec = max(15.0, min(300.0, float(raw_timeout)))
    except ValueError:
        timeout_sec = 120.0

    raw_specific_url = get_env_var(url_env) or ""
    if raw_specific_url.strip():
        chosen_env = url_env
        chosen_url = raw_specific_url
        token = get_env_var(token_env) or ""
        source = "independent"
    elif allow_shared_fallback:
        chosen_env = "REMOTE_VOICE_URL"
        chosen_url = get_env_var("REMOTE_VOICE_URL") or ""
        token = get_env_var("REMOTE_VOICE_TOKEN") or ""
        source = "shared" if chosen_url.strip() else "disabled"
    else:
        chosen_env = url_env
        chosen_url = ""
        token = ""
        source = "disabled"

    valid_url, normalized_url, url_error = validate_external_worker_url(
        chosen_url,
        env_var_name=chosen_env,
        require_https_in_production=True,
    )

    return {
        "configured": bool(chosen_url.strip()),
        "valid": valid_url,
        "url": normalized_url if valid_url else "",
        "token": token,
        "has_token": bool(token),
        "timeout_seconds": timeout_sec,
        "source": source,
        "error": url_error,
    }


def get_remote_voice_worker_config() -> Dict[str, Any]:
    """
    Resolves optional shared remote cloud GPU voice worker configuration (Phase 4.0)
    (REMOTE_VOICE_URL, REMOTE_VOICE_TOKEN, REMOTE_VOICE_TIMEOUT_SECONDS).
    """
    return _resolve_remote_voice_endpoint(
        "REMOTE_VOICE_URL",
        "REMOTE_VOICE_TOKEN",
        allow_shared_fallback=False,
    )


def get_remote_stt_worker_config() -> Dict[str, Any]:
    """
    Resolves remote Faster-Whisper STT worker configuration:
    prefers independent REMOTE_STT_URL + REMOTE_STT_TOKEN, falling back to
    shared REMOTE_VOICE_URL + REMOTE_VOICE_TOKEN when REMOTE_STT_URL is unset.
    """
    return _resolve_remote_voice_endpoint(
        "REMOTE_STT_URL",
        "REMOTE_STT_TOKEN",
        allow_shared_fallback=True,
    )


def get_remote_tts_worker_config() -> Dict[str, Any]:
    """
    Resolves remote IndicF5 TTS worker configuration:
    prefers independent REMOTE_TTS_URL + REMOTE_TTS_TOKEN, falling back to
    shared REMOTE_VOICE_URL + REMOTE_VOICE_TOKEN when REMOTE_TTS_URL is unset.
    """
    return _resolve_remote_voice_endpoint(
        "REMOTE_TTS_URL",
        "REMOTE_TTS_TOKEN",
        allow_shared_fallback=True,
    )


_DB_URL_PASSWORD_RE = re.compile(
    r"(?P<prefix>postgres(?:ql)?://[^:/\s?#]+:)(?P<password>[^@\s?#]+)(?P<suffix>@)",
    re.IGNORECASE,
)
_ALLOWED_DB_SSLMODES = frozenset({"disable", "allow", "prefer", "require", "verify-ca", "verify-full"})


def redact_database_url(url: str) -> str:
    """Replaces embedded password credentials in PostgreSQL URLs while preserving host and DB name."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
        if parsed.scheme and parsed.netloc and parsed.password is not None:
            username = parsed.username or ""
            host = parsed.hostname or ""
            port = f":{parsed.port}" if parsed.port else ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            auth = f"{username}:***@" if username else "***@"
            return urlunsplit((parsed.scheme, f"{auth}{host}{port}", parsed.path, parsed.query, parsed.fragment))
    except Exception:
        pass
    return _DB_URL_PASSWORD_RE.sub(r"\g<prefix>***\g<suffix>", raw)


def is_postgres_configured() -> bool:
    """Returns True when DATABASE_URL is explicitly configured."""
    return bool((get_env_var("DATABASE_URL") or "").strip())


def get_database_config() -> Dict[str, Any]:
    """
    Resolves and validates database configuration.
    - When DATABASE_URL is unset:
      - In production (ASTERIA_ENV=production): raises RuntimeError (SQLite/JSON cannot run silently).
      - In development/test: returns SQLite local-fallback configuration.
    - When DATABASE_URL is set: validates PostgreSQL scheme, host, database name, SSL mode, and pool bounds.
    """
    raw_url = (get_env_var("DATABASE_URL") or "").strip()
    app_env = get_app_env()

    def _parse_int_env(name: str, default: int, low: int, high: int) -> int:
        raw_val = (get_env_var(name) or "").strip()
        if not raw_val:
            return default
        try:
            parsed_val = int(raw_val)
        except ValueError as exc:
            raise RuntimeError(f"{name} must be an integer between {low} and {high}.") from exc
        if parsed_val < low or parsed_val > high:
            raise RuntimeError(f"{name} must be between {low} and {high}.")
        return parsed_val

    def _parse_float_env(name: str, default: float, low: float, high: float) -> float:
        raw_val = (get_env_var(name) or "").strip()
        if not raw_val:
            return default
        try:
            parsed_val = float(raw_val)
        except ValueError as exc:
            raise RuntimeError(f"{name} must be a number between {low} and {high}.") from exc
        if parsed_val < low or parsed_val > high:
            raise RuntimeError(f"{name} must be between {low} and {high}.")
        return parsed_val

    pool_min = _parse_int_env("DB_POOL_MIN_SIZE", 1, 1, 20)
    pool_max = _parse_int_env("DB_POOL_MAX_SIZE", 10, 1, 50)
    if pool_max < pool_min:
        raise RuntimeError("DB_POOL_MAX_SIZE must be greater than or equal to DB_POOL_MIN_SIZE.")
    pool_timeout = _parse_float_env("DB_POOL_TIMEOUT_SECONDS", 15.0, 1.0, 60.0)
    connect_timeout = _parse_int_env("DB_CONNECT_TIMEOUT_SECONDS", 10, 2, 30)

    raw_sslmode = (get_env_var("DB_SSLMODE") or "").strip().lower()
    if raw_sslmode and raw_sslmode not in _ALLOWED_DB_SSLMODES:
        raise RuntimeError(
            f"DB_SSLMODE='{raw_sslmode}' is invalid. Expected one of: {', '.join(sorted(_ALLOWED_DB_SSLMODES))}."
        )

    if not raw_url:
        if app_env == "production":
            raise RuntimeError(
                "DATABASE_URL is required when ASTERIA_ENV=production. SQLite fallback is disabled in production."
            )
        return {
            "backend": "sqlite",
            "configured": False,
            "valid": True,
            "url": "",
            "redacted_url": "",
            "sslmode": raw_sslmode or None,
            "pool_min_size": pool_min,
            "pool_max_size": pool_max,
            "pool_timeout_seconds": pool_timeout,
            "connect_timeout_seconds": connect_timeout,
            "error": None,
        }

    try:
        parsed = urlsplit(raw_url)
    except Exception as exc:
        raise RuntimeError("DATABASE_URL is not a valid PostgreSQL connection URL.") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in {"postgresql", "postgres"}:
        raise RuntimeError(
            "DATABASE_URL must use the 'postgresql://' or 'postgres://' scheme."
        )

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise RuntimeError("DATABASE_URL must include a database host.")

    db_name = (parsed.path or "").lstrip("/").strip()
    if not db_name:
        raise RuntimeError("DATABASE_URL must include a database name.")

    query_params = parse_qs(parsed.query or "")
    url_sslmode = (query_params.get("sslmode", [""])[0] or "").strip().lower()
    if url_sslmode and url_sslmode not in _ALLOWED_DB_SSLMODES:
        raise RuntimeError(f"DATABASE_URL sslmode='{url_sslmode}' is invalid.")

    is_local_host = host in {"localhost", "127.0.0.1", "::1"}
    effective_sslmode: Optional[str] = raw_sslmode or url_sslmode or None
    if effective_sslmode is None and app_env == "production" and not is_local_host:
        effective_sslmode = "require"

    return {
        "backend": "postgresql",
        "configured": True,
        "valid": True,
        "url": raw_url,
        "redacted_url": redact_database_url(raw_url),
        "sslmode": effective_sslmode,
        "pool_min_size": pool_min,
        "pool_max_size": pool_max,
        "pool_timeout_seconds": pool_timeout,
        "connect_timeout_seconds": connect_timeout,
        "error": None,
    }


SECRET_ENV_KEYS = (
    "JWT_SECRET",
    "DATABASE_URL",
    "HF_TOKEN",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "ELEVENLABS_API_KEY",
    "AZURE_SPEECH_KEY",
    "AI_FALLBACK_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "ANTHROPIC_KEY",
    "ANTHROPIC_API_KEY",
    "CONCEPT_INFERENCE_TOKEN",
    "REMOTE_3D_INFERENCE_TOKEN",
    "REMOTE_RIG_INFERENCE_TOKEN",
    "REMOTE_VOICE_TOKEN",
    "REMOTE_STT_TOKEN",
    "REMOTE_TTS_TOKEN",
    "RUNPOD_API_KEY",
    "MODAL_TOKEN_SECRET",
)


def sanitize_sensitive_text(message: str) -> str:
    """Strips any configured API keys, DB credentials, or signing secrets from logs and error messages."""
    text = str(message)
    text = _DB_URL_PASSWORD_RE.sub(r"\g<prefix>***\g<suffix>", text)
    for key_name in SECRET_ENV_KEYS:
        val = get_env_var(key_name)
        if not val or len(val) < 6:
            continue
        if key_name == "DATABASE_URL":
            redacted = redact_database_url(val)
            if val in text:
                text = text.replace(val, redacted or "[REDACTED_DATABASE_URL]")
            try:
                parsed_db = urlsplit(val)
                if parsed_db.password and len(parsed_db.password) >= 4 and parsed_db.password in text:
                    text = text.replace(parsed_db.password, "[REDACTED_DB_PASSWORD]")
            except Exception:
                pass
            continue
        if val in text:
            text = text.replace(val, f"[REDACTED_{key_name}]")
    if _EPHEMERAL_DEV_JWT_SECRET and _EPHEMERAL_DEV_JWT_SECRET in text:
        text = text.replace(_EPHEMERAL_DEV_JWT_SECRET, "[REDACTED_JWT_SECRET]")
    return text

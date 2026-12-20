"""
ASTERIA — Centralized Security & Hybrid AI Configuration
Provides environment loading, JWT secret validation, FREE_ONLY_MODE enforcement,
secret log redaction, and provider policy checks for existing and future AI modules.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import secrets
import shutil
from typing import Dict, FrozenSet, Optional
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

    valid_url = False
    url_error: Optional[str] = None
    clean_url = raw_url.rstrip("/")
    if clean_url:
        low = clean_url.lower()
        if low.startswith("https://") or low.startswith("http://"):
            valid_url = True
        else:
            url_error = "CONCEPT_INFERENCE_URL must start with http:// or https://."

    return {
        "configured": bool(clean_url),
        "valid": valid_url,
        "url": clean_url if valid_url else "",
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

    return {
        "env": get_app_env(),
        "free_only_mode": is_free_only_mode(),
        "worker_configured": worker_cfg["configured"],
        "worker_valid": worker_cfg["valid"],
        "hf_concept_configured": bool(hf_cfg["model"] and hf_cfg["provider"]),
        "rigging_enabled": rig_cfg["rigging_enabled"],
        "warnings": warnings,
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


SECRET_ENV_KEYS = (
    "JWT_SECRET",
    "HF_TOKEN",
    "GEMINI_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "ANTHROPIC_KEY",
    "ANTHROPIC_API_KEY",
    "CONCEPT_INFERENCE_TOKEN",
    "REMOTE_RIG_INFERENCE_TOKEN",
)


def sanitize_sensitive_text(message: str) -> str:
    """Strips any configured API keys or signing secrets from log strings and HTTP error messages."""
    text = str(message)
    for key_name in SECRET_ENV_KEYS:
        val = get_env_var(key_name)
        if val and len(val) >= 6 and val in text:
            text = text.replace(val, f"[REDACTED_{key_name}]")
    if _EPHEMERAL_DEV_JWT_SECRET and _EPHEMERAL_DEV_JWT_SECRET in text:
        text = text.replace(_EPHEMERAL_DEV_JWT_SECRET, "[REDACTED_JWT_SECRET]")
    return text

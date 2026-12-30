"""
ASTERIA — Phase 3: AI Mascot Concept Generation Service
Transforms a Phase-2 validated portrait or full-body photograph into a styled,
front-facing full-body A-pose 2D character concept ready for user preview and approval
prior to future Phase 4 3D reconstruction.

Provider Strategy (Free / Open-Source First, Modular Interface):
- Primary Open-Source Model Target: Qwen/Qwen-Image-Edit-2509 (Apache-2.0, commercial use permitted)
- Supports optional self-hosted / Colab GPU worker via CONCEPT_INFERENCE_URL
- Supports Hugging Face ZeroGPU Spaces via gradio_client when quota is available
- Never fabricates filtered or placeholder images when AI providers are unavailable
"""

from abc import ABC, abstractmethod
import base64
import hashlib
import io
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from services.config import (
    get_concept_hf_config,
    get_concept_worker_config,
    get_env_var,
    is_free_only_mode,
    is_hf_concept_provider_permitted,
    sanitize_sensitive_text,
    validate_external_worker_url,
)
from services.image_validation import analyze_image_quality
from services.storage_service import (
    CONCEPTS_DIR,
    UPLOADS_DIR,
    get_character_by_concept_id,
    get_concept_image_path,
    get_concept_record,
    list_concept_records,
    save_character,
    save_concept_image,
    save_concept_record,
)

logger = logging.getLogger("asteria.concept")

# ------------------------------------------------------------------------------
# Canonical Phase 3 Mascot Styles (4 distinct visual treatments)
# ------------------------------------------------------------------------------
CONCEPT_STYLES: Dict[str, Dict[str, Any]] = {
    "realistic_3d": {
        "id": "realistic_3d",
        "name": "Realistic 3D",
        "description": "Realistic human proportions, detailed face & hair, natural clothing, 3D CGI render look.",
        "model_guidance": "realistic 3D CGI character render with physically believable human proportions, finely detailed facial structure, realistic hair strands, soft studio lighting, and natural fabric textures",
        "proportions": "natural anatomical adult/subject head-to-body ratio (~1:7 to 1:7.5)",
    },
    "anime": {
        "id": "anime",
        "name": "Anime",
        "description": "Anime-inspired facial features, clean linework, recognisable hair & clothing proportions.",
        "model_guidance": "high-quality Japanese 2D anime character illustration with clean crisp line art, expressive luminous anime eyes, stylized hair locks, cel-shaded tones, and balanced full-body anime proportions",
        "proportions": "stylized anime full-body proportions (~1:6.5 to 1:7 head-to-body ratio)",
    },
    "cartoon": {
        "id": "cartoon",
        "name": "Cartoon",
        "description": "Expressive stylized features, clean appeal, balanced feature-animation proportions.",
        "model_guidance": "modern feature-animation 2D/3D-style cartoon character illustration with expressive appealing eyes, clean bold shapes, smooth shading, and balanced cartoon character proportions",
        "proportions": "appealing feature-animation proportions (~1:5.5 to 1:6 head-to-body ratio)",
    },
    "chibi": {
        "id": "chibi",
        "name": "Chibi",
        "description": "Oversized expressive head, compact body proportions, cute recognisable silhouette.",
        "model_guidance": "adorable full-body Chibi mascot illustration with large expressive head, compact cute limbs and torso, crisp clean silhouette, clear fingers and tiny shoes, and vibrant soft shading",
        "proportions": "super-deformed Chibi proportions (~1:2.2 to 1:2.8 head-to-body ratio)",
    },
}

STYLE_ALIASES = {
    "realistic": "realistic_3d",
    "realistic_3d": "realistic_3d",
    "anime": "anime",
    "cartoon": "cartoon",
    "chibi": "chibi",
}

IDENTITY_LIMITATION_NOTE = (
    "Identity preservation reflects visible features from your uploaded reference. "
    "Stylization and inferred lower-body clothing/proportions are AI-generated approximations."
)


def normalize_concept_style(style: str) -> str:
    """Normalizes incoming style keys to one of the 4 canonical Phase 3 styles."""
    key = (style or "realistic_3d").strip().lower()
    if key not in STYLE_ALIASES:
        raise ValueError(
            f"Unsupported mascot style '{style}'. Choose one of: realistic_3d, anime, cartoon, chibi."
        )
    return STYLE_ALIASES[key]


def get_available_styles() -> List[Dict[str, Any]]:
    """Returns metadata for the 4 canonical Phase 3 mascot styles."""
    return [
        {
            "id": meta["id"],
            "name": meta["name"],
            "description": meta["description"],
            "proportions": meta["proportions"],
        }
        for meta in CONCEPT_STYLES.values()
    ]


class ConceptProviderUnavailableError(RuntimeError):
    """Raised when an AI concept generation provider is unreachable, quota-exhausted, timed out, or paywalled."""

    def __init__(
        self,
        message: str,
        reason_code: str = "PROVIDER_UNAVAILABLE",
        provider_id: str = "unknown",
        retryable: bool = True,
        retry_after_seconds: int = 0,
    ):
        super().__init__(message)
        self.reason_code = reason_code
        self.provider_id = provider_id
        self.retryable = retryable
        self.retry_after_seconds = max(0, int(retry_after_seconds))


# Cooldown durations (seconds) keyed by reason_code
_COOLDOWN_SECONDS_BY_REASON: Dict[str, float] = {
    "QUOTA_EXHAUSTED": 900.0,
    "WORKER_BUSY": 10.0,
    "WORKER_OFFLINE": 60.0,
    "PROVIDER_TIMEOUT": 60.0,
    "PROVIDER_UNAVAILABLE": 30.0,
    "INVALID_OUTPUT": 30.0,
    "MODEL_ERROR": 30.0,
    "AUTH_ERROR": 300.0,
    "REDIRECT_BLOCKED": 300.0,
    "PAYMENT_REQUIRED": 300.0,
}

# Only bounded 1 retry for non-ZeroGPU transient unavailability or temporary worker busy lock;
# never retry quota exhaustion, auth failures, billing blocks, or blocked redirects.
_TRANSIENT_RETRYABLE_REASONS = frozenset({"PROVIDER_UNAVAILABLE", "WORKER_BUSY"})
_NON_RETRYABLE_REASON_CODES = frozenset({"PAYMENT_REQUIRED", "AUTH_ERROR", "REDIRECT_BLOCKED"})
_MAX_TRANSIENT_RETRIES = 1

_HEALTH_LOCK = threading.Lock()
_PROVIDER_HEALTH: Dict[str, Dict[str, Any]] = {}


def reset_concept_provider_health() -> None:
    """Clears in-memory concept provider cooldown state (primarily for tests)."""
    with _HEALTH_LOCK:
        _PROVIDER_HEALTH.clear()


def get_provider_cooldown_remaining(provider_id: str) -> int:
    """Returns whole remaining cooldown seconds for provider_id, or 0 if ready."""
    with _HEALTH_LOCK:
        state = _PROVIDER_HEALTH.get(provider_id)
        if not state:
            return 0
        rem = float(state.get("cooldown_until", 0.0)) - time.monotonic()
        return int(rem) + 1 if rem > 0 else 0


def _record_provider_success(provider_id: str) -> None:
    with _HEALTH_LOCK:
        _PROVIDER_HEALTH[provider_id] = {
            "healthy": True,
            "cooldown_until": 0.0,
            "consecutive_failures": 0,
            "last_error_code": None,
            "last_error": None,
            "updated_at": time.time(),
        }


def _record_provider_failure(provider_id: str, err: ConceptProviderUnavailableError) -> int:
    cd = float(err.retry_after_seconds) if err.retry_after_seconds > 0 else _COOLDOWN_SECONDS_BY_REASON.get(err.reason_code, 30.0)
    with _HEALTH_LOCK:
        prev = _PROVIDER_HEALTH.get(provider_id) or {}
        failures = int(prev.get("consecutive_failures", 0)) + 1
        _PROVIDER_HEALTH[provider_id] = {
            "healthy": False,
            "cooldown_until": time.monotonic() + cd if cd > 0 else 0.0,
            "consecutive_failures": failures,
            "last_error_code": err.reason_code,
            "last_error": sanitize_sensitive_text(str(err))[:220],
            "updated_at": time.time(),
        }
    return int(cd)


def _get_provider_last_error(provider_id: str) -> Optional[Dict[str, Any]]:
    with _HEALTH_LOCK:
        state = _PROVIDER_HEALTH.get(provider_id)
        return dict(state) if state else None


class ConceptGenerationProvider(ABC):
    """Modular abstract provider interface for AI reference-conditioned concept generation."""

    provider_id: str = "base"
    model_id: str = "unknown"
    license_info: str = "Unknown"
    commercial_use_allowed: Optional[bool] = None

    @abstractmethod
    def generate_concept(
        self,
        reference_images: List[bytes],
        prompt: str,
        style: str,
        width: int = 768,
        height: int = 1024,
        seed: int = 42,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """Generates a styled full-body A-pose 2D concept image from reference photograph bytes."""


def _verify_generated_image_bytes(img_bytes: bytes) -> Tuple[int, int]:
    """Validates that the provider returned a non-blank, valid PNG/JPEG/WebP image >= 256x256."""
    if not img_bytes or len(img_bytes) < 2048:
        raise ValueError("Provider returned empty or truncated image data.")
    with Image.open(io.BytesIO(img_bytes)) as im:
        im.load()
        w, h = im.size
        if w < 256 or h < 256:
            raise ValueError(f"Generated concept resolution ({w}x{h}) is below 256x256 minimum.")
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        if float(arr.std()) < 4.0:
            raise ValueError("Generated concept image appears blank or uniform.")
        return int(w), int(h)


def _normalize_output_png(img_bytes: bytes) -> Tuple[bytes, int, int]:
    """Verifies generated output and converts cleanly to PNG bytes."""
    w, h = _verify_generated_image_bytes(img_bytes)
    with Image.open(io.BytesIO(img_bytes)) as im:
        out = io.BytesIO()
        im.convert("RGB").save(out, format="PNG")
        return out.getvalue(), w, h


class CustomRemoteConceptProvider(ConceptGenerationProvider):
    """
    Calls an optional user-configured free/open-source GPU worker via CONCEPT_INFERENCE_URL.
    Contract:
      POST {endpoint_url}
        Headers (optional): Authorization: Bearer <CONCEPT_INFERENCE_TOKEN>, X-Asteria-Worker-Token: <token>
        Form/Multipart: 'image' (+ optional 'extra_image_*'), 'prompt', 'style', 'width', 'height', 'seed'
        Response: raw PNG/JPEG/WebP bytes OR JSON {"image_base64": "...", "model": "..."}
    """

    provider_id = "custom_remote_gpu"
    display_name = "External Free GPU Worker"
    model_id = "self_hosted_image_edit"
    license_info = "User-managed open-source deployment"
    commercial_use_allowed = True
    MAX_OUTPUT_BYTES = 25 * 1024 * 1024  # 25 MB safety cap for low-RAM host

    def __init__(
        self,
        endpoint_url: str,
        worker_token: Optional[str] = None,
        timeout_seconds: float = 90.0,
    ):
        self.endpoint_url = (endpoint_url or "").strip().rstrip("/")
        self.worker_token = (worker_token or "").strip() or None
        self.timeout_seconds = max(10.0, min(180.0, float(timeout_seconds)))

    def __repr__(self) -> str:
        return f"CustomRemoteConceptProvider(endpoint_url={self.endpoint_url!r}, has_token={bool(self.worker_token)})"

    def _sanitize_text(self, text: str) -> str:
        cleaned = sanitize_sensitive_text(str(text))
        if self.worker_token and len(self.worker_token) >= 4 and self.worker_token in cleaned:
            cleaned = cleaned.replace(self.worker_token, "[REDACTED_CONCEPT_INFERENCE_TOKEN]")
        if self.endpoint_url and "?" in self.endpoint_url and self.endpoint_url in cleaned:
            cleaned = cleaned.replace(self.endpoint_url, self.endpoint_url.split("?", 1)[0])
        return cleaned

    @staticmethod
    def _read_bounded_bytes(resp: Any, max_bytes: int) -> bytes:
        headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
        clen = headers_norm.get("content-length")
        if clen is not None:
            try:
                if int(clen.strip()) > max_bytes:
                    raise ConceptProviderUnavailableError(
                        f"External GPU worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
                        reason_code="INVALID_OUTPUT",
                        provider_id="custom_remote_gpu",
                        retryable=True,
                    )
            except ValueError:
                pass

        raw_attr = getattr(resp, "content", None)
        if not isinstance(raw_attr, (bytes, bytearray)):
            iter_fn = getattr(resp, "iter_content", None)
            if callable(iter_fn):
                buf = bytearray()
                for chunk in iter_fn(chunk_size=65536):
                    if not chunk:
                        continue
                    if not isinstance(chunk, (bytes, bytearray)):
                        break
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ConceptProviderUnavailableError(
                            f"External GPU worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
                            reason_code="INVALID_OUTPUT",
                            provider_id="custom_remote_gpu",
                            retryable=True,
                        )
                return bytes(buf)

        raw = raw_attr if isinstance(raw_attr, (bytes, bytearray)) else b""
        if len(raw) > max_bytes:
            raise ConceptProviderUnavailableError(
                f"External GPU worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
                reason_code="INVALID_OUTPUT",
                provider_id="custom_remote_gpu",
                retryable=True,
            )
        return bytes(raw)

    def _extract_error_meta(self, resp: Any) -> Tuple[str, str, Optional[int]]:
        """Extracts (reason_code_hint, sanitized_detail, optional_retry_after) from error responses."""
        code_hint = ""
        detail = ""
        retry_after: Optional[int] = None

        headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
        ra_hdr = headers_norm.get("retry-after")
        if ra_hdr is not None:
            try:
                retry_after = max(1, min(300, int(float(ra_hdr.strip()))))
            except ValueError:
                retry_after = None

        try:
            j = resp.json()
            if isinstance(j, dict):
                code_hint = str(j.get("error_code") or j.get("reason_code") or j.get("code") or "").strip().upper()
                detail = str(j.get("detail") or j.get("error") or j.get("message") or "")
                if retry_after is None and j.get("retry_after_seconds") is not None:
                    try:
                        retry_after = max(1, min(300, int(float(j["retry_after_seconds"]))))
                    except (TypeError, ValueError):
                        pass
        except Exception:
            detail = str(getattr(resp, "text", "") or "")[:160]

        return code_hint, self._sanitize_text(detail)[:180].strip(), retry_after

    def _classify_429(self, resp: Any) -> ConceptProviderUnavailableError:
        """
        Distinguishes temporary single-GPU external worker concurrency locks ('WORKER_BUSY')
        from genuine external quota exhaustion ('QUOTA_EXHAUSTED').
        """
        code_hint, detail, retry_after = self._extract_error_meta(resp)
        low = detail.lower()

        is_quota = code_hint in ("QUOTA_EXHAUSTED", "RATE_LIMIT_EXCEEDED") or (
            any(tok in low for tok in ("quota", "daily limit", "allowance", "exhausted", "credit"))
            and not any(tok in low for tok in ("busy", "concurrent", "in progress", "lock"))
        )
        if is_quota:
            msg = "External GPU worker reported quota or rate-limit exhaustion (HTTP 429)"
            if detail:
                msg = f"{msg}: {detail}"
            return ConceptProviderUnavailableError(
                msg,
                reason_code="QUOTA_EXHAUSTED",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=retry_after or 60,
            )

        msg = "External GPU worker is temporarily busy processing another request (HTTP 429)"
        if detail:
            msg = f"{msg}: {detail}"
        return ConceptProviderUnavailableError(
            msg,
            reason_code="WORKER_BUSY",
            provider_id=self.provider_id,
            retryable=True,
            retry_after_seconds=min(retry_after or 10, 30),
        )

    def generate_concept(
        self,
        reference_images: List[bytes],
        prompt: str,
        style: str,
        width: int = 768,
        height: int = 1024,
        seed: int = 42,
    ) -> Tuple[bytes, Dict[str, Any]]:
        import requests

        url_ok, normalized_url, url_err = validate_external_worker_url(
            self.endpoint_url,
            env_var_name="CONCEPT_INFERENCE_URL",
            require_https_in_production=True,
        )
        if not url_ok:
            raise ConceptProviderUnavailableError(
                url_err or "CONCEPT_INFERENCE_URL is misconfigured.",
                reason_code="PROVIDER_UNAVAILABLE",
                provider_id=self.provider_id,
                retryable=False,
            )

        files = [("image", ("reference_0.png", reference_images[0], "image/png"))]
        for idx, extra in enumerate(reference_images[1:4], start=1):
            files.append((f"extra_image_{idx}", (f"reference_{idx}.png", extra, "image/png")))

        headers: Dict[str, str] = {}
        if self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"
            headers["X-Asteria-Worker-Token"] = self.worker_token

        try:
            resp = requests.post(
                normalized_url,
                headers=headers,
                files=files,
                data={
                    "prompt": prompt,
                    "style": style,
                    "width": str(width),
                    "height": str(height),
                    "seed": str(seed),
                },
                timeout=(5.0, self.timeout_seconds),
                allow_redirects=False,
            )
            status_code = int(getattr(resp, "status_code", 0) or 0)
            if 300 <= status_code < 400:
                raise ConceptProviderUnavailableError(
                    f"External GPU worker attempted an HTTP redirect (HTTP {status_code}), which is blocked to protect worker credentials.",
                    reason_code="REDIRECT_BLOCKED",
                    provider_id=self.provider_id,
                    retryable=False,
                    retry_after_seconds=300,
                )
            if status_code in (401, 403):
                raise ConceptProviderUnavailableError(
                    f"External GPU worker rejected authentication token (HTTP {status_code}).",
                    reason_code="AUTH_ERROR",
                    provider_id=self.provider_id,
                    retryable=False,
                    retry_after_seconds=300,
                )
            if status_code == 402:
                raise ConceptProviderUnavailableError(
                    "External GPU worker reported payment required (blocked under free-only policy).",
                    reason_code="PAYMENT_REQUIRED",
                    provider_id=self.provider_id,
                    retryable=False,
                    retry_after_seconds=300,
                )
            if status_code == 429:
                raise self._classify_429(resp)
            if status_code >= 400 or status_code < 200:
                _, detail, _ = self._extract_error_meta(resp)
                raise ConceptProviderUnavailableError(
                    f"External GPU worker failed (HTTP {status_code}): {detail}".strip().rstrip(":"),
                    reason_code="MODEL_ERROR" if status_code >= 500 or status_code == 422 else "PROVIDER_UNAVAILABLE",
                    provider_id=self.provider_id,
                    retryable=True,
                )

            headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
            ctype = headers_norm.get("content-type", "").lower()
            reported_model = self.model_id
            if "application/json" in ctype:
                try:
                    raw_json = self._read_bounded_bytes(resp, self.MAX_OUTPUT_BYTES)
                    payload = resp.json() if hasattr(resp, "json") else None
                    if not isinstance(payload, dict) and raw_json:
                        import json as _json
                        payload = _json.loads(raw_json.decode("utf-8"))
                except ConceptProviderUnavailableError:
                    raise
                except Exception as jexc:
                    raise ConceptProviderUnavailableError(
                        f"External GPU worker returned invalid JSON response: {self._sanitize_text(str(jexc))}",
                        reason_code="INVALID_OUTPUT",
                        provider_id=self.provider_id,
                        retryable=True,
                    ) from jexc
                if not isinstance(payload, dict) or not payload.get("image_base64"):
                    raise ConceptProviderUnavailableError(
                        "External GPU worker JSON response did not include 'image_base64'.",
                        reason_code="INVALID_OUTPUT",
                        provider_id=self.provider_id,
                        retryable=True,
                    )
                if payload.get("model"):
                    reported_model = str(payload["model"])[:80]
                b64 = str(payload.get("image_base64") or "")
                if "base64," in b64:
                    b64 = b64.split("base64,", 1)[1]
                try:
                    raw = base64.b64decode(b64, validate=True)
                except Exception as bexc:
                    raise ConceptProviderUnavailableError(
                        "External GPU worker returned malformed base64 image data.",
                        reason_code="INVALID_OUTPUT",
                        provider_id=self.provider_id,
                        retryable=True,
                    ) from bexc
            else:
                raw = self._read_bounded_bytes(resp, self.MAX_OUTPUT_BYTES)

            try:
                png_bytes, out_w, out_h = _normalize_output_png(raw)
            except Exception as vexc:
                raise ConceptProviderUnavailableError(
                    f"External GPU worker returned invalid image data: {self._sanitize_text(str(vexc))}",
                    reason_code="INVALID_OUTPUT",
                    provider_id=self.provider_id,
                    retryable=True,
                ) from vexc

            return png_bytes, {
                "provider": self.provider_id,
                "model": reported_model,
                "license": self.license_info,
                "output_dimensions": {"width": out_w, "height": out_h},
            }
        except ConceptProviderUnavailableError:
            raise
        except requests.Timeout as texc:
            raise ConceptProviderUnavailableError(
                f"External GPU worker timed out after {int(self.timeout_seconds)}s.",
                reason_code="PROVIDER_TIMEOUT",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=60,
            ) from texc
        except requests.ConnectionError as cexc:
            raise ConceptProviderUnavailableError(
                "External GPU worker is offline or unreachable at CONCEPT_INFERENCE_URL.",
                reason_code="WORKER_OFFLINE",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=60,
            ) from cexc
        except Exception as exc:
            raise ConceptProviderUnavailableError(
                f"External GPU worker unavailable: {self._sanitize_text(str(exc))[:180]}",
                reason_code="PROVIDER_UNAVAILABLE",
                provider_id=self.provider_id,
                retryable=True,
            ) from exc


class QwenHFSpacesConceptProvider(ConceptGenerationProvider):
    """
    Free-tier Hugging Face Spaces provider targeting Alibaba's Apache-2.0
    Qwen-Image-Edit model family via gradio_client (no InsightFace non-commercial deps).
    Respects shared ZeroGPU account limits: stops immediately on quota/auth errors rather than
    retrying multiple Spaces that draw from the same ZeroGPU allowance.
    """

    provider_id = "huggingface_spaces_zerogpu"
    display_name = "Hugging Face ZeroGPU Spaces (Qwen-Image-Edit)"
    model_id = "Qwen/Qwen-Image-Edit-2509"
    license_info = "Apache-2.0 (commercial use permitted)"
    commercial_use_allowed = True

    DEFAULT_SPACES = (
        "Qwen/Qwen-Image-Edit-2509",
        "Qwen/Qwen-Image-Edit-2511",
        "Qwen/Qwen-Image-Edit",
    )

    def __init__(self, hf_token: Optional[str] = None, spaces: Optional[Tuple[str, ...]] = None):
        self.hf_token = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
        self.spaces = spaces or self.DEFAULT_SPACES

    def _classify_hf_exception(self, exc: Exception, space_id: str) -> ConceptProviderUnavailableError:
        msg = sanitize_sensitive_text(str(exc))
        low = msg.lower()
        if "402" in low or "payment required" in low or "credits" in low:
            return ConceptProviderUnavailableError(
                f"Hugging Face provider requires paid credits for {space_id}.",
                reason_code="PAYMENT_REQUIRED",
                provider_id=self.provider_id,
                retryable=False,
                retry_after_seconds=300,
            )
        if "401" in low or "403" in low or "unauthorized" in low or "invalid token" in low:
            return ConceptProviderUnavailableError(
                f"Hugging Face authentication failed for {space_id}. Check HF_TOKEN.",
                reason_code="AUTH_ERROR",
                provider_id=self.provider_id,
                retryable=False,
                retry_after_seconds=300,
            )
        if ("zerogpu" in low and ("quota" in low or "exceeded" in low or "limit" in low)) or (
            "429" in low or "too many requests" in low or "rate limit" in low
        ):
            return ConceptProviderUnavailableError(
                f"Free Hugging Face ZeroGPU quota exceeded on {space_id}. "
                "ZeroGPU Spaces share the same daily account allowance; wait for quota reset or configure a free external GPU worker via CONCEPT_INFERENCE_URL.",
                reason_code="QUOTA_EXHAUSTED",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=900,
            )
        if "timeout" in low or "timed out" in low or "readtimeout" in low:
            return ConceptProviderUnavailableError(
                f"Hugging Face Space {space_id} timed out during inference.",
                reason_code="PROVIDER_TIMEOUT",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=60,
            )
        if "connection" in low or "dns" in low or "name or service" in low or "unreachable" in low:
            return ConceptProviderUnavailableError(
                f"Network connection to {space_id} failed.",
                reason_code="PROVIDER_UNAVAILABLE",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=30,
            )
        return ConceptProviderUnavailableError(
            f"Generation failed on {space_id}: {msg[:200]}",
            reason_code="MODEL_ERROR",
            provider_id=self.provider_id,
            retryable=True,
            retry_after_seconds=30,
        )

    def generate_concept(
        self,
        reference_images: List[bytes],
        prompt: str,
        style: str,
        width: int = 768,
        height: int = 1024,
        seed: int = 42,
    ) -> Tuple[bytes, Dict[str, Any]]:
        from gradio_client import Client, handle_file

        CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)
        temp_paths: List[Path] = []
        last_error: Optional[ConceptProviderUnavailableError] = None

        try:
            for idx, img_bytes in enumerate(reference_images[:3]):
                tp = CONCEPTS_DIR / f"_tmp_ref_{uuid.uuid4().hex[:10]}_{idx}.png"
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(tp, format="PNG")
                temp_paths.append(tp)

            for space_id in self.spaces:
                try:
                    client = Client(space_id, token=self.hf_token, verbose=False)
                    if space_id == "Qwen/Qwen-Image-Edit":
                        res = client.predict(
                            image=handle_file(str(temp_paths[0])),
                            prompt=prompt,
                            seed=int(seed),
                            randomize_seed=False,
                            true_guidance_scale=4.0,
                            num_inference_steps=28,
                            rewrite_prompt=False,
                            api_name="/infer",
                        )
                        out_item = res[0] if isinstance(res, (list, tuple)) else res
                    else:
                        gallery = [{"image": handle_file(str(p)), "caption": None} for p in temp_paths]
                        res = client.predict(
                            images=gallery,
                            prompt=prompt,
                            seed=int(seed),
                            randomize_seed=False,
                            true_guidance_scale=4.0,
                            num_inference_steps=28,
                            height=int(height),
                            width=int(width),
                            rewrite_prompt=False,
                            api_name="/infer",
                        )
                        gallery_out = res[0] if isinstance(res, (list, tuple)) else res
                        out_item = gallery_out[0] if isinstance(gallery_out, list) and gallery_out else gallery_out

                    if isinstance(out_item, dict):
                        img_meta = out_item.get("image") if isinstance(out_item.get("image"), dict) else out_item
                        out_path = img_meta.get("path") or img_meta.get("url")
                    else:
                        out_path = str(out_item)

                    if not out_path or not os.path.isfile(out_path):
                        raise ConceptProviderUnavailableError(
                            f"{space_id} did not return a valid image artifact.",
                            reason_code="INVALID_OUTPUT",
                            provider_id=self.provider_id,
                            retryable=True,
                        )

                    with open(out_path, "rb") as rf:
                        raw_bytes = rf.read()
                    try:
                        png_bytes, out_w, out_h = _normalize_output_png(raw_bytes)
                    except Exception as vexc:
                        raise ConceptProviderUnavailableError(
                            f"{space_id} returned invalid image data: {vexc}",
                            reason_code="INVALID_OUTPUT",
                            provider_id=self.provider_id,
                            retryable=True,
                        ) from vexc
                    return png_bytes, {
                        "provider": self.provider_id,
                        "model": space_id,
                        "license": self.license_info,
                        "output_dimensions": {"width": out_w, "height": out_h},
                    }
                except ConceptProviderUnavailableError as cpe:
                    last_error = cpe
                    logger.warning(f"Concept provider {space_id} unavailable ({cpe.reason_code}): {cpe}")
                    if cpe.reason_code in ("QUOTA_EXHAUSTED", "PAYMENT_REQUIRED", "AUTH_ERROR"):
                        # Shared ZeroGPU quota / auth / billing applies across Spaces — stop immediately
                        break
                except Exception as exc:
                    cpe = self._classify_hf_exception(exc, space_id)
                    last_error = cpe
                    logger.warning(f"Concept provider {space_id} failed ({cpe.reason_code}): {cpe}")
                    if cpe.reason_code in ("QUOTA_EXHAUSTED", "PAYMENT_REQUIRED", "AUTH_ERROR"):
                        break

            raise last_error or ConceptProviderUnavailableError(
                "No free Hugging Face concept provider is currently available.",
                reason_code="PROVIDER_UNAVAILABLE",
                provider_id=self.provider_id,
                retryable=True,
            )
        finally:
            for tp in temp_paths:
                try:
                    if tp.is_file():
                        tp.unlink()
                except Exception:
                    pass


class HFInferenceConceptProvider(ConceptGenerationProvider):
    """
    Optional explicitly configured Hugging Face InferenceClient image-to-image provider.
    Activated ONLY when both HF_CONCEPT_MODEL and permitted HF_CONCEPT_PROVIDER (or legacy HF_INFERENCE_PROVIDER)
    are explicitly set, preventing surprise paid third-party calls.
    """

    provider_id = "huggingface_inference_api"
    display_name = "Hugging Face Serverless Inference"
    license_info = "Depends on configured model card"

    def __init__(self, model_id: str, provider_name: str, hf_token: Optional[str] = None):
        self.model_id = model_id.strip()
        self.provider_name = provider_name.strip()
        self.hf_token = (hf_token or os.getenv("HF_TOKEN") or "").strip()

    def generate_concept(
        self,
        reference_images: List[bytes],
        prompt: str,
        style: str,
        width: int = 768,
        height: int = 1024,
        seed: int = 42,
    ) -> Tuple[bytes, Dict[str, Any]]:
        if not is_hf_concept_provider_permitted(self.provider_name):
            raise ConceptProviderUnavailableError(
                f"Inference provider '{self.provider_name}' is blocked under FREE_ONLY_MODE=true.",
                reason_code="PAYMENT_REQUIRED",
                provider_id=self.provider_id,
                retryable=False,
            )
        if not self.hf_token:
            raise ConceptProviderUnavailableError(
                "HF_TOKEN is not configured for InferenceClient concept generation.",
                reason_code="AUTH_ERROR",
                provider_id=self.provider_id,
                retryable=False,
            )
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(provider=self.provider_name, api_key=self.hf_token)
            pil_out = client.image_to_image(
                image=reference_images[0],
                prompt=prompt,
                model=self.model_id,
            )
            buf = io.BytesIO()
            pil_out.convert("RGB").save(buf, format="PNG")
            png_bytes, out_w, out_h = _normalize_output_png(buf.getvalue())
            return png_bytes, {
                "provider": f"{self.provider_id}:{self.provider_name}",
                "model": self.model_id,
                "license": self.license_info,
                "output_dimensions": {"width": out_w, "height": out_h},
            }
        except Exception as exc:
            low = sanitize_sensitive_text(str(exc)).lower()
            if "402" in low or "payment required" in low or "credits" in low:
                code, retryable = "PAYMENT_REQUIRED", False
            elif "401" in low or "403" in low or "unauthorized" in low:
                code, retryable = "AUTH_ERROR", False
            elif "429" in low or "rate limit" in low or "quota" in low:
                code, retryable = "QUOTA_EXHAUSTED", True
            elif "timeout" in low or "timed out" in low:
                code, retryable = "PROVIDER_TIMEOUT", True
            elif "connection" in low:
                code, retryable = "PROVIDER_UNAVAILABLE", True
            else:
                code, retryable = "MODEL_ERROR", True
            raise ConceptProviderUnavailableError(
                f"InferenceClient ({self.model_id}) error: {sanitize_sensitive_text(str(exc))[:180]}",
                reason_code=code,
                provider_id=self.provider_id,
                retryable=retryable,
            ) from exc


# Optional provider factory hook for automated tests without polluting production defaults
_PROVIDER_FACTORY: Optional[Callable[[], List[ConceptGenerationProvider]]] = None


def set_provider_factory(factory: Optional[Callable[[], List[ConceptGenerationProvider]]]) -> None:
    """Allows isolated unit/integration tests to inject a deterministic provider instance."""
    global _PROVIDER_FACTORY
    _PROVIDER_FACTORY = factory


def get_configured_providers() -> List[ConceptGenerationProvider]:
    """
    Resolves ordered real AI concept providers:
    1. External free GPU worker (CONCEPT_INFERENCE_URL), if validly configured.
    2. Eligible Hugging Face ZeroGPU Spaces provider.
    3. Optional explicitly permitted Hugging Face Inference API provider (hf-inference).
    """
    if _PROVIDER_FACTORY is not None:
        return _PROVIDER_FACTORY()

    providers: List[ConceptGenerationProvider] = []

    worker_cfg = get_concept_worker_config()
    if worker_cfg["configured"]:
        if worker_cfg["valid"]:
            providers.append(
                CustomRemoteConceptProvider(
                    endpoint_url=worker_cfg["url"],
                    worker_token=get_env_var("CONCEPT_INFERENCE_TOKEN"),
                    timeout_seconds=worker_cfg["timeout_seconds"],
                )
            )
        else:
            logger.warning("Skipping invalid CONCEPT_INFERENCE_URL configuration: %s", worker_cfg["error"])

    providers.append(QwenHFSpacesConceptProvider(hf_token=get_env_var("HF_TOKEN")))

    hf_cfg = get_concept_hf_config()
    if hf_cfg["model"] and hf_cfg["provider"]:
        if is_hf_concept_provider_permitted(hf_cfg["provider"]):
            providers.append(
                HFInferenceConceptProvider(hf_cfg["model"], hf_cfg["provider"], get_env_var("HF_TOKEN"))
            )
        else:
            logger.warning(
                "Blocked HFInferenceConceptProvider for provider '%s' while FREE_ONLY_MODE=true.",
                hf_cfg["provider"],
            )

    return providers


def get_concept_provider_statuses() -> List[Dict[str, Any]]:
    """Returns sanitized concept provider priority, eligibility, and cooldown status (never exposes secrets)."""
    providers = get_configured_providers()
    statuses: List[Dict[str, Any]] = []
    for idx, prov in enumerate(providers):
        pid = getattr(prov, "provider_id", "unknown")
        cd_rem = get_provider_cooldown_remaining(pid)
        last = _get_provider_last_error(pid) or {}
        statuses.append(
            {
                "priority": idx + 1,
                "provider_id": pid,
                "display_name": getattr(prov, "display_name", pid),
                "model_id": getattr(prov, "model_id", "unknown"),
                "free_only_mode": is_free_only_mode(),
                "on_cooldown": cd_rem > 0,
                "cooldown_remaining_seconds": cd_rem,
                "last_error_code": last.get("last_error_code"),
                "healthy": last.get("healthy", True) if cd_rem == 0 else False,
            }
        )
    return statuses


# ------------------------------------------------------------------------------
# Prompt Engineering & Phase 2 Metadata Conditioning
# ------------------------------------------------------------------------------
def build_concept_prompt(
    image_analysis: Dict[str, Any],
    style: str,
    extra_images_count: int = 0,
) -> Tuple[str, List[str], str]:
    """
    Constructs a strict full-body A-pose concept generation prompt and transparent
    body-inference metadata directly from the Phase 2 image analysis result.
    Returns (prompt, inferred_regions, inference_disclosure).
    """
    canonical_style = normalize_concept_style(style)
    style_meta = CONCEPT_STYLES[canonical_style]

    image_type = str(image_analysis.get("image_type") or "UNKNOWN").upper()
    face_analysis = image_analysis.get("face_analysis") or {}
    body_analysis = image_analysis.get("body_analysis") or {}
    head_orient = str(face_analysis.get("head_orientation") or "front")

    inferred_regions: List[str] = []
    if image_type == "PORTRAIT":
        if not body_analysis.get("torso_visible"):
            inferred_regions.append("torso")
        if not body_analysis.get("hips_visible"):
            inferred_regions.append("hips")
        inferred_regions.extend(["legs", "footwear"])
        framing_instruction = (
            "The uploaded reference is a portrait/upper-body photograph. Faithfully preserve the subject's exact "
            "face shape, skin tone, eye shape and color, hairstyle, hair color, facial hair (if present), glasses or "
            "accessories, and visible collar/upper garment colors. Conservatively infer a matching natural torso, "
            "pants/trousers or outfit continuation, and plain shoes cleanly suited to the visible upper style."
        )
        inference_disclosure = (
            f"Portrait input: face and visible upper features preserved; {', '.join(inferred_regions)} were "
            "AI-inferred conservatively and are not derived as facts from the original photo."
        )
    elif image_type == "FULL_BODY":
        framing_instruction = (
            "The uploaded reference shows the full body. Faithfully preserve the subject's exact facial identity, "
            "hairstyle, hair color, skin appearance, body build/proportions, and the exact clothing design, colors, "
            "and footwear shown in the photograph, cleanly standardized into a front-facing standing A-pose."
        )
        inference_disclosure = (
            "Full-body input: visible proportions, outfit, and footwear referenced directly from the photograph."
        )
    else:  # PARTIAL_BODY
        if not body_analysis.get("hips_visible"):
            inferred_regions.append("hips")
        if not body_analysis.get("knees_visible"):
            inferred_regions.append("legs")
        if not body_analysis.get("ankles_visible"):
            inferred_regions.append("footwear")
        if not inferred_regions:
            inferred_regions = ["lower_legs", "footwear"]
        framing_instruction = (
            "The uploaded reference is a partial-body photograph with lower regions cropped. Preserve the visible face, "
            "hairstyle, facial details, and upper-body outfit exactly from the reference, and seamlessly infer only "
            f"the missing cropped lower regions ({', '.join(inferred_regions)}) cleanly matching the subject's outfit."
        )
        inference_disclosure = (
            f"Partial-body input: visible upper body/clothing preserved; cropped regions "
            f"({', '.join(inferred_regions)}) require AI inference."
        )

    orient_hint = (
        f" Gently turn the angled ({head_orient}) reference gaze into a clean straight front-facing camera gaze "
        "while preserving facial bone structure and identity."
        if head_orient not in ("front", "unknown")
        else ""
    )
    multi_hint = (
        f" Use all {extra_images_count + 1} provided reference views consistently for facial and outfit fidelity."
        if extra_images_count > 0
        else ""
    )

    prompt = (
        f"Create a single full-body front-facing character concept of this exact subject in {style_meta['model_guidance']} "
        f"with {style_meta['proportions']}. "
        f"{framing_instruction}{orient_hint}{multi_hint} "
        "Mandatory pose & composition rules: show the single complete character upright from top of head to soles of feet "
        "inside the frame with generous margin (no cropped head, hands, or feet), facing straight forward toward the camera "
        "in a clean neutral A-pose with both arms straight and angled ~30 degrees away from the torso, palms relaxed and "
        "all fingers/hands clearly separated and visible, legs straight and slightly apart with feet flat and fully visible. "
        "Place the character centered on a clean, uniform light-ivory studio background with even soft illumination. "
        "Single person only: no collage, no turnaround character sheet, no multiple views, no extra people, "
        "no duplicate limbs, no props or clutter."
    )
    return prompt, inferred_regions, inference_disclosure


# ------------------------------------------------------------------------------
# Asynchronous Job Registry & Reference Validation
# ------------------------------------------------------------------------------
_CONCEPT_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_LOCK = threading.Lock()
_CHARACTER_PROMOTE_LOCK = threading.Lock()


def _extract_reference_bytes(images: List[Dict[str, Any]]) -> Tuple[Optional[bytes], str, str, List[bytes]]:
    """Extracts primary reference image bytes, reference_image_id, filename, and extras."""
    if not images:
        return None, "", "upload.jpg", []

    def _read_one(item: Dict[str, Any]) -> Tuple[Optional[bytes], str, str]:
        up = item.get("upload_data") or {}
        fn = up.get("filename") or item.get("filename")
        img_id = up.get("image_id") or item.get("image_id") or ""
        if fn:
            disk_path = UPLOADS_DIR / os.path.basename(fn)
            if disk_path.is_file():
                with open(disk_path, "rb") as f:
                    b = f.read()
                if not img_id:
                    img_id = f"img_{hashlib.sha256(b).hexdigest()[:16]}"
                return b, img_id, fn
        data_url = item.get("dataUrl") or item.get("data_url")
        if data_url and "base64," in data_url:
            raw = base64.b64decode(data_url.split("base64,", 1)[1])
            if not img_id:
                img_id = f"img_{hashlib.sha256(raw).hexdigest()[:16]}"
            return raw, img_id, item.get("name") or "upload.png"
        return None, "", ""

    primary_bytes, ref_id, ref_fn = _read_one(images[0])
    extras: List[bytes] = []
    for extra_item in images[1:]:
        eb, _, _ = _read_one(extra_item)
        if eb and len(eb) > 100:
            extras.append(eb)
    return primary_bytes, ref_id, ref_fn, extras


def validate_concept_request(
    images: List[Dict[str, Any]],
    style: str,
) -> Tuple[bytes, str, str, List[bytes], Dict[str, Any], str]:
    """
    Validates style + reference photo(s) against Phase 2 rules BEFORE queueing a concept job.
    Raises ValueError on invalid style, missing image, multiple people, UNKNOWN framing, or poor quality.
    """
    canonical_style = normalize_concept_style(style)
    primary_bytes, ref_id, ref_fn, extras = _extract_reference_bytes(images)
    if not primary_bytes or len(primary_bytes) < 100:
        raise ValueError("Reference photograph is missing or unreadable. Please upload a valid image first.")

    mime = "image/png" if ref_fn.lower().endswith(".png") else "image/webp" if ref_fn.lower().endswith(".webp") else "image/jpeg"
    analysis = analyze_image_quality(primary_bytes, filename=ref_fn, mime_type=mime)

    is_valid = bool(analysis.get("valid", analysis.get("is_valid", False)))
    image_type = str(analysis.get("image_type") or "UNKNOWN").upper()
    multi = bool(
        (analysis.get("face_analysis") or {}).get("multiple_faces")
        or analysis.get("has_multiple_subjects")
    )

    if multi:
        raise ValueError("Multiple people detected in reference image. Please upload a photograph of a single person.")
    if not is_valid:
        reason = analysis.get("recommendation") or "; ".join(analysis.get("issues") or ["Invalid reference image."])
        raise ValueError(f"Reference image rejected by Phase 2 validation: {reason}")
    if image_type not in ("PORTRAIT", "FULL_BODY", "PARTIAL_BODY"):
        raise ValueError(
            "Unable to classify person framing (UNKNOWN). Please upload a clear portrait or full-body photograph."
        )

    return primary_bytes, ref_id, ref_fn, extras, analysis, canonical_style


def _update_concept_job(job_id: str, **fields: Any) -> None:
    with _JOB_LOCK:
        if job_id in _CONCEPT_JOBS:
            _CONCEPT_JOBS[job_id].update({"updated_at": time.time(), **fields})


def create_concept_generation_job(
    images: List[Dict[str, Any]],
    style: str = "realistic_3d",
    character_name: str = "",
    consent_id: Optional[str] = None,
    previous_concept_id: Optional[str] = None,
    seed: Optional[int] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates Phase 2 inputs synchronously and launches an async full-body concept generation job.
    """
    prev_record = get_concept_record(previous_concept_id) if previous_concept_id else None
    if prev_record and prev_record.get("user_id") and user_id and prev_record.get("user_id") != user_id:
        raise PermissionError("You do not have permission to regenerate another user's concept.")

    primary_bytes, ref_id, ref_fn, extras, analysis, canonical_style = validate_concept_request(images, style)

    # Deduplicate concurrent in-flight requests for identical (user, reference, style)
    active_statuses = ("queued", "preparing_reference", "generating_concept", "saving_preview")
    with _JOB_LOCK:
        for existing_job in _CONCEPT_JOBS.values():
            if (
                existing_job.get("user_id") == user_id
                and existing_job.get("reference_image_id") == ref_id
                and existing_job.get("style") == canonical_style
                and existing_job.get("status") in active_statuses
            ):
                return {
                    "job_id": existing_job["job_id"],
                    "concept_id": existing_job["concept_id"],
                    "status": existing_job["status"],
                    "style": canonical_style,
                    "image_type": existing_job["image_type"],
                    "deduplicated": True,
                }

    job_id = f"cjob_{uuid.uuid4().hex[:12]}"
    # Keep concept_id stable across regeneration if previous_concept_id is supplied (updates metadata cleanly without duplicate entities)
    concept_id = previous_concept_id if prev_record else f"cpt_{uuid.uuid4().hex[:12]}"
    attempt_num = (int(prev_record.get("generation_attempt", 1)) + 1) if prev_record else 1
    actual_seed = int(seed) if seed is not None else int((int(time.time() * 1000) + attempt_num) % 2147483647)

    job_record = {
        "job_id": job_id,
        "user_id": user_id,
        "concept_id": concept_id,
        "status": "queued",
        "stage": "Reference validated. Queuing full-body mascot concept generation...",
        "stage_index": 1,
        "total_stages": 4,
        "style": canonical_style,
        "style_label": CONCEPT_STYLES[canonical_style]["name"],
        "image_type": analysis["image_type"],
        "reference_image_id": ref_id,
        "character_name": (character_name or "").strip(),
        "consent_id": consent_id,
        "generation_attempt": attempt_num,
        "seed": actual_seed,
        "concept": None,
        "error": None,
        "error_code": None,
        "provider": None,
        "provider_errors": [],
        "retryable": True,
        "retry_after_seconds": 0,
        "created_at": time.time(),
        "updated_at": time.time(),
    }

    with _JOB_LOCK:
        _CONCEPT_JOBS[job_id] = job_record

    thread = threading.Thread(
        target=_run_concept_job,
        args=(job_id, primary_bytes, extras, analysis, ref_id, ref_fn, canonical_style, concept_id, attempt_num, actual_seed),
        daemon=True,
    )
    thread.start()

    return {
        "job_id": job_id,
        "concept_id": concept_id,
        "status": "queued",
        "style": canonical_style,
        "image_type": analysis["image_type"],
    }


def _summarize_provider_errors(
    provider_errors: List[ConceptProviderUnavailableError],
) -> List[Dict[str, Any]]:
    """Builds a sanitized ordered diagnostic list without leaking credentials or secrets."""
    summary: List[Dict[str, Any]] = []
    for err in provider_errors:
        summary.append(
            {
                "provider_id": err.provider_id,
                "error_code": err.reason_code,
                "error": sanitize_sensitive_text(str(err))[:220],
                "retryable": bool(err.retryable),
                "retry_after_seconds": int(err.retry_after_seconds),
            }
        )
    return summary


def _select_primary_provider_error(
    provider_errors: List[ConceptProviderUnavailableError],
) -> Optional[ConceptProviderUnavailableError]:
    """
    Selects the primary surfaced provider failure:
    - Never lets a downstream fallback QUOTA_EXHAUSTED (e.g., ZeroGPU) mask an earlier
      configured external GPU worker failure (e.g., WORKER_OFFLINE, TIMEOUT, AUTH_ERROR, REDIRECT_BLOCKED).
    - Preserves provider-specific error_code and concise sanitized fallback context.
    """
    if not provider_errors:
        return None
    if len(provider_errors) == 1:
        return provider_errors[0]

    primary: Optional[ConceptProviderUnavailableError] = None
    for err in provider_errors:
        if err.provider_id == CustomRemoteConceptProvider.provider_id:
            primary = err
            break
    if primary is None:
        primary = provider_errors[0]

    secondary_notes = [
        f"{err.provider_id} ({err.reason_code})"
        for err in provider_errors
        if err is not primary
    ]
    base_msg = sanitize_sensitive_text(str(primary)).strip()
    if secondary_notes:
        combined_msg = f"{base_msg} Fallback status: {'; '.join(secondary_notes)}."
    else:
        combined_msg = base_msg

    return ConceptProviderUnavailableError(
        combined_msg,
        reason_code=primary.reason_code,
        provider_id=primary.provider_id,
        retryable=primary.retryable,
        retry_after_seconds=primary.retry_after_seconds,
    )


def _run_concept_job(
    job_id: str,
    primary_bytes: bytes,
    extras: List[bytes],
    analysis: Dict[str, Any],
    ref_id: str,
    ref_fn: str,
    canonical_style: str,
    concept_id: str,
    attempt_num: int,
    seed: int,
) -> None:
    try:
        _update_concept_job(
            job_id,
            status="preparing_reference",
            stage="Building A-pose framing instructions & identity preservation cues...",
            stage_index=2,
        )
        prompt, inferred_regions, inference_disclosure = build_concept_prompt(
            analysis, canonical_style, extra_images_count=len(extras)
        )

        _update_concept_job(
            job_id,
            status="generating_concept",
            stage=f"Generating {CONCEPT_STYLES[canonical_style]['name']} full-body concept via AI model...",
            stage_index=3,
        )

        providers = get_configured_providers()
        if not providers:
            raise ConceptProviderUnavailableError(
                "No AI concept generation provider is configured.",
                reason_code="PROVIDER_UNAVAILABLE",
                provider_id="none",
                retryable=False,
            )

        generated_bytes: Optional[bytes] = None
        provider_meta: Dict[str, Any] = {}
        provider_errors: List[ConceptProviderUnavailableError] = []

        for prov in providers:
            pid = getattr(prov, "provider_id", "unknown")
            cd_rem = get_provider_cooldown_remaining(pid)
            if cd_rem > 0:
                last_state = _get_provider_last_error(pid) or {}
                last_code = str(last_state.get("last_error_code") or "PROVIDER_UNAVAILABLE")
                last_msg = str(last_state.get("last_error") or f"{pid} is in cooldown.")
                provider_errors.append(
                    ConceptProviderUnavailableError(
                        f"{last_msg} (Cooldown active: retry in {cd_rem}s.)",
                        reason_code=last_code,
                        provider_id=pid,
                        retryable=(last_code not in _NON_RETRYABLE_REASON_CODES),
                        retry_after_seconds=cd_rem,
                    )
                )
                continue

            max_attempts = 1 + _MAX_TRANSIENT_RETRIES
            for attempt in range(1, max_attempts + 1):
                try:
                    raw_out, provider_meta = prov.generate_concept(
                        reference_images=[primary_bytes] + extras,
                        prompt=prompt,
                        style=canonical_style,
                        width=768,
                        height=1024,
                        seed=seed,
                    )
                    # Enforce genuine validated image bytes even for injected/custom providers
                    generated_bytes, out_w, out_h = _normalize_output_png(raw_out)
                    provider_meta = {
                        **(provider_meta or {}),
                        "output_dimensions": {"width": out_w, "height": out_h},
                    }
                    _record_provider_success(pid)
                    break
                except ConceptProviderUnavailableError as cpe:
                    if cpe.reason_code in _TRANSIENT_RETRYABLE_REASONS and attempt < max_attempts:
                        delay = 0.25 * attempt if cpe.reason_code == "WORKER_BUSY" else 0.15 * attempt
                        time.sleep(delay)
                        continue
                    cd_applied = _record_provider_failure(pid, cpe)
                    if cpe.retry_after_seconds <= 0:
                        cpe.retry_after_seconds = cd_applied
                    provider_errors.append(cpe)
                    break
                except Exception as exc:
                    cpe = ConceptProviderUnavailableError(
                        f"Provider {pid} failed: {sanitize_sensitive_text(str(exc))[:180]}",
                        reason_code="INVALID_OUTPUT" if "image" in str(exc).lower() or "blank" in str(exc).lower() else "MODEL_ERROR",
                        provider_id=pid,
                        retryable=True,
                    )
                    cd_applied = _record_provider_failure(pid, cpe)
                    cpe.retry_after_seconds = cd_applied
                    provider_errors.append(cpe)
                    break

            if generated_bytes is not None:
                break

        if generated_bytes is None:
            top_err = _select_primary_provider_error(provider_errors)
            if top_err is None:
                top_err = ConceptProviderUnavailableError(
                    "All configured AI concept providers are currently unavailable.",
                    reason_code="PROVIDER_UNAVAILABLE",
                )
            setattr(top_err, "_provider_errors_summary", _summarize_provider_errors(provider_errors))
            raise top_err

        _update_concept_job(
            job_id,
            status="saving_preview",
            stage="Verifying generated concept image & storing preview asset...",
            stage_index=4,
        )

        saved_img = save_concept_image(generated_bytes, concept_id, ext=".png")
        preview_url = f"/api/v1/studio/concepts/images/{saved_img['filename']}"

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        job_snap = get_concept_job_status(job_id) or {}
        concept_record = {
            "concept_id": concept_id,
            "user_id": job_snap.get("user_id"),
            "reference_image_id": ref_id,
            "reference_filename": ref_fn,
            "generated_image_id": saved_img["generated_image_id"],
            "generated_filename": saved_img["filename"],
            "preview_url": preview_url,
            "style": canonical_style,
            "style_label": CONCEPT_STYLES[canonical_style]["name"],
            "image_type": analysis["image_type"],
            "pose_target": "front_facing_a_pose",
            "inferred_regions": inferred_regions,
            "inference_disclosure": inference_disclosure,
            "identity_limitation_note": IDENTITY_LIMITATION_NOTE,
            "provider": provider_meta.get("provider", "unknown"),
            "model": provider_meta.get("model", "unknown"),
            "license": provider_meta.get("license", "Unknown"),
            "output_dimensions": provider_meta.get("output_dimensions"),
            "generation_attempt": attempt_num,
            "seed": seed,
            "character_name": job_snap.get("character_name", ""),
            "consent_id": job_snap.get("consent_id"),
            "approval_status": "pending_approval",
            "approved_for_phase4": False,
            "approved_at": None,
            "created_at": now_iso,
            "updated_at": time.time(),
        }
        save_concept_record(concept_record)

        _update_concept_job(
            job_id,
            status="completed",
            stage=f"{CONCEPT_STYLES[canonical_style]['name']} full-body concept ready for review.",
            stage_index=4,
            concept=concept_record,
        )

    except ConceptProviderUnavailableError as cpe:
        logger.warning(f"Concept job {job_id} provider unavailable [{cpe.reason_code}]: {sanitize_sensitive_text(str(cpe))}")
        stage_label = {
            "QUOTA_EXHAUSTED": "Free generation quota exhausted",
            "WORKER_BUSY": "External GPU worker temporarily busy",
            "WORKER_OFFLINE": "External GPU worker offline",
            "PROVIDER_TIMEOUT": "Generation request timed out",
            "AUTH_ERROR": "Provider authentication failed",
            "REDIRECT_BLOCKED": "External worker redirect blocked",
            "PAYMENT_REQUIRED": "Blocked paid provider policy",
            "INVALID_OUTPUT": "Provider returned invalid image output",
            "MODEL_ERROR": "Concept model error",
        }.get(cpe.reason_code, "Concept generation provider unavailable")
        _update_concept_job(
            job_id,
            status="failed",
            stage=stage_label,
            error=sanitize_sensitive_text(str(cpe)),
            error_code=cpe.reason_code,
            provider=cpe.provider_id,
            provider_errors=getattr(cpe, "_provider_errors_summary", None),
            retryable=cpe.retryable,
            retry_after_seconds=cpe.retry_after_seconds,
        )
    except Exception as exc:
        logger.error(f"Concept job {job_id} failed: {sanitize_sensitive_text(str(exc))}")
        _update_concept_job(
            job_id,
            status="failed",
            stage="Concept generation failed",
            error=sanitize_sensitive_text(str(exc)),
            error_code="GENERATION_FAILED",
            retryable=True,
            retry_after_seconds=0,
        )


def get_concept_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """Returns real-time status & concept metadata for a Phase 3 generation job."""
    with _JOB_LOCK:
        job = _CONCEPT_JOBS.get(job_id)
        return dict(job) if job else None


def list_user_concepts(user_id: str) -> List[Dict[str, Any]]:
    """
    Lists concept records strictly owned by user_id, annotated with image presence
    and whether a saved character already exists. Never fabricates missing image files.
    """
    if not user_id:
        return []
    records = list_concept_records(user_id=user_id)
    enriched: List[Dict[str, Any]] = []
    for rec in records:
        cid = rec.get("concept_id") or ""
        gen_fn = rec.get("generated_filename") or ""
        image_exists = bool(gen_fn and get_concept_image_path(gen_fn))
        saved_char = get_character_by_concept_id(cid, user_id) if cid else None
        enriched.append({
            **rec,
            "image_exists": image_exists,
            "saved_character_id": saved_char.get("id") if saved_char else None,
        })
    return enriched


def promote_concept_to_character(
    concept_id: str,
    user_id: str,
    character_name: Optional[str] = None,
    language: Optional[str] = None,
    voice: Optional[str] = None,
    personality: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool]:
    """
    Promotes an owned, approved Phase 3 concept into a persisted user-owned character record
    with model_url=None (no fabricated 3D GLB) and status='concept_approved'.
    Idempotent per (concept_id, user_id): repeated calls return the existing record without duplicates.
    Returns (character_record, already_existed).
    """
    if not user_id:
        raise PermissionError("Authentication is required to save a character.")

    with _CHARACTER_PROMOTE_LOCK:
        record = get_concept_record(concept_id)
        if not record:
            raise ValueError(f"Concept '{concept_id}' not found.")

        owner_id = record.get("user_id")
        if not owner_id or owner_id != user_id:
            raise PermissionError("You do not have permission to save another user's concept.")

        if not record.get("approved_for_phase4"):
            raise ValueError("Concept must be approved before it can be saved to My Characters.")

        gen_fn = record.get("generated_filename") or ""
        if not gen_fn or not get_concept_image_path(gen_fn):
            raise FileNotFoundError(
                f"Concept image file for '{concept_id}' is missing on disk and cannot be saved."
            )

        existing = get_character_by_concept_id(concept_id, user_id)
        if existing:
            changed = False
            if character_name is not None and character_name.strip() and character_name.strip() != existing.get("name"):
                existing["name"] = character_name.strip()
                changed = True
            if language is not None and language.strip() and language.strip() != existing.get("language"):
                existing["language"] = language.strip()
                changed = True
            if voice is not None and voice.strip() and voice.strip() != existing.get("voice"):
                existing["voice"] = voice.strip()
                changed = True
            if personality is not None and personality.strip() and personality.strip() != existing.get("personality"):
                existing["personality"] = personality.strip()
                changed = True
            if record.get("preview_url") and existing.get("concept_preview_url") != record.get("preview_url"):
                existing["concept_preview_url"] = record.get("preview_url")
                changed = True
            if changed:
                existing = save_character(existing)
            return existing, True

        resolved_name = (
            (character_name or "").strip()
            or (record.get("character_name") or "").strip()
            or f"{record.get('style_label') or 'Asteria'} Character"
        )
        char_payload = {
            "id": f"char_{int(time.time())}_{uuid.uuid4().hex[:6]}",
            "user_id": user_id,
            "name": resolved_name,
            "language": (language or "English").strip() or "English",
            "voice": (voice or "Warm & Lifelike").strip() or "Warm & Lifelike",
            "personality": (personality or "Friendly & Conversational").strip() or "Friendly & Conversational",
            "concept_id": concept_id,
            "concept_preview_url": record.get("preview_url"),
            "style": record.get("style"),
            "style_label": record.get("style_label"),
            "image_type": record.get("image_type"),
            "status": "concept_approved",
            "model_url": None,
            "model_filename": None,
            "reference_photo": record.get("reference_filename"),
            "avatar_color": "#D8DFD2",
            "tag": f"{record.get('style_label') or 'Mascot'} Concept",
        }
        saved = save_character(char_payload)
        return saved, False


def approve_concept_record(
    concept_id: str,
    approved: bool = True,
    character_name: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Marks a generated Phase 3 concept as explicitly approved (or rejected) for future Phase 4 3D work."""
    record = get_concept_record(concept_id)
    if not record:
        raise ValueError(f"Concept '{concept_id}' not found.")

    if not record.get("user_id") or not user_id or record.get("user_id") != user_id:
        raise PermissionError("You do not have permission to modify another user's concept.")

    if character_name is not None and character_name.strip():
        record["character_name"] = character_name.strip()

    if approved:
        record["approval_status"] = "approved"
        record["approved_for_phase4"] = True
        record["approved_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        record["approval_status"] = "rejected"
        record["approved_for_phase4"] = False
        record["approved_at"] = None

    record["updated_at"] = time.time()
    return save_concept_record(record)

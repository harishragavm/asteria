"""
ASTERIA — Phase 4.2E.1: Universal GPU Provider Registry & Paid-Approval Gate.
Provides provider-independent metadata, capability tracking, free/free-credit/paid
classification, default-deny paid GPU controls, and backward-compatible support for
REMOTE_3D_INFERENCE_URL without altering existing 3D execution behaviour.
"""

from dataclasses import dataclass
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from services.config import (
    get_3d_worker_config,
    get_env_var,
    is_free_only_mode,
    is_paid_gpu_enabled,
    sanitize_sensitive_text,
    validate_external_worker_url,
)

BILLING_TIER_FREE = "free"
BILLING_TIER_FREE_CREDIT = "free_credit"
BILLING_TIER_PAID = "paid"
VALID_BILLING_TIERS = frozenset({BILLING_TIER_FREE, BILLING_TIER_FREE_CREDIT, BILLING_TIER_PAID})

SUPPORTED_GPU_MODELS = ("trellis", "spar3d", "triposr", "hunyuan3d")
DEFAULT_WORKER_MODELS = ("trellis", "spar3d", "triposr")

MODEL_MIN_VRAM_GB: Dict[str, float] = {
    "trellis": 14.0,
    "spar3d": 7.0,
    "triposr": 6.0,
    "hunyuan3d": 10.0,
}

DEFAULT_HEALTH_CACHE_TTL_SECONDS = 15.0
DEFAULT_HEALTH_CHECK_TIMEOUT_SECONDS = 3.0
DEFAULT_CIRCUIT_FAILURE_THRESHOLD = 2
DEFAULT_CIRCUIT_COOLDOWN_SECONDS = 60.0
DEFAULT_AUTH_COOLDOWN_SECONDS = 300.0


@dataclass(frozen=True)
class GPUProviderDescriptor:
    """Declarative descriptor for one 3D GPU reconstruction backend/worker."""

    provider_id: str
    provider_type: str
    display_name: str
    billing_tier: str
    supported_models: Tuple[str, ...]
    priority: int
    configured: bool
    endpoint_url: str = ""
    url_valid: bool = False
    url_error: Optional[str] = None
    has_token: bool = False
    token_env_name: str = ""
    timeout_seconds: float = 120.0
    gpu_available: Optional[bool] = None
    gpu_count: Optional[int] = None
    per_gpu_vram_gb: Optional[float] = None
    ram_gb: Optional[float] = None
    cuda_version: Optional[str] = None
    model_loaded: Optional[bool] = None
    active_jobs: Optional[int] = None
    max_concurrent_jobs: Optional[int] = None
    estimated_cost_per_job_usd: float = 0.0
    requires_explicit_approval: bool = False
    enabled: bool = True
    notes: str = ""

    def to_public_dict(
        self,
        eligible: bool,
        reason_code: str,
        reason: str,
    ) -> Dict[str, Any]:
        """Sanitized provider status view (never exposes tokens, secrets, or raw credentials)."""
        safe_host = None
        if self.endpoint_url and self.url_valid:
            try:
                parsed = urlsplit(self.endpoint_url)
                if parsed.scheme and parsed.netloc:
                    safe_host = f"{parsed.scheme}://{parsed.netloc}"
            except Exception:
                safe_host = None

        return {
            "provider_id": self.provider_id,
            "provider_type": self.provider_type,
            "display_name": self.display_name,
            "billing_tier": self.billing_tier,
            "is_paid": self.billing_tier == BILLING_TIER_PAID,
            "requires_explicit_approval": bool(self.requires_explicit_approval or self.billing_tier == BILLING_TIER_PAID),
            "priority": int(self.priority),
            "enabled": bool(self.enabled),
            "configured": bool(self.configured),
            "endpoint_host": safe_host,
            "has_token": bool(self.has_token),
            "eligible": bool(eligible),
            "eligibility_reason_code": reason_code,
            "eligibility_reason": sanitize_sensitive_text(reason),
            "supported_models": list(self.supported_models),
            "timeout_seconds": float(self.timeout_seconds),
            "estimated_cost_per_job_usd": round(float(self.estimated_cost_per_job_usd), 4),
            "capabilities": {
                "gpu_available": self.gpu_available,
                "gpu_count": self.gpu_count,
                "per_gpu_vram_gb": self.per_gpu_vram_gb,
                "ram_gb": self.ram_gb,
                "cuda_version": self.cuda_version,
                "model_loaded": self.model_loaded,
                "active_jobs": self.active_jobs,
                "max_concurrent_jobs": self.max_concurrent_jobs,
            },
            "notes": sanitize_sensitive_text(self.notes) if self.notes else "",
        }


def validate_paid_gpu_approval(
    approval: Optional[Dict[str, Any]],
    expected_provider_id: str,
    estimated_job_cost_usd: float = 0.0,
    now_ts: Optional[float] = None,
) -> Tuple[bool, str, str]:
    """
    Validates explicit user approval before any paid GPU dispatch.
    - Blocks when FREE_ONLY_MODE=true or ALLOW_PAID_GPU=false.
    - Requires approved=True, exact provider_id match, max_estimated_cost_usd > 0, and non-expired expires_at.
    """
    if is_free_only_mode():
        return False, "FREE_ONLY_MODE_BLOCKED", "Paid GPU execution is blocked while FREE_ONLY_MODE=true."

    if not is_paid_gpu_enabled():
        return False, "PAID_GPU_DISABLED", "Paid GPU execution is disabled by default (ALLOW_PAID_GPU=false)."

    if not isinstance(approval, dict):
        return False, "APPROVAL_REQUIRED", "Explicit per-job paid GPU approval is required."

    if approval.get("approved") is not True:
        return False, "APPROVAL_REQUIRED", "Paid GPU approval flag must be explicitly confirmed."

    approved_pid = str(approval.get("provider_id") or "").strip()
    if not approved_pid or approved_pid != expected_provider_id:
        return (
            False,
            "APPROVAL_PROVIDER_MISMATCH",
            f"Paid GPU approval must match target provider '{expected_provider_id}'.",
        )

    raw_max_cost = approval.get("max_estimated_cost_usd")
    try:
        max_cost = float(raw_max_cost)
    except (TypeError, ValueError):
        return False, "INVALID_APPROVAL", "Approval must specify a numeric max_estimated_cost_usd > 0."

    if max_cost <= 0.0 or max_cost != max_cost:  # NaN/non-positive guard
        return False, "INVALID_APPROVAL", "Approval max_estimated_cost_usd must be greater than 0."

    if estimated_job_cost_usd > 0.0 and max_cost < float(estimated_job_cost_usd):
        return (
            False,
            "COST_EXCEEDS_APPROVAL",
            f"Estimated job cost (${estimated_job_cost_usd:.4f}) exceeds approved limit (${max_cost:.4f}).",
        )

    raw_exp = approval.get("expires_at")
    try:
        expires_at = float(raw_exp)
    except (TypeError, ValueError):
        return False, "INVALID_APPROVAL", "Paid GPU approval must specify a valid numeric expires_at timestamp."

    if expires_at != expires_at:
        return False, "INVALID_APPROVAL", "Paid GPU approval expires_at timestamp is invalid."

    current_ts = float(time.time() if now_ts is None else now_ts)
    if expires_at <= current_ts:
        return False, "APPROVAL_EXPIRED", "Paid GPU approval has expired; fresh confirmation is required."

    return True, "APPROVED", "Explicit paid GPU approval verified."


def _normalize_models(raw_models: Any, default: Tuple[str, ...] = DEFAULT_WORKER_MODELS) -> Tuple[str, ...]:
    if not isinstance(raw_models, (list, tuple)):
        return default
    cleaned: List[str] = []
    for item in raw_models:
        m = str(item or "").strip().lower()
        if m in SUPPORTED_GPU_MODELS and m not in cleaned:
            cleaned.append(m)
    return tuple(cleaned) if cleaned else default


def _parse_optional_float(val: Any, min_val: float = 0.0, max_val: float = 10000.0) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        if f != f or f < min_val or f > max_val:
            return None
        return round(f, 3)
    except (TypeError, ValueError):
        return None


def _parse_optional_int(val: Any, min_val: int = 0, max_val: int = 128) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        i = int(val)
        if i < min_val or i > max_val:
            return None
        return i
    except (TypeError, ValueError):
        return None


class GPUProviderRegistry:
    """Manages registered 3D GPU providers, free-only/paid safety gates, and fallback selection."""

    def __init__(self, providers: Optional[List[GPUProviderDescriptor]] = None) -> None:
        self._providers: List[GPUProviderDescriptor] = []
        if providers:
            for p in providers:
                self.register(p)

    def register(self, descriptor: GPUProviderDescriptor) -> None:
        tier = descriptor.billing_tier if descriptor.billing_tier in VALID_BILLING_TIERS else BILLING_TIER_PAID
        forced_approval = bool(descriptor.requires_explicit_approval or tier == BILLING_TIER_PAID)
        normalized = GPUProviderDescriptor(
            provider_id=descriptor.provider_id.strip(),
            provider_type=descriptor.provider_type.strip().lower(),
            display_name=descriptor.display_name.strip(),
            billing_tier=tier,
            supported_models=_normalize_models(descriptor.supported_models),
            priority=int(descriptor.priority),
            configured=bool(descriptor.configured),
            endpoint_url=descriptor.endpoint_url,
            url_valid=bool(descriptor.url_valid),
            url_error=descriptor.url_error,
            has_token=bool(descriptor.has_token),
            token_env_name=descriptor.token_env_name,
            timeout_seconds=max(15.0, min(600.0, float(descriptor.timeout_seconds))),
            gpu_available=descriptor.gpu_available,
            gpu_count=descriptor.gpu_count,
            per_gpu_vram_gb=descriptor.per_gpu_vram_gb,
            ram_gb=descriptor.ram_gb,
            cuda_version=descriptor.cuda_version,
            model_loaded=descriptor.model_loaded,
            active_jobs=descriptor.active_jobs,
            max_concurrent_jobs=descriptor.max_concurrent_jobs,
            estimated_cost_per_job_usd=max(0.0, float(descriptor.estimated_cost_per_job_usd)),
            requires_explicit_approval=forced_approval,
            enabled=bool(descriptor.enabled),
            notes=descriptor.notes,
        )
        self._providers = [p for p in self._providers if p.provider_id != normalized.provider_id]
        self._providers.append(normalized)
        self._providers.sort(key=lambda item: (item.priority, item.provider_id))

    def list_providers(self) -> List[GPUProviderDescriptor]:
        return list(self._providers)

    def get_provider(self, provider_id: str) -> Optional[GPUProviderDescriptor]:
        clean = (provider_id or "").strip()
        return next((p for p in self._providers if p.provider_id == clean), None)

    def check_eligibility(
        self,
        provider: GPUProviderDescriptor,
        paid_approval: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
    ) -> Tuple[bool, str, str]:
        if not provider.enabled:
            return False, "DISABLED", "Provider is disabled."

        if not provider.configured:
            return False, "NOT_CONFIGURED", "Provider endpoint or credentials are not configured."

        if provider.endpoint_url and not provider.url_valid:
            return False, "INVALID_URL", provider.url_error or "Configured endpoint URL is invalid."

        if provider.billing_tier == BILLING_TIER_PAID or provider.requires_explicit_approval:
            ok, code, msg = validate_paid_gpu_approval(
                approval=paid_approval,
                expected_provider_id=provider.provider_id,
                estimated_job_cost_usd=provider.estimated_cost_per_job_usd,
                now_ts=now_ts,
            )
            if not ok:
                return False, code, msg
            return True, "ELIGIBLE_APPROVED", msg

        return True, "ELIGIBLE_FREE", "Free or free-credit provider ready within policy."

    def select_free_fallback_chain(self, model_name: Optional[str] = None) -> List[GPUProviderDescriptor]:
        """
        Returns eligible free / free-credit providers sorted by priority.
        Guarantees paid providers are NEVER entered automatically during free fallback.
        """
        target = (model_name or "").strip().lower()
        chain: List[GPUProviderDescriptor] = []
        for prov in self._providers:
            if prov.billing_tier == BILLING_TIER_PAID or prov.requires_explicit_approval:
                continue
            if target and target not in prov.supported_models:
                continue
            ok, _, _ = self.check_eligibility(prov)
            if ok:
                chain.append(prov)
        return chain

    def list_public_statuses(
        self,
        paid_approval: Optional[Dict[str, Any]] = None,
        now_ts: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for prov in self._providers:
            ok, code, msg = self.check_eligibility(prov, paid_approval=paid_approval, now_ts=now_ts)
            results.append(prov.to_public_dict(eligible=ok, reason_code=code, reason=msg))
        return results


def _build_legacy_remote_descriptor() -> GPUProviderDescriptor:
    cfg = get_3d_worker_config()
    raw_tier = (get_env_var("REMOTE_3D_BILLING_TIER") or BILLING_TIER_FREE).strip().lower()
    tier = raw_tier if raw_tier in VALID_BILLING_TIERS else BILLING_TIER_PAID
    raw_type = (get_env_var("REMOTE_3D_PROVIDER_TYPE") or "custom_gpu").strip().lower() or "custom_gpu"
    raw_cost = _parse_optional_float(get_env_var("REMOTE_3D_ESTIMATED_COST_USD"), min_val=0.0, max_val=100.0) or 0.0
    per_gpu_vram = _parse_optional_float(get_env_var("REMOTE_3D_PER_GPU_VRAM_GB"), min_val=1.0, max_val=1024.0)

    return GPUProviderDescriptor(
        provider_id="remote_3d_primary",
        provider_type=raw_type,
        display_name="Primary Remote 3D GPU Worker (REMOTE_3D_INFERENCE_URL)",
        billing_tier=tier,
        supported_models=DEFAULT_WORKER_MODELS,
        priority=0,
        configured=bool(cfg["configured"]),
        endpoint_url=cfg["url"],
        url_valid=bool(cfg["valid"]),
        url_error=cfg["error"],
        has_token=bool(cfg["has_token"]),
        token_env_name="REMOTE_3D_INFERENCE_TOKEN",
        timeout_seconds=float(cfg["timeout_seconds"]),
        per_gpu_vram_gb=per_gpu_vram,
        estimated_cost_per_job_usd=raw_cost,
        requires_explicit_approval=(tier == BILLING_TIER_PAID),
        enabled=True,
        notes="Configured via legacy REMOTE_3D_INFERENCE_URL (asteria.3d.v1).",
    )


def _parse_additional_workers_from_env() -> List[GPUProviderDescriptor]:
    raw_json = (get_env_var("REMOTE_3D_WORKERS_JSON") or "").strip()
    if not raw_json:
        return []
    try:
        items = json.loads(raw_json)
    except Exception:
        return [
            GPUProviderDescriptor(
                provider_id="remote_3d_workers_config_error",
                provider_type="custom_gpu",
                display_name="Additional GPU Workers Configuration",
                billing_tier=BILLING_TIER_FREE,
                supported_models=DEFAULT_WORKER_MODELS,
                priority=5,
                configured=True,
                endpoint_url="",
                url_valid=False,
                url_error="REMOTE_3D_WORKERS_JSON is not valid JSON.",
                enabled=True,
            )
        ]

    if not isinstance(items, list):
        return []

    descriptors: List[GPUProviderDescriptor] = []
    for idx, entry in enumerate(items[:16]):
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("provider_id") or f"remote_worker_{idx + 1}").strip()
        if not pid or pid == "remote_3d_primary":
            pid = f"remote_worker_{idx + 1}"
        ptype = str(entry.get("provider_type") or "custom_gpu").strip().lower() or "custom_gpu"
        name = str(entry.get("display_name") or f"Remote 3D Worker ({ptype})").strip()
        tier_raw = str(entry.get("billing_tier") or BILLING_TIER_PAID).strip().lower()
        tier = tier_raw if tier_raw in VALID_BILLING_TIERS else BILLING_TIER_PAID

        raw_url = str(entry.get("url") or "").strip()
        url_ok, norm_url, url_err = validate_external_worker_url(
            raw_url,
            env_var_name=f"REMOTE_3D_WORKERS_JSON[{idx}].url",
            require_https_in_production=True,
        )

        # Read secret token solely via referenced env var name (never persist inline secrets)
        token_env = str(entry.get("token_env") or "").strip()
        has_token = bool(token_env and (get_env_var(token_env) or "").strip())

        per_gpu_vram = _parse_optional_float(entry.get("per_gpu_vram_gb"), min_val=1.0, max_val=1024.0)
        gpu_count = _parse_optional_int(entry.get("gpu_count"), min_val=0, max_val=64)
        ram_gb = _parse_optional_float(entry.get("ram_gb"), min_val=1.0, max_val=4096.0)
        est_cost = _parse_optional_float(entry.get("estimated_cost_per_job_usd"), min_val=0.0, max_val=100.0) or 0.0
        timeout_sec = _parse_optional_float(entry.get("timeout_seconds"), min_val=15.0, max_val=600.0) or 120.0

        descriptors.append(
            GPUProviderDescriptor(
                provider_id=pid,
                provider_type=ptype,
                display_name=name,
                billing_tier=tier,
                supported_models=_normalize_models(entry.get("supported_models")),
                priority=int(entry.get("priority", 5 + idx)),
                configured=bool(raw_url),
                endpoint_url=norm_url if url_ok else "",
                url_valid=url_ok,
                url_error=url_err,
                has_token=has_token,
                token_env_name=token_env,
                timeout_seconds=timeout_sec,
                gpu_count=gpu_count,
                per_gpu_vram_gb=per_gpu_vram,
                ram_gb=ram_gb,
                estimated_cost_per_job_usd=est_cost,
                requires_explicit_approval=bool(entry.get("requires_explicit_approval") or tier == BILLING_TIER_PAID),
                enabled=bool(entry.get("enabled", True)),
                notes=str(entry.get("notes") or "")[:200],
            )
        )
    return descriptors


def _build_hf_fallback_descriptors() -> List[GPUProviderDescriptor]:
    hf_token = bool((get_env_var("HF_TOKEN") or "").strip())
    return [
        GPUProviderDescriptor(
            provider_id="hf_zerogpu_trellis",
            provider_type="hf_zerogpu",
            display_name="Hugging Face ZeroGPU Space (trellis-community/TRELLIS)",
            billing_tier=BILLING_TIER_FREE,
            supported_models=("trellis",),
            priority=100,
            configured=True,
            has_token=hf_token,
            timeout_seconds=135.0,
            per_gpu_vram_gb=None,
            notes="Shared public ZeroGPU quota; best-effort free fallback.",
        ),
        GPUProviderDescriptor(
            provider_id="hf_zerogpu_frogleo",
            provider_type="hf_zerogpu",
            display_name="Hugging Face Space (frogleo/Image-to-3D)",
            billing_tier=BILLING_TIER_FREE,
            supported_models=("hunyuan3d",),
            priority=110,
            configured=True,
            has_token=hf_token,
            timeout_seconds=95.0,
            per_gpu_vram_gb=None,
            notes="Shared Hugging Face Space fallback (shape generation).",
        ),
        GPUProviderDescriptor(
            provider_id="hf_zerogpu_hunyuan2",
            provider_type="hf_zerogpu",
            display_name="Hugging Face Space (Tencent/Hunyuan3D-2)",
            billing_tier=BILLING_TIER_FREE,
            supported_models=("hunyuan3d",),
            priority=120,
            configured=hf_token,
            has_token=hf_token,
            timeout_seconds=75.0,
            per_gpu_vram_gb=None,
            notes="Secondary Hugging Face fallback; requires HF_TOKEN.",
        ),
    ]


def build_default_gpu_registry() -> GPUProviderRegistry:
    """Builds the default GPU provider registry from current env without executing network/GPU calls."""
    registry = GPUProviderRegistry()
    registry.register(_build_legacy_remote_descriptor())
    for extra in _parse_additional_workers_from_env():
        registry.register(extra)
    for hf_desc in _build_hf_fallback_descriptors():
        registry.register(hf_desc)
    return registry


def derive_worker_health_url(endpoint_url: str) -> str:
    """Derives the non-sensitive /health endpoint URL for a remote worker HTTP endpoint."""
    raw = (endpoint_url or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = (parsed.path or "").rstrip("/")
    if not path:
        return f"{base}/health"
    if path.endswith("/health") or path.endswith("/healthz"):
        return f"{base}{path}"
    if path.endswith("/generate") or path.endswith("/infer"):
        parent = path.rsplit("/", 1)[0]
        return f"{base}{parent}/health"
    return f"{base}{path}/health"


def resolve_provider_token(provider: GPUProviderDescriptor) -> str:
    """Resolves the bearer token for a registered remote worker at request time (never cached publicly)."""
    if provider.token_env_name:
        return (get_env_var(provider.token_env_name) or "").strip()
    if provider.provider_id == "remote_3d_primary":
        return (get_env_var("REMOTE_3D_INFERENCE_TOKEN") or "").strip()
    return ""


def classify_worker_failure(message: str) -> Tuple[str, bool, bool, bool]:
    """
    Classifies a remote worker failure string into:
      (failure_kind, retryable, is_busy, is_credit_exhausted)
    Never retries authentication failures or payment-required responses.
    """
    low = str(message or "").lower()
    if "401" in low or "403" in low or "rejected authentication" in low or "auth_error" in low or "auth_not_configured" in low:
        return "auth", False, False, False
    if "402" in low or "payment required" in low or "payment_required" in low:
        return "payment", False, False, True
    if "worker_busy" in low or ("429" in low and "quota" not in low and "credit" not in low and "exhausted" not in low):
        return "busy", False, True, False
    if "quota" in low or "credit" in low or "exhausted" in low or "billing" in low or "rate-limit" in low or "rate_limited" in low:
        return "quota", False, False, True
    if "400" in low or "422" in low or "invalid_image" in low or "unsupported_protocol" in low or "protocol mismatch" in low:
        return "client_error", False, False, False
    if "timed out" in low or "timeout" in low or "generation_timeout" in low:
        return "timeout", True, False, False
    if "offline" in low or "unreachable" in low or "connection" in low or "redirect" in low:
        return "connection", True, False, False
    return "server_error", False, False, False


@dataclass(frozen=True)
class PreflightResult:
    eligible: bool
    reason_code: str
    reason: str
    from_cache: bool = False
    capabilities: Optional[Dict[str, Any]] = None


class GPUWorkerRouterState:
    """
    Thread-safe health cache, preflight checker, and circuit-breaker tracker
    across registered remote 3D GPU workers.
    """

    def __init__(
        self,
        health_cache_ttl_seconds: float = DEFAULT_HEALTH_CACHE_TTL_SECONDS,
        health_check_timeout_seconds: float = DEFAULT_HEALTH_CHECK_TIMEOUT_SECONDS,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_CIRCUIT_COOLDOWN_SECONDS,
        auth_cooldown_seconds: float = DEFAULT_AUTH_COOLDOWN_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self.health_cache_ttl_seconds = float(health_cache_ttl_seconds)
        self.health_check_timeout_seconds = float(health_check_timeout_seconds)
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = float(cooldown_seconds)
        self.auth_cooldown_seconds = float(auth_cooldown_seconds)
        self._health_cache: Dict[str, Dict[str, Any]] = {}
        self._circuit: Dict[str, Dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._health_cache.clear()
            self._circuit.clear()

    def get_cached_health(self, provider_id: str, now_ts: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now = float(time.monotonic() if now_ts is None else now_ts)
        with self._lock:
            entry = self._health_cache.get(provider_id)
            if not entry:
                return None
            if (now - float(entry.get("checked_at", 0.0))) > self.health_cache_ttl_seconds:
                return None
            return dict(entry)

    def get_circuit_snapshot(self, provider_id: str, now_ts: Optional[float] = None) -> Dict[str, Any]:
        now = float(time.monotonic() if now_ts is None else now_ts)
        with self._lock:
            st = dict(self._circuit.get(provider_id) or {})
        cd_until = float(st.get("cooldown_until", 0.0) or 0.0)
        return {
            "consecutive_failures": int(st.get("consecutive_failures", 0)),
            "on_cooldown": bool(cd_until > 0.0 and now < cd_until),
            "cooldown_remaining_seconds": round(max(0.0, cd_until - now), 1) if cd_until > now else 0.0,
            "free_credit_exhausted": bool(st.get("free_credit_exhausted", False)),
            "last_failure_kind": st.get("last_failure_kind"),
            "last_error": st.get("last_error"),
        }

    def record_success(self, provider_id: str, capabilities: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            prev = self._circuit.get(provider_id) or {}
            # Never auto-unlatch an exhausted free-credit tier into paid execution
            credit_exhausted = bool(prev.get("free_credit_exhausted", False))
            self._circuit[provider_id] = {
                "consecutive_failures": 0,
                "cooldown_until": 0.0,
                "free_credit_exhausted": credit_exhausted,
                "last_failure_kind": None,
                "last_error": None,
            }
            if capabilities is not None:
                self._health_cache[provider_id] = {
                    "checked_at": time.monotonic(),
                    "eligible": True,
                    "reason_code": "READY",
                    "reason": "Worker healthy.",
                    "capabilities": dict(capabilities),
                }

    def record_failure(
        self,
        provider_id: str,
        failure_kind: str,
        error_msg: str = "",
        billing_tier: str = BILLING_TIER_FREE,
        now_ts: Optional[float] = None,
    ) -> None:
        now = float(time.monotonic() if now_ts is None else now_ts)
        safe_err = sanitize_sensitive_text(error_msg)[:200]
        with self._lock:
            prev = self._circuit.get(provider_id) or {}
            failures = int(prev.get("consecutive_failures", 0))
            cd_until = float(prev.get("cooldown_until", 0.0) or 0.0)
            credit_exhausted = bool(prev.get("free_credit_exhausted", False))

            if failure_kind == "busy":
                # WORKER_BUSY triggers immediate skip without counting toward failure cooldown
                self._circuit[provider_id] = {
                    "consecutive_failures": failures,
                    "cooldown_until": cd_until,
                    "free_credit_exhausted": credit_exhausted,
                    "last_failure_kind": "busy",
                    "last_error": safe_err,
                }
                self._health_cache.pop(provider_id, None)
                return

            failures += 1
            if failure_kind in ("auth", "payment"):
                cd_until = now + self.auth_cooldown_seconds
            elif failure_kind == "quota":
                cd_until = now + self.auth_cooldown_seconds
            elif failures >= self.failure_threshold:
                cd_until = now + self.cooldown_seconds

            if billing_tier == BILLING_TIER_FREE_CREDIT and failure_kind in ("payment", "quota"):
                credit_exhausted = True

            self._circuit[provider_id] = {
                "consecutive_failures": failures,
                "cooldown_until": cd_until,
                "free_credit_exhausted": credit_exhausted,
                "last_failure_kind": failure_kind,
                "last_error": safe_err,
            }
            self._health_cache.pop(provider_id, None)

    def _evaluate_health_payload(
        self,
        provider: GPUProviderDescriptor,
        payload: Dict[str, Any],
        required_model: Optional[str] = None,
    ) -> Tuple[bool, str, str, Dict[str, Any]]:
        gpu_avail = payload.get("gpu_available")
        auth_cfg = payload.get("auth_configured")
        backend_supported = payload.get("backend_supported")
        active_jobs = _parse_optional_int(payload.get("active_jobs"), min_val=0, max_val=1000)
        max_jobs = _parse_optional_int(payload.get("max_concurrent_jobs"), min_val=1, max_val=1000)
        active_backend = str(payload.get("model_backend") or "").strip().lower()
        raw_supported = payload.get("supported_backends")
        supported_list = (
            [str(x).strip().lower() for x in raw_supported if str(x).strip()]
            if isinstance(raw_supported, list)
            else list(provider.supported_models)
        )
        per_gpu_vram = _parse_optional_float(payload.get("per_gpu_vram_gb"), min_val=0.5, max_val=1024.0)
        if per_gpu_vram is None:
            per_gpu_vram = provider.per_gpu_vram_gb

        model_profile = payload.get("model_profile") if isinstance(payload.get("model_profile"), dict) else {}
        reported_min_vram = _parse_optional_float(
            model_profile.get("min_vram_gb") if model_profile else payload.get("min_vram_gb"),
            min_val=0.5,
            max_val=1024.0,
        )
        cpu_offload_enabled = model_profile.get("cpu_offload_enabled") if "cpu_offload_enabled" in model_profile else payload.get("cpu_offload_enabled")

        caps = {
            "gpu_available": gpu_avail if isinstance(gpu_avail, bool) else None,
            "gpu_count": _parse_optional_int(payload.get("gpu_count"), min_val=0, max_val=64),
            "per_gpu_vram_gb": per_gpu_vram,
            "ram_gb": _parse_optional_float(payload.get("ram_gb"), min_val=0.5, max_val=4096.0),
            "cuda_version": str(payload.get("cuda_version")) if payload.get("cuda_version") else None,
            "cuda_compute_capability": (
                str(payload.get("cuda_compute_capability")) if payload.get("cuda_compute_capability") else None
            ),
            "model_backend": active_backend or None,
            "supported_backends": supported_list,
            "model_loaded": payload.get("model_loaded") if isinstance(payload.get("model_loaded"), bool) else None,
            "adapter_ready": payload.get("adapter_ready") if isinstance(payload.get("adapter_ready"), bool) else None,
            "min_vram_gb": reported_min_vram,
            "cpu_offload_enabled": cpu_offload_enabled if isinstance(cpu_offload_enabled, bool) else None,
            "active_jobs": active_jobs,
            "max_concurrent_jobs": max_jobs,
        }

        if auth_cfg is False:
            return False, "AUTH_NOT_CONFIGURED", "Worker authentication is not configured.", caps
        if gpu_avail is False:
            return False, "GPU_UNAVAILABLE", "Worker reports no CUDA GPU available.", caps
        if backend_supported is False:
            return False, "UNSUPPORTED_BACKEND", "Worker reports unsupported model backend.", caps
        if active_jobs is not None and max_jobs is not None and active_jobs >= max_jobs:
            return False, "WORKER_BUSY", "Worker is currently busy processing maximum concurrent jobs.", caps

        req_model = (required_model or "").strip().lower()
        if req_model:
            if supported_list and req_model not in supported_list:
                return False, "MODEL_UNSUPPORTED", f"Worker does not support '{req_model}'.", caps
            if active_backend and active_backend != req_model:
                return False, "MODEL_MISMATCH", f"Worker active backend is '{active_backend}', expected '{req_model}'.", caps

        target_for_vram = req_model or active_backend
        min_vram = max(MODEL_MIN_VRAM_GB.get(target_for_vram, 0.0), float(reported_min_vram or 0.0))
        if per_gpu_vram is not None and min_vram > 0.0 and per_gpu_vram < min_vram:
            return (
                False,
                "INSUFFICIENT_VRAM",
                f"Worker per-GPU VRAM ({per_gpu_vram:.1f} GB) is below {min_vram:.1f} GB required for '{target_for_vram}'.",
                caps,
            )

        return True, "READY", "Worker passed health preflight.", caps

    def preflight_check_worker(
        self,
        provider: GPUProviderDescriptor,
        required_model: Optional[str] = None,
        force_refresh: bool = False,
        now_ts: Optional[float] = None,
    ) -> PreflightResult:
        """
        Executes a bounded, cached GET /health preflight check on a custom GPU worker.
        Never uploads images when preflight fails; resets cooldown cleanly when live health recovers.
        """
        import requests

        if provider.billing_tier == BILLING_TIER_PAID or provider.requires_explicit_approval:
            return PreflightResult(
                eligible=False,
                reason_code="PAID_GPU_BLOCKED",
                reason="Paid GPU providers are disabled in Phase 4.2E.2.",
            )

        if not provider.enabled or not provider.configured:
            return PreflightResult(eligible=False, reason_code="NOT_CONFIGURED", reason="Worker not configured.")

        if not provider.url_valid or not provider.endpoint_url:
            return PreflightResult(
                eligible=False,
                reason_code="INVALID_URL",
                reason=provider.url_error or "Worker URL is invalid.",
            )

        mono_now = float(time.monotonic() if now_ts is None else now_ts)
        with self._lock:
            cst = dict(self._circuit.get(provider.provider_id) or {})

        if cst.get("free_credit_exhausted"):
            return PreflightResult(
                eligible=False,
                reason_code="FREE_CREDIT_EXHAUSTED",
                reason="Free credits exhausted for this worker; never upgrades to paid automatically.",
            )

        cd_until = float(cst.get("cooldown_until", 0.0) or 0.0)
        if not force_refresh and cd_until > 0.0 and mono_now < cd_until:
            return PreflightResult(
                eligible=False,
                reason_code="COOLDOWN",
                reason=f"Worker is in cooldown ({cst.get('last_failure_kind') or 'recent failure'}).",
            )

        if not force_refresh:
            cached = self.get_cached_health(provider.provider_id, now_ts=mono_now)
            if cached is not None:
                caps = cached.get("capabilities")
                if cached.get("eligible") and isinstance(caps, dict):
                    ok_eval, code_eval, msg_eval, norm_caps = self._evaluate_health_payload(
                        provider, caps, required_model=required_model
                    )
                    return PreflightResult(
                        eligible=ok_eval,
                        reason_code=code_eval,
                        reason=msg_eval,
                        from_cache=True,
                        capabilities=norm_caps,
                    )
                return PreflightResult(
                    eligible=bool(cached.get("eligible")),
                    reason_code=str(cached.get("reason_code") or "UNHEALTHY"),
                    reason=str(cached.get("reason") or "Cached health check unavailable."),
                    from_cache=True,
                    capabilities=caps if isinstance(caps, dict) else None,
                )

        health_url = derive_worker_health_url(provider.endpoint_url)
        timeout = float(self.health_check_timeout_seconds)
        resp = None
        try:
            resp = requests.get(
                health_url,
                timeout=(min(2.0, timeout), timeout),
                allow_redirects=False,
            )
            status = int(getattr(resp, "status_code", 0) or 0)

            if 300 <= status < 400:
                self.record_failure(provider.provider_id, "connection", "Health check redirect blocked", provider.billing_tier, now_ts=mono_now)
                return PreflightResult(False, "REDIRECT_BLOCKED", "Worker health endpoint attempted an HTTP redirect.")
            if status in (401, 403):
                self.record_failure(provider.provider_id, "auth", f"Health HTTP {status}", provider.billing_tier, now_ts=mono_now)
                return PreflightResult(False, "AUTH_ERROR", f"Worker health rejected access (HTTP {status}).")
            if status == 402:
                self.record_failure(provider.provider_id, "payment", "Health HTTP 402 payment required", provider.billing_tier, now_ts=mono_now)
                return PreflightResult(False, "PAYMENT_REQUIRED", "Worker reported payment required (blocked).")
            if status in (404, 405):
                # Legacy custom GPU endpoint without /health route
                if provider.per_gpu_vram_gb is not None and required_model:
                    min_vram = MODEL_MIN_VRAM_GB.get(required_model.lower(), 0.0)
                    if provider.per_gpu_vram_gb < min_vram:
                        return PreflightResult(
                            False,
                            "INSUFFICIENT_VRAM",
                            f"Configured per-GPU VRAM ({provider.per_gpu_vram_gb:.1f} GB) below {min_vram:.1f} GB.",
                        )
                self.record_success(provider.provider_id)
                return PreflightResult(True, "LEGACY_NO_HEALTH", "Legacy endpoint has no /health route; proceeding.")
            if status >= 400 or status < 200:
                self.record_failure(provider.provider_id, "server_error", f"Health HTTP {status}", provider.billing_tier, now_ts=mono_now)
                return PreflightResult(False, "UNHEALTHY", f"Worker health returned HTTP {status}.")

            payload = resp.json() if hasattr(resp, "json") else None
            if not isinstance(payload, dict):
                self.record_failure(provider.provider_id, "server_error", "Invalid health JSON", provider.billing_tier, now_ts=mono_now)
                return PreflightResult(False, "INVALID_HEALTH", "Worker health did not return a JSON object.")

            ok_eval, code_eval, msg_eval, norm_caps = self._evaluate_health_payload(
                provider, payload, required_model=required_model
            )
            if ok_eval:
                self.record_success(provider.provider_id, capabilities=norm_caps)
                return PreflightResult(True, code_eval, msg_eval, from_cache=False, capabilities=norm_caps)

            if code_eval == "WORKER_BUSY":
                self.record_failure(provider.provider_id, "busy", msg_eval, provider.billing_tier, now_ts=mono_now)
            else:
                with self._lock:
                    self._health_cache[provider.provider_id] = {
                        "checked_at": mono_now,
                        "eligible": False,
                        "reason_code": code_eval,
                        "reason": msg_eval,
                        "capabilities": norm_caps,
                    }
            return PreflightResult(False, code_eval, msg_eval, from_cache=False, capabilities=norm_caps)

        except requests.Timeout:
            self.record_failure(provider.provider_id, "timeout", "Worker health check timed out", provider.billing_tier, now_ts=mono_now)
            return PreflightResult(False, "HEALTH_TIMEOUT", f"Worker health check timed out after {int(timeout)}s.")
        except requests.ConnectionError:
            self.record_failure(provider.provider_id, "connection", "Worker health unreachable", provider.billing_tier, now_ts=mono_now)
            return PreflightResult(False, "WORKER_OFFLINE", "Worker health endpoint is unreachable.")
        except Exception as exc:
            safe = sanitize_sensitive_text(str(exc))[:140]
            self.record_failure(provider.provider_id, "server_error", safe, provider.billing_tier, now_ts=mono_now)
            return PreflightResult(False, "UNHEALTHY", f"Worker health check failed: {safe}")
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


_ROUTER_STATE = GPUWorkerRouterState()


def get_gpu_router_state() -> GPUWorkerRouterState:
    return _ROUTER_STATE


def reset_gpu_router_state() -> None:
    _ROUTER_STATE.reset()


def get_public_gpu_provider_statuses(paid_approval: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Returns sanitized status summaries enriched with cached health and circuit-breaker metadata."""
    reg = build_default_gpu_registry()
    router = get_gpu_router_state()
    results: List[Dict[str, Any]] = []
    for prov in reg.list_providers():
        ok, code, msg = reg.check_eligibility(prov, paid_approval=paid_approval)
        snap = router.get_circuit_snapshot(prov.provider_id)
        cached = router.get_cached_health(prov.provider_id)

        if snap.get("free_credit_exhausted"):
            ok, code, msg = False, "FREE_CREDIT_EXHAUSTED", "Free credits exhausted; never auto-switches to paid."
        elif ok and snap.get("on_cooldown"):
            ok, code, msg = False, "COOLDOWN", f"Temporarily on cooldown ({snap.get('cooldown_remaining_seconds')}s remaining)."

        d = prov.to_public_dict(eligible=ok, reason_code=code, reason=msg)
        if cached and isinstance(cached.get("capabilities"), dict):
            cc = cached["capabilities"]
            for cap_key in (
                "gpu_available",
                "gpu_count",
                "per_gpu_vram_gb",
                "ram_gb",
                "cuda_version",
                "cuda_compute_capability",
                "model_loaded",
                "active_jobs",
                "max_concurrent_jobs",
                "min_vram_gb",
                "cpu_offload_enabled",
            ):
                if cc.get(cap_key) is not None:
                    d["capabilities"][cap_key] = cc[cap_key]
        d["circuit_breaker"] = {
            "on_cooldown": snap["on_cooldown"],
            "cooldown_remaining_seconds": snap["cooldown_remaining_seconds"],
            "consecutive_failures": snap["consecutive_failures"],
            "free_credit_exhausted": snap["free_credit_exhausted"],
        }
        results.append(d)
    return results

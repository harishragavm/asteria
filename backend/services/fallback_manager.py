"""
ASTERIA — Phase 2: Controlled Multi-Provider Fallback Manager
Executes sequential, bounded-retry, free-only LLM calls without automatic paid fallback,
parallel fan-out, infinite retry loops, or sensitive log exposure.
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional

from services.config import is_free_only_mode, sanitize_sensitive_text
from services.llm_providers import (
    LLMProvider,
    LLMResult,
    ProviderInvocationError,
    build_default_providers,
)

logger = logging.getLogger("asteria.fallback")


class NoAvailableProviderError(RuntimeError):
    """Raised when zero configured & policy-permitted providers are available."""

    def __init__(self, message: str, reason_code: str = "NO_FREE_PROVIDER"):
        super().__init__(message)
        self.reason_code = reason_code


class FallbackManager:
    """
    Coordinates sequential provider selection, temporary-failure fallback,
    cooldown tracking, and strict FREE_ONLY_MODE compliance.
    """

    def __init__(
        self,
        providers: Optional[List[LLMProvider]] = None,
        max_retries_per_provider: int = 1,
        timeout_seconds: float = 15.0,
        cooldown_seconds: float = 45.0,
    ):
        self._providers: List[LLMProvider] = providers if providers is not None else build_default_providers()
        self.max_retries_per_provider = max(0, min(2, int(max_retries_per_provider)))
        self.timeout_seconds = float(timeout_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self._lock = threading.Lock()
        self._health: Dict[str, Dict[str, Any]] = {}

    def _is_on_cooldown(self, provider_id: str) -> bool:
        with self._lock:
            state = self._health.get(provider_id)
            if not state:
                return False
            return time.monotonic() < float(state.get("cooldown_until", 0.0))

    def _record_success(self, provider_id: str, latency_ms: int) -> None:
        with self._lock:
            self._health[provider_id] = {
                "healthy": True,
                "cooldown_until": 0.0,
                "consecutive_failures": 0,
                "last_failure_kind": None,
                "last_latency_ms": latency_ms,
            }

    def _record_failure(self, provider_id: str, failure_kind: str) -> None:
        with self._lock:
            prev = self._health.get(provider_id) or {}
            failures = int(prev.get("consecutive_failures", 0)) + 1
            cd = self.cooldown_seconds if failure_kind in ("rate_limit", "service_unavailable", "timeout") else 0.0
            self._health[provider_id] = {
                "healthy": False,
                "cooldown_until": time.monotonic() + cd if cd > 0 else 0.0,
                "consecutive_failures": failures,
                "last_failure_kind": failure_kind,
                "last_latency_ms": prev.get("last_latency_ms"),
            }

    def get_provider_statuses(self) -> List[Dict[str, Any]]:
        """Returns safe public provider availability metadata (never exposes secrets)."""
        statuses: List[Dict[str, Any]] = []
        now = time.monotonic()
        with self._lock:
            health_snap = {k: dict(v) for k, v in self._health.items()}

        for idx, prov in enumerate(self._providers):
            eligible, reason = prov.check_eligibility()
            h = health_snap.get(prov.provider_id) or {}
            on_cd = now < float(h.get("cooldown_until", 0.0))
            statuses.append(
                {
                    "priority": idx + 1,
                    "provider_id": prov.provider_id,
                    "display_name": prov.display_name,
                    "default_model": prov.default_model,
                    "free_tier_verified": bool(prov.free_tier_verified),
                    "configured": bool(prov.is_configured()),
                    "eligible": bool(eligible),
                    "status_reason": reason,
                    "on_cooldown": on_cd,
                }
            )
        return statuses

    def execute_chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        max_tokens: int = 400,
        temperature: float = 0.7,
    ) -> LLMResult:
        """
        Executes chat sequentially across eligible free-only providers.
        - Retries bounded temporary errors (timeout/service_unavailable).
        - Falls back sequentially ONLY on temporary errors (timeout, service_unavailable, rate_limit).
        - Stops immediately on auth_error, billing_error, bad_request, or unsupported_model.
        """
        free_only = is_free_only_mode()
        eligible_providers: List[LLMProvider] = []
        blocked_reasons: List[str] = []

        for prov in self._providers:
            if free_only and not prov.free_tier_verified:
                blocked_reasons.append(f"{prov.provider_id}: blocked under FREE_ONLY_MODE=true")
                continue
            ok, reason = prov.check_eligibility()
            if ok:
                eligible_providers.append(prov)
            else:
                blocked_reasons.append(f"{prov.provider_id}: {reason}")

        if not eligible_providers:
            logger.warning(
                "No permitted free conversation provider available (free_only=%s).",
                free_only,
            )
            raise NoAvailableProviderError(
                "No permitted free AI conversation provider is currently configured. "
                "Configure GEMINI_API_KEY in backend/.env to enable free-tier chat.",
                reason_code="NO_FREE_PROVIDER",
            )

        # Prefer providers not currently in cooldown; if all are in cooldown, try in configured order once cooldown isn't skipped blindly
        ready = [p for p in eligible_providers if not self._is_on_cooldown(p.provider_id)]
        ordered_candidates = ready if ready else eligible_providers

        last_temp_error: Optional[ProviderInvocationError] = None

        for prov in ordered_candidates:
            # Never retry rate_limit immediately in a tight loop; only retry transient timeout/5xx up to limit
            max_attempts = 1 + self.max_retries_per_provider
            for attempt in range(1, max_attempts + 1):
                try:
                    result = prov.generate_reply(
                        messages=messages,
                        system_prompt=system_prompt,
                        timeout_seconds=self.timeout_seconds,
                        max_tokens=max_tokens,
                        temperature=temperature,
                    )
                    self._record_success(prov.provider_id, result.latency_ms)
                    logger.info(
                        "Conversation reply succeeded via provider=%s model=%s latency_ms=%d",
                        result.provider_id,
                        result.model,
                        result.latency_ms,
                    )
                    return result

                except ProviderInvocationError as err:
                    safe_msg = sanitize_sensitive_text(str(err))
                    logger.warning(
                        "Provider failure provider=%s kind=%s attempt=%d/%d fallback_eligible=%s msg=%s",
                        prov.provider_id,
                        err.failure_kind,
                        attempt,
                        max_attempts,
                        err.is_fallback_eligible,
                        safe_msg,
                    )

                    if not err.is_fallback_eligible:
                        # Non-recoverable / policy / auth / billing / bad request -> do NOT fallback
                        raise

                    self._record_failure(prov.provider_id, err.failure_kind)
                    last_temp_error = err

                    if err.failure_kind == "rate_limit":
                        # Move straight to next eligible provider on 429 instead of hammering the same quota
                        break
                    if attempt < max_attempts:
                        time.sleep(0.25 * attempt)

        if last_temp_error is not None:
            raise last_temp_error

        raise NoAvailableProviderError(
            "No permitted free AI conversation provider succeeded.",
            reason_code="NO_FREE_PROVIDER",
        )

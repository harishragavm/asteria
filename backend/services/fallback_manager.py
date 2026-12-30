"""
ASTERIA — Phase 2 & 4.5: Controlled Multi-Provider Router & Circuit Breaker
Executes sequential, bounded-retry, free-only LLM chat & streaming calls without
automatic paid fallback, parallel fan-out, infinite retry loops, duplicate replies,
or sensitive log exposure.
"""

import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

from services.config import is_free_only_mode, sanitize_sensitive_text
from services.llm_providers import (
    LLMProvider,
    LLMResult,
    ProviderCancelledError,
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
    circuit-breaker state, cooldown tracking, and strict FREE_ONLY_MODE compliance.
    """

    def __init__(
        self,
        providers: Optional[List[LLMProvider]] = None,
        max_retries_per_provider: int = 1,
        timeout_seconds: float = 20.0,
        cooldown_seconds: float = 45.0,
        circuit_failure_threshold: int = 2,
    ):
        self._providers: List[LLMProvider] = providers if providers is not None else build_default_providers()
        self.max_retries_per_provider = max(0, min(2, int(max_retries_per_provider)))
        self.timeout_seconds = float(timeout_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.circuit_failure_threshold = max(1, int(circuit_failure_threshold))
        self._lock = threading.Lock()
        self._health: Dict[str, Dict[str, Any]] = {}
        self._last_diagnostics: Dict[str, Any] = {}

    def _compute_circuit_state(self, state: Dict[str, Any], now: float) -> str:
        cd_until = float(state.get("cooldown_until", 0.0) or 0.0)
        raw_state = state.get("circuit_state") or "closed"
        if raw_state == "open":
            return "open" if now < cd_until else "half_open"
        return "closed"

    def _is_on_cooldown(self, provider_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            state = self._health.get(provider_id)
            if not state:
                return False
            return now < float(state.get("cooldown_until", 0.0) or 0.0)

    def _record_success(self, provider_id: str, model: str, latency_ms: int) -> None:
        with self._lock:
            prev = self._health.get(provider_id) or {}
            self._health[provider_id] = {
                "healthy": True,
                "circuit_state": "closed",
                "cooldown_until": 0.0,
                "consecutive_failures": 0,
                "last_failure_kind": None,
                "last_latency_ms": latency_ms,
                "model": model,
                "total_requests": int(prev.get("total_requests", 0)) + 1,
                "total_failures": int(prev.get("total_failures", 0)),
            }

    def _record_failure(self, provider_id: str, failure_kind: str) -> None:
        with self._lock:
            prev = self._health.get(provider_id) or {}
            failures = int(prev.get("consecutive_failures", 0)) + 1
            open_immediately = failure_kind in ("rate_limit", "timeout", "service_unavailable") and (
                failure_kind == "rate_limit" or failures >= self.circuit_failure_threshold
            )
            cd = self.cooldown_seconds if open_immediately else 0.0
            self._health[provider_id] = {
                "healthy": False,
                "circuit_state": "open" if cd > 0 else "closed",
                "cooldown_until": time.monotonic() + cd if cd > 0 else 0.0,
                "consecutive_failures": failures,
                "last_failure_kind": failure_kind,
                "last_latency_ms": prev.get("last_latency_ms"),
                "model": prev.get("model"),
                "total_requests": int(prev.get("total_requests", 0)) + 1,
                "total_failures": int(prev.get("total_failures", 0)) + 1,
            }

    def _record_diagnostics(self, diag: Dict[str, Any]) -> None:
        with self._lock:
            self._last_diagnostics = dict(diag)

    def get_last_diagnostics(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._last_diagnostics)

    def get_provider_statuses(self) -> List[Dict[str, Any]]:
        """Returns safe public provider availability metadata (never exposes secrets)."""
        statuses: List[Dict[str, Any]] = []
        now = time.monotonic()
        with self._lock:
            health_snap = {k: dict(v) for k, v in self._health.items()}

        for idx, prov in enumerate(self._providers):
            eligible, reason = prov.check_eligibility()
            h = health_snap.get(prov.provider_id) or {}
            on_cd = now < float(h.get("cooldown_until", 0.0) or 0.0)
            circuit_state = self._compute_circuit_state(h, now) if h else "closed"
            statuses.append(
                {
                    "priority": idx + 1,
                    "provider_id": prov.provider_id,
                    "display_name": prov.display_name,
                    "model": prov.get_model_name() or prov.default_model,
                    "default_model": prov.default_model,
                    "free_tier_verified": bool(prov.free_tier_verified),
                    "configured": bool(prov.is_configured()),
                    "eligible": bool(eligible),
                    "healthy": bool(h.get("healthy", eligible)),
                    "circuit_state": circuit_state,
                    "consecutive_failures": int(h.get("consecutive_failures", 0)),
                    "last_failure_kind": h.get("last_failure_kind"),
                    "last_latency_ms": h.get("last_latency_ms"),
                    "status_reason": reason,
                    "on_cooldown": on_cd,
                }
            )
        return statuses

    def _resolve_ordered_candidates(self) -> List[LLMProvider]:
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

        ready = [p for p in eligible_providers if not self._is_on_cooldown(p.provider_id)]
        return ready if ready else eligible_providers

    def execute_chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        max_tokens: int = 520,
        temperature: float = 0.75,
    ) -> LLMResult:
        """
        Executes chat sequentially across eligible free-only providers.
        - Retries bounded temporary errors (timeout/5xx/malformed) up to limit.
        - Falls back sequentially ONLY on temporary errors (timeout, service_unavailable, rate_limit, etc.).
        - Stops immediately on auth_error, billing_error, bad_request, or unsupported_model.
        """
        ordered_candidates = self._resolve_ordered_candidates()
        last_temp_error: Optional[ProviderInvocationError] = None
        failure_trail: List[str] = []

        for idx, prov in enumerate(ordered_candidates):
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
                    self._record_success(prov.provider_id, result.model, result.latency_ms)
                    fallback_used = idx > 0 or bool(failure_trail)
                    fallback_reason = "; ".join(failure_trail) if failure_trail else None
                    self._record_diagnostics(
                        {
                            "provider": result.provider_id,
                            "model": result.model,
                            "latency_ms": result.latency_ms,
                            "streamed": False,
                            "fallback_used": fallback_used,
                            "fallback_reason": fallback_reason,
                        }
                    )
                    logger.info(
                        "Conversation reply succeeded provider=%s model=%s latency_ms=%d streamed=false fallback_used=%s",
                        result.provider_id,
                        result.model,
                        result.latency_ms,
                        fallback_used,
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
                        raise

                    self._record_failure(prov.provider_id, err.failure_kind)
                    last_temp_error = err
                    failure_trail.append(f"{prov.provider_id}:{err.failure_kind}")

                    if err.failure_kind == "rate_limit":
                        break
                    if attempt < max_attempts:
                        time.sleep(0.25 * attempt)

        if last_temp_error is not None:
            raise last_temp_error

        raise NoAvailableProviderError(
            "No permitted free AI conversation provider succeeded.",
            reason_code="NO_FREE_PROVIDER",
        )

    def execute_chat_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        max_tokens: int = 520,
        temperature: float = 0.75,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[Dict[str, Any]]:
        """
        Streams chat sequentially across eligible free-only providers.
        Fallback happens ONLY if a provider fails BEFORE yielding any chunk, guaranteeing
        zero duplicate or mixed assistant replies if a stream drops mid-generation.
        """
        ordered_candidates = self._resolve_ordered_candidates()
        last_temp_error: Optional[ProviderInvocationError] = None
        failure_trail: List[str] = []

        for idx, prov in enumerate(ordered_candidates):
            max_attempts = 1 + self.max_retries_per_provider
            for attempt in range(1, max_attempts + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelledError("Client cancelled stream before provider start.")

                t0 = time.monotonic()
                emitted_chunk = False
                full_parts: List[str] = []
                active_model = prov.get_model_name() or prov.default_model
                last_usage: Optional[Dict[str, int]] = None

                try:
                    for chunk in prov.generate_reply_stream(
                        messages=messages,
                        system_prompt=system_prompt,
                        timeout_seconds=self.timeout_seconds,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        cancel_event=cancel_event,
                    ):
                        if cancel_event is not None and cancel_event.is_set():
                            raise ProviderCancelledError("Client cancelled stream.")
                        if chunk.model:
                            active_model = chunk.model
                        if chunk.usage is not None:
                            last_usage = chunk.usage
                        if chunk.text:
                            emitted_chunk = True
                            full_parts.append(chunk.text)
                            yield {
                                "type": "chunk",
                                "text": chunk.text,
                                "provider": prov.provider_id,
                                "model": active_model,
                            }

                    latency_ms = int((time.monotonic() - t0) * 1000)
                    full_reply = "".join(full_parts).strip()
                    if not full_reply:
                        raise ProviderInvocationError(
                            f"{prov.display_name} returned empty stream output.",
                            failure_kind="service_unavailable",
                            provider_id=prov.provider_id,
                        )

                    self._record_success(prov.provider_id, active_model, latency_ms)
                    fallback_used = idx > 0 or bool(failure_trail)
                    fallback_reason = "; ".join(failure_trail) if failure_trail else None
                    self._record_diagnostics(
                        {
                            "provider": prov.provider_id,
                            "model": active_model,
                            "latency_ms": latency_ms,
                            "streamed": True,
                            "fallback_used": fallback_used,
                            "fallback_reason": fallback_reason,
                        }
                    )
                    logger.info(
                        "Conversation stream succeeded provider=%s model=%s latency_ms=%d streamed=true fallback_used=%s",
                        prov.provider_id,
                        active_model,
                        latency_ms,
                        fallback_used,
                    )
                    yield {
                        "type": "complete",
                        "reply": full_reply,
                        "provider": prov.provider_id,
                        "model": active_model,
                        "latency_ms": latency_ms,
                        "usage": last_usage,
                        "streamed": True,
                        "fallback_used": fallback_used,
                        "fallback_reason": fallback_reason,
                    }
                    return

                except ProviderCancelledError:
                    raise

                except ProviderInvocationError as err:
                    safe_msg = sanitize_sensitive_text(str(err))
                    logger.warning(
                        "Stream provider failure provider=%s kind=%s emitted=%s attempt=%d/%d msg=%s",
                        prov.provider_id,
                        err.failure_kind,
                        emitted_chunk,
                        attempt,
                        max_attempts,
                        safe_msg,
                    )
                    self._record_failure(prov.provider_id, err.failure_kind)

                    # Never switch providers once visible chunks have started flowing to client
                    if emitted_chunk or not err.is_fallback_eligible:
                        raise

                    last_temp_error = err
                    failure_trail.append(f"{prov.provider_id}:{err.failure_kind}")
                    if err.failure_kind == "rate_limit":
                        break
                    if attempt < max_attempts:
                        time.sleep(0.25 * attempt)

        if last_temp_error is not None:
            raise last_temp_error

        raise NoAvailableProviderError(
            "No permitted free AI conversation provider succeeded.",
            reason_code="NO_FREE_PROVIDER",
        )

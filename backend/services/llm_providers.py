"""
ASTERIA — Phase 2: Modular LLM Provider Abstraction
Supports provider-independent chat interfaces with strict free-tier verification:
- Google Gemini (AI Studio free tier — verified free-tier eligibility)
- OpenAI, Anthropic Claude, DeepSeek, xAI Grok (paid/trial-only APIs — blocked under FREE_ONLY_MODE=true)

Never exposes API secrets and never silently activates paid billing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from services.config import get_env_var, is_free_only_mode

FALLBACK_ELIGIBLE_KINDS = frozenset({"timeout", "service_unavailable", "rate_limit"})


class ProviderInvocationError(RuntimeError):
    """Structured provider failure carrying explicit fallback-eligibility semantics."""

    def __init__(
        self,
        message: str,
        failure_kind: str,
        provider_id: str,
        status_code: Optional[int] = None,
    ):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.provider_id = provider_id
        self.status_code = status_code

    @property
    def is_fallback_eligible(self) -> bool:
        """Only temporary availability, timeout, or rate-limit errors allow fallback."""
        return self.failure_kind in FALLBACK_ELIGIBLE_KINDS


@dataclass(frozen=True)
class LLMResult:
    """Normalized reply payload returned by any conversation provider."""

    reply: str
    provider_id: str
    model: str
    latency_ms: int
    usage: Optional[Dict[str, int]] = None


class LLMProvider(ABC):
    """Abstract base interface for ASTERIA conversation model providers."""

    provider_id: str = "base"
    display_name: str = "Base LLM"
    env_key: str = ""
    model_env_key: str = ""
    default_model: str = ""
    supported_models: Tuple[str, ...] = ()
    free_tier_verified: bool = False

    def get_api_key(self) -> str:
        return (get_env_var(self.env_key) or "") if self.env_key else ""

    def get_model_name(self) -> str:
        configured = (get_env_var(self.model_env_key) or "") if self.model_env_key else ""
        return configured or self.default_model

    def is_configured(self) -> bool:
        return bool(self.get_api_key())

    def is_model_supported(self, model_name: Optional[str] = None) -> bool:
        target = model_name or self.get_model_name()
        return bool(target and target in self.supported_models)

    def check_eligibility(self) -> Tuple[bool, str]:
        """
        Determines whether this provider may be invoked under current security & free-only rules.
        Paid providers remain disabled when FREE_ONLY_MODE=true even if an API key exists.
        """
        if is_free_only_mode() and not self.free_tier_verified:
            return (
                False,
                f"{self.display_name} does not offer an ongoing verified free API tier and is blocked under FREE_ONLY_MODE=true.",
            )

        if not self.free_tier_verified:
            # Even if FREE_ONLY_MODE=false, prevent accidental paid usage without explicit opt-in
            opt_in = (get_env_var(f"ENABLE_{self.provider_id.upper()}_PAID_API") or "").lower() == "true"
            if not opt_in:
                return (
                    False,
                    f"{self.display_name} requires paid API usage and is disabled by default.",
                )

        if not self.is_configured():
            return False, f"{self.display_name} API key ({self.env_key}) is not configured."

        chosen_model = self.get_model_name()
        if self.supported_models and chosen_model not in self.supported_models:
            return (
                False,
                f"Configured model '{chosen_model}' is not in {self.display_name} supported models.",
            )

        return True, "Eligible"

    @abstractmethod
    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 15.0,
        max_tokens: int = 400,
        temperature: float = 0.7,
    ) -> LLMResult:
        """Executes a single non-streaming chat completion call."""


class GeminiProvider(LLMProvider):
    """
    Google Gemini Developer API (Google AI Studio).
    Initial primary free-tier provider supporting English, Tamil, and bilingual dialogue.
    """

    provider_id = "gemini"
    display_name = "Google Gemini (AI Studio Free Tier)"
    env_key = "GEMINI_API_KEY"
    model_env_key = "GEMINI_MODEL"
    default_model = "gemini-3.5-flash-lite"
    supported_models = (
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3-flash-preview",
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-3.8-flash",
    )
    free_tier_verified = True

    API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 15.0,
        max_tokens: int = 400,
        temperature: float = 0.7,
    ) -> LLMResult:
        eligible, reason = self.check_eligibility()
        if not eligible:
            raise ProviderInvocationError(reason, failure_kind="policy_blocked", provider_id=self.provider_id)

        api_key = self.get_api_key()
        model = self.get_model_name()
        if not self.is_model_supported(model):
            raise ProviderInvocationError(
                f"Unsupported Gemini model '{model}'.",
                failure_kind="unsupported_model",
                provider_id=self.provider_id,
            )

        contents = []
        for turn in messages:
            role = "model" if turn.get("role") == "assistant" else "user"
            text = str(turn.get("content") or "").strip()
            if text:
                contents.append({"role": role, "parts": [{"text": text}]})

        if not contents:
            raise ProviderInvocationError(
                "Conversation contains no user content.",
                failure_kind="bad_request",
                provider_id=self.provider_id,
            )

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }

        url = f"{self.API_BASE}/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        t0 = time.monotonic()
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)
        except requests.Timeout as exc:
            raise ProviderInvocationError(
                "Gemini request timed out.",
                failure_kind="timeout",
                provider_id=self.provider_id,
            ) from exc
        except requests.RequestException as exc:
            raise ProviderInvocationError(
                f"Gemini connection error: {type(exc).__name__}",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
            ) from exc

        latency_ms = int((time.monotonic() - t0) * 1000)

        if resp.status_code == 429:
            raise ProviderInvocationError(
                "Gemini free-tier rate limit reached.",
                failure_kind="rate_limit",
                provider_id=self.provider_id,
                status_code=429,
            )
        if resp.status_code in (401, 403):
            raise ProviderInvocationError(
                "Gemini authentication failed. Verify GEMINI_API_KEY.",
                failure_kind="auth_error",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )
        if resp.status_code == 402:
            raise ProviderInvocationError(
                "Gemini billing/credit error reported.",
                failure_kind="billing_error",
                provider_id=self.provider_id,
                status_code=402,
            )
        if resp.status_code == 404:
            raise ProviderInvocationError(
                f"Gemini model '{model}' was not found.",
                failure_kind="unsupported_model",
                provider_id=self.provider_id,
                status_code=404,
            )
        if resp.status_code >= 500:
            raise ProviderInvocationError(
                f"Gemini service unavailable (HTTP {resp.status_code}).",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            err_msg = ""
            try:
                err_msg = (resp.json().get("error") or {}).get("message", "")
            except Exception:
                err_msg = ""
            if "api key" in err_msg.lower() or "permission" in err_msg.lower():
                raise ProviderInvocationError(
                    "Gemini rejected API credentials.",
                    failure_kind="auth_error",
                    provider_id=self.provider_id,
                    status_code=resp.status_code,
                )
            raise ProviderInvocationError(
                f"Gemini rejected request (HTTP {resp.status_code}).",
                failure_kind="bad_request",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )

        data = resp.json()
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        reply_text = "".join(str(p.get("text") or "") for p in parts).strip()
        if not reply_text:
            raise ProviderInvocationError(
                "Gemini returned an empty response.",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )

        usage_meta = data.get("usageMetadata") or {}
        usage = {
            "prompt_tokens": int(usage_meta.get("promptTokenCount") or 0),
            "completion_tokens": int(usage_meta.get("candidatesTokenCount") or 0),
        }
        return LLMResult(
            reply=reply_text,
            provider_id=self.provider_id,
            model=model,
            latency_ms=latency_ms,
            usage=usage,
        )


class _DisabledPaidProviderBase(LLMProvider):
    """
    Base class for commercial API providers without an ongoing perpetual free API tier.
    Enforces policy rejection cleanly when FREE_ONLY_MODE=true or without explicit opt-in.
    """

    free_tier_verified = False

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 15.0,
        max_tokens: int = 400,
        temperature: float = 0.7,
    ) -> LLMResult:
        eligible, reason = self.check_eligibility()
        if not eligible:
            raise ProviderInvocationError(
                reason,
                failure_kind="policy_blocked",
                provider_id=self.provider_id,
            )
        raise ProviderInvocationError(
            f"{self.display_name} transport is not enabled in ASTERIA Phase 2 free-only build.",
            failure_kind="policy_blocked",
            provider_id=self.provider_id,
        )


class OpenAIProvider(_DisabledPaidProviderBase):
    provider_id = "openai"
    display_name = "OpenAI"
    env_key = "OPENAI_API_KEY"
    model_env_key = "OPENAI_MODEL"
    default_model = "gpt-4o-mini"
    supported_models = ("gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1")
    free_tier_verified = False


class ClaudeProvider(_DisabledPaidProviderBase):
    provider_id = "claude"
    display_name = "Anthropic Claude"
    env_key = "ANTHROPIC_API_KEY"
    model_env_key = "ANTHROPIC_MODEL"
    default_model = "claude-3-5-haiku-latest"
    supported_models = ("claude-3-5-haiku-latest", "claude-sonnet-4-20250514")
    free_tier_verified = False


class DeepSeekProvider(_DisabledPaidProviderBase):
    provider_id = "deepseek"
    display_name = "DeepSeek"
    env_key = "DEEPSEEK_API_KEY"
    model_env_key = "DEEPSEEK_MODEL"
    default_model = "deepseek-chat"
    supported_models = ("deepseek-chat", "deepseek-reasoner")
    free_tier_verified = False


class GrokProvider(_DisabledPaidProviderBase):
    provider_id = "grok"
    display_name = "xAI Grok"
    env_key = "XAI_API_KEY"
    model_env_key = "XAI_MODEL"
    default_model = "grok-3-mini"
    supported_models = ("grok-3-mini", "grok-3")
    free_tier_verified = False


def build_default_providers() -> List[LLMProvider]:
    """Ordered provider list with Google Gemini as initial primary free provider."""
    return [
        GeminiProvider(),
        OpenAIProvider(),
        ClaudeProvider(),
        DeepSeekProvider(),
        GrokProvider(),
    ]

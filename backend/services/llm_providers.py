"""
ASTERIA — Phase 2 & 4.5: Modular LLM Provider Abstraction
Supports provider-independent chat & streaming interfaces with strict free-tier verification:
- Google Gemini (AI Studio free tier — verified free-tier eligibility, SSE + REST fallback)
- Independent OpenAI-compatible fallback (configured via AI_FALLBACK_BASE_URL / AI_FALLBACK_MODEL)
- Optional local Ollama OpenAI-compatible endpoint (OLLAMA_BASE_URL / OLLAMA_MODEL)
- OpenAI, Anthropic Claude, DeepSeek, xAI Grok (paid/trial-only APIs — blocked under FREE_ONLY_MODE=true)

Never exposes API secrets and never silently activates paid billing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from services.config import (
    get_env_var,
    get_ollama_config,
    get_openai_compatible_fallback_config,
    is_free_only_mode,
)

FALLBACK_ELIGIBLE_KINDS = frozenset(
    {"timeout", "service_unavailable", "rate_limit", "malformed_response", "stream_interrupted"}
)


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


class ProviderCancelledError(RuntimeError):
    """Raised when a streaming provider invocation is cancelled cleanly by caller/client."""


@dataclass(frozen=True)
class LLMResult:
    """Normalized reply payload returned by any conversation provider."""

    reply: str
    provider_id: str
    model: str
    latency_ms: int
    usage: Optional[Dict[str, int]] = None


@dataclass(frozen=True)
class LLMStreamChunk:
    """Incremental chunk emitted during provider streaming inference."""

    text: str = ""
    done: bool = False
    usage: Optional[Dict[str, int]] = None
    model: str = ""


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

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 20.0,
        max_tokens: int = 520,
        temperature: float = 0.75,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[LLMStreamChunk]:
        """Streams response chunks; default implementation wraps non-streaming generate_reply()."""
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelledError("Client cancelled request before provider invocation.")
        res = self.generate_reply(
            messages=messages,
            system_prompt=system_prompt,
            timeout_seconds=timeout_seconds,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelledError("Client cancelled request.")
        yield LLMStreamChunk(text=res.reply, done=True, usage=res.usage, model=res.model)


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

    def _raise_for_gemini_http_error(self, resp: requests.Response, model: str) -> None:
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

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 20.0,
        max_tokens: int = 520,
        temperature: float = 0.75,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[LLMStreamChunk]:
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

        url = f"{self.API_BASE}/{model}:streamGenerateContent?alt=sse"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-goog-api-key": api_key,
        }

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds, stream=True)
        except requests.Timeout as exc:
            raise ProviderInvocationError(
                "Gemini streaming request timed out.",
                failure_kind="timeout",
                provider_id=self.provider_id,
            ) from exc
        except requests.RequestException as exc:
            raise ProviderInvocationError(
                f"Gemini streaming connection error: {type(exc).__name__}",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
            ) from exc

        try:
            if resp.status_code >= 400:
                self._raise_for_gemini_http_error(resp, model)

            emitted_any = False
            last_usage: Optional[Dict[str, int]] = None
            data_lines: List[str] = []

            def _parse_gemini_event_payload(raw_json: str) -> Tuple[str, Optional[Dict[str, int]]]:
                try:
                    chunk_obj = json.loads(raw_json)
                except ValueError as exc:
                    raise ProviderInvocationError(
                        "Gemini returned malformed SSE chunk JSON.",
                        failure_kind="malformed_response",
                        provider_id=self.provider_id,
                    ) from exc
                cands = chunk_obj.get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                chunk_text = "".join(str(p.get("text") or "") for p in parts)
                um = chunk_obj.get("usageMetadata")
                usage_out = (
                    {
                        "prompt_tokens": int(um.get("promptTokenCount") or 0),
                        "completion_tokens": int(um.get("candidatesTokenCount") or 0),
                    }
                    if isinstance(um, dict)
                    else None
                )
                return chunk_text, usage_out

            try:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProviderCancelledError("Client cancelled Gemini stream.")
                    line = raw_line if isinstance(raw_line, str) else (raw_line.decode("utf-8", errors="replace") if raw_line else "")
                    stripped = line.strip()
                    if not stripped:
                        if data_lines:
                            joined = "\n".join(data_lines).strip()
                            data_lines.clear()
                            if joined and joined != "[DONE]":
                                txt, u = _parse_gemini_event_payload(joined)
                                if u is not None:
                                    last_usage = u
                                if txt:
                                    emitted_any = True
                                    yield LLMStreamChunk(text=txt, done=False, usage=last_usage, model=model)
                        continue
                    if stripped.startswith(":"):
                        continue
                    if stripped.startswith("data:"):
                        data_lines.append(stripped[5:].lstrip())
            except ProviderCancelledError:
                raise
            except ProviderInvocationError:
                raise
            except requests.Timeout as exc:
                raise ProviderInvocationError(
                    "Gemini stream timed out.",
                    failure_kind="stream_interrupted" if emitted_any else "timeout",
                    provider_id=self.provider_id,
                ) from exc
            except requests.RequestException as exc:
                raise ProviderInvocationError(
                    f"Gemini stream interrupted: {type(exc).__name__}",
                    failure_kind="stream_interrupted" if emitted_any else "service_unavailable",
                    provider_id=self.provider_id,
                ) from exc

            if data_lines:
                joined = "\n".join(data_lines).strip()
                if joined and joined != "[DONE]":
                    txt, u = _parse_gemini_event_payload(joined)
                    if u is not None:
                        last_usage = u
                    if txt:
                        emitted_any = True
                        yield LLMStreamChunk(text=txt, done=False, usage=last_usage, model=model)

            if not emitted_any:
                raise ProviderInvocationError(
                    "Gemini returned an empty stream response.",
                    failure_kind="service_unavailable",
                    provider_id=self.provider_id,
                )

            yield LLMStreamChunk(text="", done=True, usage=last_usage, model=model)
        finally:
            try:
                resp.close()
            except Exception:
                pass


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


class _OpenAICompatibleBase(LLMProvider):
    """
    Shared OpenAI-compatible /v1/chat/completions adapter for server-configured free external
    inference endpoints or optional local Ollama instances. Disabled by default unless valid
    endpoint URL and model are configured. Never exposes API keys or follows HTTP redirects.
    """

    free_tier_verified = True

    def _get_runtime_config(self) -> Dict[str, Any]:
        return {"configured": False, "valid": False, "base_url": "", "model": "", "error": "Not configured."}

    def get_model_name(self) -> str:
        return str(self._get_runtime_config().get("model") or "")

    def is_configured(self) -> bool:
        return bool(self._get_runtime_config().get("configured"))

    def is_model_supported(self, model_name: Optional[str] = None) -> bool:
        return bool((model_name or self.get_model_name()).strip())

    def check_eligibility(self) -> Tuple[bool, str]:
        cfg = self._get_runtime_config()
        if not cfg.get("has_url"):
            return False, f"{self.display_name} is not configured."
        if not cfg.get("valid"):
            return False, str(cfg.get("error") or f"{self.display_name} configuration is incomplete.")
        return True, "Eligible"

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key = self.get_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _build_openai_messages(self, messages: List[Dict[str, str]], system_prompt: str) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in messages:
            role = "assistant" if turn.get("role") == "assistant" else "user"
            txt = str(turn.get("content") or "").strip()
            if txt:
                out.append({"role": role, "content": txt})
        return out

    def _raise_for_http_error(self, resp: requests.Response, model: str) -> None:
        if 300 <= resp.status_code < 400:
            raise ProviderInvocationError(
                f"{self.display_name} attempted an unexpected redirect.",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )
        if resp.status_code == 429:
            raise ProviderInvocationError(
                f"{self.display_name} rate limit reached.",
                failure_kind="rate_limit",
                provider_id=self.provider_id,
                status_code=429,
            )
        if resp.status_code in (401, 403):
            raise ProviderInvocationError(
                f"{self.display_name} authentication failed.",
                failure_kind="auth_error",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )
        if resp.status_code == 402:
            raise ProviderInvocationError(
                f"{self.display_name} reported billing required (blocked in FREE_ONLY_MODE).",
                failure_kind="billing_error",
                provider_id=self.provider_id,
                status_code=402,
            )
        if resp.status_code == 404:
            raise ProviderInvocationError(
                f"{self.display_name} model or endpoint '{model}' not found.",
                failure_kind="unsupported_model",
                provider_id=self.provider_id,
                status_code=404,
            )
        if resp.status_code >= 500:
            raise ProviderInvocationError(
                f"{self.display_name} unavailable (HTTP {resp.status_code}).",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"{self.display_name} rejected request (HTTP {resp.status_code}).",
                failure_kind="bad_request",
                provider_id=self.provider_id,
                status_code=resp.status_code,
            )

    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 15.0,
        max_tokens: int = 520,
        temperature: float = 0.75,
    ) -> LLMResult:
        eligible, reason = self.check_eligibility()
        if not eligible:
            raise ProviderInvocationError(reason, failure_kind="policy_blocked", provider_id=self.provider_id)

        cfg = self._get_runtime_config()
        model = str(cfg["model"])
        url = f"{cfg['base_url']}/v1/chat/completions"
        openai_messages = self._build_openai_messages(messages, system_prompt)
        if len(openai_messages) <= 1:
            raise ProviderInvocationError(
                "Conversation contains no user content.",
                failure_kind="bad_request",
                provider_id=self.provider_id,
            )

        payload = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

        t0 = time.monotonic()
        try:
            resp = requests.post(
                url,
                headers=self._build_headers(),
                json=payload,
                timeout=timeout_seconds,
                allow_redirects=False,
            )
        except requests.Timeout as exc:
            raise ProviderInvocationError(
                f"{self.display_name} request timed out.",
                failure_kind="timeout",
                provider_id=self.provider_id,
            ) from exc
        except requests.RequestException as exc:
            raise ProviderInvocationError(
                f"{self.display_name} connection error: {type(exc).__name__}",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
            ) from exc

        latency_ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code >= 300:
            self._raise_for_http_error(resp, model)

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderInvocationError(
                f"{self.display_name} returned invalid JSON.",
                failure_kind="malformed_response",
                provider_id=self.provider_id,
            ) from exc

        choices = data.get("choices") or []
        msg_obj = (choices[0].get("message") if choices and isinstance(choices[0], dict) else {}) or {}
        reply_text = str(msg_obj.get("content") or "").strip()
        if not reply_text:
            raise ProviderInvocationError(
                f"{self.display_name} returned an empty response.",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
            )

        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
        }
        return LLMResult(
            reply=reply_text,
            provider_id=self.provider_id,
            model=model,
            latency_ms=latency_ms,
            usage=usage,
        )

    def generate_reply_stream(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        timeout_seconds: float = 20.0,
        max_tokens: int = 520,
        temperature: float = 0.75,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[LLMStreamChunk]:
        cfg = self._get_runtime_config()
        if not cfg.get("streaming_enabled", True):
            yield from super().generate_reply_stream(
                messages=messages,
                system_prompt=system_prompt,
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
                temperature=temperature,
                cancel_event=cancel_event,
            )
            return

        eligible, reason = self.check_eligibility()
        if not eligible:
            raise ProviderInvocationError(reason, failure_kind="policy_blocked", provider_id=self.provider_id)

        model = str(cfg["model"])
        url = f"{cfg['base_url']}/v1/chat/completions"
        openai_messages = self._build_openai_messages(messages, system_prompt)
        if len(openai_messages) <= 1:
            raise ProviderInvocationError(
                "Conversation contains no user content.",
                failure_kind="bad_request",
                provider_id=self.provider_id,
            )

        payload = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        headers = {**self._build_headers(), "Accept": "text/event-stream"}

        try:
            resp = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout_seconds,
                stream=True,
                allow_redirects=False,
            )
        except requests.Timeout as exc:
            raise ProviderInvocationError(
                f"{self.display_name} streaming request timed out.",
                failure_kind="timeout",
                provider_id=self.provider_id,
            ) from exc
        except requests.RequestException as exc:
            raise ProviderInvocationError(
                f"{self.display_name} streaming error: {type(exc).__name__}",
                failure_kind="service_unavailable",
                provider_id=self.provider_id,
            ) from exc

        try:
            if resp.status_code >= 300:
                self._raise_for_http_error(resp, model)

            emitted_any = False
            last_usage: Optional[Dict[str, int]] = None
            data_lines: List[str] = []

            def _parse_openai_sse(raw_json: str) -> Tuple[str, Optional[Dict[str, int]]]:
                try:
                    chunk_obj = json.loads(raw_json)
                except ValueError as exc:
                    raise ProviderInvocationError(
                        f"{self.display_name} returned malformed SSE chunk.",
                        failure_kind="malformed_response",
                        provider_id=self.provider_id,
                    ) from exc
                choices = chunk_obj.get("choices") or []
                delta = (choices[0].get("delta") if choices and isinstance(choices[0], dict) else {}) or {}
                txt = str(delta.get("content") or "")
                u_raw = chunk_obj.get("usage")
                u_out = (
                    {
                        "prompt_tokens": int(u_raw.get("prompt_tokens") or 0),
                        "completion_tokens": int(u_raw.get("completion_tokens") or 0),
                    }
                    if isinstance(u_raw, dict)
                    else None
                )
                return txt, u_out

            try:
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProviderCancelledError(f"Client cancelled {self.provider_id} stream.")
                    line = raw_line if isinstance(raw_line, str) else (raw_line.decode("utf-8", errors="replace") if raw_line else "")
                    stripped = line.strip()
                    if not stripped:
                        if data_lines:
                            joined = "\n".join(data_lines).strip()
                            data_lines.clear()
                            if joined == "[DONE]":
                                break
                            if joined:
                                txt, u = _parse_openai_sse(joined)
                                if u is not None:
                                    last_usage = u
                                if txt:
                                    emitted_any = True
                                    yield LLMStreamChunk(text=txt, done=False, usage=last_usage, model=model)
                        continue
                    if stripped.startswith(":"):
                        continue
                    if stripped.startswith("data:"):
                        val = stripped[5:].lstrip()
                        if val == "[DONE]":
                            break
                        data_lines.append(val)
            except ProviderCancelledError:
                raise
            except ProviderInvocationError:
                raise
            except requests.Timeout as exc:
                raise ProviderInvocationError(
                    f"{self.display_name} stream timed out.",
                    failure_kind="stream_interrupted" if emitted_any else "timeout",
                    provider_id=self.provider_id,
                ) from exc
            except requests.RequestException as exc:
                raise ProviderInvocationError(
                    f"{self.display_name} stream interrupted: {type(exc).__name__}",
                    failure_kind="stream_interrupted" if emitted_any else "service_unavailable",
                    provider_id=self.provider_id,
                ) from exc

            if data_lines:
                joined = "\n".join(data_lines).strip()
                if joined and joined != "[DONE]":
                    txt, u = _parse_openai_sse(joined)
                    if u is not None:
                        last_usage = u
                    if txt:
                        emitted_any = True
                        yield LLMStreamChunk(text=txt, done=False, usage=last_usage, model=model)

            if not emitted_any:
                raise ProviderInvocationError(
                    f"{self.display_name} returned an empty stream response.",
                    failure_kind="service_unavailable",
                    provider_id=self.provider_id,
                )

            yield LLMStreamChunk(text="", done=True, usage=last_usage, model=model)
        finally:
            try:
                resp.close()
            except Exception:
                pass


class OpenAICompatibleFallbackProvider(_OpenAICompatibleBase):
    """Independent OpenAI-compatible external fallback adapter (disabled unless configured)."""

    provider_id = "openai_compatible_fallback"
    display_name = "OpenAI-Compatible Free Fallback"
    env_key = "AI_FALLBACK_API_KEY"
    model_env_key = "AI_FALLBACK_MODEL"

    def _get_runtime_config(self) -> Dict[str, Any]:
        return get_openai_compatible_fallback_config()


class OllamaProvider(_OpenAICompatibleBase):
    """Optional local Ollama OpenAI-compatible provider (disabled unless configured)."""

    provider_id = "ollama"
    display_name = "Local Ollama (OpenAI-Compatible)"
    env_key = ""
    model_env_key = "OLLAMA_MODEL"

    def _get_runtime_config(self) -> Dict[str, Any]:
        cfg = get_ollama_config()
        cfg["streaming_enabled"] = True
        return cfg


def build_default_providers() -> List[LLMProvider]:
    """
    Ordered provider list:
    1. Gemini primary (free tier)
    2. Independent OpenAI-compatible fallback (if configured)
    3. Local Ollama endpoint (if configured)
    4. Commercial paid-only stubs (policy-blocked in FREE_ONLY_MODE)
    """
    return [
        GeminiProvider(),
        OpenAICompatibleFallbackProvider(),
        OllamaProvider(),
        OpenAIProvider(),
        ClaudeProvider(),
        DeepSeekProvider(),
        GrokProvider(),
    ]

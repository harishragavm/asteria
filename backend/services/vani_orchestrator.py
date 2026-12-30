"""
ASTERIA — Phase 5.0: Vani Voice Orchestration Layer (VAM/1.0-Compatible Adapter)

Integrates compatible, Apache-2.0 voice orchestration capabilities inspired by and
aligned with `vani-voice/vani` (Copyright 2026 Vani Protocol Authors, Apache-2.0):
  - Session negotiation & code-switch configuration (`SessionConfig`, `LanguageHint`,
    `AudioProfile`, `SessionCapabilities`, `VaniSession`)
  - Backend adapter contracts & result types (`VamSTTBackend`, `VamTTSBackend`,
    `VamLLMBackend`, `CodeSwitchSpan`, `TranscriptResult`, `SynthesisResult`, `LLMResult`)
  - Turn lifecycle state machine & signals (`TurnState`, `TurnSignal`, `GatewayEvent`)
  - Tamil-English (`ta-en`) code-switch annotation with Unicode code-point offsets

Critical ASTERIA Ownership & Safety Boundaries:
  - ASTERIA remains the SOLE owner of AI reasoning (`ConversationService`), companion
    personality (`personality_engine`), persistent SQLite memory (`memory_service`),
    multilingual prompt detection (`multilingual_engine`), and Two-Character identity
    & speaker isolation (`two_character_identity`).
  - Existing STT (`FasterWhisperSpeechRecognizer` + Phase 4.0 REMOTE_VOICE_URL) and TTS
    (`IndicF5SpeechSynthesizer` + Phase 4.0 REMOTE_VOICE_URL) are wrapped rather than
    replaced.
  - Vani's paid/external providers (`vani.backends.sarvam`, Azure, Google, OpenAI, and
    default-disabled Bhashini) are strictly blocked while `FREE_ONLY_MODE=true`.
"""

from __future__ import annotations

import abc
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
import re
import threading
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
import uuid

from services import config
from services.companion_templates import resolve_companion_voice_profile
from services.conversation_service import (
    ConversationContextConflictError,
    ConversationValidationError,
    DuplicateConversationRequestError,
    get_conversation_service,
)
from services.multilingual_engine import _THANGLISH_HYPHEN_SUFFIX_RE, _THANGLISH_WORDS
from services.speech_recognition import (
    MAX_AUDIO_BYTES,
    get_speech_recognizer,
)
from services.speech_synthesis import (
    INDICF5_SAMPLE_RATE,
    TTSSynthesisError,
    TTSModelLoadError,
    TTSNotConfiguredError,
    TTSValidationError,
    get_speech_synthesizer,
)


VANI_PROTOCOL_VERSION = "VAM/1.0-asteria"
_MAX_SESSIONS = 256
_SESSION_TTL_SECONDS = 3600.0
_TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]")
_WORD_OR_CONTRACTION_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+|-[A-Za-z0-9]+)*|[\u0B80-\u0BFF]+")
_ASCII_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+(?:['’][A-Za-z0-9]+|-[A-Za-z0-9]+)*$")


# -----------------------------------------------------------------------------
# Policy & Orchestration Exceptions
# -----------------------------------------------------------------------------
class VaniPolicyError(PermissionError):
    """Raised when a session requests a paid/blocked backend under FREE_ONLY_MODE."""

    def __init__(self, message: str, status_code: int = 403, code: str = "vani_policy_blocked"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class VaniAuthorizationError(PermissionError):
    """Raised when a user accesses another user's voice session or companion."""

    def __init__(self, message: str, status_code: int = 403, code: str = "vani_forbidden"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class VaniSessionNotFoundError(KeyError):
    """Raised when referencing an unknown or expired voice session."""

    def __init__(self, message: str, status_code: int = 404, code: str = "vani_session_not_found"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class VaniValidationError(ValueError):
    """Raised when voice orchestration configuration or turn state transition is invalid."""

    def __init__(self, message: str, status_code: int = 400, code: str = "vani_invalid_request"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


# -----------------------------------------------------------------------------
# Vani Protocol Enums & Session Config Models (Apache-2.0 VAM/1.0-aligned)
# -----------------------------------------------------------------------------
class ModelBackend(str, Enum):
    ASTERIA_FASTER_WHISPER = "ASTERIA_FASTER_WHISPER"
    ASTERIA_CONVERSATION = "ASTERIA_CONVERSATION"
    ASTERIA_INDICF5 = "ASTERIA_INDICF5"
    SARVAM = "SARVAM"
    BHASHINI = "BHASHINI"
    AZURE = "AZURE"
    GOOGLE = "GOOGLE"
    OPENAI = "OPENAI"
    CUSTOM = "CUSTOM"


BLOCKED_PAID_BACKENDS = frozenset(
    {
        ModelBackend.SARVAM.value,
        ModelBackend.AZURE.value,
        ModelBackend.GOOGLE.value,
        ModelBackend.OPENAI.value,
    }
)
DISABLED_EXTERNAL_BACKENDS = frozenset({ModelBackend.BHASHINI.value})


class ScriptPreference(str, Enum):
    NATIVE = "NATIVE"
    ROMAN = "ROMAN"
    BOTH = "BOTH"


class AudioCodec(str, Enum):
    AMR_NB_8K = "AMR_NB_8K"
    OPUS_16K = "OPUS_16K"
    PCM_16K_16 = "PCM_16K_16"
    WAV_24K_16 = "WAV_24K_16"


class DataResidency(str, Enum):
    INDIA_ONLY = "INDIA_ONLY"
    ANY = "ANY"
    ON_PREM = "ON_PREM"


class TurnState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    INTERRUPTED = "INTERRUPTED"
    END_OF_TURN = "END_OF_TURN"
    ERROR = "ERROR"


VALID_TURN_TRANSITIONS: Dict[TurnState, frozenset[TurnState]] = {
    TurnState.IDLE: frozenset({TurnState.LISTENING, TurnState.END_OF_TURN, TurnState.ERROR, TurnState.IDLE}),
    TurnState.LISTENING: frozenset({TurnState.THINKING, TurnState.INTERRUPTED, TurnState.IDLE, TurnState.END_OF_TURN, TurnState.ERROR}),
    TurnState.THINKING: frozenset({TurnState.SPEAKING, TurnState.INTERRUPTED, TurnState.IDLE, TurnState.END_OF_TURN, TurnState.ERROR}),
    TurnState.SPEAKING: frozenset({TurnState.LISTENING, TurnState.END_OF_TURN, TurnState.INTERRUPTED, TurnState.IDLE, TurnState.ERROR}),
    TurnState.INTERRUPTED: frozenset({TurnState.LISTENING, TurnState.IDLE, TurnState.END_OF_TURN, TurnState.ERROR}),
    TurnState.END_OF_TURN: frozenset({TurnState.IDLE, TurnState.LISTENING, TurnState.ERROR}),
    TurnState.ERROR: frozenset({TurnState.IDLE, TurnState.LISTENING}),
}

TANGLISH = [("ta-IN", 0.7), ("en-US", 0.3)]


@dataclass
class LanguageHint:
    bcp47_code: str
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be 0.0-1.0, got {self.confidence}")


@dataclass
class AudioProfile:
    codec: AudioCodec = AudioCodec.PCM_16K_16
    sample_rate: int = 16000
    channels: int = 1
    bitrate_kbps: int = 256

    @classmethod
    def tier_b(cls) -> "AudioProfile":
        return cls(codec=AudioCodec.OPUS_16K, sample_rate=16000, bitrate_kbps=32)

    @classmethod
    def tier_c(cls) -> "AudioProfile":
        return cls(codec=AudioCodec.PCM_16K_16, sample_rate=16000, bitrate_kbps=256)

    @classmethod
    def wav_24k(cls) -> "AudioProfile":
        return cls(codec=AudioCodec.WAV_24K_16, sample_rate=INDICF5_SAMPLE_RATE, bitrate_kbps=384)


@dataclass
class SessionCapabilities:
    code_switch_detection: bool = True
    dialect_routing: bool = False
    speaker_diarization: bool = False
    action_execution: bool = False
    transliteration_output: bool = False  # ASTERIA preserves raw scripts without forced transliteration
    continuous_vad: bool = False
    noise_suppression: bool = False
    streaming_tts: bool = False  # IndicF5 returns full WAV output cleanly


@dataclass
class ModelPreferences:
    asr: List[ModelBackend] = field(default_factory=lambda: [ModelBackend.ASTERIA_FASTER_WHISPER])
    llm: List[ModelBackend] = field(default_factory=lambda: [ModelBackend.ASTERIA_CONVERSATION])
    tts: List[ModelBackend] = field(default_factory=lambda: [ModelBackend.ASTERIA_INDICF5])


@dataclass
class SessionConfig:
    language_hints: List[LanguageHint] = field(
        default_factory=lambda: [LanguageHint(code, conf) for code, conf in TANGLISH]
    )
    script_preference: ScriptPreference = ScriptPreference.BOTH
    audio_profile: AudioProfile = field(default_factory=AudioProfile.tier_c)
    model_preferences: ModelPreferences = field(default_factory=ModelPreferences)
    data_residency: DataResidency = DataResidency.ON_PREM
    capabilities: SessionCapabilities = field(default_factory=SessionCapabilities)
    caller_id: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)
    session_id: str = field(default_factory=lambda: f"vani_{uuid.uuid4().hex[:16]}")

    @classmethod
    def for_tanglish(cls, caller_id: str = "", **kwargs: Any) -> "SessionConfig":
        return cls(
            language_hints=[LanguageHint("ta-IN", 0.7), LanguageHint("en-US", 0.3)],
            script_preference=ScriptPreference.BOTH,
            caller_id=caller_id,
            capabilities=SessionCapabilities(code_switch_detection=True),
            **kwargs,
        )

    @classmethod
    def for_tamil(cls, caller_id: str = "", **kwargs: Any) -> "SessionConfig":
        return cls(
            language_hints=[LanguageHint("ta-IN", 1.0)],
            script_preference=ScriptPreference.NATIVE,
            caller_id=caller_id,
            capabilities=SessionCapabilities(code_switch_detection=True),
            **kwargs,
        )

    @classmethod
    def for_english(cls, caller_id: str = "", **kwargs: Any) -> "SessionConfig":
        return cls(
            language_hints=[LanguageHint("en-IN", 0.8), LanguageHint("en-US", 0.2)],
            script_preference=ScriptPreference.ROMAN,
            caller_id=caller_id,
            capabilities=SessionCapabilities(code_switch_detection=True),
            **kwargs,
        )

    @classmethod
    def for_language(cls, language_mode: Optional[str], caller_id: str = "") -> "SessionConfig":
        clean = str(language_mode or "").strip().lower()
        if clean in ("tamil", "ta", "ta-in"):
            return cls.for_tamil(caller_id=caller_id)
        if clean in ("english", "en", "en-in", "en-us"):
            return cls.for_english(caller_id=caller_id)
        return cls.for_tanglish(caller_id=caller_id)


def _normalize_backend_token(raw_backend: Any) -> str:
    if isinstance(raw_backend, ModelBackend):
        return raw_backend.value
    return str(raw_backend or "").strip().upper()


def validate_free_only_backends(requested_backends: Optional[List[Any]]) -> None:
    """Rejects paid/proprietary Vani providers (e.g. Sarvam) while FREE_ONLY_MODE=true."""
    if not requested_backends:
        return
    free_only = config.is_free_only_mode()
    for item in requested_backends:
        token = _normalize_backend_token(item)
        if not token:
            continue
        if token in BLOCKED_PAID_BACKENDS:
            if free_only:
                raise VaniPolicyError(
                    f"Voice backend '{token}' is a paid/API-key provider and is blocked under FREE_ONLY_MODE=true."
                )
            raise VaniPolicyError(
                f"Voice backend '{token}' is not enabled in ASTERIA's free-only voice orchestration pipeline."
            )
        if token in DISABLED_EXTERNAL_BACKENDS:
            raise VaniPolicyError(
                f"Voice backend '{token}' is not active in ASTERIA; use ASTERIA Faster-Whisper + ConversationService + IndicF5."
            )


# -----------------------------------------------------------------------------
# Vani Backend Contracts & Result Dataclasses
# -----------------------------------------------------------------------------
@dataclass
class CodeSwitchSpan:
    start_char: int
    end_char: int
    language_bcp47: str
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_char": self.start_char,
            "end_char": self.end_char,
            "language_bcp47": self.language_bcp47,
            "confidence": round(float(self.confidence), 4),
        }


@dataclass
class TranscriptResult:
    text: str
    is_final: bool
    language_bcp47: str
    utterance_id: str = ""
    text_roman: str = ""
    detected_script: str = ""
    confidence: float = 0.0
    code_switch_spans: List[CodeSwitchSpan] = field(default_factory=list)
    dialect_tag: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesisResult:
    audio_bytes: bytes
    codec: str
    is_final: bool = False
    duration_ms: int = 0
    chunk_index: int = 0
    sample_rate: int = INDICF5_SAMPLE_RATE
    voice_id: str = ""
    language_note: str = ""
    processing_time: float = 0.0


@dataclass
class LLMResult:
    text_delta: str
    is_final: bool = False
    finish_reason: str = "stop"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnSignal:
    event: TurnState
    turn_id: str
    session_id: str
    elapsed_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event.value,
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "elapsed_ms": max(0, int(self.elapsed_ms)),
        }


@dataclass
class GatewayEvent:
    transcript: Optional[TranscriptResult] = None
    turn_signal: Optional[TurnSignal] = None
    synthesis_chunk: Optional[SynthesisResult] = None
    llm_result: Optional[LLMResult] = None
    llm_text: Optional[str] = None
    error: Optional[str] = None


class VamSTTBackend(abc.ABC):
    @property
    @abc.abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abc.abstractmethod
    def supported_languages(self) -> List[str]: ...

    @property
    def supports_code_switching(self) -> bool:
        return True

    @abc.abstractmethod
    async def transcribe_stream(
        self,
        audio_iter: AsyncIterator[bytes],
        language_hints: List[str],
        *,
        session_id: str = "",
        code_switch: bool = False,
        dialect_routing: bool = False,
    ) -> AsyncIterator[TranscriptResult]: ...


class VamTTSBackend(abc.ABC):
    @property
    @abc.abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abc.abstractmethod
    def supported_languages(self) -> List[str]: ...

    @property
    def supports_streaming(self) -> bool:
        return False

    @abc.abstractmethod
    async def synthesize_stream(
        self,
        text: str,
        language_bcp47: str,
        *,
        voice_id: str = "",
        speaking_rate: float = 1.0,
        pitch: float = 0.0,
        output_codec: str = AudioCodec.WAV_24K_16.value,
        session_id: str = "",
    ) -> AsyncIterator[SynthesisResult]: ...


class VamLLMBackend(abc.ABC):
    @property
    @abc.abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abc.abstractmethod
    def supported_languages(self) -> List[str]: ...

    @abc.abstractmethod
    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        language_hint: str = "ta-IN",
        session_id: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
    ) -> AsyncIterator[LLMResult]: ...


# -----------------------------------------------------------------------------
# VAM/1.0 Tamil-English Code-Switch Span Annotation (Preserves Raw Text)
# -----------------------------------------------------------------------------
def _classify_token(token: str) -> str:
    if _TAMIL_UNICODE_RE.search(token):
        return "ta-IN"
    low = token.lower().strip("’'")
    if low in _THANGLISH_WORDS or _THANGLISH_HYPHEN_SUFFIX_RE.search(low):
        return "ta-Latn"
    if _ASCII_TOKEN_RE.match(token):
        # Pure digits don't trigger a code switch on their own
        if token.isdigit():
            return "NEUTRAL"
        return "en-US"
    return "NEUTRAL"


def _merge_adjacent_spans(
    text: str,
    raw_spans: List[Tuple[int, int, str, float]],
) -> List[CodeSwitchSpan]:
    if not raw_spans:
        return []
    merged: List[Tuple[int, int, str, float]] = []
    for start, end, lang, conf in sorted(raw_spans, key=lambda item: (item[0], item[1] - item[0])):
        if not merged:
            merged.append((start, end, lang, conf))
            continue
        prev_start, prev_end, prev_lang, prev_conf = merged[-1]
        # Guarantee strictly non-overlapping offsets; shortest/earliest wins when colliding
        if start < prev_end:
            continue
        gap = text[prev_end:start]
        if prev_lang == lang and gap and all(ch in " \t'" for ch in gap):
            merged[-1] = (prev_start, end, prev_lang, min(prev_conf, conf))
        else:
            merged.append((start, end, lang, conf))
    return [
        CodeSwitchSpan(start_char=s, end_char=e, language_bcp47=lang, confidence=conf)
        for s, e, lang, conf in merged
    ]


def annotate_code_switch_spans(
    text: str,
    detected_language: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Annotates Tamil-English (`ta-en`) code-switch segments using Unicode code-point offsets
    following Vani `spec/VAM-CodeSwitch.md` without modifying, translating, or
    transliterating `text`.
    """
    raw_text = str(text or "")
    has_tamil_unicode = bool(_TAMIL_UNICODE_RE.search(raw_text))

    classified: List[Tuple[int, int, str, str]] = []
    counts = {"ta-IN": 0, "ta-Latn": 0, "en-US": 0}
    for match in _WORD_OR_CONTRACTION_RE.finditer(raw_text):
        tok = match.group(0)
        label = _classify_token(tok)
        if label in counts:
            counts[label] += 1
        classified.append((match.start(), match.end(), tok, label))

    hint_low = str(detected_language or "").strip().lower()
    if has_tamil_unicode:
        primary_bcp47 = "ta-IN"
        switch_targets = {"en-US", "ta-Latn"}
    elif counts["ta-Latn"] > 0 and counts["en-US"] > 0:
        primary_bcp47 = "ta-IN" if counts["ta-Latn"] >= counts["en-US"] else "en-US"
        switch_targets = {"en-US"} if primary_bcp47 == "ta-IN" else {"ta-Latn"}
    elif counts["ta-Latn"] > 0:
        primary_bcp47 = "ta-IN"
        switch_targets = set()
    elif hint_low.startswith("ta"):
        primary_bcp47 = "ta-IN"
        switch_targets = {"en-US"} if counts["en-US"] > 0 else set()
    elif hint_low == "en":
        primary_bcp47 = "en-US"
        switch_targets = set()
    else:
        primary_bcp47 = "en-US"
        switch_targets = set()

    raw_spans: List[Tuple[int, int, str, float]] = []
    for start, end, _tok, label in classified:
        if label in switch_targets:
            conf = 0.94 if label == "en-US" else 0.88
            raw_spans.append((start, end, label, conf))

    spans = _merge_adjacent_spans(raw_text, raw_spans)

    if has_tamil_unicode:
        detected_script = "MIXED_TAMIL_LATIN" if spans else "TAMIL"
    elif counts["ta-Latn"] > 0:
        detected_script = "ROMAN_THANGLISH"
    else:
        detected_script = "LATIN"

    is_code_switched = bool(spans) or (has_tamil_unicode and counts["en-US"] > 0) or (
        counts["ta-Latn"] > 0 and counts["en-US"] > 0
    )

    vani_meta = {
        "protocol": VANI_PROTOCOL_VERSION,
        "code_switch_profile": "ta-en" if (has_tamil_unicode or counts["ta-Latn"] > 0) else "monolingual",
        "primary_language": primary_bcp47,
        "is_code_switched": is_code_switched,
        "detected_script": detected_script,
        "code_switches": [
            {
                "text": raw_text[s.start_char : s.end_char],
                "language": s.language_bcp47,
                "start": s.start_char,
                "end": s.end_char,
                "confidence": round(s.confidence, 4),
            }
            for s in spans
        ],
    }

    return {
        "primary_language_bcp47": primary_bcp47,
        "detected_script": detected_script,
        "code_switch_spans": spans,
        "vani_meta": vani_meta,
    }


def _bcp47_to_whisper_hint(language_hints: List[str]) -> Optional[str]:
    if not language_hints:
        return None
    # When multiple hints (code-switching, e.g. ['ta-IN', 'en-US']), let Faster-Whisper auto-detect
    # rather than forcing monolingual decoding.
    if len(language_hints) > 1:
        return "auto"
    first = str(language_hints[0] or "").strip().lower()
    if first.startswith("ta"):
        return "ta"
    if first.startswith("en"):
        return "en"
    return None


# -----------------------------------------------------------------------------
# Concrete ASTERIA Adapters Implementing Vani Contracts
# -----------------------------------------------------------------------------
class AsteriaFasterWhisperSTTAdapter(VamSTTBackend):
    """Vani VamSTTBackend backed by ASTERIA's FasterWhisperSpeechRecognizer (local or Phase 4.0 remote worker)."""

    @property
    def backend_name(self) -> str:
        remote_cfg = config.get_remote_stt_worker_config()
        if remote_cfg["configured"] and remote_cfg["valid"]:
            return "ASTERIA Faster-Whisper (Remote Cloud Worker)"
        return "ASTERIA Faster-Whisper (Lazy Local Adapter)"

    @property
    def supported_languages(self) -> List[str]:
        return ["ta-IN", "en-IN", "en-US"]

    async def transcribe_stream(
        self,
        audio_iter: AsyncIterator[bytes],
        language_hints: List[str],
        *,
        session_id: str = "",
        code_switch: bool = True,
        dialect_routing: bool = False,
        mime_type: Optional[str] = None,
        filename: Optional[str] = None,
        explicit_language: Optional[str] = None,
    ) -> AsyncIterator[TranscriptResult]:
        _ = (session_id, dialect_routing)
        utterance_id = f"utt_{uuid.uuid4().hex[:12]}"
        primary_hint = language_hints[0] if language_hints else "ta-IN"

        yield TranscriptResult(
            text="",
            is_final=False,
            language_bcp47=primary_hint,
            utterance_id=utterance_id,
        )

        chunks: List[bytes] = []
        total_len = 0
        async for chunk in audio_iter:
            if not chunk:
                continue
            total_len += len(chunk)
            if total_len > MAX_AUDIO_BYTES:
                raise VaniValidationError(
                    f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
                    status_code=413,
                    code="audio_too_large",
                )
            chunks.append(chunk)

        audio_bytes = b"".join(chunks)
        whisper_lang = explicit_language if explicit_language is not None else _bcp47_to_whisper_hint(language_hints)

        loop = asyncio.get_running_loop()
        stt_result = await loop.run_in_executor(
            None,
            lambda: get_speech_recognizer().transcribe_bytes(
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                filename=filename,
                language=whisper_lang,
            ),
        )

        raw_text = stt_result.get("text", "")
        annotated = annotate_code_switch_spans(raw_text, stt_result.get("language"))
        spans = annotated["code_switch_spans"] if code_switch else []
        prob = stt_result.get("language_probability")

        yield TranscriptResult(
            text=raw_text,
            is_final=True,
            language_bcp47=annotated["primary_language_bcp47"],
            utterance_id=utterance_id,
            detected_script=annotated["detected_script"],
            confidence=float(prob) if isinstance(prob, (int, float)) else 0.0,
            code_switch_spans=spans,
            metadata={
                "language": stt_result.get("language"),
                "language_probability": prob,
                "segments": stt_result.get("segments", []),
                "processing_time": stt_result.get("processing_time", 0.0),
                "vani_meta": annotated["vani_meta"],
            },
        )


class AsteriaConversationLLMBackend(VamLLMBackend):
    """
    Vani VamLLMBackend delegating 100% of reasoning, personality, memory ownership,
    and Two-Character isolation to ASTERIA's existing `ConversationService`.
    """

    def __init__(self, turn_context: Optional[Dict[str, Any]] = None) -> None:
        self._turn_context = dict(turn_context or {})

    @property
    def backend_name(self) -> str:
        return "ASTERIA ConversationService (Personality + Memory + Hybrid Free LLMs)"

    @property
    def supported_languages(self) -> List[str]:
        return ["ta-IN", "en-IN", "en-US"]

    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        language_hint: str = "ta-IN",
        session_id: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
        override_context: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[LLMResult]:
        _ = (session_id, max_tokens, temperature, language_hint)
        ctx = dict(self._turn_context)
        if override_context:
            ctx.update(override_context)

        user_id = str(ctx.get("user_id") or "").strip()
        if not user_id:
            raise VaniAuthorizationError("Authenticated user_id is required for ASTERIA conversation execution.")

        user_message = str(ctx.get("message") or "").strip()
        if not user_message:
            for item in reversed(messages):
                if item.get("role") == "user" and str(item.get("content") or "").strip():
                    user_message = str(item["content"]).strip()
                    break
        if not user_message:
            raise VaniValidationError("Empty transcript cannot be sent to ASTERIA conversation brain.")

        history = ctx.get("history")
        if history is None:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in messages[:-1]
                if m.get("role") in ("user", "assistant") and str(m.get("content") or "").strip()
            ][-12:]

        loop = asyncio.get_running_loop()
        conv_result = await loop.run_in_executor(
            None,
            lambda: get_conversation_service().converse(
                user_id=user_id,
                message=user_message,
                history=history,
                conversation_id=ctx.get("conversation_id"),
                character_name=ctx.get("character_name"),
                language=ctx.get("language"),
                personality=ctx.get("personality"),
                character_id=ctx.get("character_id"),
                template_id=ctx.get("template_id"),
                companion_category=ctx.get("companion_category"),
                user_name=ctx.get("user_name"),
                two_character_mode=bool(ctx.get("two_character_mode", False)),
                memory_owner_id=ctx.get("memory_owner_id"),
            ),
        )

        yield LLMResult(
            text_delta=conv_result.get("reply", ""),
            is_final=True,
            finish_reason="stop",
            metadata=conv_result,
        )


class AsteriaIndicF5TTSAdapter(VamTTSBackend):
    """Vani VamTTSBackend backed by ASTERIA's IndicF5SpeechSynthesizer (local or Phase 4.0 remote worker)."""

    @property
    def backend_name(self) -> str:
        remote_cfg = config.get_remote_tts_worker_config()
        if remote_cfg["configured"] and remote_cfg["valid"]:
            return "ASTERIA IndicF5 (Remote Cloud Worker)"
        return "ASTERIA IndicF5 (Lazy Local Adapter)"

    @property
    def supported_languages(self) -> List[str]:
        return ["ta-IN"]

    async def synthesize_stream(
        self,
        text: str,
        language_bcp47: str,
        *,
        voice_id: str = "",
        speaking_rate: float = 1.0,
        pitch: float = 0.0,
        output_codec: str = AudioCodec.WAV_24K_16.value,
        session_id: str = "",
        template_id: Optional[str] = None,
        companion_category: Optional[str] = None,
        language_label: Optional[str] = None,
    ) -> AsyncIterator[SynthesisResult]:
        _ = (voice_id, speaking_rate, pitch, session_id)
        lang_arg = language_label or ("Tamil" if str(language_bcp47).lower().startswith("ta") else language_bcp47)
        loop = asyncio.get_running_loop()
        tts_result = await loop.run_in_executor(
            None,
            lambda: get_speech_synthesizer().synthesize(
                text=text,
                template_id=template_id,
                companion_category=companion_category,
                language=lang_arg,
            ),
        )
        wav_bytes = tts_result.get("wav_bytes") or b""
        sample_rate = int(tts_result.get("sample_rate") or INDICF5_SAMPLE_RATE)
        approx_duration_ms = int((max(len(wav_bytes) - 44, 0) / max(sample_rate * 2, 1)) * 1000)

        yield SynthesisResult(
            audio_bytes=wav_bytes,
            codec=output_codec or AudioCodec.WAV_24K_16.value,
            is_final=True,
            duration_ms=approx_duration_ms,
            chunk_index=0,
            sample_rate=sample_rate,
            voice_id=str(tts_result.get("voice_id") or ""),
            language_note=str(tts_result.get("language_note") or ""),
            processing_time=float(tts_result.get("processing_time") or 0.0),
        )


# -----------------------------------------------------------------------------
# Vani Session & Turn Orchestrator
# -----------------------------------------------------------------------------
@dataclass
class VaniVoiceSessionRecord:
    session_id: str
    user_id: str
    config: SessionConfig
    context: Dict[str, Any]
    state: TurnState = TurnState.IDLE
    turn_id: str = field(default_factory=lambda: f"turn_{uuid.uuid4().hex[:12]}")
    turn_count: int = 0
    interrupted_turns: int = 0
    conversation_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.monotonic)


class AsteriaVaniOrchestrator:
    """
    User-scoped Vani voice orchestration coordinator wrapping ASTERIA's existing
    STT -> ConversationService -> TTS pipeline with TurnState transitions and
    code-switch preservation.
    """

    def __init__(
        self,
        stt_backend: Optional[VamSTTBackend] = None,
        tts_backend: Optional[VamTTSBackend] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, VaniVoiceSessionRecord]" = OrderedDict()
        self._stt = stt_backend or AsteriaFasterWhisperSTTAdapter()
        self._tts = tts_backend or AsteriaIndicF5TTSAdapter()

    def reset(self) -> None:
        with self._lock:
            self._sessions.clear()

    def _evict_stale_locked(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, rec in self._sessions.items()
            if (now - rec.updated_at) > _SESSION_TTL_SECONDS
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) > _MAX_SESSIONS:
            self._sessions.popitem(last=False)

    def create_session(
        self,
        *,
        user_id: str,
        resolved_context: Dict[str, Any],
        language_mode: Optional[str] = None,
        code_switch_detection: bool = True,
        requested_backends: Optional[List[Any]] = None,
        conversation_id: Optional[str] = None,
    ) -> VaniVoiceSessionRecord:
        if not user_id:
            raise VaniAuthorizationError("Authenticated user_id is required to open a voice session.")
        validate_free_only_backends(requested_backends)

        session_cfg = SessionConfig.for_language(
            language_mode or resolved_context.get("language"),
            caller_id=user_id,
        )
        session_cfg.capabilities.code_switch_detection = bool(code_switch_detection)
        voice_profile = resolve_companion_voice_profile(
            resolved_context.get("template_id"),
            resolved_context.get("companion_category"),
        )
        session_cfg.metadata = {
            "character_id": str(resolved_context.get("character_id") or ""),
            "memory_owner_id": str(resolved_context.get("memory_owner_id") or ""),
            "template_id": str(resolved_context.get("template_id") or ""),
            "two_character_mode": "true" if resolved_context.get("two_character_mode") else "false",
            "voice_id": str((voice_profile or {}).get("voice_id") or ""),
        }

        rec = VaniVoiceSessionRecord(
            session_id=session_cfg.session_id,
            user_id=user_id,
            config=session_cfg,
            context=dict(resolved_context),
            conversation_id=conversation_id,
        )
        with self._lock:
            self._evict_stale_locked()
            self._sessions[rec.session_id] = rec
            self._sessions.move_to_end(rec.session_id)
        return rec

    def get_owned_session(self, session_id: str, user_id: str) -> VaniVoiceSessionRecord:
        with self._lock:
            self._evict_stale_locked()
            rec = self._sessions.get(session_id)
            if not rec:
                raise VaniSessionNotFoundError("Voice session not found or expired.")
            if rec.user_id != user_id:
                raise VaniAuthorizationError("Not authorized to access another user's voice session.")
            rec.updated_at = time.monotonic()
            self._sessions.move_to_end(session_id)
            return rec

    @staticmethod
    def _emit_transition(
        rec: VaniVoiceSessionRecord,
        next_state: TurnState,
        turn_start_monotonic: float,
    ) -> TurnSignal:
        allowed = VALID_TURN_TRANSITIONS.get(rec.state, frozenset())
        if next_state not in allowed:
            raise VaniValidationError(
                f"Invalid Vani turn state transition: {rec.state.value} -> {next_state.value}",
                status_code=409,
                code="invalid_turn_transition",
            )
        rec.state = next_state
        rec.updated_at = time.monotonic()
        elapsed_ms = int((time.monotonic() - turn_start_monotonic) * 1000)
        return TurnSignal(
            event=next_state,
            turn_id=rec.turn_id,
            session_id=rec.session_id,
            elapsed_ms=elapsed_ms,
        )

    def interrupt_session(self, session_id: str, user_id: str) -> Dict[str, Any]:
        """Handles barge-in / turn cancellation following Vani's INTERRUPTED -> LISTENING contract."""
        with self._lock:
            rec = self.get_owned_session(session_id, user_id)
            t0 = time.monotonic()
            if rec.state not in (TurnState.LISTENING, TurnState.THINKING, TurnState.SPEAKING, TurnState.INTERRUPTED):
                # Allow idle interruption gracefully by normalizing to INTERRUPTED -> IDLE
                rec.state = TurnState.SPEAKING
            sig_interrupted = self._emit_transition(rec, TurnState.INTERRUPTED, t0)
            rec.interrupted_turns += 1
            rec.turn_id = f"turn_{uuid.uuid4().hex[:12]}"
            sig_listening = self._emit_transition(rec, TurnState.LISTENING, t0)
            return {
                "session_id": rec.session_id,
                "state": rec.state.value,
                "interrupted_turns": rec.interrupted_turns,
                "turn_signals": [sig_interrupted.to_dict(), sig_listening.to_dict()],
            }

    async def stream_voice_turn(
        self,
        *,
        user_id: str,
        resolved_context: Dict[str, Any],
        audio_bytes: bytes,
        mime_type: Optional[str] = None,
        filename: Optional[str] = None,
        session_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        language: Optional[str] = None,
        user_name: Optional[str] = None,
        synthesize_audio: bool = False,
        requested_backends: Optional[List[Any]] = None,
    ) -> AsyncIterator[GatewayEvent]:
        """
        Executes a full orchestrated voice turn yielding Vani GatewayEvents in order:
          TurnSignal(LISTENING) -> TranscriptResult -> TurnSignal(THINKING)
          -> LLMResult (ASTERIA ConversationService) -> [TurnSignal(SPEAKING) -> SynthesisResult]
          -> TurnSignal(END_OF_TURN) -> resets state to IDLE.
        """
        validate_free_only_backends(requested_backends)

        if session_id:
            rec = self.get_owned_session(session_id, user_id)
            # Server-resolved context takes strict precedence over any stale/mismatched client state
            rec.context = dict(resolved_context)
        else:
            rec = self.create_session(
                user_id=user_id,
                resolved_context=resolved_context,
                language_mode=language,
                requested_backends=requested_backends,
                conversation_id=conversation_id,
            )

        t0 = time.monotonic()
        with self._lock:
            if rec.state != TurnState.IDLE:
                rec.state = TurnState.IDLE
            rec.turn_id = f"turn_{uuid.uuid4().hex[:12]}"
            listening_signal = self._emit_transition(rec, TurnState.LISTENING, t0)
        yield GatewayEvent(turn_signal=listening_signal)

        language_hints = [h.bcp47_code for h in rec.config.language_hints]

        async def _chunk_iter() -> AsyncIterator[bytes]:
            yield audio_bytes

        final_transcript: Optional[TranscriptResult] = None
        try:
            async for t_event in self._stt.transcribe_stream(
                _chunk_iter(),
                language_hints,
                session_id=rec.session_id,
                code_switch=rec.config.capabilities.code_switch_detection,
                dialect_routing=rec.config.capabilities.dialect_routing,
                mime_type=mime_type,
                filename=filename,
                explicit_language=language,
            ):
                yield GatewayEvent(transcript=t_event)
                if t_event.is_final:
                    final_transcript = t_event
        except Exception as stt_exc:
            with self._lock:
                err_sig = self._emit_transition(rec, TurnState.ERROR, t0)
                rec.state = TurnState.IDLE
            yield GatewayEvent(turn_signal=err_sig, error=str(stt_exc))
            raise

        if not final_transcript or not final_transcript.text.strip():
            with self._lock:
                idle_sig = self._emit_transition(rec, TurnState.IDLE, t0)
            yield GatewayEvent(turn_signal=idle_sig)
            return

        with self._lock:
            thinking_signal = self._emit_transition(rec, TurnState.THINKING, t0)
        yield GatewayEvent(turn_signal=thinking_signal)

        effective_conv_id = conversation_id or rec.conversation_id
        llm_backend = AsteriaConversationLLMBackend(
            turn_context={
                "user_id": user_id,
                "message": final_transcript.text,  # Exact raw transcript (Tamil / English / Thanglish preserved)
                "conversation_id": effective_conv_id,
                "character_id": resolved_context.get("character_id"),
                "memory_owner_id": resolved_context.get("memory_owner_id"),
                "character_name": resolved_context.get("character_name"),
                "language": language or resolved_context.get("language"),
                "personality": resolved_context.get("personality"),
                "template_id": resolved_context.get("template_id"),
                "companion_category": resolved_context.get("companion_category"),
                "user_name": user_name,
                "two_character_mode": bool(resolved_context.get("two_character_mode", False)),
            }
        )

        final_llm: Optional[LLMResult] = None
        try:
            async for llm_ev in llm_backend.chat_stream(
                [{"role": "user", "content": final_transcript.text}],
                language_hint=final_transcript.language_bcp47,
                session_id=rec.session_id,
            ):
                if llm_ev.is_final:
                    final_llm = llm_ev
                yield GatewayEvent(llm_result=llm_ev, llm_text=llm_ev.text_delta)
        except Exception as llm_exc:
            with self._lock:
                err_sig = self._emit_transition(rec, TurnState.ERROR, t0)
                rec.state = TurnState.IDLE
            yield GatewayEvent(turn_signal=err_sig, error=str(llm_exc))
            raise

        if final_llm and final_llm.metadata.get("conversation_id"):
            rec.conversation_id = str(final_llm.metadata["conversation_id"])

        reply_text = str(final_llm.text_delta if final_llm else "").strip()
        if synthesize_audio and reply_text:
            with self._lock:
                speaking_sig = self._emit_transition(rec, TurnState.SPEAKING, t0)
            yield GatewayEvent(turn_signal=speaking_sig)
            try:
                reply_lang = (final_llm.metadata.get("language") if final_llm else None) or final_transcript.language_bcp47
                async for synth_chunk in self._tts.synthesize_stream(
                    reply_text,
                    str(reply_lang),
                    output_codec=AudioCodec.WAV_24K_16.value,
                    session_id=rec.session_id,
                    template_id=resolved_context.get("template_id"),
                    companion_category=resolved_context.get("companion_category"),
                    language_label=final_llm.metadata.get("language") if final_llm else None,
                ):
                    yield GatewayEvent(synthesis_chunk=synth_chunk)
            except (TTSValidationError, TTSNotConfiguredError, TTSModelLoadError, TTSSynthesisError) as tts_err:
                # Non-fatal TTS failure: preserve transcript & ASTERIA AI reply text
                yield GatewayEvent(error=f"TTS unavailable: {tts_err}")

        with self._lock:
            rec.turn_count += 1
            eot_sig = self._emit_transition(rec, TurnState.END_OF_TURN, t0)
            rec.state = TurnState.IDLE
        yield GatewayEvent(turn_signal=eot_sig)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            self._evict_stale_locked()
            active_sessions = len(self._sessions)
        whisper_cfg = config.get_whisper_config()
        indicf5_cfg = config.get_indicf5_config()
        remote_stt = config.get_remote_stt_worker_config()
        remote_tts = config.get_remote_tts_worker_config()
        remote_voice = config.get_remote_voice_worker_config()
        return {
            "protocol": VANI_PROTOCOL_VERSION,
            "free_only_mode": config.is_free_only_mode(),
            "sarvam_blocked": True,
            "paid_providers_blocked": True,
            "asteria_sole_brain_owner": True,
            "active_sessions": active_sessions,
            "adapters": {
                "stt": self._stt.backend_name,
                "llm": "ASTERIA ConversationService (PersonalityEngine + MemoryService + FallbackManager)",
                "tts": self._tts.backend_name,
            },
            "capabilities": {
                "code_switch_detection": True,
                "code_switch_profiles": ["ta-en"],
                "turn_state_machine": True,
                "barge_in_interrupt": True,
                "remote_voice_worker_configured": bool(
                    (remote_voice["configured"] and remote_voice["valid"])
                    or (remote_stt["configured"] and remote_stt["valid"])
                    or (remote_tts["configured"] and remote_tts["valid"])
                ),
                "remote_stt_configured": bool(remote_stt["configured"] and remote_stt["valid"]),
                "remote_tts_configured": bool(remote_tts["configured"] and remote_tts["valid"]),
                "whisper_configured": whisper_cfg["configured"],
                "indicf5_configured": indicf5_cfg["configured"],
            },
        }


_vani_orchestrator = AsteriaVaniOrchestrator()


def get_vani_orchestrator() -> AsteriaVaniOrchestrator:
    return _vani_orchestrator

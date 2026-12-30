"""
ASTERIA — Phase 2.1: Faster-Whisper Speech-to-Text Foundation Service
Modular, lazy-loading multilingual STT adapter built around SYSTRAN/faster-whisper.

Key design guarantees:
- Lazy initialization: never imports faster_whisper or loads weights at module import or FastAPI startup.
- Zero automatic downloads by default: missing WHISPER_MODEL / WHISPER_MODEL_PATH fails with a structured
  configuration error, and local_files_only defaults to True unless WHISPER_ALLOW_DOWNLOAD=true.
- Multilingual preservation: retains original Tamil Unicode, English, and Romanized Tamil (Thanglish) tokens
  from faster-whisper without forced translation or lossy custom transliteration.
"""

import logging
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from services import config

logger = logging.getLogger("asteria.stt")

MIN_AUDIO_BYTES = 64
MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB audio upload cap

ALLOWED_AUDIO_MIME_TYPES = frozenset(
    {
        "audio/wav",
        "audio/wave",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp3",
        "audio/webm",
        "audio/ogg",
        "audio/mp4",
        "audio/m4a",
        "audio/x-m4a",
        "audio/flac",
        "audio/aac",
    }
)

_EXT_BY_MIME = {
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/flac": "flac",
    "audio/aac": "aac",
}

_MIME_BY_EXT = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "m4a": "audio/m4a",
    "mp4": "audio/mp4",
    "flac": "audio/flac",
    "aac": "audio/aac",
}


class AudioValidationError(ValueError):
    """Raised when uploaded audio violates emptiness, byte limit, or MIME/format rules."""

    def __init__(self, message: str, status_code: int = 400, code: str = "invalid_audio"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class SpeechModelNotConfiguredError(RuntimeError):
    """Raised when neither WHISPER_MODEL nor WHISPER_MODEL_PATH is validly configured."""

    def __init__(self, message: str, code: str = "model_not_configured"):
        super().__init__(message)
        self.status_code = 503
        self.code = code


class SpeechModelLoadError(RuntimeError):
    """Raised when faster-whisper cannot be imported or the configured model fails to initialize."""

    def __init__(self, message: str, code: str = "model_load_failed"):
        super().__init__(message)
        self.status_code = 503
        self.code = code


class SpeechTranscriptionError(RuntimeError):
    """Raised when inference fails at runtime or produces unusable output."""

    def __init__(self, message: str, status_code: int = 502, code: str = "transcription_failed"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def normalize_audio_mime(raw_mime: Optional[str]) -> str:
    """Strips codec/charset parameters from a MIME content-type header."""
    return str(raw_mime or "").split(";", 1)[0].strip().lower()


def _extract_safe_extension(filename: Optional[str]) -> str:
    if not filename:
        return ""
    suffix = Path(str(filename).strip()).suffix.lower().lstrip(".")
    return suffix if suffix.isalnum() else ""


def validate_audio_input(
    audio_bytes: bytes,
    mime_type: Optional[str] = None,
    filename: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Validates non-empty audio size bounds and safe audio container/MIME format.
    Returns (canonical_mime, canonical_extension).
    """
    if not audio_bytes or len(audio_bytes) == 0:
        raise AudioValidationError("Audio upload is empty.", status_code=400, code="empty_audio")

    if len(audio_bytes) < MIN_AUDIO_BYTES:
        raise AudioValidationError(
            "Audio clip is too short or corrupted to transcribe.",
            status_code=400,
            code="audio_too_short",
        )

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise AudioValidationError(
            f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
            status_code=413,
            code="audio_too_large",
        )

    clean_mime = normalize_audio_mime(mime_type)
    ext = _extract_safe_extension(filename)

    if clean_mime in ALLOWED_AUDIO_MIME_TYPES:
        return clean_mime, _EXT_BY_MIME[clean_mime]

    if clean_mime in ("", "application/octet-stream") and ext in _MIME_BY_EXT:
        return _MIME_BY_EXT[ext], ext

    raise AudioValidationError(
        f"Unsupported audio format '{clean_mime or ext or 'unknown'}'. Supported formats: WAV, MP3, WebM, OGG, M4A, FLAC, AAC.",
        status_code=415,
        code="unsupported_audio_type",
    )


def normalize_transcript_text(raw_text: str) -> str:
    """
    Normalizes spacing only while preserving Tamil Unicode script, English technical words,
    and Romanized Tamil (Thanglish) tokens verbatim without translation or transliteration.
    """
    text = str(raw_text or "").strip()
    if not text:
        return ""
    return re.sub(r"[ \t\r\n]+", " ", text).strip()


def _optional_round(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN guard
        return None
    return round(num, digits)


def format_language_metadata(info: Any, requested_language: Optional[str] = None) -> Tuple[str, Optional[float]]:
    """Extracts detected/used language code and clamped probability from faster-whisper info."""
    raw_lang = getattr(info, "language", None) if info is not None else None
    clean_lang = str(raw_lang or requested_language or "unknown").strip().lower() or "unknown"

    prob = _optional_round(getattr(info, "language_probability", None) if info is not None else None, digits=4)
    if prob is not None:
        prob = max(0.0, min(1.0, prob))
    return clean_lang, prob


def _default_whisper_model_factory(
    model_source: str,
    device: str,
    compute_type: str,
    local_files_only: bool,
) -> Any:
    """Imports faster_whisper lazily only when real model initialization is requested."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SpeechModelLoadError(
            "faster-whisper runtime package is not installed on this host.",
            code="dependency_unavailable",
        ) from exc

    return WhisperModel(
        model_source,
        device=device,
        compute_type=compute_type,
        local_files_only=local_files_only,
    )


class FasterWhisperSpeechRecognizer:
    """
    Thread-safe, lazy-loading SYSTRAN/faster-whisper speech recognition service.
    Model initialization never runs at import or FastAPI startup.
    """

    def __init__(
        self,
        model_factory: Optional[Callable[..., Any]] = None,
        config_provider: Callable[[], Dict[str, Any]] = config.get_whisper_config,
        remote_config_provider: Callable[[], Dict[str, Any]] = config.get_remote_stt_worker_config,
    ) -> None:
        self._lock = threading.Lock()
        self._model_factory = model_factory or _default_whisper_model_factory
        self._config_provider = config_provider
        self._remote_config_provider = remote_config_provider
        self._model: Any = None
        self._loaded_signature: Optional[Tuple[Any, ...]] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        """Clears cached model handle cleanly (primarily for isolated unit tests)."""
        with self._lock:
            self._model = None
            self._loaded_signature = None

    def _validate_and_resolve_config(self) -> Dict[str, Any]:
        cfg = self._config_provider()
        if not cfg.get("configured"):
            raise SpeechModelNotConfiguredError(
                "Speech recognition model is not configured. Set WHISPER_MODEL (e.g. 'small') or WHISPER_MODEL_PATH.",
                code="model_not_configured",
            )
        if cfg.get("error"):
            raise SpeechModelNotConfiguredError(str(cfg["error"]), code="invalid_model_config")

        model_path = cfg.get("model_path") or ""
        if model_path and not Path(model_path).exists():
            raise SpeechModelLoadError(
                "Configured local Whisper model path does not exist on this host.",
                code="model_path_missing",
            )
        return cfg

    def _ensure_model_loaded(self) -> Tuple[Any, Dict[str, Any]]:
        cfg = self._validate_and_resolve_config()
        sig = (
            cfg["model_source"],
            cfg["device"],
            cfg["compute_type"],
            bool(cfg.get("local_files_only", True)),
        )

        with self._lock:
            if self._model is not None and self._loaded_signature == sig:
                return self._model, cfg

            try:
                model = self._model_factory(
                    cfg["model_source"],
                    device=cfg["device"],
                    compute_type=cfg["compute_type"],
                    local_files_only=bool(cfg.get("local_files_only", True)),
                )
            except (SpeechModelNotConfiguredError, SpeechModelLoadError):
                raise
            except Exception as exc:
                logger.warning(
                    "Whisper model initialization failed (%s)",
                    type(exc).__name__,
                )
                raise SpeechModelLoadError(
                    "Failed to load faster-whisper speech recognition model.",
                    code="model_load_failed",
                ) from exc

            if model is None:
                raise SpeechModelLoadError(
                    "Speech recognition engine returned no model instance.",
                    code="model_load_failed",
                )

            self._model = model
            self._loaded_signature = sig
            return self._model, cfg

    def _transcribe_via_remote_worker(
        self,
        remote_cfg: Dict[str, Any],
        audio_bytes: bytes,
        clean_mime: str,
        ext: str,
        explicit_lang: Optional[str],
    ) -> Dict[str, Any]:
        if not remote_cfg.get("valid") or not remote_cfg.get("url"):
            raise SpeechModelNotConfiguredError(
                remote_cfg.get("error") or "Configured REMOTE_VOICE_URL is invalid.",
                code="invalid_remote_voice_url",
            )

        endpoint = f"{remote_cfg['url']}/voice/transcribe"
        headers: Dict[str, str] = {}
        token = str(remote_cfg.get("token") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        data_fields: Dict[str, str] = {}
        if explicit_lang:
            data_fields["language"] = explicit_lang

        timeout = (10.0, float(remote_cfg.get("timeout_seconds") or 120.0))
        t0 = time.monotonic()
        try:
            resp = requests.post(
                endpoint,
                headers=headers,
                files={"audio": (f"voice_input.{ext}", audio_bytes, clean_mime)},
                data=data_fields,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.Timeout as exc:
            raise SpeechTranscriptionError(
                "Remote cloud STT worker timed out while transcribing audio.",
                status_code=504,
                code="remote_stt_timeout",
            ) from exc
        except requests.RequestException as exc:
            logger.warning("Remote voice STT connection error (%s)", type(exc).__name__)
            raise SpeechTranscriptionError(
                "Unable to reach remote cloud STT worker.",
                status_code=503,
                code="remote_stt_unreachable",
            ) from exc

        if 300 <= resp.status_code < 400:
            raise SpeechTranscriptionError(
                "Remote cloud STT worker returned an unsafe redirect.",
                status_code=502,
                code="remote_stt_redirect_blocked",
            )

        try:
            payload = resp.json()
        except ValueError:
            payload = None

        if resp.status_code != 200 or not isinstance(payload, dict) or payload.get("success") is False:
            if resp.status_code in (401, 403):
                raise SpeechModelLoadError(
                    "Remote cloud voice worker rejected authentication token.",
                    code="remote_stt_auth_failed",
                )
            if resp.status_code in (400, 413, 415):
                raise AudioValidationError(
                    "Remote cloud STT worker rejected the audio upload.",
                    status_code=resp.status_code,
                    code="remote_audio_rejected",
                )
            raise SpeechTranscriptionError(
                f"Remote cloud STT worker failed (HTTP {resp.status_code}).",
                status_code=503 if resp.status_code >= 500 else 502,
                code="remote_stt_failed",
            )

        return {
            "text": normalize_transcript_text(payload.get("text", "")),
            "language": str(payload.get("language") or explicit_lang or "unknown").strip().lower(),
            "language_probability": _optional_round(payload.get("language_probability"), 4),
            "segments": payload.get("segments") if isinstance(payload.get("segments"), list) else [],
            "processing_time": _optional_round(payload.get("processing_time"), 4)
            or round(max(0.0, time.monotonic() - t0), 4),
        }

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        mime_type: Optional[str] = None,
        filename: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Validates audio bytes, routes to REMOTE_VOICE_URL if configured, or lazily initializes
        the local WhisperModel, transcribes the temporary audio file, and returns normalized output.
        """
        clean_mime, ext = validate_audio_input(audio_bytes, mime_type=mime_type, filename=filename)
        remote_cfg = self._remote_config_provider()
        if remote_cfg.get("configured"):
            explicit_lang = config.normalize_whisper_language(language) if language is not None else None
            return self._transcribe_via_remote_worker(remote_cfg, audio_bytes, clean_mime, ext, explicit_lang)

        model, cfg = self._ensure_model_loaded()

        explicit_lang = config.normalize_whisper_language(language) if language is not None else cfg.get("language")

        tmp_path: Optional[str] = None
        t0 = time.monotonic()
        try:
            with tempfile.NamedTemporaryFile(prefix="asteria_stt_", suffix=f".{ext}", delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name

            raw_result = model.transcribe(
                tmp_path,
                language=explicit_lang,
                beam_size=5,
                condition_on_previous_text=True,
            )
            if not isinstance(raw_result, tuple) or len(raw_result) != 2:
                raise SpeechTranscriptionError(
                    "Unexpected response format from faster-whisper transcription engine.",
                    status_code=502,
                    code="invalid_engine_output",
                )
            segments_iter, info = raw_result

            segments_out: List[Dict[str, Any]] = []
            text_parts: List[str] = []
            for idx, seg in enumerate(segments_iter or []):
                seg_text = normalize_transcript_text(getattr(seg, "text", ""))
                if not seg_text:
                    continue
                text_parts.append(seg_text)
                seg_item: Dict[str, Any] = {
                    "id": int(getattr(seg, "id", idx) if getattr(seg, "id", None) is not None else idx),
                    "start": _optional_round(getattr(seg, "start", 0.0), 3) or 0.0,
                    "end": _optional_round(getattr(seg, "end", 0.0), 3) or 0.0,
                    "text": seg_text,
                }
                avg_lp = _optional_round(getattr(seg, "avg_logprob", None), 4)
                if avg_lp is not None:
                    seg_item["avg_logprob"] = avg_lp
                no_sp = _optional_round(getattr(seg, "no_speech_prob", None), 4)
                if no_sp is not None:
                    seg_item["no_speech_prob"] = no_sp
                segments_out.append(seg_item)

            combined_text = normalize_transcript_text(" ".join(text_parts))
            detected_lang, lang_prob = format_language_metadata(info, requested_language=explicit_lang)
            processing_time = round(max(0.0, time.monotonic() - t0), 4)

            return {
                "text": combined_text,
                "language": detected_lang,
                "language_probability": lang_prob,
                "segments": segments_out,
                "processing_time": processing_time,
            }
        except (SpeechModelNotConfiguredError, SpeechModelLoadError, SpeechTranscriptionError, AudioValidationError):
            raise
        except Exception as exc:
            logger.warning("Whisper transcription failed (%s)", type(exc).__name__)
            raise SpeechTranscriptionError(
                "Speech transcription failed while processing audio.",
                status_code=502,
                code="transcription_failed",
            ) from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


_DEFAULT_RECOGNIZER: Optional[FasterWhisperSpeechRecognizer] = None
_DEFAULT_LOCK = threading.Lock()


def get_speech_recognizer() -> FasterWhisperSpeechRecognizer:
    """Returns process-wide lazy-initializing speech recognizer singleton (zero weights loaded until call)."""
    global _DEFAULT_RECOGNIZER
    if _DEFAULT_RECOGNIZER is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_RECOGNIZER is None:
                _DEFAULT_RECOGNIZER = FasterWhisperSpeechRecognizer()
    return _DEFAULT_RECOGNIZER

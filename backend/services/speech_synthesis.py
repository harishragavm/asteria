"""
ASTERIA — Speech Synthesis Adapter (AI4Bharat/IndicF5 Integration)
Modular, lazy-loading Text-to-Speech adapter built around AI4Bharat/IndicF5
(MIT-licensed F5-TTS flow-matching model supporting Tamil and 10 other Indian languages).

Design guarantees:
- Lazy initialization: never imports torch/transformers or loads ~0.4B weights at FastAPI startup.
- Zero automatic downloads by default: local_files_only defaults to True unless INDICF5_ALLOW_DOWNLOAD=true.
- Voice identity alignment: resolves companion-specific reference prompts safely from server configuration
  using ASTERIA's existing immutable CompanionVoiceProfile (`voice_id`) when available.
- Honest language scope: IndicF5 officially documents 11 Indian languages (including Tamil); English/Thanglish
  playback quality is not guaranteed without verification on a suitable cloud/GPU host.
"""

import io
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
import wave

import numpy as np
import requests

from services import config
from services.companion_templates import resolve_companion_voice_profile

logger = logging.getLogger("asteria.tts")

INDICF5_SAMPLE_RATE = 24000
MAX_TTS_TEXT_CHARS = 2000

# Languages explicitly documented on AI4Bharat/IndicF5 model card
INDICF5_DOCUMENTED_LANGUAGES = frozenset(
    {
        "ta",
        "tamil",
        "hi",
        "hindi",
        "bn",
        "bengali",
        "te",
        "telugu",
        "mr",
        "marathi",
        "kn",
        "kannada",
        "ml",
        "malayalam",
        "gu",
        "gujarati",
        "pa",
        "punjabi",
        "or",
        "odia",
        "as",
        "assamese",
    }
)


class TTSValidationError(ValueError):
    """Raised when synthesis text or voice options fail input validation."""

    def __init__(self, message: str, status_code: int = 400, code: str = "invalid_tts_request"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class TTSNotConfiguredError(RuntimeError):
    """Raised when IndicF5 model or reference prompt audio/text is unconfigured."""

    def __init__(self, message: str, code: str = "tts_not_configured"):
        super().__init__(message)
        self.status_code = 503
        self.code = code


class TTSModelLoadError(RuntimeError):
    """Raised when torch/transformers/IndicF5 runtime cannot load on this host."""

    def __init__(self, message: str, code: str = "tts_model_load_failed"):
        super().__init__(message)
        self.status_code = 503
        self.code = code


class TTSSynthesisError(RuntimeError):
    """Raised when audio waveform synthesis fails or returns invalid output."""

    def __init__(self, message: str, status_code: int = 502, code: str = "tts_synthesis_failed"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def validate_tts_text(raw_text: Optional[str]) -> str:
    """Validates non-empty bounded text input for synthesis."""
    text = str(raw_text or "").strip()
    if not text:
        raise TTSValidationError("Text is required for speech synthesis.", status_code=400, code="empty_tts_text")
    if len(text) > MAX_TTS_TEXT_CHARS:
        raise TTSValidationError(
            f"Text exceeds maximum speech synthesis length of {MAX_TTS_TEXT_CHARS} characters.",
            status_code=400,
            code="tts_text_too_long",
        )
    return text


def encode_pcm_audio_to_wav(audio_samples: Any, sample_rate: int = INDICF5_SAMPLE_RATE) -> bytes:
    """
    Normalizes IndicF5 output waveform array into standard 16-bit PCM mono WAV bytes (24 kHz).
    Uses NumPy + Python stdlib `wave` so serialization stays lightweight without extra C dependencies.
    """
    if audio_samples is None:
        raise TTSSynthesisError("Speech synthesis engine returned empty audio.", code="empty_audio_output")

    arr = np.asarray(audio_samples)
    if arr.size == 0:
        raise TTSSynthesisError("Speech synthesis engine produced zero samples.", code="empty_audio_output")

    # Flatten multi-dimensional channel tensors if needed (take first channel if 2D)
    if arr.ndim > 1:
        arr = arr.reshape(-1, arr.shape[-1])[:, 0] if arr.shape[-1] <= 2 else arr.reshape(-1)
    else:
        arr = arr.reshape(-1)

    if np.issubdtype(arr.dtype, np.integer):
        pcm16 = np.clip(arr, -32768, 32767).astype(np.int16)
    else:
        float_arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        peak = float(np.max(np.abs(float_arr))) if float_arr.size else 0.0
        if peak > 1.0:
            float_arr = float_arr / peak
        pcm16 = np.clip(float_arr * 32767.0, -32768, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def resolve_voice_reference_prompt(
    voice_profile: Dict[str, Any],
    indicf5_cfg: Dict[str, Any],
) -> Tuple[str, str]:
    """
    Resolves a verified reference prompt WAV and exact verbatim reference transcript required by IndicF5.
    Prefers companion-specific prompt pairs in `INDICF5_PROMPTS_DIR/<voice_id>.{wav,txt}` if present,
    falling back cleanly to configured server-side `INDICF5_REF_AUDIO_PATH` and `INDICF5_REF_TEXT`.
    Never accepts raw client paths.
    """
    voice_id = str(voice_profile.get("voice_id") or "asteria_default_companion").strip()
    prompts_dir_raw = str(indicf5_cfg.get("prompts_dir") or "").strip()

    if prompts_dir_raw:
        prompts_dir = Path(prompts_dir_raw)
        if prompts_dir.is_dir():
            safe_stem = "".join(ch for ch in voice_id if ch.isalnum() or ch in ("_", "-"))
            candidate_wav = prompts_dir / f"{safe_stem}.wav"
            candidate_txt = prompts_dir / f"{safe_stem}.txt"
            if candidate_wav.is_file() and candidate_txt.is_file():
                ref_text = candidate_txt.read_text(encoding="utf-8").strip()
                if ref_text:
                    return str(candidate_wav), ref_text

    ref_audio = str(indicf5_cfg.get("ref_audio_path") or "").strip()
    ref_text = str(indicf5_cfg.get("ref_text") or "").strip()
    if not ref_audio or not ref_text:
        raise TTSNotConfiguredError(
            "IndicF5 reference audio prompt (INDICF5_REF_AUDIO_PATH) and reference transcript (INDICF5_REF_TEXT) are required.",
            code="missing_reference_prompt",
        )
    if not Path(ref_audio).is_file():
        raise TTSModelLoadError(
            "Configured IndicF5 reference prompt audio file was not found on this host.",
            code="reference_prompt_missing",
        )
    return ref_audio, ref_text


def _default_indicf5_model_factory(
    model_source: str,
    device: str,
    local_files_only: bool,
) -> Any:
    """Lazily imports torch + transformers and instantiates AI4Bharat/IndicF5."""
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TTSModelLoadError(
            "IndicF5 runtime dependencies (torch / transformers) are not installed on this host.",
            code="dependency_unavailable",
        ) from exc

    model = AutoModel.from_pretrained(
        model_source,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    target_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    if hasattr(model, "to"):
        model = model.to(target_device)
    return model


class IndicF5SpeechSynthesizer:
    """
    Thread-safe, lazy-loading AI4Bharat/IndicF5 speech synthesis service.
    Model initialization never runs at import or FastAPI startup.
    """

    def __init__(
        self,
        model_factory: Optional[Callable[..., Any]] = None,
        config_provider: Callable[[], Dict[str, Any]] = config.get_indicf5_config,
        remote_config_provider: Callable[[], Dict[str, Any]] = config.get_remote_tts_worker_config,
    ) -> None:
        self._lock = threading.Lock()
        self._model_factory = model_factory or _default_indicf5_model_factory
        self._config_provider = config_provider
        self._remote_config_provider = remote_config_provider
        self._model: Any = None
        self._loaded_signature: Optional[Tuple[Any, ...]] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        """Clears cached model handle cleanly for isolated unit tests."""
        with self._lock:
            self._model = None
            self._loaded_signature = None

    def _validate_and_resolve_config(self) -> Dict[str, Any]:
        cfg = self._config_provider()
        if not cfg.get("configured"):
            raise TTSNotConfiguredError(
                "IndicF5 TTS model is not configured. Set INDICF5_MODEL (e.g. 'ai4bharat/IndicF5') or INDICF5_MODEL_PATH.",
                code="tts_not_configured",
            )
        if cfg.get("error"):
            raise TTSNotConfiguredError(str(cfg["error"]), code="invalid_tts_config")

        model_path = str(cfg.get("model_path") or "").strip()
        if model_path and not Path(model_path).exists():
            raise TTSModelLoadError(
                "Configured local IndicF5 model path does not exist on this host.",
                code="tts_model_path_missing",
            )
        return cfg

    def _ensure_model_loaded(self) -> Tuple[Any, Dict[str, Any]]:
        cfg = self._validate_and_resolve_config()
        sig = (
            cfg["model_source"],
            cfg["device"],
            bool(cfg.get("local_files_only", True)),
        )

        with self._lock:
            if self._model is not None and self._loaded_signature == sig:
                return self._model, cfg

            try:
                model = self._model_factory(
                    cfg["model_source"],
                    device=cfg["device"],
                    local_files_only=bool(cfg.get("local_files_only", True)),
                )
            except (TTSNotConfiguredError, TTSModelLoadError):
                raise
            except Exception as exc:
                logger.warning("IndicF5 model initialization failed (%s)", type(exc).__name__)
                raise TTSModelLoadError(
                    "Failed to initialize AI4Bharat IndicF5 TTS model.",
                    code="tts_model_load_failed",
                ) from exc

            if model is None:
                raise TTSModelLoadError(
                    "IndicF5 runtime returned no model instance.",
                    code="tts_model_load_failed",
                )

            self._model = model
            self._loaded_signature = sig
            return self._model, cfg

    def _synthesize_via_remote_worker(
        self,
        remote_cfg: Dict[str, Any],
        clean_text: str,
        voice_profile: Dict[str, Any],
        template_id: Optional[str],
        companion_category: Optional[str],
        language: Optional[str],
    ) -> Dict[str, Any]:
        if not remote_cfg.get("valid") or not remote_cfg.get("url"):
            raise TTSNotConfiguredError(
                remote_cfg.get("error") or "Configured REMOTE_VOICE_URL is invalid.",
                code="invalid_remote_voice_url",
            )

        endpoint = f"{remote_cfg['url']}/voice/synthesize"
        headers: Dict[str, str] = {"Content-Type": "application/json", "Accept": "audio/wav, application/json"}
        token = str(remote_cfg.get("token") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        body: Dict[str, Any] = {
            "text": clean_text,
            "voice_id": voice_profile["voice_id"],
        }
        if template_id:
            body["template_id"] = template_id
        if companion_category:
            body["companion_category"] = companion_category
        if language:
            body["language"] = language

        timeout = (10.0, float(remote_cfg.get("timeout_seconds") or 120.0))
        max_wav_bytes = 25 * 1024 * 1024
        t0 = time.monotonic()
        try:
            resp = requests.post(
                endpoint,
                headers=headers,
                json=body,
                timeout=timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.Timeout as exc:
            raise TTSSynthesisError(
                "Remote cloud IndicF5 worker timed out while generating speech.",
                status_code=504,
                code="remote_tts_timeout",
            ) from exc
        except requests.RequestException as exc:
            logger.warning("Remote voice TTS connection error (%s)", type(exc).__name__)
            raise TTSSynthesisError(
                "Unable to reach remote cloud IndicF5 worker.",
                status_code=503,
                code="remote_tts_unreachable",
            ) from exc

        try:
            if 300 <= resp.status_code < 400:
                raise TTSSynthesisError(
                    "Remote cloud IndicF5 worker returned an unsafe redirect.",
                    status_code=502,
                    code="remote_tts_redirect_blocked",
                )

            if resp.status_code != 200:
                if resp.status_code in (401, 403):
                    raise TTSModelLoadError(
                        "Remote cloud voice worker rejected authentication token.",
                        code="remote_tts_auth_failed",
                    )
                raise TTSSynthesisError(
                    f"Remote cloud IndicF5 worker failed (HTTP {resp.status_code}).",
                    status_code=503 if resp.status_code >= 500 else 502,
                    code="remote_tts_failed",
                )

            chunks = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_wav_bytes:
                    raise TTSSynthesisError(
                        "Remote cloud TTS audio response exceeded maximum 25 MB limit.",
                        status_code=502,
                        code="remote_tts_oversized",
                    )
                chunks.append(chunk)
            wav_bytes = b"".join(chunks)
        finally:
            resp.close()

        if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
            raise TTSSynthesisError(
                "Remote cloud voice worker returned invalid WAV audio data.",
                status_code=502,
                code="invalid_remote_wav",
            )

        clean_lang = str(language or "").strip().lower()
        sample_rate_hdr = resp.headers.get("X-Sample-Rate")
        sample_rate = int(sample_rate_hdr) if (sample_rate_hdr and sample_rate_hdr.isdigit()) else INDICF5_SAMPLE_RATE
        language_note = resp.headers.get("X-Language-Support") or (
            "official_indic_language"
            if (not clean_lang or clean_lang in INDICF5_DOCUMENTED_LANGUAGES)
            else "unverified_language_for_indicf5"
        )
        return {
            "wav_bytes": wav_bytes,
            "sample_rate": sample_rate,
            "mime_type": "audio/wav",
            "voice_id": voice_profile["voice_id"],
            "processing_time": round(max(0.0, time.monotonic() - t0), 4),
            "language_note": language_note,
        }

    def synthesize(
        self,
        text: str,
        template_id: Optional[str] = None,
        companion_category: Optional[str] = None,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Synthesizes WAV audio (24 kHz) from finalized AI text via REMOTE_VOICE_URL when configured,
        or local lazy-loaded AI4Bharat/IndicF5 using ASTERIA's immutable voice_profile metadata.
        """
        clean_text = validate_tts_text(text)
        voice_profile = resolve_companion_voice_profile(
            template_id=template_id,
            companion_category=companion_category,
        )

        remote_cfg = self._remote_config_provider()
        if remote_cfg.get("configured"):
            return self._synthesize_via_remote_worker(
                remote_cfg,
                clean_text,
                voice_profile,
                template_id,
                companion_category,
                language,
            )

        cfg = self._validate_and_resolve_config()
        ref_audio_path, ref_text = resolve_voice_reference_prompt(voice_profile, cfg)
        model, _ = self._ensure_model_loaded()

        t0 = time.monotonic()
        try:
            raw_audio = model(
                clean_text,
                ref_audio_path=ref_audio_path,
                ref_text=ref_text,
            )
            wav_bytes = encode_pcm_audio_to_wav(raw_audio, sample_rate=INDICF5_SAMPLE_RATE)
        except (TTSValidationError, TTSNotConfiguredError, TTSModelLoadError, TTSSynthesisError):
            raise
        except Exception as exc:
            logger.warning("IndicF5 synthesis failed (%s)", type(exc).__name__)
            raise TTSSynthesisError(
                "Speech generation failed while synthesizing audio.",
                code="tts_synthesis_failed",
            ) from exc

        processing_time = round(max(0.0, time.monotonic() - t0), 4)
        clean_lang = str(language or "").strip().lower()
        language_note = (
            "official_indic_language"
            if (not clean_lang or clean_lang in INDICF5_DOCUMENTED_LANGUAGES)
            else "unverified_language_for_indicf5"
        )

        return {
            "wav_bytes": wav_bytes,
            "sample_rate": INDICF5_SAMPLE_RATE,
            "mime_type": "audio/wav",
            "voice_id": voice_profile["voice_id"],
            "processing_time": processing_time,
            "language_note": language_note,
        }


_DEFAULT_SYNTHESIZER: Optional[IndicF5SpeechSynthesizer] = None
_DEFAULT_LOCK = threading.Lock()


def get_speech_synthesizer() -> IndicF5SpeechSynthesizer:
    """Returns process-wide lazy-initializing IndicF5 speech synthesizer singleton."""
    global _DEFAULT_SYNTHESIZER
    if _DEFAULT_SYNTHESIZER is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_SYNTHESIZER is None:
                _DEFAULT_SYNTHESIZER = IndicF5SpeechSynthesizer()
    return _DEFAULT_SYNTHESIZER

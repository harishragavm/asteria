"""
ASTERIA — Phase D.3.2 / D.3.3 / D.3.4: Rigging Service & Remote-First Adapter
Clean service boundary for remote-first and optional local Blender 3D rigging.

Priority order:
1. Existing already-rigged GLB: reuse immediately after strict inspection.
2. Configured remote rigging worker (REMOTE_RIG_INFERENCE_URL + REMOTE_RIG_INFERENCE_TOKEN).
3. Local Blender subprocess only when explicitly configured and available.
4. Safe static GLB fallback preserving original bytes on all failures.

Worker HTTP Contract (asteria.rig.v1):
- Endpoint: POST {REMOTE_RIG_INFERENCE_URL} (no redirects allowed)
- Auth Headers: Authorization: Bearer <token> and X-Asteria-Worker-Token: <token>
- Request (multipart/form-data):
    file: mesh=@input.glb (model/gltf-binary, <= 50 MB)
    fields: protocol_version, category, style, rig_target, output_format, max_faces, [landmarks_json]
    (strictly non-PII; no user images, emails, IDs, or personal data)
- Response (HTTP 200):
    Either binary GLB bytes (Content-Type: model/gltf-binary | application/octet-stream)
    OR JSON {"success": true, "glb_base64": "...", "rig_target": "...", "bone_count": int}
    (<= 64 MB, independently verified via inspect_glb_rig_capabilities() before acceptance)
- Error Response (HTTP >= 400):
    JSON {"success": false, "reason_code": "UNSUPPORTED_TOPOLOGY|RIG_FAILED|...", "error": "..."}
"""

from abc import ABC, abstractmethod
import base64
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, Optional

from services.config import get_env_var, get_rig_config, sanitize_sensitive_text
from services.universal_3d_engine import inspect_glb_rig_capabilities, validate_glb_geometry

logger = logging.getLogger("asteria.rig")

# Honest Rig Status Constants
RIG_STATUS_UNRIGGED = "unrigged"
RIG_STATUS_DISABLED = "rigging_disabled"
RIG_STATUS_UNSUPPORTED_TOPOLOGY = "unsupported_topology"
RIG_STATUS_BLENDER_NOT_FOUND = "blender_not_found"
RIG_STATUS_WORKER_OFFLINE = "worker_offline"
RIG_STATUS_TIMEOUT = "rig_timeout"
RIG_STATUS_FAILED = "rig_failed"
RIG_STATUS_RIGGED = "rigged"

# Canonical humanoid armature applies only to humanoid/stylized characters
HUMANOID_ELIGIBLE_CATEGORIES = frozenset({"human", "cartoon"})

BLENDER_AUTORIG_SCRIPT = Path(__file__).resolve().parent.parent / "workers" / "blender_autorig.py"
MAX_RIG_INPUT_BYTES = 50 * 1024 * 1024
MAX_RIG_OUTPUT_BYTES = 64 * 1024 * 1024

# Documented ASTERIA remote rigging worker protocol (Phase D.3.4)
REMOTE_RIG_WORKER_CONTRACT: Dict[str, Any] = {
    "protocol_version": "asteria.rig.v1",
    "method": "POST",
    "request_content_type": "multipart/form-data",
    "auth_headers": ["Authorization: Bearer <token>", "X-Asteria-Worker-Token: <token>"],
    "file_field": "mesh",
    "file_content_type": "model/gltf-binary",
    "metadata_fields": [
        "protocol_version",
        "category",
        "style",
        "rig_target",
        "output_format",
        "max_faces",
        "landmarks_json (optional sanitized numeric pose hints only)",
    ],
    "rig_target": "humanoid_apose_v1",
    "max_input_bytes": MAX_RIG_INPUT_BYTES,
    "max_output_bytes": MAX_RIG_OUTPUT_BYTES,
    "allow_redirects": False,
    "success_response_formats": [
        "Binary GLB stream (Content-Type: model/gltf-binary or application/octet-stream)",
        "JSON object with {'success': true, 'glb_base64': '<base64>'}",
    ],
    "error_response_format": "JSON object with {'success': false, 'reason_code': '...', 'error': '...'}",
}


class RigExecutionError(RuntimeError):
    """Structured error raised by a rigging adapter so callers receive honest failure classifications."""

    def __init__(self, message: str, reason_code: str = RIG_STATUS_FAILED):
        super().__init__(message)
        self.reason_code = reason_code


class RigBackendAdapter(ABC):
    """Abstract adapter interface for future Blender local or remote worker rigging backends."""

    adapter_id: str = "base"

    @abstractmethod
    def rig_glb(
        self,
        glb_bytes: bytes,
        character_name: str,
        category: str,
        style: str,
        landmarks: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 60.0,
    ) -> bytes:
        """Attempts to produce a rigged GLB from static input GLB bytes."""


def _resolve_blender_executable(configured_path: str) -> Optional[str]:
    clean = (configured_path or "").strip()
    if not clean:
        return None
    cand = Path(clean)
    if cand.is_file():
        return str(cand)
    return shutil.which(clean)


class BlenderSubprocessRigAdapter(RigBackendAdapter):
    """
    Executes backend/workers/blender_autorig.py inside an isolated headless Blender
    subprocess using a controlled temporary working directory and strict timeout.
    Never modifies original input assets and never uses shell=True.
    """

    adapter_id = "blender_local_subprocess"

    def __init__(self, blender_executable: str, script_path: Optional[Path] = None):
        self.blender_executable = (blender_executable or "").strip()
        self.script_path = Path(script_path) if script_path else BLENDER_AUTORIG_SCRIPT

    def rig_glb(
        self,
        glb_bytes: bytes,
        character_name: str,
        category: str,
        style: str,
        landmarks: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 60.0,
    ) -> bytes:
        exe = _resolve_blender_executable(self.blender_executable)
        if not exe:
            raise RigExecutionError("Configured Blender executable was not found.", reason_code=RIG_STATUS_BLENDER_NOT_FOUND)

        if not self.script_path.is_file():
            raise RigExecutionError("Blender auto-rigging worker script is missing.", reason_code=RIG_STATUS_FAILED)

        if len(glb_bytes) > MAX_RIG_INPUT_BYTES:
            raise RigExecutionError("Input GLB exceeds maximum 50MB rigging limit.", reason_code=RIG_STATUS_UNSUPPORTED_TOPOLOGY)

        safe_cat = "cartoon" if (category or "").strip().lower() == "cartoon" else "human"
        timeout = max(10.0, min(300.0, float(timeout_seconds)))

        with tempfile.TemporaryDirectory(prefix="asteria_rig_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str).resolve()
            in_glb = (tmp_dir / "input.glb").resolve()
            out_glb = (tmp_dir / "output_rigged.glb").resolve()
            status_json = (tmp_dir / "rig_status.json").resolve()

            # Ensure paths strictly stay inside temporary directory
            if in_glb.parent != tmp_dir or out_glb.parent != tmp_dir or status_json.parent != tmp_dir:
                raise RigExecutionError("Invalid temporary working path resolution.", reason_code=RIG_STATUS_FAILED)

            in_glb.write_bytes(glb_bytes)

            cmd = [
                exe,
                "--background",
                "--factory-startup",
                "--python",
                str(self.script_path),
                "--",
                "--input",
                str(in_glb),
                "--output",
                str(out_glb),
                "--status-json",
                str(status_json),
                "--category",
                safe_cat,
                "--max-faces",
                "15000",
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    shell=False,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise RigExecutionError("Blender executable could not be started.", reason_code=RIG_STATUS_BLENDER_NOT_FOUND) from exc
            except subprocess.TimeoutExpired as exc:
                raise RigExecutionError(
                    f"Blender rigging timed out after {int(timeout)}s.",
                    reason_code=RIG_STATUS_TIMEOUT,
                ) from exc

            worker_status: Dict[str, Any] = {}
            if status_json.is_file():
                try:
                    parsed = json.loads(status_json.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        worker_status = parsed
                except Exception:
                    worker_status = {}

            if proc.returncode != 0 or not worker_status.get("success", proc.returncode == 0):
                reason = str(worker_status.get("reason_code") or "")
                mapped_status = (
                    RIG_STATUS_UNSUPPORTED_TOPOLOGY
                    if reason == "UNSUPPORTED_TOPOLOGY"
                    else RIG_STATUS_FAILED
                )
                detail = worker_status.get("error") or (proc.stderr or proc.stdout or "").strip()[-240:]
                raise RigExecutionError(
                    sanitize_sensitive_text(f"Blender auto-rigging failed (exit {proc.returncode}): {detail}".strip()),
                    reason_code=mapped_status,
                )

            if not out_glb.is_file():
                raise RigExecutionError("Blender finished without creating output GLB.", reason_code=RIG_STATUS_FAILED)

            out_bytes = out_glb.read_bytes()
            if not out_bytes:
                raise RigExecutionError("Blender produced an empty output GLB.", reason_code=RIG_STATUS_FAILED)

            return out_bytes


_SAFE_LANDMARK_TOP_KEYS = frozenset(
    {
        "pose_type",
        "image_type",
        "aspect_ratio",
        "height_width_ratio",
        "keypoints",
        "body_landmarks",
        "proportions",
        "bbox",
    }
)


def _sanitize_landmark_value(value: Any, depth: int = 0) -> Any:
    """Recursively keeps only numeric/boolean geometry values and short safe enum tags (no PII/images)."""
    if depth > 4:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 5)
    if isinstance(value, str):
        clean = value.strip()
        if not clean or len(clean) > 40 or "://" in clean or "/" in clean or "\\" in clean or "@" in clean or "base64" in clean.lower():
            return None
        return clean
    if isinstance(value, (list, tuple)):
        out = []
        for item in value[:64]:
            san = _sanitize_landmark_value(item, depth + 1)
            if san is not None:
                out.append(san)
        return out
    if isinstance(value, dict):
        out_dict: Dict[str, Any] = {}
        for k, v in list(value.items())[:32]:
            key_str = str(k).strip()
            if not key_str or len(key_str) > 40 or any(tok in key_str.lower() for tok in ("image", "photo", "user", "email", "name", "token", "secret", "path")):
                continue
            san = _sanitize_landmark_value(v, depth + 1)
            if san is not None:
                out_dict[key_str] = san
        return out_dict
    return None


def _sanitize_landmarks_payload(landmarks: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(landmarks, dict) or not landmarks:
        return None
    cleaned: Dict[str, Any] = {}
    for k, v in landmarks.items():
        key_str = str(k).strip()
        if key_str not in _SAFE_LANDMARK_TOP_KEYS:
            continue
        san = _sanitize_landmark_value(v, depth=0)
        if san is not None:
            cleaned[key_str] = san
    return cleaned or None


def _read_bounded_response_bytes(resp: Any, max_bytes: int) -> bytes:
    headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
    content_len_hdr = headers_norm.get("content-length")
    if content_len_hdr is not None:
        try:
            if int(content_len_hdr.strip()) > max_bytes:
                raise RigExecutionError(
                    f"Remote rigging worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
                    reason_code=RIG_STATUS_FAILED,
                )
        except ValueError:
            pass

    import requests

    if isinstance(resp, requests.Response) or not isinstance(getattr(resp, "content", None), (bytes, bytearray)):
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
                    raise RigExecutionError(
                        f"Remote rigging worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
                        reason_code=RIG_STATUS_FAILED,
                    )
            if buf:
                return bytes(buf)

    raw = getattr(resp, "content", b"")
    if not isinstance(raw, (bytes, bytearray)):
        raise RigExecutionError("Remote rigging worker returned invalid non-binary payload.", reason_code=RIG_STATUS_FAILED)
    if len(raw) > max_bytes:
        raise RigExecutionError(
            f"Remote rigging worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit.",
            reason_code=RIG_STATUS_FAILED,
        )
    return bytes(raw)


class RemoteRigInferenceAdapter(RigBackendAdapter):
    """
    Authenticated HTTP client for an optional ASTERIA-compatible remote rigging worker
    (REMOTE_RIG_INFERENCE_URL + REMOTE_RIG_INFERENCE_TOKEN).
    """

    adapter_id = "remote_rig_worker"

    def __init__(
        self,
        endpoint_url: str,
        worker_token: Optional[str] = None,
        timeout_seconds: float = 60.0,
    ):
        self.endpoint_url = (endpoint_url or "").strip().rstrip("/")
        self.worker_token = (worker_token or "").strip() or None
        self.timeout_seconds = max(10.0, min(300.0, float(timeout_seconds)))

    def __repr__(self) -> str:
        return f"RemoteRigInferenceAdapter(endpoint_url={self.endpoint_url!r}, has_token={bool(self.worker_token)})"

    def build_auth_headers(self) -> Dict[str, str]:
        if not self.worker_token:
            raise RigExecutionError(
                "REMOTE_RIG_INFERENCE_TOKEN is required for authenticated remote rigging requests.",
                reason_code=RIG_STATUS_FAILED,
            )
        return {
            "Authorization": f"Bearer {self.worker_token}",
            "X-Asteria-Worker-Token": self.worker_token,
            "Accept": "model/gltf-binary, application/octet-stream, application/json",
        }

    def rig_glb(
        self,
        glb_bytes: bytes,
        character_name: str,
        category: str,
        style: str,
        landmarks: Optional[Dict[str, Any]] = None,
        timeout_seconds: float = 60.0,
    ) -> bytes:
        import requests

        low_url = self.endpoint_url.lower()
        if not (low_url.startswith("http://") or low_url.startswith("https://")):
            raise RigExecutionError(
                "REMOTE_RIG_INFERENCE_URL is misconfigured (must start with http:// or https://).",
                reason_code=RIG_STATUS_WORKER_OFFLINE,
            )

        if not glb_bytes:
            raise RigExecutionError("Cannot send empty GLB input to remote rigging worker.", reason_code=RIG_STATUS_FAILED)
        if len(glb_bytes) > MAX_RIG_INPUT_BYTES:
            raise RigExecutionError(
                f"Input GLB exceeds maximum {MAX_RIG_INPUT_BYTES // (1024 * 1024)}MB rigging limit.",
                reason_code=RIG_STATUS_UNSUPPORTED_TOPOLOGY,
            )

        headers = self.build_auth_headers()
        timeout = max(10.0, min(300.0, float(timeout_seconds or self.timeout_seconds)))
        safe_cat = "cartoon" if (category or "").strip().lower() == "cartoon" else "human"
        safe_style = (style or "stylized").strip().lower()[:32] or "stylized"

        form_data: Dict[str, str] = {
            "protocol_version": REMOTE_RIG_WORKER_CONTRACT["protocol_version"],
            "category": safe_cat,
            "style": safe_style,
            "rig_target": REMOTE_RIG_WORKER_CONTRACT["rig_target"],
            "output_format": "glb",
            "max_faces": "15000",
        }
        safe_landmarks = _sanitize_landmarks_payload(landmarks)
        if safe_landmarks:
            form_data["landmarks_json"] = json.dumps(safe_landmarks, separators=(",", ":"))

        files = [("mesh", ("input.glb", glb_bytes, "model/gltf-binary"))]

        resp = None
        try:
            resp = requests.post(
                self.endpoint_url,
                headers=headers,
                files=files,
                data=form_data,
                timeout=(min(5.0, timeout), timeout),
                allow_redirects=False,
                stream=True,
            )

            status = int(getattr(resp, "status_code", 0) or 0)
            if 300 <= status < 400:
                raise RigExecutionError(
                    "Remote rigging worker attempted an HTTP redirect, which is blocked for security.",
                    reason_code=RIG_STATUS_FAILED,
                )
            if status in (401, 403):
                raise RigExecutionError(
                    f"Remote rigging worker rejected authentication (HTTP {status}).",
                    reason_code=RIG_STATUS_FAILED,
                )
            if status == 402:
                raise RigExecutionError(
                    "Remote rigging worker reported payment required (blocked under free-only policy).",
                    reason_code=RIG_STATUS_FAILED,
                )
            if status >= 400 or status < 200:
                mapped_code = RIG_STATUS_UNSUPPORTED_TOPOLOGY if status == 422 else RIG_STATUS_FAILED
                detail = ""
                try:
                    raw_err = _read_bounded_response_bytes(resp, 64 * 1024)
                    parsed_err = json.loads(raw_err.decode("utf-8", errors="replace"))
                    if isinstance(parsed_err, dict):
                        if str(parsed_err.get("reason_code") or "").upper() == "UNSUPPORTED_TOPOLOGY":
                            mapped_code = RIG_STATUS_UNSUPPORTED_TOPOLOGY
                        detail = str(parsed_err.get("error") or parsed_err.get("detail") or "")[:180]
                except Exception:
                    try:
                        detail = str(getattr(resp, "text", "") or "")[:140]
                    except Exception:
                        detail = ""
                msg = f"Remote rigging worker failed (HTTP {status})"
                if detail:
                    msg = f"{msg}: {detail}"
                raise RigExecutionError(sanitize_sensitive_text(msg), reason_code=mapped_code)

            raw_bytes = _read_bounded_response_bytes(resp, MAX_RIG_OUTPUT_BYTES)
            if not raw_bytes:
                raise RigExecutionError("Remote rigging worker returned an empty response body.", reason_code=RIG_STATUS_FAILED)

            headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
            ctype = headers_norm.get("content-type", "").lower()

            if "application/json" in ctype or (not raw_bytes.startswith(b"glTF") and raw_bytes.lstrip().startswith(b"{")):
                try:
                    payload = json.loads(raw_bytes.decode("utf-8"))
                except Exception as jexc:
                    raise RigExecutionError(f"Remote rigging worker returned invalid JSON response: {jexc}", reason_code=RIG_STATUS_FAILED) from jexc

                if not isinstance(payload, dict):
                    raise RigExecutionError("Remote rigging worker JSON response must be an object.", reason_code=RIG_STATUS_FAILED)

                if payload.get("success") is False:
                    reason = str(payload.get("reason_code") or "").upper()
                    mapped_code = RIG_STATUS_UNSUPPORTED_TOPOLOGY if reason == "UNSUPPORTED_TOPOLOGY" else RIG_STATUS_FAILED
                    err_text = sanitize_sensitive_text(str(payload.get("error") or "Remote rigging worker reported failure.")[:200])
                    raise RigExecutionError(err_text, reason_code=mapped_code)

                b64_val = payload.get("glb_base64")
                if not isinstance(b64_val, str) or not b64_val.strip():
                    raise RigExecutionError("Remote rigging worker JSON response missing 'glb_base64'.", reason_code=RIG_STATUS_FAILED)
                if "base64," in b64_val:
                    b64_val = b64_val.split("base64,", 1)[1]
                try:
                    decoded = base64.b64decode(b64_val.strip(), validate=True)
                except Exception as bexc:
                    raise RigExecutionError("Remote rigging worker returned malformed base64 GLB payload.", reason_code=RIG_STATUS_FAILED) from bexc

                if not decoded:
                    raise RigExecutionError("Remote rigging worker decoded GLB payload is empty.", reason_code=RIG_STATUS_FAILED)
                if len(decoded) > MAX_RIG_OUTPUT_BYTES:
                    raise RigExecutionError(
                        f"Remote rigging worker decoded GLB exceeds maximum {MAX_RIG_OUTPUT_BYTES // (1024 * 1024)}MB limit.",
                        reason_code=RIG_STATUS_FAILED,
                    )
                return decoded

            return raw_bytes

        except RigExecutionError:
            raise
        except requests.Timeout as texc:
            raise RigExecutionError(
                f"Remote rigging worker timed out after {int(timeout)}s.",
                reason_code=RIG_STATUS_TIMEOUT,
            ) from texc
        except requests.ConnectionError as cexc:
            raise RigExecutionError(
                "Remote rigging worker is offline or unreachable.",
                reason_code=RIG_STATUS_WORKER_OFFLINE,
            ) from cexc
        except Exception as exc:
            raise RigExecutionError(
                sanitize_sensitive_text(f"Remote rigging request failed: {exc}"),
                reason_code=RIG_STATUS_FAILED,
            ) from exc
        finally:
            close_fn = getattr(resp, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


_RIG_BACKEND_ADAPTER: Optional[RigBackendAdapter] = None


def set_rig_backend_adapter(adapter: Optional[RigBackendAdapter]) -> None:
    """Allows isolated automated tests to inject a deterministic rig adapter without running Blender."""
    global _RIG_BACKEND_ADAPTER
    _RIG_BACKEND_ADAPTER = adapter


def inspect_rig_capabilities(glb_bytes: bytes) -> Dict[str, Any]:
    """Convenience wrapper delegating to the pure-Python GLB rig capability inspector."""
    return inspect_glb_rig_capabilities(glb_bytes)


def evaluate_rigging_readiness(
    category: Optional[str] = "human",
    is_fullbody: Optional[bool] = True,
) -> Dict[str, Any]:
    """
    Checks rigging eligibility and backend readiness without executing Blender or making network calls.
    """
    cfg = get_rig_config()
    clean_cat = (category or "human").strip().lower()

    if clean_cat not in HUMANOID_ELIGIBLE_CATEGORIES:
        return {
            "ready": False,
            "status": RIG_STATUS_UNSUPPORTED_TOPOLOGY,
            "reason": f"Category '{clean_cat}' is not eligible for humanoid rigging in this phase.",
            "rigging_enabled": cfg["rigging_enabled"],
        }

    if not cfg["rigging_enabled"]:
        return {
            "ready": False,
            "status": RIG_STATUS_DISABLED,
            "reason": "Optional 3D rigging is disabled (RIGGING_ENABLED=false).",
            "rigging_enabled": False,
        }

    if cfg["remote_worker_configured"]:
        if not cfg["remote_worker_valid"]:
            return {
                "ready": False,
                "status": RIG_STATUS_WORKER_OFFLINE,
                "reason": cfg["remote_url_error"] or "REMOTE_RIG_INFERENCE_URL is invalid.",
                "rigging_enabled": True,
            }
        if not cfg["has_remote_token"]:
            return {
                "ready": False,
                "status": RIG_STATUS_FAILED,
                "reason": "REMOTE_RIG_INFERENCE_TOKEN is required when REMOTE_RIG_INFERENCE_URL is configured.",
                "rigging_enabled": True,
            }
        return {
            "ready": True,
            "backend": "remote_rig_worker",
            "status": RIG_STATUS_UNRIGGED,
            "reason": "Remote rigging worker configured and ready.",
            "rigging_enabled": True,
        }

    if cfg["blender_found"]:
        return {
            "ready": True,
            "backend": "blender_local_subprocess",
            "status": RIG_STATUS_UNRIGGED,
            "reason": "Local Blender executable found and ready.",
            "rigging_enabled": True,
        }

    return {
        "ready": False,
        "status": RIG_STATUS_BLENDER_NOT_FOUND,
        "reason": "Neither REMOTE_RIG_INFERENCE_URL nor a valid BLENDER_EXECUTABLE is configured.",
        "rigging_enabled": True,
    }


def _fallback_result(
    original_glb_bytes: bytes,
    rig_status: str,
    rig_capabilities: Dict[str, Any],
    message: str,
    error: Optional[str] = None,
    backend_used: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "glb_bytes": original_glb_bytes,
        "rigged": False,
        "rig_status": rig_status,
        "rig_capabilities": rig_capabilities,
        "backend_used": backend_used,
        "fallback_applied": True,
        "message": message,
        "error": sanitize_sensitive_text(error) if error else None,
    }


def _emit_rig_stage(
    stage_callback: Optional[Callable[[str, str], None]],
    stage_key: str,
    message: str,
) -> None:
    if not callable(stage_callback):
        return
    try:
        stage_callback(stage_key, sanitize_sensitive_text(message))
    except Exception:
        pass


def process_rig_stage(
    glb_bytes: bytes,
    character_name: str = "Character",
    category: str = "human",
    style: str = "stylized",
    is_fullbody: bool = True,
    landmarks: Optional[Dict[str, Any]] = None,
    require_geometry_validation: bool = True,
    stage_callback: Optional[Callable[[str, str], None]] = None,
) -> Dict[str, Any]:
    """
    Integration boundary wired into generation_service.py ('preparing_rig' -> 'rigging' -> 'validating_rig').

    Inspects input GLB bytes, checks eligibility and rigging configuration, executes
    any active rig adapter, verifies output capabilities honestly, and falls back
    to preserving the original GLB bytes whenever rigging is disabled or unavailable.
    """
    _emit_rig_stage(stage_callback, "preparing_rig", "Inspecting 3D GLB structure and rigging readiness...")
    caps = inspect_glb_rig_capabilities(glb_bytes)
    if not caps.get("valid_glb"):
        return _fallback_result(
            glb_bytes,
            RIG_STATUS_FAILED,
            caps,
            "Input GLB failed binary glTF 2.0 inspection.",
            error=caps.get("error") or "Invalid GLB structure.",
        )

    if require_geometry_validation:
        try:
            validate_glb_geometry(glb_bytes)
        except Exception as exc:
            return _fallback_result(
                glb_bytes,
                RIG_STATUS_FAILED,
                caps,
                "Input GLB failed geometric validation.",
                error=str(exc),
            )

    # Never claim rigged unless confirmed by actual GLB inspection
    if caps.get("has_skeleton") and caps.get("has_skin_weights"):
        _emit_rig_stage(stage_callback, "validating_rig", "Verified existing skeleton and skin weights on 3D mesh.")
        return {
            "glb_bytes": glb_bytes,
            "rigged": True,
            "rig_status": RIG_STATUS_RIGGED,
            "rig_capabilities": caps,
            "backend_used": "pre_rigged_input",
            "fallback_applied": False,
            "message": "Input GLB already contains a validated skeleton and skin weights.",
            "error": None,
        }

    clean_cat = (category or "human").strip().lower()
    if clean_cat not in HUMANOID_ELIGIBLE_CATEGORIES:
        _emit_rig_stage(stage_callback, "validating_rig", f"Humanoid rigging skipped for category '{clean_cat}'; static GLB preserved.")
        return _fallback_result(
            glb_bytes,
            RIG_STATUS_UNSUPPORTED_TOPOLOGY,
            caps,
            f"Humanoid rigging skipped for category '{clean_cat}'; original static GLB preserved.",
        )

    cfg = get_rig_config()
    if not cfg["rigging_enabled"]:
        _emit_rig_stage(stage_callback, "validating_rig", "Optional rigging disabled; static GLB preserved.")
        return _fallback_result(
            glb_bytes,
            RIG_STATUS_DISABLED,
            caps,
            "Optional 3D rigging is disabled (RIGGING_ENABLED=false); original static GLB preserved.",
        )

    # Resolve active rigging adapter priority:
    # 1. Pre-rigged GLB already returned above
    # 2. Test hook (_RIG_BACKEND_ADAPTER) -> Configured remote worker -> Local Blender subprocess -> Static fallback
    adapter = _RIG_BACKEND_ADAPTER
    if adapter is None:
        if cfg["remote_worker_configured"]:
            if not cfg["remote_worker_valid"]:
                _emit_rig_stage(stage_callback, "validating_rig", "Remote rigging worker URL invalid; static GLB preserved.")
                return _fallback_result(
                    glb_bytes,
                    RIG_STATUS_WORKER_OFFLINE,
                    caps,
                    cfg["remote_url_error"] or "REMOTE_RIG_INFERENCE_URL is invalid; original static GLB preserved.",
                    error=cfg["remote_url_error"],
                    backend_used="remote_rig_worker",
                )
            if not cfg["has_remote_token"]:
                _emit_rig_stage(stage_callback, "validating_rig", "Remote rigging worker token missing; static GLB preserved.")
                return _fallback_result(
                    glb_bytes,
                    RIG_STATUS_FAILED,
                    caps,
                    "REMOTE_RIG_INFERENCE_TOKEN is required for authenticated remote rigging; original static GLB preserved.",
                    error="Missing REMOTE_RIG_INFERENCE_TOKEN.",
                    backend_used="remote_rig_worker",
                )
            adapter = RemoteRigInferenceAdapter(
                endpoint_url=cfg["remote_worker_url"],
                worker_token=get_env_var("REMOTE_RIG_INFERENCE_TOKEN"),
                timeout_seconds=cfg["timeout_seconds"],
            )
        elif cfg["blender_found"] and cfg["blender_executable"]:
            adapter = BlenderSubprocessRigAdapter(cfg["blender_executable"])
        else:
            _emit_rig_stage(stage_callback, "validating_rig", "No rigging worker configured; static GLB preserved.")
            return _fallback_result(
                glb_bytes,
                RIG_STATUS_BLENDER_NOT_FOUND,
                caps,
                "Neither remote rigging worker nor local Blender executable is configured; original static GLB preserved.",
            )

    try:
        _emit_rig_stage(stage_callback, "rigging", f"Rigging humanoid 3D mesh via {adapter.adapter_id}...")
        candidate_bytes = adapter.rig_glb(
            glb_bytes=glb_bytes,
            character_name=character_name,
            category=clean_cat,
            style=style,
            landmarks=landmarks,
            timeout_seconds=cfg["timeout_seconds"],
        )
        _emit_rig_stage(stage_callback, "validating_rig", "Validating rigged GLB skeleton, skin weights, and geometry...")
        out_caps = inspect_glb_rig_capabilities(candidate_bytes)
        if not out_caps.get("valid_glb"):
            return _fallback_result(
                glb_bytes,
                RIG_STATUS_FAILED,
                caps,
                "Rigging adapter returned invalid GLB; original static GLB preserved.",
                error=out_caps.get("error"),
                backend_used=adapter.adapter_id,
            )

        if require_geometry_validation:
            validate_glb_geometry(candidate_bytes)

        if out_caps.get("has_skeleton") and out_caps.get("has_skin_weights"):
            return {
                "glb_bytes": candidate_bytes,
                "rigged": True,
                "rig_status": RIG_STATUS_RIGGED,
                "rig_capabilities": out_caps,
                "backend_used": adapter.adapter_id,
                "fallback_applied": False,
                "message": "3D mesh rigged and validated successfully.",
                "error": None,
            }

        return _fallback_result(
            glb_bytes,
            RIG_STATUS_UNRIGGED,
            caps,
            "Rigging adapter output lacked a usable skeleton/skin weights; original static GLB preserved.",
            backend_used=adapter.adapter_id,
        )
    except RigExecutionError as rerr:
        logger.warning("Rigging failed [%s/%s]: %s", getattr(adapter, "adapter_id", "unknown"), rerr.reason_code, sanitize_sensitive_text(str(rerr)))
        return _fallback_result(
            glb_bytes,
            rerr.reason_code,
            caps,
            "Rigging failed safely; original static GLB preserved.",
            error=str(rerr),
            backend_used=getattr(adapter, "adapter_id", None),
        )
    except Exception as exc:
        logger.warning("Rigging adapter failed [%s]: %s", getattr(adapter, "adapter_id", "unknown"), sanitize_sensitive_text(str(exc)))
        return _fallback_result(
            glb_bytes,
            RIG_STATUS_FAILED,
            caps,
            "Rigging failed safely; original static GLB preserved.",
            error=str(exc),
            backend_used=getattr(adapter, "adapter_id", None),
        )

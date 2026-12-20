"""
Request validation, authentication, concurrency control, temporary directory
management, and Blender execution orchestration for the standalone remote worker.
"""

import hmac
import json
import logging
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional, Tuple

try:
    from .configuration import (
        PROTOCOL_VERSION,
        RIG_TARGET,
        WorkerConfig,
        sanitize_worker_text,
    )
    from .glb_inspector import inspect_glb_file_complexity, inspect_glb_rig_capabilities
except ImportError:
    from configuration import (
        PROTOCOL_VERSION,
        RIG_TARGET,
        WorkerConfig,
        sanitize_worker_text,
    )
    from glb_inspector import inspect_glb_file_complexity, inspect_glb_rig_capabilities

logger = logging.getLogger("asteria.remote_rig_worker")

SUPPORTED_CATEGORIES = frozenset({"human", "cartoon"})
SUPPORTED_RIG_TARGETS = frozenset({RIG_TARGET})
SUPPORTED_OUTPUT_FORMATS = frozenset({"glb"})


class WorkerError(RuntimeError):
    """Structured error carrying HTTP status code and protocol reason_code."""

    def __init__(self, status_code: int, reason_code: str, message: str):
        clean_msg = sanitize_worker_text(message)
        super().__init__(clean_msg)
        self.status_code = int(status_code)
        self.reason_code = reason_code
        self.message = clean_msg


class ConcurrencyGate:
    """Thread-safe bounded job gate preventing unbounded concurrent Blender processes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._max_jobs = 1
        self._active = 0

    def try_acquire(self, max_concurrent_jobs: int) -> bool:
        limit = max(1, int(max_concurrent_jobs))
        with self._lock:
            self._max_jobs = limit
            if self._active >= limit:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1

    @property
    def active_jobs(self) -> int:
        with self._lock:
            return self._active


_CONCURRENCY_GATE = ConcurrencyGate()


def get_active_job_count() -> int:
    return _CONCURRENCY_GATE.active_jobs


def verify_worker_auth(
    authorization: Optional[str],
    worker_token_header: Optional[str],
    expected_token: str,
) -> None:
    """
    Validates Bearer and/or X-Asteria-Worker-Token headers using constant-time comparison.
    Never exposes expected or supplied token strings in errors or logs.
    """
    bearer_tok: Optional[str] = None
    if authorization is not None and authorization.strip():
        parts = authorization.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise WorkerError(401, "AUTH_ERROR", "Invalid Authorization header format; expected Bearer token.")
        bearer_tok = parts[1].strip()

    header_tok: Optional[str] = None
    if worker_token_header is not None and worker_token_header.strip():
        header_tok = worker_token_header.strip()

    if not bearer_tok and not header_tok:
        raise WorkerError(401, "AUTH_ERROR", "Worker authentication token is required.")

    if not expected_token:
        raise WorkerError(503, "AUTH_NOT_CONFIGURED", "Remote worker authentication token is not configured.")

    if bearer_tok and header_tok and not hmac.compare_digest(bearer_tok, header_tok):
        raise WorkerError(401, "AUTH_ERROR", "Conflicting worker authentication headers provided.")

    candidate = bearer_tok or header_tok or ""
    if not hmac.compare_digest(candidate, expected_token):
        raise WorkerError(401, "AUTH_ERROR", "Invalid worker authentication token.")


def validate_rig_request_fields(
    protocol_version: str,
    category: str,
    style: str,
    rig_target: str,
    output_format: str,
    max_faces: str,
    landmarks_json: Optional[str],
) -> Dict[str, Any]:
    clean_proto = (protocol_version or "").strip()
    if clean_proto != PROTOCOL_VERSION:
        raise WorkerError(
            400,
            "UNSUPPORTED_PROTOCOL",
            f"Unsupported protocol_version '{clean_proto or 'missing'}'; expected '{PROTOCOL_VERSION}'.",
        )

    clean_cat = (category or "").strip().lower()
    if clean_cat not in SUPPORTED_CATEGORIES:
        raise WorkerError(
            422,
            "UNSUPPORTED_TOPOLOGY",
            f"Unsupported category '{clean_cat or 'empty'}'; only human and cartoon humanoid meshes are supported.",
        )

    clean_target = (rig_target or "").strip()
    if clean_target not in SUPPORTED_RIG_TARGETS:
        raise WorkerError(
            422,
            "UNSUPPORTED_TOPOLOGY",
            f"Unsupported rig_target '{clean_target or 'empty'}'; expected '{RIG_TARGET}'.",
        )

    clean_fmt = (output_format or "").strip().lower()
    if clean_fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise WorkerError(
            400,
            "INVALID_REQUEST",
            f"Unsupported output_format '{clean_fmt or 'empty'}'; expected 'glb'.",
        )

    try:
        parsed_faces = int(str(max_faces).strip())
    except (TypeError, ValueError):
        raise WorkerError(400, "INVALID_REQUEST", "max_faces must be an integer.")
    clamped_faces = max(2000, min(50000, parsed_faces))

    if landmarks_json is not None and landmarks_json.strip():
        if len(landmarks_json) > 32 * 1024:
            raise WorkerError(400, "INVALID_REQUEST", "landmarks_json payload exceeds 32KB limit.")
        try:
            parsed_lm = json.loads(landmarks_json)
            if not isinstance(parsed_lm, dict):
                raise ValueError("landmarks_json must decode to a JSON object.")
        except Exception as exc:
            raise WorkerError(400, "INVALID_REQUEST", f"Invalid landmarks_json: {exc}") from exc

    clean_style = (style or "stylized").strip().lower()[:32] or "stylized"
    return {
        "protocol_version": clean_proto,
        "category": clean_cat,
        "style": clean_style,
        "rig_target": clean_target,
        "output_format": clean_fmt,
        "max_faces": clamped_faces,
    }


def execute_blender_rig_job(
    input_glb_path: Path,
    category: str,
    max_faces: int,
    cfg: WorkerConfig,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Runs the existing Blender headless auto-rigging worker against a validated temporary
    input GLB file, re-inspects the output GLB, and guarantees temp cleanup.
    """
    if not cfg.blender_available or not cfg.blender_executable or not cfg.blender_script_path:
        raise WorkerError(503, "BLENDER_UNAVAILABLE", "Blender runtime or auto-rigging script is unavailable.")

    complexity = inspect_glb_file_complexity(
        input_glb_path,
        max_triangles=cfg.max_mesh_triangles,
        max_vertices=cfg.max_mesh_vertices,
    )
    if not complexity.get("ok"):
        kind = complexity.get("error_kind")
        if kind == "INVALID_GLB":
            raise WorkerError(400, "INVALID_GLB", complexity.get("error") or "Invalid GLB upload.")
        raise WorkerError(422, "UNSUPPORTED_TOPOLOGY", complexity.get("error") or "Unsupported mesh topology.")

    if not _CONCURRENCY_GATE.try_acquire(cfg.max_concurrent_jobs):
        raise WorkerError(
            429,
            "WORKER_BUSY",
            f"Worker concurrency limit reached ({cfg.max_concurrent_jobs} active job(s)); retry shortly.",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="asteria_worker_out_") as out_tmp_str:
            out_tmp = Path(out_tmp_str).resolve()
            out_glb = (out_tmp / "output_rigged.glb").resolve()
            status_json = (out_tmp / "rig_status.json").resolve()

            # Ensure fixed argument vector (never builds shell strings or forwards arbitrary commands)
            cmd = [
                str(cfg.blender_executable),
                "--background",
                "--factory-startup",
                "--python",
                str(cfg.blender_script_path),
                "--",
                "--input",
                str(input_glb_path.resolve()),
                "--output",
                str(out_glb),
                "--status-json",
                str(status_json),
                "--category",
                "cartoon" if category == "cartoon" else "human",
                "--max-faces",
                str(int(max_faces)),
            ]

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(out_tmp),
                    capture_output=True,
                    text=True,
                    timeout=cfg.timeout_seconds,
                    shell=False,
                    check=False,
                )
            except FileNotFoundError as exc:
                raise WorkerError(503, "BLENDER_UNAVAILABLE", "Configured Blender executable could not be started.") from exc
            except subprocess.TimeoutExpired as exc:
                raise WorkerError(
                    504,
                    "RIG_TIMEOUT",
                    f"Blender rigging timed out after {int(cfg.timeout_seconds)}s.",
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
                reason = str(worker_status.get("reason_code") or "RIG_FAILED").upper()
                detail = str(worker_status.get("error") or (proc.stderr or proc.stdout or "").strip()[-240:])
                if reason in ("UNSUPPORTED_TOPOLOGY", "SKIN_WEIGHTING_FAILED", "MESH_TOO_DENSE"):
                    raise WorkerError(
                        422,
                        "UNSUPPORTED_TOPOLOGY",
                        f"Rigging rejected mesh ({reason}): {detail}".strip(),
                    )
                raise WorkerError(
                    500,
                    "RIG_FAILED",
                    f"Blender rigging failed (exit {proc.returncode}): {detail}".strip(),
                )

            if not out_glb.is_file():
                raise WorkerError(500, "RIG_FAILED", "Blender exited cleanly without producing an output GLB file.")

            out_size = out_glb.stat().st_size
            if out_size <= 0:
                raise WorkerError(500, "RIG_FAILED", "Blender produced an empty output GLB file.")
            if out_size > cfg.max_output_bytes:
                raise WorkerError(
                    500,
                    "OUTPUT_TOO_LARGE",
                    f"Rigged GLB ({out_size} bytes) exceeds maximum {cfg.max_output_bytes // (1024 * 1024)}MB output limit.",
                )

            out_bytes = out_glb.read_bytes()

        caps = inspect_glb_rig_capabilities(out_bytes)
        if not caps.get("valid_glb"):
            raise WorkerError(
                500,
                "INVALID_OUTPUT_GLB",
                caps.get("error") or "Generated GLB failed binary glTF 2.0 inspection.",
            )
        if not (caps.get("has_skeleton") and caps.get("has_skin_weights")):
            raise WorkerError(
                422,
                "UNRIGGED_OUTPUT",
                "Generated GLB lacks a verified skeleton or skin weights.",
            )

        return out_bytes, caps
    finally:
        _CONCURRENCY_GATE.release()

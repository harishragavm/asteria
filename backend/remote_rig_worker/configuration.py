"""
Isolated configuration loader for the ASTERIA standalone remote rigging worker.
Independent from the main ASTERIA app database, JWT, and AI provider secrets.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Optional


PROTOCOL_VERSION = "asteria.rig.v1"
RIG_TARGET = "humanoid_apose_v1"

DEFAULT_MAX_INPUT_BYTES = 50 * 1024 * 1024   # 50 MB
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024  # 64 MB
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_CONCURRENT_JOBS = 1
DEFAULT_MAX_MESH_TRIANGLES = 300000
DEFAULT_MAX_MESH_VERTICES = 350000

_WORKER_DIR = Path(__file__).resolve().parent
_DEFAULT_MONOREPO_SCRIPT = _WORKER_DIR.parent / "workers" / "blender_autorig.py"
_LOCAL_BUNDLED_SCRIPT = _WORKER_DIR / "blender_autorig.py"


def _parse_int(raw: Optional[str], default: int, min_val: int, max_val: int) -> int:
    try:
        val = int(str(raw).strip()) if raw is not None and str(raw).strip() else default
    except ValueError:
        val = default
    return max(min_val, min(max_val, val))


def _parse_float(raw: Optional[str], default: float, min_val: float, max_val: float) -> float:
    try:
        val = float(str(raw).strip()) if raw is not None and str(raw).strip() else default
    except ValueError:
        val = default
    return max(min_val, min(max_val, val))


def _resolve_blender_executable(configured: str) -> Optional[str]:
    clean = (configured or "").strip()
    if clean:
        cand = Path(clean)
        if cand.is_file():
            return str(cand)
        hit = shutil.which(clean)
        if hit:
            return hit
        return None
    return shutil.which("blender")


def _resolve_autorig_script(configured: str) -> Optional[Path]:
    clean = (configured or "").strip()
    if clean:
        cand = Path(clean)
        return cand if cand.is_file() else None
    if _LOCAL_BUNDLED_SCRIPT.is_file():
        return _LOCAL_BUNDLED_SCRIPT
    if _DEFAULT_MONOREPO_SCRIPT.is_file():
        return _DEFAULT_MONOREPO_SCRIPT
    return None


@dataclass(frozen=True)
class WorkerConfig:
    worker_token: str
    blender_executable: Optional[str]
    blender_script_path: Optional[Path]
    timeout_seconds: float
    max_input_bytes: int
    max_output_bytes: int
    max_concurrent_jobs: int
    max_mesh_triangles: int
    max_mesh_vertices: int
    host: str
    port: int

    @property
    def blender_available(self) -> bool:
        return bool(self.blender_executable and self.blender_script_path and self.blender_script_path.is_file())

    @property
    def auth_configured(self) -> bool:
        return bool(self.worker_token)

    def to_public_status(self, active_jobs: int = 0) -> dict:
        """Non-sensitive status view for /health; omits tokens and internal paths."""
        ready = self.blender_available and self.auth_configured
        return {
            "status": "ok" if ready else "degraded",
            "service": "asteria-remote-rig-worker",
            "protocol_version": PROTOCOL_VERSION,
            "rig_target": RIG_TARGET,
            "blender_available": self.blender_available,
            "rigging_ready": ready,
            "auth_configured": self.auth_configured,
            "max_input_bytes": self.max_input_bytes,
            "max_output_bytes": self.max_output_bytes,
            "timeout_seconds": self.timeout_seconds,
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "active_jobs": max(0, int(active_jobs)),
        }


def get_worker_config() -> WorkerConfig:
    raw_token = (
        os.getenv("REMOTE_RIG_WORKER_TOKEN")
        or os.getenv("REMOTE_RIG_INFERENCE_TOKEN")
        or ""
    ).strip()

    raw_blender = (os.getenv("BLENDER_EXECUTABLE") or "").strip()
    raw_script = (os.getenv("REMOTE_RIG_AUTORIG_SCRIPT") or "").strip()

    timeout_sec = _parse_float(
        os.getenv("REMOTE_RIG_WORKER_TIMEOUT_SECONDS") or os.getenv("RIGGING_TIMEOUT_SECONDS"),
        default=DEFAULT_TIMEOUT_SECONDS,
        min_val=10.0,
        max_val=300.0,
    )
    max_in = _parse_int(
        os.getenv("REMOTE_RIG_WORKER_MAX_INPUT_BYTES"),
        default=DEFAULT_MAX_INPUT_BYTES,
        min_val=1024 * 1024,
        max_val=100 * 1024 * 1024,
    )
    max_out = _parse_int(
        os.getenv("REMOTE_RIG_WORKER_MAX_OUTPUT_BYTES"),
        default=DEFAULT_MAX_OUTPUT_BYTES,
        min_val=1024 * 1024,
        max_val=128 * 1024 * 1024,
    )
    max_jobs = _parse_int(
        os.getenv("REMOTE_RIG_WORKER_MAX_CONCURRENT_JOBS"),
        default=DEFAULT_MAX_CONCURRENT_JOBS,
        min_val=1,
        max_val=4,
    )
    max_tris = _parse_int(
        os.getenv("REMOTE_RIG_WORKER_MAX_MESH_TRIANGLES"),
        default=DEFAULT_MAX_MESH_TRIANGLES,
        min_val=5000,
        max_val=500000,
    )
    max_verts = _parse_int(
        os.getenv("REMOTE_RIG_WORKER_MAX_MESH_VERTICES"),
        default=DEFAULT_MAX_MESH_VERTICES,
        min_val=5000,
        max_val=600000,
    )

    host = (os.getenv("REMOTE_RIG_WORKER_HOST") or "0.0.0.0").strip() or "0.0.0.0"
    port = _parse_int(os.getenv("REMOTE_RIG_WORKER_PORT"), default=8080, min_val=1, max_val=65535)

    return WorkerConfig(
        worker_token=raw_token,
        blender_executable=_resolve_blender_executable(raw_blender),
        blender_script_path=_resolve_autorig_script(raw_script),
        timeout_seconds=timeout_sec,
        max_input_bytes=max_in,
        max_output_bytes=max_out,
        max_concurrent_jobs=max_jobs,
        max_mesh_triangles=max_tris,
        max_mesh_vertices=max_verts,
        host=host,
        port=port,
    )


def sanitize_worker_text(message: str) -> str:
    """Strips configured worker tokens from log strings and HTTP error messages."""
    text = str(message or "")
    for env_key in ("REMOTE_RIG_WORKER_TOKEN", "REMOTE_RIG_INFERENCE_TOKEN"):
        val = (os.getenv(env_key) or "").strip()
        if val and len(val) >= 6 and val in text:
            text = text.replace(val, "[REDACTED_WORKER_TOKEN]")
    return text

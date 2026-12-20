"""
ASTERIA — Phase D.3.5: Standalone Remote Rigging Worker HTTP Server (asteria.rig.v1).
Runs independently from the main ASTERIA application backend.
"""

import logging
from pathlib import Path
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

try:
    from .configuration import PROTOCOL_VERSION, RIG_TARGET, get_worker_config, sanitize_worker_text
    from .worker_service import (
        WorkerError,
        execute_blender_rig_job,
        get_active_job_count,
        validate_rig_request_fields,
        verify_worker_auth,
    )
except ImportError:
    from configuration import PROTOCOL_VERSION, RIG_TARGET, get_worker_config, sanitize_worker_text
    from worker_service import (
        WorkerError,
        execute_blender_rig_job,
        get_active_job_count,
        validate_rig_request_fields,
        verify_worker_auth,
    )

logger = logging.getLogger("asteria.remote_rig_worker")

app = FastAPI(
    title="ASTERIA Remote Rigging Worker",
    description="Standalone Blender headless humanoid auto-rigging worker implementing asteria.rig.v1.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)


def _error_json(exc: WorkerError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "reason_code": exc.reason_code,
            "error": sanitize_worker_text(exc.message),
            "protocol_version": PROTOCOL_VERSION,
        },
    )


@app.get("/health")
@app.get("/healthz")
async def health_check():
    cfg = get_worker_config()
    return cfg.to_public_status(active_jobs=get_active_job_count())


@app.post("/")
async def rig_character_glb(
    request: Request,
    mesh: Optional[UploadFile] = File(None),
    protocol_version: str = Form(""),
    category: str = Form("human"),
    style: str = Form("stylized"),
    rig_target: str = Form(RIG_TARGET),
    output_format: str = Form("glb"),
    max_faces: str = Form("15000"),
    landmarks_json: Optional[str] = Form(None),
    authorization: Optional[str] = Header(None),
    x_asteria_worker_token: Optional[str] = Header(None),
):
    cfg = get_worker_config()

    try:
        verify_worker_auth(
            authorization=authorization,
            worker_token_header=x_asteria_worker_token,
            expected_token=cfg.worker_token,
        )

        # Early Content-Length ceiling guard (multipart overhead capped at +2 MB)
        raw_cl = request.headers.get("content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl) > (cfg.max_input_bytes + 2 * 1024 * 1024):
                    raise WorkerError(
                        413,
                        "PAYLOAD_TOO_LARGE",
                        f"Request exceeds maximum {cfg.max_input_bytes // (1024 * 1024)}MB input limit.",
                    )
            except ValueError:
                pass

        fields = validate_rig_request_fields(
            protocol_version=protocol_version,
            category=category,
            style=style,
            rig_target=rig_target,
            output_format=output_format,
            max_faces=max_faces,
            landmarks_json=landmarks_json,
        )

        if mesh is None:
            raise WorkerError(400, "INVALID_REQUEST", "Multipart field 'mesh' (GLB file) is required.")

        with tempfile.TemporaryDirectory(prefix="asteria_remote_in_") as tmp_in_dir:
            in_path = (Path(tmp_in_dir).resolve() / "input.glb").resolve()
            total_bytes = 0
            try:
                with in_path.open("wb") as dst:
                    while True:
                        chunk = await mesh.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > cfg.max_input_bytes:
                            raise WorkerError(
                                413,
                                "PAYLOAD_TOO_LARGE",
                                f"Uploaded GLB exceeds maximum {cfg.max_input_bytes // (1024 * 1024)}MB limit.",
                            )
                        dst.write(chunk)
            finally:
                await mesh.close()

            if total_bytes == 0:
                raise WorkerError(400, "INVALID_REQUEST", "Uploaded GLB file is empty.")

            out_bytes, out_caps = await run_in_threadpool(
                execute_blender_rig_job,
                in_path,
                fields["category"],
                fields["max_faces"],
                cfg,
            )

        return Response(
            content=out_bytes,
            status_code=200,
            media_type="model/gltf-binary",
            headers={
                "X-Asteria-Protocol-Version": PROTOCOL_VERSION,
                "X-Asteria-Rig-Target": fields["rig_target"],
                "X-Asteria-Bone-Count": str(out_caps.get("bone_count", 0)),
            },
        )
    except WorkerError as werr:
        logger.warning("Remote rig worker rejected/failed [%s]: %s", werr.reason_code, werr.message)
        return _error_json(werr)
    except Exception as exc:
        clean_err = sanitize_worker_text(f"Unexpected remote rig worker error: {type(exc).__name__}: {exc}")
        logger.exception("Unhandled error in remote rig worker: %s", clean_err)
        return _error_json(WorkerError(500, "RIG_FAILED", clean_err))


if __name__ == "__main__":
    import uvicorn

    cfg = get_worker_config()
    uvicorn.run(app, host=cfg.host, port=cfg.port)

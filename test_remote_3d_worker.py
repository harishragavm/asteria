"""
ASTERIA — Phase 4.2C: Standalone Remote 3D Worker Automated Tests.
Tests health security, dual-header authentication, fail-closed missing token,
input/output size limits, ConcurrencyGate 429 rejection, invalid image rejection,
GPU unavailable / real-adapter fail-closed behavior, valid mocked GLB output,
temp directory cleanup, token redaction, and end-to-end asteria.3d.v1 client compatibility.
"""

import io
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_3d_worker import app as worker_app_module
from remote_3d_worker import configuration as worker_cfg
from remote_3d_worker import worker_service
from services import reconstruction_engine, storage_service
from test_phase42a_3d_hardening import _make_two_part_scene_glb


def _make_png(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(240, 238, 232))
    for y in range(20, height - 15):
        for x in range(36, width - 36):
            img.putpixel((x, y), (75, 115, 185))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _base_form(**overrides):
    data = {
        "protocol_version": worker_cfg.PROTOCOL_VERSION,
        "style": "stylized",
        "category": "cartoon",
        "output_format": "glb",
        "texture_size": "1024",
        "remove_background": "true",
        "seed": "42",
    }
    data.update(overrides)
    return data


def test_health_endpoint_security():
    print("\n=== 1. REMOTE 3D WORKER HEALTH & SECRET HYGIENE ===")
    client = TestClient(worker_app_module.app)
    secret_tok = "worker_3d_health_secret_tok99"

    worker_service.set_inference_adapter(None)
    with patch.dict(
        os.environ,
        {
            "REMOTE_3D_WORKER_TOKEN": "",
            "REMOTE_3D_INFERENCE_TOKEN": "",
            "REMOTE_3D_MODEL_BACKEND": "trellis",
        },
        clear=False,
    ):
        with patch.object(worker_service, "_detect_cuda_gpu", return_value=False):
            r = client.get("/health")
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "degraded"
            assert body["protocol_version"] == "asteria.3d.v1"
            assert body["auth_configured"] is False
            assert body["gpu_available"] is False
            assert body["adapter_ready"] is False
            assert body["worker_ready"] is False

    mock_adapter = worker_service.Mock3DInferenceAdapter(model_backend="spar3d", glb_bytes=b"glTF" + b"\x00" * 32)
    worker_service.set_inference_adapter(mock_adapter)
    try:
        with patch.dict(
            os.environ,
            {
                "REMOTE_3D_WORKER_TOKEN": secret_tok,
                "REMOTE_3D_MODEL_BACKEND": "spar3d",
            },
            clear=False,
        ):
            r2 = client.get("/healthz")
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["status"] == "ok"
            assert body2["worker_ready"] is True
            assert body2["model_backend"] == "spar3d"
            assert body2["auth_configured"] is True
            assert secret_tok not in r2.text
    finally:
        worker_service.set_inference_adapter(None)

    print("[OK] Health endpoints accurately report readiness and never expose secrets")


def test_auth_input_limits_and_real_adapters():
    print("\n=== 2. AUTHENTICATION, INPUT LIMITS & REAL-ADAPTER FAIL-CLOSED ===")
    client = TestClient(worker_app_module.app)
    token = "worker_3d_auth_secret_4242"
    valid_png = _make_png(128, 128)

    with tempfile.TemporaryDirectory(prefix="asteria_r3d_glb_") as d:
        glb_path = Path(d) / "valid_scene.glb"
        _make_two_part_scene_glb(glb_path, textured=True)
        valid_glb = glb_path.read_bytes()

    # A. Missing token fails closed with 503 AUTH_NOT_CONFIGURED
    worker_service.set_inference_adapter(worker_service.Mock3DInferenceAdapter(glb_bytes=valid_glb))
    try:
        with patch.dict(
            os.environ,
            {"REMOTE_3D_WORKER_TOKEN": "", "REMOTE_3D_INFERENCE_TOKEN": ""},
            clear=False,
        ):
            r_unconf = client.post(
                "/",
                headers={"Authorization": f"Bearer {token}"},
                data=_base_form(),
                files={"image": ("hero.png", valid_png, "image/png")},
            )
            assert r_unconf.status_code == 503
            assert r_unconf.json()["reason_code"] == "AUTH_NOT_CONFIGURED"

        env = {
            "REMOTE_3D_WORKER_TOKEN": token,
            "REMOTE_3D_MODEL_BACKEND": "trellis",
            "REMOTE_3D_WORKER_MAX_INPUT_BYTES": str(128 * 1024),  # 128 KB limit for test
        }
        with patch.dict(os.environ, env, clear=False):
            # B. Missing / invalid / mismatched dual-header auth -> 401
            r_no_auth = client.post("/", data=_base_form(), files={"image": ("hero.png", valid_png, "image/png")})
            assert r_no_auth.status_code == 401 and r_no_auth.json()["reason_code"] == "AUTH_ERROR"

            for bad_hdrs in (
                {"Authorization": "Bearer wrong_tok"},
                {"Authorization": "Basic abc123"},
                {"X-Asteria-Worker-Token": "wrong_tok"},
                {"Authorization": f"Bearer {token}", "X-Asteria-Worker-Token": "other_tok"},
            ):
                r_bad = client.post(
                    "/", headers=bad_hdrs, data=_base_form(), files={"image": ("hero.png", valid_png, "image/png")}
                )
                assert r_bad.status_code == 401
                assert token not in r_bad.text

            # Both valid auth headers accepted (Bearer, X-Asteria-Worker-Token, or matching both)
            for ok_hdrs in (
                {"Authorization": f"Bearer {token}"},
                {"X-Asteria-Worker-Token": token},
                {"Authorization": f"Bearer {token}", "X-Asteria-Worker-Token": token},
            ):
                r_ok = client.post(
                    "/", headers=ok_hdrs, data=_base_form(), files={"image": ("hero.png", valid_png, "image/png")}
                )
                assert r_ok.status_code == 200
                assert r_ok.content == valid_glb

            auth_hdr = {"Authorization": f"Bearer {token}"}

            # C. Unsupported protocol -> 400 UNSUPPORTED_PROTOCOL
            r_proto = client.post(
                "/",
                headers=auth_hdr,
                data=_base_form(protocol_version="asteria.3d.v0"),
                files={"image": ("hero.png", valid_png, "image/png")},
            )
            assert r_proto.status_code == 400
            assert r_proto.json()["reason_code"] == "UNSUPPORTED_PROTOCOL"

            # D. Invalid / missing / corrupt / too-small image -> 400 INVALID_IMAGE
            r_miss = client.post("/", headers=auth_hdr, data=_base_form())
            assert r_miss.status_code == 400 and r_miss.json()["reason_code"] == "INVALID_IMAGE"

            r_empty = client.post("/", headers=auth_hdr, data=_base_form(), files={"image": ("e.png", b"", "image/png")})
            assert r_empty.status_code == 400 and r_empty.json()["reason_code"] == "INVALID_IMAGE"

            r_corrupt = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("bad.png", b"NOT_AN_IMAGE", "image/png")}
            )
            assert r_corrupt.status_code == 400 and r_corrupt.json()["reason_code"] == "INVALID_IMAGE"

            r_tiny = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("tiny.png", _make_png(32, 32), "image/png")}
            )
            assert r_tiny.status_code == 400 and r_tiny.json()["reason_code"] == "INVALID_IMAGE"

            # E. Input size limit enforced (413 PAYLOAD_TOO_LARGE)
            oversized_img = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (200 * 1024))
            r_big = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("big.png", oversized_img, "image/png")}
            )
            assert r_big.status_code == 413
            assert r_big.json()["reason_code"] == "PAYLOAD_TOO_LARGE"
    finally:
        worker_service.set_inference_adapter(None)

    # F. Built-in real adapters must fail closed cleanly (zero fake GLBs)
    with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
        auth_hdr = {"Authorization": f"Bearer {token}"}
        for backend_name in ("trellis", "spar3d", "triposr"):
            with patch.dict(os.environ, {"REMOTE_3D_MODEL_BACKEND": backend_name}, clear=False):
                with patch.object(worker_service, "_detect_cuda_gpu", return_value=False):
                    r_nogpu = client.post(
                        "/", headers=auth_hdr, data=_base_form(), files={"image": ("hero.png", valid_png, "image/png")}
                    )
                    assert r_nogpu.status_code == 503
                    assert r_nogpu.json()["reason_code"] == "GPU_UNAVAILABLE"

                with patch.object(worker_service, "_detect_cuda_gpu", return_value=True):
                    r_unimpl = client.post(
                        "/", headers=auth_hdr, data=_base_form(), files={"image": ("hero.png", valid_png, "image/png")}
                    )
                    assert r_unimpl.status_code == 503
                    assert r_unimpl.json()["reason_code"] in (
                        "DEPENDENCY_MISSING",
                        "GPU_UNAVAILABLE",
                        "INSUFFICIENT_VRAM",
                    )

    print("[OK] Dual-header auth, 503 fail-closed, invalid image, 413 limit & real-adapter stubs verified")


def test_concurrency_output_limits_cleanup_and_redaction():
    print("\n=== 3. CONCURRENCY GATE, OUTPUT LIMITS, CLEANUP & TOKEN REDACTION ===")
    client = TestClient(worker_app_module.app)
    token = "worker_3d_exec_secret_8899"
    valid_png = _make_png(128, 128)
    auth_hdr = {"Authorization": f"Bearer {token}"}

    with tempfile.TemporaryDirectory(prefix="asteria_r3d_exec_") as d:
        glb_path = Path(d) / "valid_scene.glb"
        _make_two_part_scene_glb(glb_path, textured=True)
        valid_glb = glb_path.read_bytes()

    try:
        # A. ConcurrencyGate allows only 1 active job -> second gets 429 WORKER_BUSY
        started = threading.Event()
        release_job = threading.Event()

        def slow_gen(**kwargs):
            started.set()
            release_job.wait(timeout=5.0)
            return valid_glb

        worker_service.set_inference_adapter(worker_service.Mock3DInferenceAdapter(generator_fn=slow_gen))
        results = {}

        def run_first():
            with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
                results["first"] = client.post(
                    "/", headers=auth_hdr, data=_base_form(), files={"image": ("h.png", valid_png, "image/png")}
                )

        t1 = threading.Thread(target=run_first)
        t1.start()
        assert started.wait(timeout=3.0), "First worker job failed to start"

        with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
            r_busy = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("h2.png", valid_png, "image/png")}
            )
            assert r_busy.status_code == 429
            assert r_busy.json()["reason_code"] == "WORKER_BUSY"

        release_job.set()
        t1.join(timeout=5.0)
        assert results["first"].status_code == 200
        assert worker_service.get_active_job_count() == 0

        # B. Temp directory cleaned up after job finishes
        seen_tmp_dirs = []

        def inspect_tmp_gen(image_path, **kwargs):
            seen_tmp_dirs.append(image_path.parent)
            assert image_path.is_file()
            return valid_glb

        worker_service.set_inference_adapter(worker_service.Mock3DInferenceAdapter(generator_fn=inspect_tmp_gen))
        with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
            r_tmp = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("h.png", valid_png, "image/png")}
            )
            assert r_tmp.status_code == 200
        assert seen_tmp_dirs and not seen_tmp_dirs[0].exists(), "Worker temp job dir must be cleaned up"

        # C. Output size limit & invalid GLB payload rejection
        worker_service.set_inference_adapter(
            worker_service.Mock3DInferenceAdapter(glb_bytes=b"glTF" + b"\x00" * 8000)
        )
        with patch.dict(
            os.environ,
            {"REMOTE_3D_WORKER_TOKEN": token, "REMOTE_3D_WORKER_MAX_OUTPUT_BYTES": "4096"},
            clear=False,
        ):
            r_over = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("h.png", valid_png, "image/png")}
            )
            assert r_over.status_code == 500
            assert r_over.json()["reason_code"] == "OUTPUT_TOO_LARGE"

        worker_service.set_inference_adapter(worker_service.Mock3DInferenceAdapter(glb_bytes=b"NOT_GLB_DATA" * 10))
        with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
            r_bad_glb = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("h.png", valid_png, "image/png")}
            )
            assert r_bad_glb.status_code == 500
            assert r_bad_glb.json()["reason_code"] == "INVALID_OUTPUT_GLB"

        # D. Token redaction in worker failure payloads
        worker_service.set_inference_adapter(
            worker_service.Mock3DInferenceAdapter(error_to_raise=RuntimeError(f"CUDA failure leaking {token}"))
        )
        with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False):
            r_leak = client.post(
                "/", headers=auth_hdr, data=_base_form(), files={"image": ("h.png", valid_png, "image/png")}
            )
            assert r_leak.status_code == 500
            assert r_leak.json()["reason_code"] == "GENERATION_FAILED"
            assert token not in r_leak.text
            assert "[REDACTED_WORKER_TOKEN]" in r_leak.text
    finally:
        worker_service.set_inference_adapter(None)

    print("[OK] ConcurrencyGate, temp cleanup, output limits, GLB validation & redaction verified")


def test_e2e_client_protocol_and_backward_compat():
    print("\n=== 4. E2E BACKEND CLIENT <-> WORKER PROTOCOL & BACKWARD COMPATIBILITY ===")
    client = TestClient(worker_app_module.app)
    token = "e2e_3d_proto_token_7711"
    valid_png = _make_png(256, 256)

    with tempfile.TemporaryDirectory(prefix="asteria_r3d_e2e_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_src = tmp_p / "sample.glb"
        _make_two_part_scene_glb(glb_src, textured=True)
        valid_glb = glb_src.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(valid_png)

        captured_forms = []

        def adapter_gen(**kwargs):
            captured_forms.append(kwargs)
            return valid_glb

        worker_service.set_inference_adapter(worker_service.Mock3DInferenceAdapter(generator_fn=adapter_gen))

        def bridge_get(url, **kwargs):
            return client.get("/health")

        def bridge_post(url, headers=None, files=None, data=None, **kwargs):
            # Normalize tuple/list files for TestClient forwarding to FastAPI worker
            tc_files = []
            for field_name, file_tuple in (files or []):
                tc_files.append((field_name, file_tuple))
            return client.post("/", headers=headers or {}, files=tc_files, data=data or {})

        env = {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "true",
            "REMOTE_3D_INFERENCE_URL": "https://remote-3d-worker.example.com",
            "REMOTE_3D_INFERENCE_TOKEN": token,
            "REMOTE_3D_WORKER_TOKEN": token,
            "REMOTE_3D_MODEL_BACKEND": "trellis",
        }

        try:
            from services import gpu_orchestrator
            gpu_orchestrator.reset_gpu_router_state()
            with (
                patch.dict(os.environ, env, clear=False),
                patch.object(storage_service, "UPLOADS_DIR", tmp_p),
                patch.object(requests, "get", side_effect=bridge_get),
                patch.object(requests, "post", side_effect=bridge_post),
            ):
                # 1. Backward-compatible 3-argument call works seamlessly with asteria.3d.v1 worker
                out_3arg = reconstruction_engine._call_remote_custom_gpu(
                    "https://remote-3d-worker.example.com", img_p, "cartoon"
                )
                assert out_3arg and Path(out_3arg).read_bytes() == valid_glb
                assert captured_forms[-1]["style"] == "cartoon"
                assert captured_forms[-1]["category"] == "human"
                Path(out_3arg).unlink(missing_ok=True)

                # 2. Full reconstruct_neural_3d flow forwards category & consumes X-Asteria-Protocol-Version
                out_glb, engine_used, stats = reconstruction_engine.reconstruct_neural_3d(
                    valid_png, "Nadia", style="stylized", category="cartoon"
                )
                assert engine_used == "remote_custom_gpu"
                assert stats["texture_mode"] == "ai_multiview_pbr"
                assert captured_forms[-1]["category"] == "cartoon"
                assert captured_forms[-1]["texture_size"] == 1024
                assert len(out_glb) > 40000

                # 3. 429 WORKER_BUSY triggers clean worker busy message + preserves HF fallback
                def busy_post(url, headers=None, files=None, data=None, **kwargs):
                    from fastapi.responses import JSONResponse
                    return type("Resp", (), {
                        "status_code": 429,
                        "headers": {"Content-Type": "application/json", "X-Asteria-Protocol-Version": "asteria.3d.v1"},
                        "content": b'{"success": false, "reason_code": "WORKER_BUSY", "error": "Worker busy"}',
                        "iter_content": lambda self, chunk_size=65536: [self.content],
                        "close": lambda self: None,
                    })()

                with patch.object(requests, "post", side_effect=busy_post):
                    try:
                        reconstruction_engine._call_remote_custom_gpu(
                            "https://remote-3d-worker.example.com", img_p, "stylized"
                        )
                        raise AssertionError("Expected WORKER_BUSY error")
                    except RuntimeError as e:
                        assert "WORKER_BUSY" in str(e)

                # 4. Protocol header mismatch rejected cleanly
                def wrong_proto_post(url, **kwargs):
                    return type("Resp", (), {
                        "status_code": 200,
                        "headers": {"X-Asteria-Protocol-Version": "asteria.3d.v99"},
                        "content": valid_glb,
                        "iter_content": lambda self, chunk_size=65536: [valid_glb],
                        "close": lambda self: None,
                    })()

                with patch.object(requests, "post", side_effect=wrong_proto_post):
                    try:
                        reconstruction_engine._call_remote_custom_gpu(
                            "https://remote-3d-worker.example.com", img_p, "stylized"
                        )
                        raise AssertionError("Expected protocol mismatch rejection")
                    except RuntimeError as e:
                        assert "protocol mismatch" in str(e).lower()
        finally:
            worker_service.set_inference_adapter(None)

    print("[OK] E2E asteria.3d.v1 protocol & 3-arg backward compatibility verified")


if __name__ == "__main__":
    test_health_endpoint_security()
    test_auth_input_limits_and_real_adapters()
    test_concurrency_output_limits_cleanup_and_redaction()
    test_e2e_client_protocol_and_backward_compat()
    print("\nALL PHASE 4.2C REMOTE 3D WORKER TESTS PASSED!")

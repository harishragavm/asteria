"""
ASTERIA — Phase D.3.5: Standalone Remote Rigging Worker Automated Tests.
Tests health, auth, protocol validation, complexity & size bounds, concurrency limit,
Blender failure/timeout handling, GLB verification, temp cleanup, token redaction,
and end-to-end D.3.4 client compatibility without requiring Blender or network access.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_rig_worker import app as worker_app_module
from remote_rig_worker import configuration as worker_cfg
from remote_rig_worker import worker_service
from services import rig_service
from test_rig_service import _make_rigged_fixture_glb


def _base_form(**overrides):
    data = {
        "protocol_version": "asteria.rig.v1",
        "category": "human",
        "style": "anime",
        "rig_target": "humanoid_apose_v1",
        "output_format": "glb",
        "max_faces": "15000",
    }
    data.update(overrides)
    return data


def test_health_and_secret_hygiene():
    print("\n=== 1. WORKER HEALTH & SECRET HYGIENE ===")
    client = TestClient(worker_app_module.app)
    token = "worker_super_secret_token_alpha99"

    # Without Blender / token configured
    with patch.dict(
        os.environ,
        {"REMOTE_RIG_WORKER_TOKEN": "", "REMOTE_RIG_INFERENCE_TOKEN": "", "BLENDER_EXECUTABLE": ""},
        clear=False,
    ):
        with patch("remote_rig_worker.configuration.shutil.which", return_value=None):
            r = client.get("/health")
            assert r.status_code == 200
            body = r.json()
            assert body["status"] == "degraded"
            assert body["protocol_version"] == "asteria.rig.v1"
            assert body["blender_available"] is False
            assert body["rigging_ready"] is False
            assert body["auth_configured"] is False

    # With fake Blender binary + token configured: must not leak token or executable path
    with tempfile.TemporaryDirectory(prefix="asteria_fake_exe_") as d:
        fake_blender = Path(d) / "blender_secret_dir_binary.exe"
        fake_blender.write_bytes(b"MZ_FAKE")
        with patch.dict(
            os.environ,
            {"REMOTE_RIG_WORKER_TOKEN": token, "BLENDER_EXECUTABLE": str(fake_blender)},
            clear=False,
        ):
            r2 = client.get("/healthz")
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["status"] == "ok"
            assert body2["blender_available"] is True
            assert body2["rigging_ready"] is True
            assert body2["auth_configured"] is True
            raw_text = r2.text
            assert token not in raw_text
            assert "blender_secret_dir_binary" not in raw_text
            assert str(d) not in raw_text

    print("[OK] Health endpoints report readiness accurately without leaking secrets or filesystem paths")


def test_auth_and_protocol_validation():
    print("\n=== 2. AUTHENTICATION, PROTOCOL & INPUT VALIDATION ===")
    client = TestClient(worker_app_module.app)
    token = "worker_auth_secret_token_4242"
    static_glb = _make_rigged_fixture_glb(include_skin=False, include_weights=False, include_animations=False, include_named_morphs=False)

    with tempfile.TemporaryDirectory(prefix="asteria_fake_exe2_") as d:
        fake_blender = Path(d) / "blender.exe"
        fake_blender.write_bytes(b"MZ_FAKE")

        env = {
            "REMOTE_RIG_WORKER_TOKEN": token,
            "BLENDER_EXECUTABLE": str(fake_blender),
            "REMOTE_RIG_WORKER_MAX_INPUT_BYTES": str(1024 * 1024),  # 1 MB for bounded upload test
        }
        with patch.dict(os.environ, env, clear=False):
            # Missing auth
            r_no_auth = client.post("/", data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_no_auth.status_code == 401
            assert r_no_auth.json()["reason_code"] == "AUTH_ERROR"

            # Invalid auth (wrong Bearer, malformed Bearer, conflicting headers)
            for hdrs in (
                {"Authorization": "Bearer wrong_token"},
                {"Authorization": "Basic abc123"},
                {"X-Asteria-Worker-Token": "wrong_token"},
                {"Authorization": f"Bearer {token}", "X-Asteria-Worker-Token": "mismatch"},
            ):
                r_bad = client.post("/", headers=hdrs, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_bad.status_code == 401
                assert token not in r_bad.text

            ok_hdrs = {"Authorization": f"Bearer {token}"}
            alt_hdrs = {"X-Asteria-Worker-Token": token}

            # Unsupported protocol
            r_proto = client.post("/", headers=ok_hdrs, data=_base_form(protocol_version="asteria.rig.v0"), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_proto.status_code == 400
            assert r_proto.json()["reason_code"] == "UNSUPPORTED_PROTOCOL"

            # Unsupported category & rig_target
            r_cat = client.post("/", headers=alt_hdrs, data=_base_form(category="animal"), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_cat.status_code == 422
            assert r_cat.json()["reason_code"] == "UNSUPPORTED_TOPOLOGY"

            r_tgt = client.post("/", headers=ok_hdrs, data=_base_form(rig_target="quadruped_v1"), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_tgt.status_code == 422

            # Missing mesh upload & empty upload
            r_miss = client.post("/", headers=ok_hdrs, data=_base_form())
            assert r_miss.status_code == 400
            assert r_miss.json()["reason_code"] == "INVALID_REQUEST"

            r_empty = client.post("/", headers=ok_hdrs, data=_base_form(), files={"mesh": ("in.glb", b"", "model/gltf-binary")})
            assert r_empty.status_code == 400

            # Invalid GLB bytes
            r_corrupt = client.post("/", headers=ok_hdrs, data=_base_form(), files={"mesh": ("in.glb", b"NOT_A_GLB_FILE", "model/gltf-binary")})
            assert r_corrupt.status_code == 400
            assert r_corrupt.json()["reason_code"] == "INVALID_GLB"

            # Excessive mesh complexity rejected before invoking Blender
            dense_glb = _make_rigged_fixture_glb(
                include_skin=False,
                include_weights=False,
                include_animations=False,
                include_named_morphs=False,
                vertex_count=400000,
                tri_count=400000,
            )
            with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=AssertionError("Blender must not run for dense mesh")):
                r_dense = client.post("/", headers=ok_hdrs, data=_base_form(), files={"mesh": ("dense.glb", dense_glb, "model/gltf-binary")})
                assert r_dense.status_code == 422
                assert r_dense.json()["reason_code"] == "UNSUPPORTED_TOPOLOGY"

            # Oversized input payload (> 1 MB configured test limit)
            oversized_glb = b"glTF" + (b"\x00" * (1200 * 1024))
            r_big = client.post("/", headers=ok_hdrs, data=_base_form(), files={"mesh": ("big.glb", oversized_glb, "model/gltf-binary")})
            assert r_big.status_code == 413
            assert r_big.json()["reason_code"] == "PAYLOAD_TOO_LARGE"

        # Server token unconfigured fails closed (503)
        with patch.dict(
            os.environ,
            {"REMOTE_RIG_WORKER_TOKEN": "", "REMOTE_RIG_INFERENCE_TOKEN": "", "BLENDER_EXECUTABLE": str(fake_blender)},
            clear=False,
        ):
            r_unconf = client.post("/", headers={"Authorization": f"Bearer {token}"}, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_unconf.status_code == 503
            assert r_unconf.json()["reason_code"] == "AUTH_NOT_CONFIGURED"

    print("[OK] Worker auth, protocol, category, complexity, missing/invalid/oversized GLB validation verified")


def test_execution_failures_cleanup_concurrency_and_e2e():
    print("\n=== 3. BLENDER EXECUTION, FAILURES, CONCURRENCY, CLEANUP & E2E COMPATIBILITY ===")
    client = TestClient(worker_app_module.app)
    token = "worker_exec_secret_token_8899"
    static_glb = _make_rigged_fixture_glb(include_skin=False, include_weights=False, include_animations=False, include_named_morphs=False)
    static_sha = hashlib.sha256(static_glb).hexdigest()
    rigged_glb = _make_rigged_fixture_glb()
    rigged_sha = hashlib.sha256(rigged_glb).hexdigest()
    headers = {"Authorization": f"Bearer {token}", "X-Asteria-Worker-Token": token}

    # A. Blender unavailable -> 503
    with patch.dict(os.environ, {"REMOTE_RIG_WORKER_TOKEN": token, "BLENDER_EXECUTABLE": ""}, clear=False):
        with patch("remote_rig_worker.configuration.shutil.which", return_value=None):
            r_nob = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
            assert r_nob.status_code == 503
            assert r_nob.json()["reason_code"] == "BLENDER_UNAVAILABLE"

    with tempfile.TemporaryDirectory(prefix="asteria_fake_exe3_") as d:
        fake_blender = Path(d) / "blender.exe"
        fake_blender.write_bytes(b"MZ_FAKE")

        env = {
            "REMOTE_RIG_WORKER_TOKEN": token,
            "BLENDER_EXECUTABLE": str(fake_blender),
            "REMOTE_RIG_WORKER_TIMEOUT_SECONDS": "12",
            "REMOTE_RIG_WORKER_MAX_CONCURRENT_JOBS": "1",
        }
        tracked_out_dirs = []
        tracked_in_dirs = []

        orig_tempdir = tempfile.TemporaryDirectory

        class SpyTempDir:
            def __init__(self, *args, **kwargs):
                self._inner = orig_tempdir(*args, **kwargs)
                self._prefix = kwargs.get("prefix", "")

            def __enter__(self):
                p = Path(self._inner.__enter__())
                if self._prefix == "asteria_worker_out_":
                    tracked_out_dirs.append(p)
                elif self._prefix == "asteria_remote_in_":
                    tracked_in_dirs.append(p)
                return str(p)

            def __exit__(self, exc_type, exc_val, exc_tb):
                return self._inner.__exit__(exc_type, exc_val, exc_tb)

        with patch.dict(os.environ, env, clear=False), patch("tempfile.TemporaryDirectory", SpyTempDir):
            # B. Timeout -> 504
            with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="blender", timeout=12)):
                r_to = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_to.status_code == 504
                assert r_to.json()["reason_code"] == "RIG_TIMEOUT"

            # C. Blender process failure + token redaction -> 500
            with patch(
                "remote_rig_worker.worker_service.subprocess.run",
                return_value=SimpleNamespace(returncode=1, stdout="", stderr=f"Segfault leaking {token}"),
            ):
                r_fail = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_fail.status_code == 500
                assert r_fail.json()["reason_code"] == "RIG_FAILED"
                assert token not in r_fail.text
                assert "[REDACTED_WORKER_TOKEN]" in r_fail.text

            # D. Missing output GLB -> 500
            with patch(
                "remote_rig_worker.worker_service.subprocess.run",
                return_value=SimpleNamespace(returncode=0, stdout="", stderr=""),
            ):
                r_miss_out = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_miss_out.status_code == 500
                assert r_miss_out.json()["reason_code"] == "RIG_FAILED"

            # E. Invalid output GLB -> 500 INVALID_OUTPUT_GLB
            def mock_bad_glb(cmd, **kwargs):
                Path(cmd[cmd.index("--output") + 1]).write_bytes(b"CORRUPT_OUTPUT_GLB")
                Path(cmd[cmd.index("--status-json") + 1]).write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=mock_bad_glb):
                r_bad_glb = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_bad_glb.status_code == 500
                assert r_bad_glb.json()["reason_code"] == "INVALID_OUTPUT_GLB"

            # F. Valid static GLB without skeleton/weights -> 422 UNRIGGED_OUTPUT
            def mock_unrigged_glb(cmd, **kwargs):
                Path(cmd[cmd.index("--output") + 1]).write_bytes(static_glb)
                Path(cmd[cmd.index("--status-json") + 1]).write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=mock_unrigged_glb):
                r_unrig = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_unrig.status_code == 422
                assert r_unrig.json()["reason_code"] == "UNRIGGED_OUTPUT"

            # G. Concurrency limit enforcement (second simultaneous request gets 429 WORKER_BUSY)
            entered = threading.Event()
            release = threading.Event()

            def mock_slow_rig(cmd, **kwargs):
                entered.set()
                release.wait(timeout=5.0)
                Path(cmd[cmd.index("--output") + 1]).write_bytes(rigged_glb)
                Path(cmd[cmd.index("--status-json") + 1]).write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            holder = {}

            def run_first():
                holder["resp"] = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})

            with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=mock_slow_rig):
                t = threading.Thread(target=run_first)
                t.start()
                assert entered.wait(timeout=3.0)
                r_busy = client.post("/", headers=headers, data=_base_form(), files={"mesh": ("in.glb", static_glb, "model/gltf-binary")})
                assert r_busy.status_code == 429
                assert r_busy.json()["reason_code"] == "WORKER_BUSY"
                release.set()
                t.join(timeout=5.0)

            assert holder["resp"].status_code == 200
            assert hashlib.sha256(holder["resp"].content).hexdigest() == rigged_sha

            # H. End-to-end D.3.4 RemoteRigInferenceAdapter -> D.3.5 worker round-trip compatibility
            def mock_fast_rig(cmd, **kwargs):
                in_file = Path(cmd[cmd.index("--input") + 1])
                assert hashlib.sha256(in_file.read_bytes()).hexdigest() == static_sha
                Path(cmd[cmd.index("--output") + 1]).write_bytes(rigged_glb)
                Path(cmd[cmd.index("--status-json") + 1]).write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def bridge_requests_post(url, headers=None, files=None, data=None, timeout=None, allow_redirects=None, stream=None):
                forwarded = client.post("/", headers=headers, files=files, data=data)
                return SimpleNamespace(
                    status_code=forwarded.status_code,
                    headers=dict(forwarded.headers),
                    content=forwarded.content,
                    text=forwarded.text,
                    close=lambda: None,
                )

            rig_service.set_rig_backend_adapter(None)
            with patch.dict(
                os.environ,
                {
                    "RIGGING_ENABLED": "true",
                    "REMOTE_RIG_INFERENCE_URL": "https://worker.local/",
                    "REMOTE_RIG_INFERENCE_TOKEN": token,
                },
                clear=False,
            ):
                with patch("remote_rig_worker.worker_service.subprocess.run", side_effect=mock_fast_rig):
                    with patch("requests.post", side_effect=bridge_requests_post):
                        res_e2e = rig_service.process_rig_stage(static_glb, character_name="WorkerRoundTrip", category="human", style="anime")
                        assert res_e2e["rigged"] is True
                        assert res_e2e["rig_status"] == rig_service.RIG_STATUS_RIGGED
                        assert res_e2e["backend_used"] == "remote_rig_worker"
                        assert res_e2e["rig_capabilities"]["bone_count"] == 3
                        assert hashlib.sha256(res_e2e["glb_bytes"]).hexdigest() == rigged_sha

        assert len(tracked_in_dirs) >= 7
        assert len(tracked_out_dirs) >= 7
        for p in tracked_in_dirs + tracked_out_dirs:
            assert not p.exists(), f"Worker temporary directory leaked: {p}"

    print("[OK] Blender unavailable/failure/timeout, concurrency gate, temp cleanup, token redaction & D.3.4<->D.3.5 compatibility verified")


if __name__ == "__main__":
    test_health_and_secret_hygiene()
    test_auth_and_protocol_validation()
    test_execution_failures_cleanup_concurrency_and_e2e()
    print("\nALL PHASE D.3.5 REMOTE RIGGING WORKER TESTS PASSED!")

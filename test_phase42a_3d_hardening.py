"""
ASTERIA — Phase 4.2A: 3D Backend Reliability & Security Hardening Tests.
Tests:
1. UPLOADS_DIR usage (no CWD-relative temp upload directory).
2. Cleanup of temporary Gradio-generated mesh files in finally blocks (success & error).
3. Validated REMOTE_3D_INFERENCE_URL, REMOTE_3D_INFERENCE_TOKEN, and REMOTE_3D_TIMEOUT_SECONDS config.
4. Hardened _call_remote_custom_gpu() (auth headers, allow_redirects=False, connect/read timeout,
   HTTP 402 free-only guard, bounded streaming size, JSON error sanitization, base64 GLB support).
5. Multi-mesh Scene preservation in _apply_neural_texture_and_export_glb() (textured & untextured).
6. Multi-mesh / multi-primitive GLB validation in validate_glb_geometry().
7. Generation error sanitization before persistence in generation_service._process_generation_job().
"""

import base64
import io
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
import trimesh
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from services import config, generation_service, reconstruction_engine, rig_service, storage_service, universal_3d_engine
from test_rig_service import _build_glb_from_json_and_bin, _make_rigged_fixture_glb


def _make_sample_png_bytes(width: int = 256, height: int = 256) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(240, 240, 240))
    for y in range(40, height - 20):
        for x in range(80, width - 80):
            img.putpixel((x, y), (70, 120, 185))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_two_part_scene_glb(path: Path, textured: bool = True) -> None:
    """Writes a 2-geometry GLB Scene where each submesh alone is <800 verts / <1200 faces,
    but combined exceeds 1,200 faces (~1,284 verts / 2,560 faces)."""
    m_body = trimesh.creation.icosphere(subdivisions=3, radius=0.45)  # 642 verts, 1280 faces
    m_head = trimesh.creation.icosphere(subdivisions=3, radius=0.28)  # 642 verts, 1280 faces
    m_head.apply_translation([0.0, 0.72, 0.0])

    if textured:
        rng = np.random.default_rng(42)
        tex_arr = rng.integers(30, 230, size=(128, 128, 3), dtype=np.uint8)
        tex_img = Image.fromarray(tex_arr)
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex_img)
        m_body.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(m_body.vertices), 2)), material=mat
        )
        m_head.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(m_head.vertices), 2)), material=mat
        )

    sc = trimesh.Scene({"body_part": m_body, "head_part": m_head})
    path.write_bytes(sc.export(file_type="glb"))


def test_config_and_secret_redaction():
    secret_tok = "tok_super_secret_3d_987654"
    with patch.dict(
        os.environ,
        {
            "ASTERIA_ENV": "production",
            "REMOTE_3D_INFERENCE_URL": "https://gpu3d.example.com/generate/",
            "REMOTE_3D_INFERENCE_TOKEN": secret_tok,
            "REMOTE_3D_TIMEOUT_SECONDS": "180",
        },
        clear=False,
    ):
        cfg = config.get_3d_worker_config()
        assert cfg["configured"] is True
        assert cfg["valid"] is True
        assert cfg["url"] == "https://gpu3d.example.com/generate"
        assert cfg["has_token"] is True
        assert cfg["timeout_seconds"] == 180.0
        assert secret_tok not in json.dumps(cfg)

        redacted = config.sanitize_sensitive_text(f"Worker crashed using token={secret_tok}")
        assert secret_tok not in redacted
        assert "[REDACTED_REMOTE_3D_INFERENCE_TOKEN]" in redacted

    # HTTP non-loopback rejected in production, localhost allowed, invalid timeout clamped
    with patch.dict(
        os.environ,
        {
            "ASTERIA_ENV": "production",
            "REMOTE_3D_INFERENCE_URL": "http://remote-host.example.com:9000",
            "REMOTE_3D_TIMEOUT_SECONDS": "9999",
        },
        clear=False,
    ):
        bad_cfg = config.get_3d_worker_config()
        assert bad_cfg["configured"] is True and bad_cfg["valid"] is False
        assert bad_cfg["timeout_seconds"] == 300.0
        rt = config.validate_runtime_configuration()
        assert rt["remote_3d_configured"] is True and rt["remote_3d_valid"] is False
        assert any("REMOTE_3D_INFERENCE_URL" in w for w in rt["warnings"])

    with patch.dict(
        os.environ,
        {
            "ASTERIA_ENV": "production",
            "REMOTE_3D_INFERENCE_URL": "http://127.0.0.1:8090/infer",
            "REMOTE_3D_TIMEOUT_SECONDS": "5",
        },
        clear=False,
    ):
        local_cfg = config.get_3d_worker_config()
        assert local_cfg["valid"] is True
        assert local_cfg["timeout_seconds"] == 15.0

    print("  [PASS] 3D worker config validation, timeout clamping & secret redaction")


def test_uploads_dir_and_gradio_temp_cleanup():
    png_bytes = _make_sample_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_p42a_uploads_") as tmp_u, tempfile.TemporaryDirectory(
        prefix="asteria_p42a_cwd_"
    ) as tmp_cwd:
        uploads_dir = Path(tmp_u)
        stale_rel = Path(tmp_cwd) / "backend" / "storage" / "uploads"

        # Temporary Gradio mesh inside OS tempdir should be cleaned up in finally (success path)
        fd, g_mesh_name = tempfile.mkstemp(prefix="gradio_3d_", suffix=".glb")
        os.close(fd)
        g_mesh = Path(g_mesh_name)
        _make_two_part_scene_glb(g_mesh, textured=True)

        old_cwd = os.getcwd()
        try:
            os.chdir(tmp_cwd)
            with (
                patch.object(storage_service, "UPLOADS_DIR", uploads_dir),
                patch.dict(os.environ, {"REMOTE_3D_INFERENCE_URL": ""}, clear=False),
                patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=str(g_mesh)),
            ):
                glb_bytes, engine_used, stats = reconstruction_engine.reconstruct_neural_3d(
                    png_bytes, "Sora", style="stylized"
                )
                assert engine_used == "neural_trellis_360_pbr"
                assert stats["texture_mode"] == "ai_multiview_pbr"
                assert len(glb_bytes) > 40000
        finally:
            os.chdir(old_cwd)

        assert not stale_rel.exists(), "Must never create CWD-relative backend/storage/uploads"
        assert not g_mesh.exists(), "Temporary Gradio mesh must be cleaned up on success"
        assert list(uploads_dir.iterdir()) == [], "Temp input PNGs in UPLOADS_DIR must be cleaned up"

        # Also clean up Gradio temp mesh if _apply_neural_texture_and_export_glb fails
        fd2, g_bad_name = tempfile.mkstemp(prefix="gradio_3d_fail_", suffix=".glb")
        os.close(fd2)
        g_bad = Path(g_bad_name)
        g_bad.write_bytes(b"corrupt")

        with (
            patch.object(storage_service, "UPLOADS_DIR", uploads_dir),
            patch.dict(os.environ, {"REMOTE_3D_INFERENCE_URL": ""}, clear=False),
            patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=str(g_bad)),
        ):
            try:
                reconstruction_engine.reconstruct_neural_3d(png_bytes, "SoraFail")
                raise AssertionError("Expected error on corrupt Gradio GLB")
            except Exception:
                pass
        assert not g_bad.exists(), "Temporary Gradio mesh must be cleaned up on failure too"

    print("  [PASS] UPLOADS_DIR isolation and Gradio temp mesh cleanup")


class _MockResp:
    def __init__(self, status_code=200, content=b"", headers=None, chunks=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self._chunks = chunks
        self.closed = False

    def iter_content(self, chunk_size=65536):
        if self._chunks is not None:
            for c in self._chunks:
                yield c
        elif self.content:
            yield self.content

    @property
    def text(self):
        return self.content.decode("utf-8", errors="replace")

    def close(self):
        self.closed = True


def test_hardened_remote_custom_gpu_and_priority():
    png_bytes = _make_sample_png_bytes()
    secret_tok = "tok_3d_worker_secret_xyz"

    with tempfile.TemporaryDirectory(prefix="asteria_p42a_remote_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        img_p = tmp_p / "input.png"
        img_p.write_bytes(png_bytes)

        # Build a valid textured GLB payload
        sample_glb_path = tmp_p / "sample.glb"
        _make_two_part_scene_glb(sample_glb_path, textured=True)
        valid_glb = sample_glb_path.read_bytes()

        env_cfg = {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "true",
            "REMOTE_3D_INFERENCE_URL": "https://3d-worker.example.com/generate",
            "REMOTE_3D_INFERENCE_TOKEN": secret_tok,
            "REMOTE_3D_TIMEOUT_SECONDS": "140",
        }

        with patch.dict(os.environ, env_cfg, clear=False):
            # 1. Sends auth headers, allow_redirects=False, tuple timeout, stream=True
            captured = {}

            def ok_post(url, **kwargs):
                captured["url"] = url
                captured["kwargs"] = kwargs
                return _MockResp(status_code=200, content=valid_glb, headers={"Content-Type": "model/gltf-binary"})

            with patch.object(requests, "post", side_effect=ok_post):
                out_path = reconstruction_engine._call_remote_custom_gpu(
                    "https://3d-worker.example.com/generate", img_p, "stylized", extra_images=[png_bytes]
                )
                assert out_path and Path(out_path).read_bytes() == valid_glb
                assert captured["kwargs"]["allow_redirects"] is False
                assert captured["kwargs"]["stream"] is True
                assert captured["kwargs"]["timeout"] == (10.0, 140.0)
                assert captured["kwargs"]["headers"]["Authorization"] == f"Bearer {secret_tok}"
                assert captured["kwargs"]["headers"]["X-Asteria-Worker-Token"] == secret_tok
                assert len(captured["kwargs"]["files"]) == 2
                Path(out_path).unlink(missing_ok=True)

            # 2. JSON glb_base64 response works cleanly
            b64_resp = json.dumps({"glb_base64": base64.b64encode(valid_glb).decode("ascii")}).encode("utf-8")
            with patch.object(
                requests,
                "post",
                return_value=_MockResp(status_code=200, content=b64_resp, headers={"Content-Type": "application/json"}),
            ):
                out_b64 = reconstruction_engine._call_remote_custom_gpu(
                    "https://3d-worker.example.com/generate", img_p, "cartoon"
                )
                assert out_b64 and Path(out_b64).read_bytes() == valid_glb
                Path(out_b64).unlink(missing_ok=True)

            # 3. Redirect blocked
            with patch.object(requests, "post", return_value=_MockResp(status_code=302)):
                try:
                    reconstruction_engine._call_remote_custom_gpu("https://3d-worker.example.com/generate", img_p, "stylized")
                    raise AssertionError("Expected redirect rejection")
                except RuntimeError as e:
                    assert "redirect" in str(e).lower()

            # 4. HTTP 402 free-only guard
            with patch.object(requests, "post", return_value=_MockResp(status_code=402)):
                try:
                    reconstruction_engine._call_remote_custom_gpu("https://3d-worker.example.com/generate", img_p, "stylized")
                    raise AssertionError("Expected HTTP 402 rejection")
                except RuntimeError as e:
                    assert "payment" in str(e).lower()

            # 5. JSON error sanitized
            err_json = json.dumps({"error": f"Worker boom with {secret_tok}"}).encode("utf-8")
            with patch.object(
                requests,
                "post",
                return_value=_MockResp(status_code=500, content=err_json, headers={"Content-Type": "application/json"}),
            ):
                try:
                    reconstruction_engine._call_remote_custom_gpu("https://3d-worker.example.com/generate", img_p, "stylized")
                    raise AssertionError("Expected HTTP 500 RuntimeError")
                except RuntimeError as e:
                    assert secret_tok not in str(e)
                    assert "[REDACTED_REMOTE_3D_INFERENCE_TOKEN]" in str(e)

            # 6. Bounded streaming output limit enforced
            with (
                patch.object(reconstruction_engine, "MAX_REMOTE_3D_OUTPUT_BYTES", 1024),
                patch.object(requests, "post", return_value=_MockResp(status_code=200, chunks=[b"x" * 700, b"y" * 700])),
            ):
                try:
                    reconstruction_engine._call_remote_custom_gpu("https://3d-worker.example.com/generate", img_p, "stylized")
                    raise AssertionError("Expected size cap rejection")
                except RuntimeError as e:
                    assert "exceeds maximum" in str(e).lower()

            # 7. Provider priority preserved: remote fail falls back to TRELLIS
            fd, trellis_glb_name = tempfile.mkstemp(prefix="trellis_fallback_", suffix=".glb")
            os.close(fd)
            Path(trellis_glb_name).write_bytes(valid_glb)
            with (
                patch.object(storage_service, "UPLOADS_DIR", tmp_p),
                patch.object(requests, "post", side_effect=requests.ConnectionError("offline")),
                patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=trellis_glb_name),
            ):
                out_bytes, engine_used, _ = reconstruction_engine.reconstruct_neural_3d(png_bytes, "FallbackTest")
                assert engine_used == "neural_trellis_360_pbr" and len(out_bytes) > 40000
            assert not Path(trellis_glb_name).exists()

    print("  [PASS] Hardened _call_remote_custom_gpu & preserved HF fallback priority")


def test_multi_mesh_scene_and_validation():
    png_bytes = _make_sample_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_p42a_scene_") as tmp_dir:
        tmp_p = Path(tmp_dir)

        # Untextured multi-mesh Scene -> merges BOTH meshes without dropping head_part
        untex_path = tmp_p / "untex_scene.glb"
        _make_two_part_scene_glb(untex_path, textured=False)
        out_untex_glb, untex_stats = reconstruction_engine._apply_neural_texture_and_export_glb(
            str(untex_path), png_bytes, style="cartoon"
        )
        assert untex_stats["num_vertices"] >= 1200, untex_stats
        assert untex_stats["num_triangles"] >= 2400, untex_stats
        assert untex_stats["texture_mode"] == "reference_projected_fallback"
        assert universal_3d_engine.validate_glb_geometry(out_untex_glb) is True

        # Textured multi-mesh Scene -> preserves both submeshes & ai_multiview_pbr mode
        tex_path = tmp_p / "tex_scene.glb"
        _make_two_part_scene_glb(tex_path, textured=True)
        out_tex_glb, tex_stats = reconstruction_engine._apply_neural_texture_and_export_glb(
            str(tex_path), png_bytes, style="stylized"
        )
        assert tex_stats["num_vertices"] >= 1200, tex_stats
        assert tex_stats["num_triangles"] >= 2400, tex_stats
        assert tex_stats["texture_mode"] == "ai_multiview_pbr"
        reloaded = trimesh.load(trimesh.util.wrap_as_stream(out_tex_glb), file_type="glb")
        assert isinstance(reloaded, trimesh.Scene) and len(reloaded.geometry) == 2

    # Direct validate_glb_geometry multi-mesh fixture where mesh[0] alone would fail (<800 verts, flat Z)
    multi_gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"mesh": 0}, {"mesh": 1}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": 2}, "indices": 3, "material": 0}]},
        ],
        "materials": [{"name": "M"}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 400, "type": "VEC3", "min": [-0.1, 0.0, 0.0], "max": [0.1, 0.2, 0.05]},
            {"bufferView": 0, "componentType": 5123, "count": 1800, "type": "SCALAR"},
            {"bufferView": 0, "componentType": 5126, "count": 600, "type": "VEC3", "min": [-0.4, 0.0, -0.25], "max": [0.4, 1.7, 0.25]},
            {"bufferView": 0, "componentType": 5123, "count": 2700, "type": "SCALAR"},
        ],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 42000}],
        "buffers": [{"byteLength": 42000}],
    }
    multi_glb = _build_glb_from_json_and_bin(multi_gltf, bin_size=42000)
    assert universal_3d_engine.validate_glb_geometry(multi_glb) is True

    # Flat across all meshes must still fail
    multi_gltf["accessors"][2]["min"] = [-0.4, 0.0, 0.0]
    multi_gltf["accessors"][2]["max"] = [0.4, 1.7, 0.04]
    flat_glb = _build_glb_from_json_and_bin(multi_gltf, bin_size=42000)
    try:
        universal_3d_engine.validate_glb_geometry(flat_glb)
        raise AssertionError("Expected flat multi-mesh GLB rejection")
    except ValueError as ve:
        assert "depth" in str(ve).lower()

    print("  [PASS] Multi-mesh Scene export & multi-primitive GLB validation")


def test_generation_error_sanitization():
    png_bytes = _make_sample_png_bytes()
    b64_png = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
    secret_tok = "tok_leak_in_exception_12345"

    rig_service.set_rig_backend_adapter(None)
    with patch.dict(os.environ, {"REMOTE_3D_INFERENCE_TOKEN": secret_tok}, clear=False):
        with patch.object(
            generation_service,
            "generate_character_3d",
            side_effect=RuntimeError(f"3D pipeline crashed with bearer {secret_tok}"),
        ):
            job_id = generation_service.create_generation_job(
                character_name="LeakCheck",
                images=[{"filename": "ref.png", "data_url": b64_png}],
                mode="quick",
                style="stylized",
                user_id="usr_p42a_err",
            )
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                st = generation_service.get_job_status(job_id)
                if st and st.get("status") == "failed":
                    final_job = dict(st)
                    break
                time.sleep(0.02)

            with generation_service._LOCK:
                generation_service._JOBS.pop(job_id, None)

            assert final_job is not None
            assert secret_tok not in (final_job.get("error") or "")
            assert secret_tok not in (final_job.get("stage") or "")
            assert "[REDACTED_REMOTE_3D_INFERENCE_TOKEN]" in (final_job.get("error") or "")

    print("  [PASS] Generation job error sanitization before persistence")


if __name__ == "__main__":
    print("\n=== PHASE 4.2A: 3D BACKEND RELIABILITY HARDENING TESTS ===")
    test_config_and_secret_redaction()
    test_uploads_dir_and_gradio_temp_cleanup()
    test_hardened_remote_custom_gpu_and_priority()
    test_multi_mesh_scene_and_validation()
    test_generation_error_sanitization()
    print("\nALL PHASE 4.2A 3D HARDENING TESTS PASSED!")

"""
ASTERIA — Phase 4.2D.1: Mocked CPU Unit & Integration Tests for TrellisInferenceAdapter.
Tests lazy initialization, CUDA & VRAM guards, missing dependency errors,
repo/revision resolution, model loading failures, inference failures/timeouts,
GLB export & validation, temporary-file cleanup, pipeline reuse across requests,
and /health readiness reporting without installing PyTorch/TRELLIS or downloading weights.
"""

import io
import os
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_3d_worker import app as worker_app_module
from remote_3d_worker import worker_service
from test_phase42a_3d_hardening import _make_two_part_scene_glb


def _make_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (242, 240, 234))
    for y in range(20, height - 12):
        for x in range(36, width - 36):
            img.putpixel((x, y), (70, 120, 185))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_fake_torch(cuda_available: bool = True, vram_gb: float = 24.0):
    empty_cache_calls = {"count": 0}

    class _CudaMod:
        @staticmethod
        def is_available():
            return cuda_available

        @staticmethod
        def get_device_properties(idx: int):
            return SimpleNamespace(total_memory=int(vram_gb * (1024 ** 3)))

        @staticmethod
        def empty_cache():
            empty_cache_calls["count"] += 1

    mod = types.ModuleType("torch")
    mod.cuda = _CudaMod()
    return mod, empty_cache_calls


def _install_fake_trellis_modules(valid_glb: bytes, state: dict):
    """Builds lightweight in-memory trellis.pipelines and trellis.utils.postprocessing_utils modules."""
    trellis_pkg = types.ModuleType("trellis")
    pipelines_mod = types.ModuleType("trellis.pipelines")
    utils_mod = types.ModuleType("trellis.utils")
    postproc_mod = types.ModuleType("trellis.utils.postprocessing_utils")

    class FakePipeline:
        def __init__(self, loaded_from: str):
            self.loaded_from = loaded_from
            self.on_cuda = False

        @classmethod
        def from_pretrained(cls, path: str):
            state["from_pretrained_calls"].append(path)
            if state.get("raise_on_load"):
                raise state["raise_on_load"]
            return cls(path)

        def cuda(self):
            self.on_cuda = True
            return self

        def run(self, image, **kwargs):
            state["run_calls"].append({"image": image, "kwargs": kwargs})
            if state.get("raise_on_run"):
                raise state["raise_on_run"]
            if state.get("incomplete_outputs"):
                return {"gaussian": ["g0"]}
            return {"gaussian": ["g0"], "mesh": ["m0"]}

        def run_multi_image(self, images, **kwargs):
            state["multi_calls"].append({"count": len(images), "kwargs": kwargs})
            if state.get("raise_on_run"):
                raise state["raise_on_run"]
            return {"gaussian": ["g0"], "mesh": ["m0"]}

    class FakeGLBExport:
        def export(self, out_path: str):
            state["export_paths"].append(Path(out_path))
            payload = state.get("export_bytes", valid_glb)
            Path(out_path).write_bytes(payload)
            return payload

    def to_glb(gaussian, mesh, simplify=0.95, texture_size=1024):
        state["to_glb_calls"].append({"simplify": simplify, "texture_size": texture_size})
        return FakeGLBExport()

    pipelines_mod.TrellisImageTo3DPipeline = FakePipeline
    postproc_mod.to_glb = to_glb
    utils_mod.postprocessing_utils = postproc_mod
    trellis_pkg.pipelines = pipelines_mod
    trellis_pkg.utils = utils_mod

    return {
        "trellis": trellis_pkg,
        "trellis.pipelines": pipelines_mod,
        "trellis.utils": utils_mod,
        "trellis.utils.postprocessing_utils": postproc_mod,
    }


def _fresh_state(valid_glb: bytes) -> dict:
    return {
        "from_pretrained_calls": [],
        "run_calls": [],
        "multi_calls": [],
        "to_glb_calls": [],
        "export_paths": [],
        "export_bytes": valid_glb,
        "raise_on_load": None,
        "raise_on_run": None,
        "incomplete_outputs": False,
    }


def test_cuda_vram_and_missing_dependency_guards():
    print("\n=== 1. TRELLIS CUDA, VRAM & DEPENDENCY GUARDS ===")
    adapter = worker_service.TrellisInferenceAdapter()
    assert adapter.supports_lazy_load is True
    assert adapter.is_ready() is False

    png_bytes = _make_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_trellis_guard_") as tmp_dir:
        img_p = Path(tmp_dir) / "hero.png"
        img_p.write_bytes(png_bytes)

        # A. CUDA unavailable -> 503 GPU_UNAVAILABLE
        fake_torch_no_cuda, _ = _make_fake_torch(cuda_available=False, vram_gb=24.0)
        with patch.dict(sys.modules, {"torch": fake_torch_no_cuda}):
            assert adapter.is_gpu_available() is False
            try:
                adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected GPU_UNAVAILABLE")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "GPU_UNAVAILABLE"

        # B. Insufficient VRAM (8 GB < 14 GB) -> 503 INSUFFICIENT_VRAM
        fake_torch_low_vram, _ = _make_fake_torch(cuda_available=True, vram_gb=8.0)
        with (
            patch.dict(sys.modules, {"torch": fake_torch_low_vram}),
            patch.dict(os.environ, {"TRELLIS_MIN_VRAM_GB": "14.0"}, clear=False),
        ):
            assert adapter.is_gpu_available() is True
            try:
                adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected INSUFFICIENT_VRAM")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "INSUFFICIENT_VRAM"
                assert adapter.is_ready() is False

        # C. CUDA + VRAM ok, missing `trellis` package -> 503 DEPENDENCY_MISSING
        fake_torch_ok, _ = _make_fake_torch(cuda_available=True, vram_gb=24.0)
        with patch.dict(sys.modules, {"torch": fake_torch_ok, "trellis": None, "trellis.pipelines": None}):
            try:
                adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected DEPENDENCY_MISSING")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "DEPENDENCY_MISSING"
                assert adapter.is_ready() is False

    print("[OK] Lazy guards enforce CUDA, minimum VRAM, and TRELLIS dependencies cleanly")


def test_lazy_init_reuse_revision_and_failures():
    print("\n=== 2. LAZY LOADING, MODEL REUSE, REVISION & FAILURE MODES ===")
    with tempfile.TemporaryDirectory(prefix="asteria_trellis_unit_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_file = tmp_p / "fixture.glb"
        _make_two_part_scene_glb(glb_file, textured=True)
        valid_glb = glb_file.read_bytes()

        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png_bytes(160, 220))
        extra_p = tmp_p / "side.png"
        extra_p.write_bytes(_make_png_bytes(160, 220))

        # A. Model load failure with secret redaction
        token = "trellis_secret_tok_5511"
        state = _fresh_state(valid_glb)
        state["raise_on_load"] = RuntimeError(f"HF hub timeout using {token}")
        fake_torch, empty_calls = _make_fake_torch(cuda_available=True, vram_gb=24.0)
        fake_mods = _install_fake_trellis_modules(valid_glb, state)

        adapter = worker_service.TrellisInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": fake_torch, **fake_mods}),
            patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": token}, clear=False),
        ):
            try:
                adapter.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 7, 120.0)
                raise AssertionError("Expected MODEL_LOAD_FAILED")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "MODEL_LOAD_FAILED"
                assert token not in we.message
                assert "[REDACTED_WORKER_TOKEN]" in we.message
                assert adapter.is_ready() is False

        # B. Pinned repo + revision snapshot_download, lazy init once, reuse across single + multi-view calls
        state2 = _fresh_state(valid_glb)
        fake_torch2, empty_calls2 = _make_fake_torch(cuda_available=True, vram_gb=24.0)
        fake_mods2 = _install_fake_trellis_modules(valid_glb, state2)
        adapter2 = worker_service.TrellisInferenceAdapter()

        fake_hf = types.ModuleType("huggingface_hub")
        snap_calls = []

        def fake_snapshot_download(repo_id: str, revision: str):
            snap_calls.append((repo_id, revision))
            return str(tmp_p / "pinned_trellis_snapshot")

        fake_hf.snapshot_download = fake_snapshot_download

        with (
            patch.dict(sys.modules, {"torch": fake_torch2, "huggingface_hub": fake_hf, **fake_mods2}),
            patch.dict(
                os.environ,
                {
                    "TRELLIS_MODEL_REPO": "microsoft/TRELLIS-image-large",
                    "TRELLIS_MODEL_REVISION": "abc123pinned",
                    "TRELLIS_MESH_SIMPLIFY": "0.94",
                    "TRELLIS_SS_STEPS": "10",
                    "TRELLIS_SLAT_STEPS": "14",
                },
                clear=False,
            ),
        ):
            assert adapter2.is_ready() is False
            out1 = adapter2.generate_glb(img_p, [], "cartoon", "cartoon", 1024, True, 42, 120.0)
            assert out1 == valid_glb
            assert adapter2.is_ready() is True
            assert len(snap_calls) == 1 and snap_calls[0] == ("microsoft/TRELLIS-image-large", "abc123pinned")
            assert len(state2["from_pretrained_calls"]) == 1
            assert len(state2["run_calls"]) == 1
            assert state2["to_glb_calls"][-1] == {"simplify": 0.94, "texture_size": 1024}
            assert not state2["export_paths"][-1].parent.exists(), "Intermediate export temp dir must be cleaned up"

            # Second request with multi-view images MUST reuse existing pipeline (no second from_pretrained!)
            out2 = adapter2.generate_glb(img_p, [extra_p], "realistic", "human", 512, False, 99, 120.0)
            assert out2 == valid_glb
            assert len(state2["from_pretrained_calls"]) == 1, "Pipeline must load once and reuse across requests"
            assert len(state2["multi_calls"]) == 1 and state2["multi_calls"][0]["count"] == 2
            assert empty_calls2["count"] == 2

            # C. Corrupt/invalid exported GLB rejected
            state2["export_bytes"] = b"INVALID_GLB_DATA"
            try:
                adapter2.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected INVALID_OUTPUT_GLB")
            except worker_service.WorkerError as we:
                assert we.status_code == 500 and we.reason_code == "INVALID_OUTPUT_GLB"
                assert not state2["export_paths"][-1].parent.exists()

            # D. Incomplete pipeline output rejected cleanly
            state2["export_bytes"] = valid_glb
            state2["incomplete_outputs"] = True
            try:
                adapter2.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected GENERATION_FAILED")
            except worker_service.WorkerError as we:
                assert we.status_code == 500 and we.reason_code == "GENERATION_FAILED"
            state2["incomplete_outputs"] = False

            # E. Inference exception & empty_cache cleanup
            prev_empty = empty_calls2["count"]
            state2["raise_on_run"] = RuntimeError("CUDA out of memory")
            try:
                adapter2.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected GENERATION_FAILED")
            except worker_service.WorkerError as we:
                assert we.status_code == 500 and we.reason_code == "GENERATION_FAILED"
                assert "CUDA out of memory" in we.message
            assert empty_calls2["count"] == prev_empty + 1
            state2["raise_on_run"] = None

            # F. Invalid/missing input image rejected
            try:
                adapter2.generate_glb(tmp_p / "missing.png", [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected INVALID_IMAGE")
            except worker_service.WorkerError as we:
                assert we.status_code == 400 and we.reason_code == "INVALID_IMAGE"

    print("[OK] Lazy initialization, revision loading, pipeline reuse, GLB checks & cleanup verified")


def test_worker_api_and_health_readiness_integration():
    print("\n=== 3. WORKER API & /health READINESS INTEGRATION ===")
    client = TestClient(worker_app_module.app)
    token = "trellis_worker_api_tok_9900"
    png_bytes = _make_png_bytes(128, 128)

    with tempfile.TemporaryDirectory(prefix="asteria_trellis_api_") as tmp_dir:
        glb_file = Path(tmp_dir) / "valid.glb"
        _make_two_part_scene_glb(glb_file, textured=True)
        valid_glb = glb_file.read_bytes()

        state = _fresh_state(valid_glb)
        fake_torch, _ = _make_fake_torch(cuda_available=True, vram_gb=24.0)
        fake_mods = _install_fake_trellis_modules(valid_glb, state)
        fresh_trellis = worker_service.TrellisInferenceAdapter()

        worker_service.set_inference_adapter(None)
        try:
            with (
                patch.dict(sys.modules, {"torch": fake_torch, **fake_mods}),
                patch.dict(worker_service._BUILTIN_ADAPTERS, {"trellis": fresh_trellis}),
                patch.dict(
                    os.environ,
                    {
                        "REMOTE_3D_WORKER_TOKEN": token,
                        "REMOTE_3D_MODEL_BACKEND": "trellis",
                        "TRELLIS_MODEL_REPO": "microsoft/TRELLIS-image-large",
                    },
                    clear=False,
                ),
            ):
                # Before first request: GPU available, model NOT loaded yet (lazy)
                h_before = client.get("/health").json()
                assert h_before["gpu_available"] is True
                assert h_before["model_loaded"] is False
                assert h_before["adapter_ready"] is False
                assert h_before["model_repo"] == "microsoft/TRELLIS-image-large"
                assert token not in str(h_before)

                # First POST / triggers lazy model initialization & exports GLB
                res1 = client.post(
                    "/",
                    headers={"Authorization": f"Bearer {token}"},
                    data={
                        "protocol_version": "asteria.3d.v1",
                        "style": "anime",
                        "category": "cartoon",
                        "output_format": "glb",
                        "texture_size": "1024",
                        "remove_background": "true",
                        "seed": "42",
                    },
                    files={"image": ("character.png", png_bytes, "image/png")},
                )
                assert res1.status_code == 200, res1.text
                assert res1.headers.get("x-asteria-protocol-version") == "asteria.3d.v1"
                assert res1.headers.get("x-asteria-model-backend") == "trellis"
                assert res1.content == valid_glb

                # After first request: /healthz reports model_loaded=True and status=ok
                h_after = client.get("/healthz").json()
                assert h_after["status"] == "ok"
                assert h_after["gpu_available"] is True
                assert h_after["model_loaded"] is True
                assert h_after["adapter_ready"] is True
                assert h_after["worker_ready"] is True

                # Second POST / reuses initialized pipeline (from_pretrained still 1)
                res2 = client.post(
                    "/",
                    headers={"X-Asteria-Worker-Token": token},
                    data={
                        "protocol_version": "asteria.3d.v1",
                        "style": "stylized",
                        "category": "human",
                        "output_format": "glb",
                        "texture_size": "1024",
                    },
                    files={"image": ("character2.png", png_bytes, "image/png")},
                )
                assert res2.status_code == 200
                assert len(state["from_pretrained_calls"]) == 1
                assert len(state["run_calls"]) == 2
        finally:
            worker_service.set_inference_adapter(None)

    print("[OK] /health readiness transitions & end-to-end POST / pipeline reuse verified")


if __name__ == "__main__":
    test_cuda_vram_and_missing_dependency_guards()
    test_lazy_init_reuse_revision_and_failures()
    test_worker_api_and_health_readiness_integration()
    print("\nALL PHASE 4.2D.1 TRELLIS ADAPTER CPU TESTS PASSED!")

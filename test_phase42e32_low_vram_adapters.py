"""
ASTERIA — Phase 4.2E.3.2: Real SPAR3D + TripoSR Adapters & TRELLIS Low-VRAM Tests.
Verifies without GPU hardware or downloading model weights:
1. TRELLIS automatic stage-wise CPU offload on < 20 GB GPUs (e.g., 16 GB T4) vs full pipe.cuda() on >= 20 GB.
2. Spar3dInferenceAdapter lazy guards, low-VRAM toggle (< 12 GB), remesh/autocast flow, GLB export, and FastAPI integration.
3. TriposrInferenceAdapter lazy guards, chunk-size tuning (< 8 GB), baked UV texture & vertex-color fallback, and FastAPI integration.
"""

import io
import os
import sys
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_3d_worker import app as worker_app_module
from remote_3d_worker import configuration as worker_cfg
from remote_3d_worker import worker_service
from test_phase42a_3d_hardening import _make_two_part_scene_glb


def _make_png(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (236, 239, 244))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_fake_torch(cuda_available: bool = True, vram_gb: float = 16.0, arch: tuple = (7, 5)):
    empty_calls = {"count": 0}
    autocast_calls = []

    @contextmanager
    def _no_grad():
        yield

    @contextmanager
    def _autocast(device_type="cuda", dtype=None):
        autocast_calls.append((device_type, dtype))
        yield

    class _Cuda:
        @staticmethod
        def is_available():
            return cuda_available

        @staticmethod
        def device_count():
            return 1 if cuda_available else 0

        @staticmethod
        def get_device_properties(idx: int):
            return SimpleNamespace(total_memory=int(vram_gb * (1024 ** 3)))

        @staticmethod
        def get_device_capability(idx: int):
            return arch

        @staticmethod
        def empty_cache():
            empty_calls["count"] += 1

    mod = types.ModuleType("torch")
    mod.cuda = _Cuda()
    mod.version = SimpleNamespace(cuda="12.1")
    mod.no_grad = _no_grad
    mod.autocast = _autocast
    mod.bfloat16 = "torch.bfloat16"
    return mod, empty_calls, autocast_calls


def test_trellis_low_vram_stage_offload():
    print("\n=== 1. TRELLIS STAGE CPU OFFLOAD ON 16 GB T4 VS 24 GB ===")
    with tempfile.TemporaryDirectory(prefix="asteria_p42e32_trellis_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png())

        class FakeSubmodule:
            def __init__(self, name: str, device_log: list):
                self.name = name
                self.device = "cpu"
                self._hooks = []
                self._device_log = device_log

            def cuda(self):
                self.device = "cuda"
                return self

            def cpu(self):
                self.device = "cpu"
                return self

            def register_forward_pre_hook(self, fn):
                self._hooks.append(fn)

                class _Handle:
                    def __init__(self, lst, hook):
                        self._lst = lst
                        self._hook = hook

                    def remove(self):
                        if self._hook in self._lst:
                            self._lst.remove(self._hook)

                return _Handle(self._hooks, fn)

            def forward(self, all_models: dict):
                for h in list(self._hooks):
                    h(self, ())
                on_cuda = [k for k, m in all_models.items() if m.device == "cuda"]
                self._device_log.append((self.name, list(on_cuda)))

        trellis_state = {"pipe_cuda_calls": 0, "device_log": []}
        trellis_pkg = types.ModuleType("trellis")
        pipelines_mod = types.ModuleType("trellis.pipelines")
        utils_mod = types.ModuleType("trellis.utils")
        postproc_mod = types.ModuleType("trellis.utils.postprocessing_utils")

        class StagePipe:
            def __init__(self):
                self.models = {
                    "image_cond_model": FakeSubmodule("image_cond_model", trellis_state["device_log"]),
                    "sparse_structure_flow_model": FakeSubmodule(
                        "sparse_structure_flow_model", trellis_state["device_log"]
                    ),
                    "slat_decoder_mesh": FakeSubmodule("slat_decoder_mesh", trellis_state["device_log"]),
                }

            @classmethod
            def from_pretrained(cls, source: str):
                return cls()

            def cuda(self):
                trellis_state["pipe_cuda_calls"] += 1
                for m in self.models.values():
                    m.cuda()
                return self

            def run(self, image, **kwargs):
                for m in self.models.values():
                    m.forward(self.models)
                return {"gaussian": ["g0"], "mesh": ["m0"]}

        class GLBObj:
            def export(self, out_p: str):
                Path(out_p).write_bytes(valid_glb)
                return valid_glb

        pipelines_mod.TrellisImageTo3DPipeline = StagePipe
        postproc_mod.to_glb = lambda *a, **k: GLBObj()
        utils_mod.postprocessing_utils = postproc_mod
        trellis_pkg.pipelines = pipelines_mod
        trellis_pkg.utils = utils_mod
        fake_mods = {
            "trellis": trellis_pkg,
            "trellis.pipelines": pipelines_mod,
            "trellis.utils": utils_mod,
            "trellis.utils.postprocessing_utils": postproc_mod,
        }

        # A. 16 GB VRAM (T4) + TRELLIS_LOW_VRAM=auto activates stage offload without upfront pipe.cuda()
        torch_t4, empty_t4, _ = _make_fake_torch(cuda_available=True, vram_gb=16.0, arch=(7, 5))
        adapter = worker_service.TrellisInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": torch_t4, **fake_mods}),
            patch.dict(os.environ, {"TRELLIS_LOW_VRAM": "auto"}, clear=False),
        ):
            out_glb = adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
            assert out_glb == valid_glb
            assert trellis_state["pipe_cuda_calls"] == 0, "Stage offload must skip upfront pipe.cuda()"
            assert adapter.is_cpu_offload_enabled() is True
            # At every stage forward pass, ONLY that submodule resided on CUDA!
            assert len(trellis_state["device_log"]) == 3
            for stage_name, active_cuda in trellis_state["device_log"]:
                assert active_cuda == [stage_name], f"Expected only {stage_name} on CUDA, got {active_cuda}"
            # After completion, all submodules swept back to CPU
            assert all(m.device == "cpu" for m in adapter._pipeline.models.values())
            assert empty_t4["count"] >= 4

        # B. 24 GB VRAM + TRELLIS_LOW_VRAM=auto keeps full pipe.cuda()
        trellis_state2 = {"pipe_cuda_calls": 0, "device_log": []}
        torch_24, _, _ = _make_fake_torch(cuda_available=True, vram_gb=24.0, arch=(8, 6))
        adapter_24 = worker_service.TrellisInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": torch_24, **fake_mods}),
            patch.dict(os.environ, {"TRELLIS_LOW_VRAM": "auto"}, clear=False),
        ):
            adapter_24.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
            assert adapter_24.is_cpu_offload_enabled() is False
            assert trellis_state["pipe_cuda_calls"] == 1

    print("[OK] TRELLIS stage CPU offload verified (only 1 submodule active on 16 GB; full CUDA on 24 GB)")


def test_spar3d_real_adapter_and_e2e():
    print("\n=== 2. REAL SPAR3D ADAPTER GUARDS, LOW-VRAM MODE & E2E API ===")
    worker_service.reset_adapter_registry()
    with tempfile.TemporaryDirectory(prefix="asteria_p42e32_spar3d_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "spar.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png())

        adapter = worker_service.Spar3dInferenceAdapter()
        assert adapter.supports_lazy_load is True and adapter.is_ready() is False

        # A. Guards: < 7 GB -> INSUFFICIENT_VRAM; missing `spar3d` -> DEPENDENCY_MISSING
        t_5gb, _, _ = _make_fake_torch(cuda_available=True, vram_gb=5.0)
        with patch.dict(sys.modules, {"torch": t_5gb}):
            try:
                adapter.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 42, 120.0)
                raise AssertionError("Expected INSUFFICIENT_VRAM")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "INSUFFICIENT_VRAM"

        t_8gb, _, _ = _make_fake_torch(cuda_available=True, vram_gb=8.0)
        with patch.dict(sys.modules, {"torch": t_8gb, "spar3d": None, "spar3d.system": None}):
            try:
                adapter.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 42, 120.0)
                raise AssertionError("Expected DEPENDENCY_MISSING")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "DEPENDENCY_MISSING"

        # B. Mocked `spar3d.system.SPAR3D` + low VRAM on 8 GB -> SPAR3D_LOW_VRAM=1, remesh passed, secret redacted
        call_log = {"from_pretrained": [], "run_image": [], "bg_calls": 0, "crop_calls": 0, "eval": 0}
        spar_pkg = types.ModuleType("spar3d")
        spar_sys = types.ModuleType("spar3d.system")
        spar_utils = types.ModuleType("spar3d.utils")

        class FakeMesh:
            def export(self, path: str, include_normals: bool = True):
                assert include_normals is True
                Path(path).write_bytes(valid_glb)
                return valid_glb

        class FakeSPAR3D:
            def __init__(self, raise_load=False):
                self.device = "cpu"
                self.low_vram_env = os.environ.get("SPAR3D_LOW_VRAM")

            @classmethod
            def from_pretrained(cls, repo_or_path: str):
                call_log["from_pretrained"].append((repo_or_path, os.environ.get("SPAR3D_LOW_VRAM")))
                if os.environ.get("FAIL_SPAR_LOAD") == "1":
                    tok = os.environ.get("REMOTE_3D_WORKER_TOKEN", "")
                    raise RuntimeError(f"Gated repo denied with {tok}")
                return cls()

            def to(self, dev: str):
                self.device = dev
                return self

            def eval(self):
                call_log["eval"] += 1
                return self

            def run_image(self, images, bake_resolution=1024, remesh="none", return_points=False):
                assert len(images) == 1 and images[0].mode == "RGBA"
                call_log["run_image"].append({"res": bake_resolution, "remesh": remesh})
                return [FakeMesh()], {}

        spar_sys.SPAR3D = FakeSPAR3D
        spar_utils.remove_background = lambda im, *a: (call_log.__setitem__("bg_calls", call_log["bg_calls"] + 1) or im.convert("RGBA"))
        spar_utils.foreground_crop = lambda im: (call_log.__setitem__("crop_calls", call_log["crop_calls"] + 1) or im)
        spar_pkg.system = spar_sys
        spar_pkg.utils = spar_utils

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.snapshot_download = lambda repo_id, revision: f"/cached/{repo_id}@{revision}"

        tok = "spar3d_secret_tok_6677"
        with (
            patch.dict(sys.modules, {"torch": t_8gb, "spar3d": spar_pkg, "spar3d.system": spar_sys, "spar3d.utils": spar_utils, "huggingface_hub": fake_hf}),
            patch.dict(os.environ, {"FAIL_SPAR_LOAD": "1", "REMOTE_3D_WORKER_TOKEN": tok}, clear=False),
        ):
            try:
                adapter.ensure_loaded()
                raise AssertionError("Expected MODEL_LOAD_FAILED")
            except worker_service.WorkerError as we:
                assert we.status_code == 503 and we.reason_code == "MODEL_LOAD_FAILED"
                assert tok not in we.message and "[REDACTED_WORKER_TOKEN]" in we.message
                assert adapter.is_ready() is False

        with (
            patch.dict(sys.modules, {"torch": t_8gb, "spar3d": spar_pkg, "spar3d.system": spar_sys, "spar3d.utils": spar_utils, "huggingface_hub": fake_hf}),
            patch.dict(
                os.environ,
                {
                    "FAIL_SPAR_LOAD": "0",
                    "REMOTE_3D_WORKER_TOKEN": tok,
                    "REMOTE_3D_MODEL_BACKEND": "spar3d",
                    "SPAR3D_MODEL_REVISION": "rev_spar_1",
                    "SPAR3D_LOW_VRAM": "auto",
                    "SPAR3D_REMESH_OPTION": "triangle",
                },
                clear=False,
            ),
        ):
            client = TestClient(worker_app_module.app)
            pr = client.post(
                "/",
                headers={"Authorization": f"Bearer {tok}"},
                data={
                    "protocol_version": worker_cfg.PROTOCOL_VERSION,
                    "style": "stylized",
                    "category": "cartoon",
                    "output_format": "glb",
                    "texture_size": "512",
                    "remove_background": "true",
                    "seed": "42",
                },
                files={"image": ("c.png", _make_png(), "image/png")},
            )
            assert pr.status_code == 200 and pr.content == valid_glb
            assert call_log["from_pretrained"][-1] == ("/cached/stabilityai/stable-point-aware-3d@rev_spar_1", "1")
            assert call_log["run_image"][-1] == {"res": 512, "remesh": "triangle"}
            assert call_log["bg_calls"] == 1 and call_log["crop_calls"] == 1

            hr = client.get("/health")
            hb = hr.json()
            assert hb["status"] == "ok"
            assert hb["model_backend"] == "spar3d"
            assert hb["model_repo"] == "stabilityai/stable-point-aware-3d"
            assert hb["cpu_offload_enabled"] is True

            # Unload resets readiness
            worker_service.get_active_adapter(worker_cfg.get_worker_config()).unload()
            assert hb["adapter_ready"] is True
            assert worker_service.get_active_adapter(worker_cfg.get_worker_config()).is_ready() is False

    print("[OK] SPAR3D low-VRAM, guards, remesh, E2E FastAPI & unload verified")


def test_triposr_real_adapter_and_e2e():
    print("\n=== 3. REAL TRIPOSR ADAPTER CHUNKING, BAKING, FALLBACK & E2E API ===")
    worker_service.reset_adapter_registry()
    with tempfile.TemporaryDirectory(prefix="asteria_p42e32_tsr_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "tsr.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png())

        call_log = {"chunk_sizes": [], "extract_calls": [], "bake_calls": []}
        tsr_pkg = types.ModuleType("tsr")
        tsr_sys = types.ModuleType("tsr.system")
        tsr_bake = types.ModuleType("tsr.bake_texture")
        tsr_utils = types.ModuleType("tsr.utils")

        class RawMesh:
            vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int64)

            def export(self, out_p: str):
                Path(out_p).write_bytes(valid_glb)
                return valid_glb

        class FakeTSR:
            @classmethod
            def from_pretrained(cls, source: str, config_name="config.yaml", weight_name="model.ckpt"):
                inst = cls()
                inst.renderer = SimpleNamespace(set_chunk_size=lambda cs: call_log["chunk_sizes"].append(cs))
                return inst

            def to(self, dev: str):
                return self

            def __call__(self, images, device="cuda"):
                assert len(images) == 1 and images[0].mode == "RGB"
                return ["scene_code_0"]

            def extract_mesh(self, scene_codes, has_vertex_color=True, resolution=256):
                call_log["extract_calls"].append({"has_vertex_color": has_vertex_color, "resolution": resolution})
                return [RawMesh()]

        def fake_bake(mesh, model, sc, texture_resolution=1024):
            call_log["bake_calls"].append(texture_resolution)
            return {
                "uvs": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                "colors": np.ones((16, 16, 3), dtype=np.float32) * 0.6,
            }

        tsr_sys.TSR = FakeTSR
        tsr_bake.bake_texture = fake_bake
        tsr_utils.remove_background = lambda im, *a: im.convert("RGBA")
        tsr_utils.resize_foreground = lambda im, ratio: im
        tsr_pkg.system = tsr_sys
        tsr_pkg.bake_texture = tsr_bake
        tsr_pkg.utils = tsr_utils

        # A. Low VRAM (6.5 GB < 8 GB) halves chunk size 8192 -> 4096 & bakes GLB via trimesh
        t_low, _, _ = _make_fake_torch(cuda_available=True, vram_gb=6.5)
        fake_trimesh_mods = {
            "torch": t_low,
            "tsr": tsr_pkg,
            "tsr.system": tsr_sys,
            "tsr.bake_texture": tsr_bake,
            "tsr.utils": tsr_utils,
        }

        tok = "tsr_secret_tok_4455"
        with (
            patch.dict(sys.modules, fake_trimesh_mods),
            patch.dict(
                os.environ,
                {
                    "REMOTE_3D_WORKER_TOKEN": tok,
                    "REMOTE_3D_MODEL_BACKEND": "triposr",
                    "TRIPOSR_LOW_VRAM": "auto",
                    "TRIPOSR_CHUNK_SIZE": "8192",
                    "TRIPOSR_BAKE_TEXTURE": "true",
                },
                clear=False,
            ),
        ):
            client = TestClient(worker_app_module.app)
            pr = client.post(
                "/",
                headers={"Authorization": f"Bearer {tok}"},
                data={
                    "protocol_version": worker_cfg.PROTOCOL_VERSION,
                    "style": "stylized",
                    "category": "mascot",
                    "output_format": "glb",
                    "texture_size": "512",
                    "remove_background": "true",
                    "seed": "7",
                },
                files={"image": ("m.png", _make_png(), "image/png")},
            )
            assert pr.status_code == 200
            assert pr.content[:4] == b"glTF"
            assert call_log["chunk_sizes"][-1] == 4096
            assert call_log["extract_calls"][-1]["has_vertex_color"] is False
            assert call_log["bake_calls"][-1] == 512

            hr = client.get("/health").json()
            assert hr["model_backend"] == "triposr"
            assert hr["model_repo"] == "stabilityai/TripoSR"
            assert hr["cpu_offload_enabled"] is True

        # B. 12 GB + TRIPOSR_BAKE_TEXTURE=false keeps full 8192 chunk & exports vertex-colored mesh
        worker_service.reset_adapter_registry()
        t_12, _, _ = _make_fake_torch(cuda_available=True, vram_gb=12.0)
        with (
            patch.dict(sys.modules, {**fake_trimesh_mods, "torch": t_12}),
            patch.dict(
                os.environ,
                {
                    "REMOTE_3D_WORKER_TOKEN": tok,
                    "REMOTE_3D_MODEL_BACKEND": "triposr",
                    "TRIPOSR_LOW_VRAM": "auto",
                    "TRIPOSR_CHUNK_SIZE": "8192",
                    "TRIPOSR_BAKE_TEXTURE": "false",
                },
                clear=False,
            ),
        ):
            adapter_vcol = worker_service.get_active_adapter(worker_cfg.get_worker_config())
            out_vcol = adapter_vcol.generate_glb(img_p, [], "stylized", "object", 1024, True, 42, 120.0)
            assert out_vcol == valid_glb
            assert call_log["chunk_sizes"][-1] == 8192
            assert call_log["extract_calls"][-1]["has_vertex_color"] is True
            assert adapter_vcol.is_cpu_offload_enabled() is False

    print("[OK] TripoSR low-VRAM chunking, UV baking, vertex-color fallback & E2E verified")


if __name__ == "__main__":
    test_trellis_low_vram_stage_offload()
    test_spar3d_real_adapter_and_e2e()
    test_triposr_real_adapter_and_e2e()
    print("\nALL PHASE 4.2E.3.2 SPAR3D, TRIPOSR & LOW-VRAM ADAPTER TESTS PASSED!")

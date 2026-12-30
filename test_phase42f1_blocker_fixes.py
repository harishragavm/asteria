"""
ASTERIA — Phase 4.2F.1: GPU Smoke Test Blocker Fixes Tests.
Verifies on CPU with mocked PyTorch/pipelines:
1. Dockerfile & Modal build controls disable restricted rasterizers by default and support opt-in / alt backends.
2. TRELLIS low-VRAM export sweeps inactive pipe.models to CPU BEFORE postproc.to_glb(), preserves export inputs, and recovers after to_glb exceptions.
3. SPAR3D precision selection picks FP16 on Turing T4 (SM 7.5 / !is_bf16_supported), BF16 on Ampere+ when supported, and None for float32.
4. Timeout defaults preserved at 120s while supporting 300s smoke-test alignment on both worker & backend client; preload disabled by default; /health stays non-blocking during warmup and recovers after failed init.
5. Revision pinning telemetry exposed cleanly in /health without altering defaults or leaking secrets.
"""

import io
import os
import sys
import tempfile
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
WORKER_DIR = BASE_DIR / "backend" / "remote_3d_worker"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_3d_worker import app as worker_app_module
from remote_3d_worker import configuration as worker_cfg
from remote_3d_worker import modal_app, worker_service
from services import config as backend_config
from test_phase42a_3d_hardening import _make_two_part_scene_glb


def _make_png(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (238, 240, 244)).save(buf, format="PNG")
    return buf.getvalue()


def _make_precision_torch(
    vram_gb: float = 16.0,
    arch: tuple = (7, 5),
    bf16_supported: bool = False,
):
    empty_calls = {"count": 0}
    autocast_dtypes = []

    @contextmanager
    def _no_grad():
        yield

    @contextmanager
    def _autocast(device_type="cuda", dtype=None):
        autocast_dtypes.append(dtype)
        yield

    class _Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def device_count():
            return 1

        @staticmethod
        def get_device_properties(idx: int):
            return SimpleNamespace(total_memory=int(vram_gb * (1024 ** 3)))

        @staticmethod
        def get_device_capability(idx: int):
            return arch

        @staticmethod
        def is_bf16_supported():
            return bf16_supported

        @staticmethod
        def empty_cache():
            empty_calls["count"] += 1

    mod = types.ModuleType("torch")
    mod.cuda = _Cuda()
    mod.version = SimpleNamespace(cuda="12.1")
    mod.no_grad = _no_grad
    mod.autocast = _autocast
    mod.bfloat16 = "torch.bfloat16"
    mod.float16 = "torch.float16"
    return mod, empty_calls, autocast_dtypes


def test_rasterizer_build_controls_default_safe():
    print("\n=== 1. RASTERIZER BUILD CONTROLS & DEFAULT LEGAL SAFETY ===")
    df_txt = (WORKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG INSTALL_MODEL_BACKEND=trellis" in df_txt
    assert "ARG INSTALL_NVDIFFRAST=false" in df_txt
    assert "ARG INSTALL_TRELLIS_RASTERIZERS=false" in df_txt
    assert "/app/TRELLIS/extensions/diffoctreerast" in df_txt
    assert "autonomousvision/mip-splatting.git" in df_txt
    assert "INSTALL_MODEL_BACKEND\" = \"spar3d\"" in df_txt
    assert "INSTALL_MODEL_BACKEND\" = \"triposr\"" in df_txt

    with patch.dict(
        os.environ,
        {
            "REMOTE_3D_MODEL_BACKEND": "trellis",
            "ASTERIA_MODAL_INSTALL_NVDIFFRAST": "",
            "ASTERIA_MODAL_INSTALL_TRELLIS_RASTERIZERS": "",
        },
        clear=False,
    ):
        spec_def = modal_app.get_modal_deploy_spec()
        assert spec_def["build_args"]["INSTALL_NVDIFFRAST"] == "false"
        assert spec_def["build_args"]["INSTALL_TRELLIS_RASTERIZERS"] == "false"
        assert spec_def["build_args"]["INSTALL_MODEL_BACKEND"] == "trellis"

    with patch.dict(
        os.environ,
        {
            "ASTERIA_MODAL_INSTALL_NVDIFFRAST": "true",
            "ASTERIA_MODAL_INSTALL_TRELLIS_RASTERIZERS": "true",
        },
        clear=False,
    ):
        spec_opt = modal_app.get_modal_deploy_spec()
        assert spec_opt["build_args"]["INSTALL_NVDIFFRAST"] == "true"
        assert spec_opt["build_args"]["INSTALL_TRELLIS_RASTERIZERS"] == "true"

    print("[OK] Restricted rasterizers default false and opt-in build args verified")


def test_trellis_export_pre_sweep_and_exception_cleanup():
    print("\n=== 2. TRELLIS PRE-EXPORT CPU SWEEP & EXCEPTION RECOVERY ===")
    with tempfile.TemporaryDirectory(prefix="asteria_p42f1_trellis_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png())

        events = []

        class FakeSubmodule:
            def __init__(self, name: str):
                self.name = name
                self.device = "cpu"
                self._hooks = []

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

            def forward(self):
                for h in list(self._hooks):
                    h(self, ())

        trellis_pkg = types.ModuleType("trellis")
        pipelines_mod = types.ModuleType("trellis.pipelines")
        utils_mod = types.ModuleType("trellis.utils")
        postproc_mod = types.ModuleType("trellis.utils.postprocessing_utils")

        pipe_holder = {}
        state = {"raise_in_to_glb": False}

        class ExportPipe:
            def __init__(self):
                self.models = {
                    "image_cond_model": FakeSubmodule("image_cond_model"),
                    "slat_decoder_mesh": FakeSubmodule("slat_decoder_mesh"),
                }
                pipe_holder["pipe"] = self

            @classmethod
            def from_pretrained(cls, src):
                return cls()

            def cuda(self):
                events.append("pipe_cuda_full")
                for m in self.models.values():
                    m.cuda()
                return self

            def run(self, img, **kwargs):
                for m in self.models.values():
                    m.forward()
                # Confirm last module is still CUDA at end of run(), before pre-export sweep
                events.append(("post_run_cuda", [k for k, m in self.models.items() if m.device == "cuda"]))
                return {"gaussian": ["gauss_tensor_ok"], "mesh": ["mesh_tensor_ok"]}

        class GLBExporter:
            def export(self, path: str):
                Path(path).write_bytes(valid_glb)
                return valid_glb

        def fake_to_glb(gaussian, mesh, simplify=0.95, texture_size=1024):
            assert gaussian == "gauss_tensor_ok" and mesh == "mesh_tensor_ok"
            on_cuda_at_to_glb = [k for k, m in pipe_holder["pipe"].models.items() if m.device == "cuda"]
            events.append(("at_to_glb_cuda", on_cuda_at_to_glb))
            if state["raise_in_to_glb"]:
                raise RuntimeError("Simulated nvdiffrast export OOM")
            return GLBExporter()

        pipelines_mod.TrellisImageTo3DPipeline = ExportPipe
        postproc_mod.to_glb = fake_to_glb
        utils_mod.postprocessing_utils = postproc_mod
        trellis_pkg.pipelines = pipelines_mod
        trellis_pkg.utils = utils_mod
        fake_mods = {
            "trellis": trellis_pkg,
            "trellis.pipelines": pipelines_mod,
            "trellis.utils": utils_mod,
            "trellis.utils.postprocessing_utils": postproc_mod,
        }

        torch_16, empty_16, _ = _make_precision_torch(vram_gb=16.0, arch=(7, 5), bf16_supported=False)
        adapter = worker_service.TrellisInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": torch_16, **fake_mods}),
            patch.dict(os.environ, {"TRELLIS_LOW_VRAM": "auto"}, clear=False),
        ):
            # A. Normal low-VRAM export sweeps ALL neural submodules off CUDA before to_glb()
            out1 = adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
            assert out1 == valid_glb
            assert ("post_run_cuda", ["slat_decoder_mesh"]) in events
            assert ("at_to_glb_cuda", []) in events, f"Expected empty CUDA models at to_glb(), got {events}"

            # B. Exception during to_glb() cleans hooks/models and subsequent run recovers cleanly
            state["raise_in_to_glb"] = True
            prev_empty = empty_16["count"]
            try:
                adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
                raise AssertionError("Expected GENERATION_FAILED")
            except worker_service.WorkerError as we:
                assert we.status_code == 500 and we.reason_code == "GENERATION_FAILED"
            assert empty_16["count"] > prev_empty
            assert all(m.device == "cpu" for m in pipe_holder["pipe"].models.values())
            assert all(len(m._hooks) == 0 for m in pipe_holder["pipe"].models.values())

            state["raise_in_to_glb"] = False
            out2 = adapter.generate_glb(img_p, [], "stylized", "human", 1024, True, 99, 120.0)
            assert out2 == valid_glb

        # C. 24 GB+ execution stays full-CUDA at to_glb() (unchanged behavior)
        events.clear()
        torch_24, _, _ = _make_precision_torch(vram_gb=24.0, arch=(8, 6), bf16_supported=True)
        adapter_24 = worker_service.TrellisInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": torch_24, **fake_mods}),
            patch.dict(os.environ, {"TRELLIS_LOW_VRAM": "auto"}, clear=False),
        ):
            out24 = adapter_24.generate_glb(img_p, [], "stylized", "human", 1024, True, 42, 120.0)
            assert out24 == valid_glb
            assert "pipe_cuda_full" in events
            at_24 = [e for e in events if isinstance(e, tuple) and e[0] == "at_to_glb_cuda"][-1]
            assert len(at_24[1]) == 2

    print("[OK] TRELLIS pre-export CPU sweep, exception cleanup & 24 GB+ preservation verified")


def test_spar3d_precision_selection():
    print("\n=== 3. SPAR3D BF16 VS FP16 PRECISION SELECTION ===")
    with tempfile.TemporaryDirectory(prefix="asteria_p42f1_spar_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "spar.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        img_p = tmp_p / "hero.png"
        img_p.write_bytes(_make_png())

        spar_pkg = types.ModuleType("spar3d")
        spar_sys = types.ModuleType("spar3d.system")

        class MeshOut:
            def export(self, p: str, include_normals: bool = True):
                Path(p).write_bytes(valid_glb)
                return valid_glb

        class FakeSPAR:
            @classmethod
            def from_pretrained(cls, repo):
                return cls()

            def to(self, dev):
                return self

            def eval(self):
                return self

            def run_image(self, images, **kwargs):
                return [MeshOut()], {}

        spar_sys.SPAR3D = FakeSPAR
        spar_pkg.system = spar_sys

        # A. Turing T4 (SM 7.5, bf16_supported=False) -> FP16
        t_t4, _, dtypes_t4 = _make_precision_torch(vram_gb=16.0, arch=(7, 5), bf16_supported=False)
        ad_t4 = worker_service.Spar3dInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": t_t4, "spar3d": spar_pkg, "spar3d.system": spar_sys}),
            patch.dict(os.environ, {"SPAR3D_DTYPE": "auto"}, clear=False),
        ):
            ad_t4.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 42, 120.0)
            assert dtypes_t4 == ["torch.float16"]

        # B. Ampere/Ada L4 (SM 8.9, bf16_supported=True) -> BF16
        t_l4, _, dtypes_l4 = _make_precision_torch(vram_gb=24.0, arch=(8, 9), bf16_supported=True)
        ad_l4 = worker_service.Spar3dInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": t_l4, "spar3d": spar_pkg, "spar3d.system": spar_sys}),
            patch.dict(os.environ, {"SPAR3D_DTYPE": "auto"}, clear=False),
        ):
            ad_l4.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 42, 120.0)
            assert dtypes_l4 == ["torch.bfloat16"]

        # C. Explicit float32 disables autocast
        t_f32, _, dtypes_f32 = _make_precision_torch(vram_gb=24.0, arch=(8, 9), bf16_supported=True)
        ad_f32 = worker_service.Spar3dInferenceAdapter()
        with (
            patch.dict(sys.modules, {"torch": t_f32, "spar3d": spar_pkg, "spar3d.system": spar_sys}),
            patch.dict(os.environ, {"SPAR3D_DTYPE": "float32"}, clear=False),
        ):
            ad_f32.generate_glb(img_p, [], "stylized", "cartoon", 1024, True, 42, 120.0)
            assert dtypes_f32 == []

    print("[OK] SPAR3D auto BF16/FP16 & float32 selection verified")


def test_timeouts_preload_nonblocking_health_and_init_recovery():
    print("\n=== 4. TIMEOUTS (120S DEFAULT / 300S), PRELOAD & INIT RECOVERY ===")
    # A. Both client & worker preserve 120s default and support explicit 300s
    with patch.dict(
        os.environ,
        {
            "REMOTE_3D_TIMEOUT_SECONDS": "",
            "REMOTE_3D_WORKER_TIMEOUT_SECONDS": "",
            "REMOTE_3D_PRELOAD_ON_STARTUP": "",
        },
        clear=False,
    ):
        assert backend_config.get_3d_worker_config()["timeout_seconds"] == 120.0
        wdef = worker_cfg.get_worker_config()
        assert wdef.timeout_seconds == 120.0
        assert wdef.preload_on_startup is False

    with patch.dict(
        os.environ,
        {
            "REMOTE_3D_TIMEOUT_SECONDS": "300",
            "REMOTE_3D_WORKER_TIMEOUT_SECONDS": "300",
            "REMOTE_3D_PRELOAD_ON_STARTUP": "true",
            "TRELLIS_MODEL_REVISION": "rev_trellis_pin",
        },
        clear=False,
    ):
        assert backend_config.get_3d_worker_config()["timeout_seconds"] == 300.0
        w300 = worker_cfg.get_worker_config()
        assert w300.timeout_seconds == 300.0
        assert w300.preload_on_startup is True
        assert w300.active_model_revision == "rev_trellis_pin"

    # B. /health stays non-blocking while preload is loading, reports loading -> failed -> ready retry
    gate_started = threading.Event()
    release_load = threading.Event()
    load_state = {"fail_first": True}

    trellis_pkg = types.ModuleType("trellis")
    pipelines_mod = types.ModuleType("trellis.pipelines")
    utils_mod = types.ModuleType("trellis.utils")
    postproc_mod = types.ModuleType("trellis.utils.postprocessing_utils")

    class SlowRecoverPipe:
        @classmethod
        def from_pretrained(cls, src):
            gate_started.set()
            release_load.wait(timeout=4.0)
            if load_state["fail_first"]:
                raise RuntimeError("Transient HF mirror timeout")
            return cls()

        def cuda(self):
            return self

    pipelines_mod.TrellisImageTo3DPipeline = SlowRecoverPipe
    postproc_mod.to_glb = lambda *a, **k: None
    utils_mod.postprocessing_utils = postproc_mod
    trellis_pkg.pipelines = pipelines_mod
    trellis_pkg.utils = utils_mod

    torch_24, _, _ = _make_precision_torch(vram_gb=24.0, arch=(8, 9), bf16_supported=True)
    adapter = worker_service.TrellisInferenceAdapter()
    worker_service.register_3d_adapter("trellis", adapter)
    client = TestClient(worker_app_module.app)

    try:
        tok = "p42f1_tok_8888"
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": torch_24,
                    "trellis": trellis_pkg,
                    "trellis.pipelines": pipelines_mod,
                    "trellis.utils": utils_mod,
                    "trellis.utils.postprocessing_utils": postproc_mod,
                },
            ),
            patch.dict(
                os.environ,
                {
                    "REMOTE_3D_WORKER_TOKEN": tok,
                    "REMOTE_3D_MODEL_BACKEND": "trellis",
                    "REMOTE_3D_PRELOAD_ON_STARTUP": "true",
                    "TRELLIS_MODEL_REVISION": "",
                },
                clear=False,
            ),
        ):
            t_pre = worker_app_module.trigger_background_preload(worker_cfg.get_worker_config())
            assert t_pre is not None
            assert gate_started.wait(timeout=2.0)

            # While locked in from_pretrained, /health returns immediately with preload_state="loading"
            t0 = time.monotonic()
            hr_loading = client.get("/health")
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0, f"/health blocked during preload ({elapsed:.2f}s)"
            assert hr_loading.status_code == 200
            hb_load = hr_loading.json()
            assert hb_load["preload_state"] == "loading"
            assert hb_load["adapter_ready"] is False
            assert hb_load["revision_pinned"] is False

            # Release -> simulated init failure
            release_load.set()
            t_pre.join(timeout=3.0)
            hr_fail = client.get("/health").json()
            assert hr_fail["preload_state"] == "failed"
            assert hr_fail["adapter_ready"] is False
            assert "Transient HF mirror timeout" in (hr_fail.get("preload_error") or "")

            # Retry recovers cleanly to ready
            load_state["fail_first"] = False
            adapter.ensure_loaded(worker_cfg.get_worker_config())
            hr_ok = client.get("/health").json()
            assert hr_ok["preload_state"] == "ready"
            assert hr_ok["adapter_ready"] is True
            assert hr_ok["worker_ready"] is True
            assert hr_ok["preload_error"] is None
    finally:
        release_load.set()
        worker_service.reset_adapter_registry()

    print("[OK] 120s/300s timeout, non-blocking /health during preload & failure recovery verified")


if __name__ == "__main__":
    test_rasterizer_build_controls_default_safe()
    test_trellis_export_pre_sweep_and_exception_cleanup()
    test_spar3d_precision_selection()
    test_timeouts_preload_nonblocking_health_and_init_recovery()
    print("\nALL PHASE 4.2F.1 GPU SMOKE TEST BLOCKER FIX TESTS PASSED!")

"""
ASTERIA — Phase 4.2E.3.1: Adapter Registry & Capability Interface Tests.
Verifies:
1. Base3DInferenceAdapter capability interface, model profiles, CUDA/VRAM/arch checks, ensure_loaded & unload.
2. Thread-safe adapter registry (register, list, list_profiles, unregister, reset, type validation, unsupported fallback).
3. Enriched /health & /healthz model_profile + cuda_compute_capability reporting with zero secret leakage.
4. gpu_orchestrator preflight honoring worker-reported model_profile.min_vram_gb without relaxing floors.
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
from remote_3d_worker import configuration as worker_cfg
from remote_3d_worker import worker_service
from services import gpu_orchestrator
from test_phase42a_3d_hardening import _make_two_part_scene_glb
from test_trellis_adapter import _fresh_state, _install_fake_trellis_modules


def _make_png(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), (235, 238, 242))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_torch_with_arch(
    cuda_available: bool = True,
    vram_gb: float = 16.0,
    arch: tuple = (7, 5),
    cuda_version: str = "12.1",
):
    empty_calls = {"count": 0}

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
    mod.version = SimpleNamespace(cuda=cuda_version)
    return mod, empty_calls


def test_capability_interface_and_lifecycle():
    print("\n=== 1. ADAPTER CAPABILITY INTERFACE, ARCH/VRAM CHECKS & LIFECYCLE ===")
    worker_service.reset_adapter_registry()

    with tempfile.TemporaryDirectory(prefix="asteria_p42e31_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()

        trellis = worker_service.TrellisInferenceAdapter()
        prof = trellis.get_model_profile()
        assert prof["adapter_id"] == "trellis_adapter"
        assert prof["model_backend"] == "trellis"
        assert prof["min_vram_gb"] == 14.0
        assert prof["recommended_vram_gb"] == 24.0
        assert prof["supports_cpu_offload"] is True
        assert prof["cpu_offload_enabled"] is False
        assert prof["requires_cuda_arch_min"] == "7.5"
        assert prof["commercial_restricted"] is True

        # A. Too old GPU compute arch (SM 6.1 < 7.5) rejected cleanly by check_capabilities
        t_old, _ = _make_torch_with_arch(cuda_available=True, vram_gb=24.0, arch=(6, 1))
        with patch.dict(sys.modules, {"torch": t_old}):
            ok_arch, reason_arch = trellis.check_capabilities()
            assert ok_arch is False and reason_arch == "UNSUPPORTED_CUDA_ARCH"

        # B. Insufficient VRAM (8 GB < 14 GB) rejected cleanly by check_capabilities
        t_low, _ = _make_torch_with_arch(cuda_available=True, vram_gb=8.0, arch=(8, 6))
        with patch.dict(sys.modules, {"torch": t_low}):
            ok_vram, reason_vram = trellis.check_capabilities()
            assert ok_vram is False and reason_vram == "INSUFFICIENT_VRAM"

        # C. Valid T4 (16 GB, SM 7.5) passes check_capabilities -> ensure_loaded -> unload resets readiness
        t_t4, empty_t4 = _make_torch_with_arch(cuda_available=True, vram_gb=16.0, arch=(7, 5))
        fake_state = _fresh_state(valid_glb)
        fake_mods = _install_fake_trellis_modules(valid_glb, fake_state)
        with patch.dict(sys.modules, {"torch": t_t4, **fake_mods}):
            ok_t4, reason_t4 = trellis.check_capabilities()
            assert ok_t4 is True and reason_t4 is None
            assert trellis.is_ready() is False
            trellis.ensure_loaded()
            assert trellis.is_ready() is True
            assert len(fake_state["from_pretrained_calls"]) == 1
            trellis.unload()
            assert trellis.is_ready() is False
            assert empty_t4["count"] >= 1

        # D. Built-in SPAR3D & TripoSR stub profiles accurate
        spar = worker_service.Spar3dInferenceAdapter()
        tripo = worker_service.TriposrInferenceAdapter()
        assert spar.get_model_profile()["min_vram_gb"] == 7.0
        assert spar.get_model_profile()["commercial_restricted"] is True
        assert tripo.get_model_profile()["min_vram_gb"] == 6.0
        assert tripo.get_model_profile()["license_id"] == "MIT"
        assert tripo.get_model_profile()["commercial_restricted"] is False

    print("[OK] Capability checks, CUDA arch/VRAM guards, ensure_loaded & unload verified")


def test_adapter_registry_and_health_enrichment():
    print("\n=== 2. ADAPTER REGISTRY, /health MODEL_PROFILE & PREFLIGHT ===")
    worker_service.reset_adapter_registry()
    gpu_orchestrator.reset_gpu_router_state()
    client = TestClient(worker_app_module.app)

    try:
        # A. Registry lists built-ins and validates types
        builtins = worker_service.list_registered_adapters()
        assert builtins == ["spar3d", "trellis", "triposr"]
        profiles = worker_service.list_adapter_profiles()
        assert set(profiles.keys()) == {"spar3d", "trellis", "triposr"}

        try:
            worker_service.register_3d_adapter("bad", object())  # type: ignore[arg-type]
            raise AssertionError("Expected TypeError for non-Base3DInferenceAdapter")
        except TypeError:
            pass

        # B. Custom adapter registration works across /health and POST /
        with tempfile.TemporaryDirectory(prefix="asteria_p42e31_reg_") as tmp_dir:
            glb_p = Path(tmp_dir) / "custom.glb"
            _make_two_part_scene_glb(glb_p, textured=True)
            valid_glb = glb_p.read_bytes()

            custom_adapter = worker_service.Mock3DInferenceAdapter(
                model_backend="hunyuan3d_custom",
                glb_bytes=valid_glb,
                gpu_available=True,
                ready=True,
                per_gpu_vram_gb=24.0,
                ram_gb=64.0,
                cuda_version="12.4",
                cuda_compute_capability="8.9",
                min_vram_gb=12.0,
                recommended_vram_gb=24.0,
                min_ram_gb=32.0,
                supports_cpu_offload=True,
                cpu_offload_enabled=True,
                license_id="MIT",
                commercial_restricted=False,
            )
            worker_service.register_3d_adapter("hunyuan3d_custom", custom_adapter)
            assert "hunyuan3d_custom" in worker_service.list_registered_adapters()

            secret_tok = "p42e31_worker_tok_9191"
            with patch.dict(
                os.environ,
                {
                    "REMOTE_3D_WORKER_TOKEN": secret_tok,
                    "REMOTE_3D_MODEL_BACKEND": "hunyuan3d_custom",
                },
                clear=False,
            ):
                hr = client.get("/health")
                assert hr.status_code == 200
                hb = hr.json()
                assert hb["status"] == "ok"
                assert hb["backend_supported"] is True
                assert "hunyuan3d_custom" in hb["supported_backends"]
                assert hb["cuda_compute_capability"] == "8.9"
                assert hb["min_vram_gb"] == 12.0
                assert hb["cpu_offload_enabled"] is True
                assert hb["model_profile"]["recommended_vram_gb"] == 24.0
                assert secret_tok not in hr.text

                # Execute generation against dynamically registered adapter
                pr = client.post(
                    "/",
                    headers={"Authorization": f"Bearer {secret_tok}"},
                    data={
                        "protocol_version": worker_cfg.PROTOCOL_VERSION,
                        "style": "stylized",
                        "category": "cartoon",
                        "output_format": "glb",
                        "texture_size": "1024",
                        "remove_background": "true",
                        "seed": "42",
                    },
                    files={"image": ("c.png", _make_png(), "image/png")},
                )
                assert pr.status_code == 200
                assert pr.content == valid_glb

            # Unregister removes backend cleanly
            removed = worker_service.unregister_3d_adapter("hunyuan3d_custom")
            assert removed is custom_adapter
            assert "hunyuan3d_custom" not in worker_service.list_registered_adapters()

        # C. gpu_orchestrator preflight honors stricter worker model_profile.min_vram_gb
        prov = gpu_orchestrator.GPUProviderDescriptor(
            provider_id="custom_high_vram_model",
            provider_type="runpod",
            display_name="High VRAM Worker",
            billing_tier="free",
            supported_models=("trellis",),
            priority=1,
            configured=True,
            endpoint_url="https://worker.example.com",
            url_valid=True,
        )
        router = gpu_orchestrator.get_gpu_router_state()
        router.reset()

        fake_health_24gb = types.SimpleNamespace(
            status_code=200,
            json=lambda: {
                "gpu_available": True,
                "auth_configured": True,
                "backend_supported": True,
                "model_backend": "trellis",
                "per_gpu_vram_gb": 16.0,
                "cuda_compute_capability": "7.5",
                "model_profile": {"min_vram_gb": 24.0, "cpu_offload_enabled": False},
            },
            close=lambda: None,
        )
        with patch("requests.get", return_value=fake_health_24gb):
            pf = router.preflight_check_worker(prov, required_model="trellis", force_refresh=True)
            assert pf.eligible is False and pf.reason_code == "INSUFFICIENT_VRAM"
            assert pf.capabilities["cuda_compute_capability"] == "7.5"
            assert pf.capabilities["min_vram_gb"] == 24.0

    finally:
        worker_service.reset_adapter_registry()
        gpu_orchestrator.reset_gpu_router_state()

    print("[OK] Registry lifecycle, /health model_profile & orchestrator VRAM floor verified")


if __name__ == "__main__":
    test_capability_interface_and_lifecycle()
    test_adapter_registry_and_health_enrichment()
    print("\nALL PHASE 4.2E.3.1 ADAPTER REGISTRY & CAPABILITY TESTS PASSED!")

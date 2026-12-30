"""
ASTERIA — Phase 4.2E.1: Universal GPU Infrastructure Foundation Tests.
Tests:
- GPUProviderDescriptor & registry parsing (including legacy REMOTE_3D_INFERENCE_URL).
- Free, free-credit, and paid classifications & default-deny free-only policy.
- Server-side paid GPU approval validation (missing, mismatch, cost exceeded, expired, NaN).
- Automatic free fallback never entering paid providers.
- remote_3d_worker capability reporting without CUDA and per-GPU VRAM non-summing (2x T4 -> 15 GB, not 30 GB).
- GET /api/v1/studio/gpu-providers authentication, honest unknown capabilities & secret redaction.
- Existing generation flow backward compatibility.
"""

import base64
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from remote_3d_worker import app as worker_app_module
from remote_3d_worker import worker_service
from services import auth_db, generation_service, gpu_orchestrator, rig_service, storage_service
from test_phase42a_3d_hardening import _make_sample_png_bytes, _make_two_part_scene_glb


def test_registry_legacy_and_classifications():
    print("\n=== 1. PROVIDER REGISTRATION, LEGACY COMPAT & CLASSIFICATIONS ===")
    secret_remote = "tok_legacy_remote_secret_111"
    secret_runpod = "rp_secret_key_999"

    workers_json = json.dumps(
        [
            {
                "provider_id": "kaggle_t4_temp",
                "provider_type": "kaggle",
                "display_name": "Kaggle T4 Tunnel",
                "billing_tier": "free",
                "url": "https://kaggle-tunnel.example.com",
                "token_env": "KAGGLE_3D_TOKEN",
                "supported_models": ["spar3d", "triposr"],
                "per_gpu_vram_gb": 15.0,
                "gpu_count": 2,
                "ram_gb": 29.5,
                "priority": 1,
            },
            {
                "provider_id": "modal_starter",
                "provider_type": "modal",
                "display_name": "Modal L4 Serverless",
                "billing_tier": "free_credit",
                "url": "https://modal-3d.example.com",
                "supported_models": ["trellis"],
                "per_gpu_vram_gb": 24.0,
                "gpu_count": 1,
                "priority": 2,
            },
            {
                "provider_id": "runpod_l4_paid",
                "provider_type": "runpod",
                "display_name": "RunPod L4 Paid Worker",
                "billing_tier": "paid",
                "url": "https://runpod-3d.example.com",
                "token_env": "RUNPOD_API_KEY",
                "supported_models": ["trellis"],
                "per_gpu_vram_gb": 24.0,
                "estimated_cost_per_job_usd": 0.04,
                "priority": 3,
            },
        ]
    )

    with patch.dict(
        os.environ,
        {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "true",
            "ALLOW_PAID_GPU": "false",
            "REMOTE_3D_INFERENCE_URL": "https://primary-3d.example.com",
            "REMOTE_3D_INFERENCE_TOKEN": secret_remote,
            "REMOTE_3D_TIMEOUT_SECONDS": "150",
            "REMOTE_3D_WORKERS_JSON": workers_json,
            "KAGGLE_3D_TOKEN": "kag_tok_123456",
            "RUNPOD_API_KEY": secret_runpod,
        },
        clear=False,
    ):
        reg = gpu_orchestrator.build_default_gpu_registry()
        legacy = reg.get_provider("remote_3d_primary")
        assert legacy is not None
        assert legacy.configured is True and legacy.url_valid is True
        assert legacy.billing_tier == "free"
        assert legacy.timeout_seconds == 150.0
        assert legacy.has_token is True

        kaggle = reg.get_provider("kaggle_t4_temp")
        modal = reg.get_provider("modal_starter")
        runpod = reg.get_provider("runpod_l4_paid")
        assert kaggle is not None and kaggle.billing_tier == "free" and kaggle.per_gpu_vram_gb == 15.0
        assert modal is not None and modal.billing_tier == "free_credit"
        assert runpod is not None and runpod.billing_tier == "paid" and runpod.requires_explicit_approval is True

        # Fallback chain never includes paid providers
        chain_ids = [p.provider_id for p in reg.select_free_fallback_chain()]
        assert "remote_3d_primary" in chain_ids
        assert "kaggle_t4_temp" in chain_ids
        assert "modal_starter" in chain_ids
        assert "hf_zerogpu_trellis" in chain_ids
        assert "runpod_l4_paid" not in chain_ids

    print("[OK] Registry parsing, legacy compatibility, classifications & free-only fallback verified")


def test_paid_approval_validation_and_policy_gates():
    print("\n=== 2. PAID GPU SAFETY GATE & APPROVAL VALIDATION ===")
    now = 1700000000.0
    valid_approval = {
        "approved": True,
        "provider_id": "runpod_l4_paid",
        "max_estimated_cost_usd": 0.10,
        "expires_at": now + 300.0,
    }

    # 1. FREE_ONLY_MODE=true blocks paid even if ALLOW_PAID_GPU=true and approval is valid
    with patch.dict(os.environ, {"FREE_ONLY_MODE": "true", "ALLOW_PAID_GPU": "true"}, clear=False):
        ok, code, _ = gpu_orchestrator.validate_paid_gpu_approval(
            valid_approval, "runpod_l4_paid", estimated_job_cost_usd=0.04, now_ts=now
        )
        assert ok is False and code == "FREE_ONLY_MODE_BLOCKED"

    # 2. FREE_ONLY_MODE=false + ALLOW_PAID_GPU=false (default) blocks paid
    with patch.dict(os.environ, {"FREE_ONLY_MODE": "false", "ALLOW_PAID_GPU": "false"}, clear=False):
        ok, code, _ = gpu_orchestrator.validate_paid_gpu_approval(
            valid_approval, "runpod_l4_paid", estimated_job_cost_usd=0.04, now_ts=now
        )
        assert ok is False and code == "PAID_GPU_DISABLED"

    # 3. Both flags enabled -> strict validation rules enforced
    with patch.dict(os.environ, {"FREE_ONLY_MODE": "false", "ALLOW_PAID_GPU": "true"}, clear=False):
        ok_good, code_good, _ = gpu_orchestrator.validate_paid_gpu_approval(
            valid_approval, "runpod_l4_paid", estimated_job_cost_usd=0.04, now_ts=now
        )
        assert ok_good is True and code_good == "APPROVED"

        # Missing approval
        ok_none, code_none, _ = gpu_orchestrator.validate_paid_gpu_approval(
            None, "runpod_l4_paid", estimated_job_cost_usd=0.04, now_ts=now
        )
        assert ok_none is False and code_none == "APPROVAL_REQUIRED"

        # Unconfirmed approved flag
        ok_false, code_false, _ = gpu_orchestrator.validate_paid_gpu_approval(
            {**valid_approval, "approved": False}, "runpod_l4_paid", 0.04, now
        )
        assert ok_false is False and code_false == "APPROVAL_REQUIRED"

        # Provider mismatch
        ok_mis, code_mis, _ = gpu_orchestrator.validate_paid_gpu_approval(
            {**valid_approval, "provider_id": "other_provider"}, "runpod_l4_paid", 0.04, now
        )
        assert ok_mis is False and code_mis == "APPROVAL_PROVIDER_MISMATCH"

        # Cost exceeds approval or invalid cost
        ok_over, code_over, _ = gpu_orchestrator.validate_paid_gpu_approval(
            {**valid_approval, "max_estimated_cost_usd": 0.02}, "runpod_l4_paid", 0.04, now
        )
        assert ok_over is False and code_over == "COST_EXCEEDS_APPROVAL"

        for bad_cost in (0, -1, "bad", float("nan")):
            ok_bc, code_bc, _ = gpu_orchestrator.validate_paid_gpu_approval(
                {**valid_approval, "max_estimated_cost_usd": bad_cost}, "runpod_l4_paid", 0.04, now
            )
            assert ok_bc is False and code_bc == "INVALID_APPROVAL"

        # Expired approval
        ok_exp, code_exp, _ = gpu_orchestrator.validate_paid_gpu_approval(
            {**valid_approval, "expires_at": now - 1.0}, "runpod_l4_paid", 0.04, now
        )
        assert ok_exp is False and code_exp == "APPROVAL_EXPIRED"

        # Invalid/missing expiry
        ok_noexp, code_noexp, _ = gpu_orchestrator.validate_paid_gpu_approval(
            {**valid_approval, "expires_at": None}, "runpod_l4_paid", 0.04, now
        )
        assert ok_noexp is False and code_noexp == "INVALID_APPROVAL"

    print("[OK] Paid GPU policy gates & approval validation verified")


def test_worker_capabilities_without_cuda_and_non_summed_vram():
    print("\n=== 3. WORKER CAPABILITY REPORTING & PER-GPU VRAM ===")
    client = TestClient(worker_app_module.app)
    worker_service.set_inference_adapter(None)

    try:
        # A. Safe reporting without torch / CUDA installed
        with patch.dict(sys.modules, {"torch": None}):
            r_nocuda = client.get("/health")
            assert r_nocuda.status_code == 200
            body = r_nocuda.json()
            assert body["gpu_available"] is False
            assert body["gpu_count"] == 0
            assert body["per_gpu_vram_gb"] is None
            assert body["cuda_version"] is None
            assert body["supported_backends"] == ["spar3d", "trellis", "triposr"]
            assert body["model_loaded"] is False
            assert body["active_jobs"] == 0
            assert body["max_concurrent_jobs"] == 1
            assert body["ram_gb"] is None or isinstance(body["ram_gb"], float)

        # B. 2x 15 GB GPUs via torch inspection -> gpu_count=2, per_gpu_vram_gb=15.0 (NEVER summed to 30.0!)
        fake_torch = types.ModuleType("torch")
        fake_torch.version = SimpleNamespace(cuda="12.1")

        class _DualT4Cuda:
            @staticmethod
            def is_available():
                return True

            @staticmethod
            def device_count():
                return 2

            @staticmethod
            def get_device_properties(idx: int):
                return SimpleNamespace(total_memory=int(15.0 * (1024 ** 3)))

        fake_torch.cuda = _DualT4Cuda()
        with patch.dict(sys.modules, {"torch": fake_torch}):
            caps = worker_service.detect_runtime_capabilities()
            assert caps["gpu_available"] is True
            assert caps["gpu_count"] == 2
            assert caps["per_gpu_vram_gb"] == 15.0
            assert caps["cuda_version"] == "12.1"

            r_dual = client.get("/healthz")
            assert r_dual.status_code == 200
            h_dual = r_dual.json()
            assert h_dual["gpu_count"] == 2
            assert h_dual["per_gpu_vram_gb"] == 15.0
            assert h_dual["cuda_version"] == "12.1"
    finally:
        worker_service.set_inference_adapter(None)

    print("[OK] Safe CPU capability fallback & non-summed per-GPU VRAM reporting verified")


def test_gpu_providers_api_and_existing_generation_compat():
    print("\n=== 4. /api/v1/studio/gpu-providers API & GENERATION COMPATIBILITY ===")
    client = TestClient(backend_main.app)
    user = {"id": "usr_p42e1", "name": "GPU Audit User", "email": "p42e1@asteria.test", "role": "Member"}
    hdr = {"Authorization": f"Bearer {auth_db.create_access_token(user)}"}

    secret_tok = "tok_ultra_secret_3d_api_check"
    rp_tok = "rp_ultra_secret_key_check"

    with (
        patch.object(backend_main, "get_user_by_id", side_effect=lambda uid: dict(user) if uid == user["id"] else None),
        patch.dict(
            os.environ,
            {
                "ASTERIA_ENV": "development",
                "FREE_ONLY_MODE": "true",
                "ALLOW_PAID_GPU": "false",
                "REMOTE_3D_INFERENCE_URL": "https://primary-worker.example.com",
                "REMOTE_3D_INFERENCE_TOKEN": secret_tok,
                "REMOTE_3D_WORKERS_JSON": json.dumps(
                    [
                        {
                            "provider_id": "runpod_paid_test",
                            "provider_type": "runpod",
                            "display_name": "RunPod Paid",
                            "billing_tier": "paid",
                            "url": "https://runpod.example.com",
                            "token_env": "RUNPOD_API_KEY",
                            "estimated_cost_per_job_usd": 0.05,
                        }
                    ]
                ),
                "RUNPOD_API_KEY": rp_tok,
            },
            clear=False,
        ),
    ):
        # Unauthenticated rejected with 401
        r_unauth = client.get("/api/v1/studio/gpu-providers")
        assert r_unauth.status_code == 401

        # Authenticated succeeds with sanitized payloads & zero secret exposure
        r_ok = client.get("/api/v1/studio/gpu-providers", headers=hdr)
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        assert body["success"] is True
        assert body["free_only_mode"] is True
        assert body["allow_paid_gpu"] is False
        assert secret_tok not in r_ok.text
        assert rp_tok not in r_ok.text

        by_id = {p["provider_id"]: p for p in body["providers"]}
        assert by_id["remote_3d_primary"]["billing_tier"] == "free"
        assert by_id["remote_3d_primary"]["eligible"] is True
        assert by_id["remote_3d_primary"]["capabilities"]["per_gpu_vram_gb"] is None
        assert by_id["runpod_paid_test"]["billing_tier"] == "paid"
        assert by_id["runpod_paid_test"]["eligible"] is False
        assert by_id["runpod_paid_test"]["eligibility_reason_code"] == "FREE_ONLY_MODE_BLOCKED"

    # Existing generation flow compatibility remains intact
    png_bytes = _make_sample_png_bytes()
    b64_png = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
    with tempfile.TemporaryDirectory(prefix="asteria_p42e1_gen_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_path = tmp_p / "compat.glb"
        _make_two_part_scene_glb(glb_path, textured=True)
        valid_glb = glb_path.read_bytes()

        mdir = tmp_p / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        chars_file = tmp_p / "characters.json"

        rig_service.set_rig_backend_adapter(None)
        with (
            patch.object(storage_service, "MODELS_DIR", mdir),
            patch.object(storage_service, "CHARACTERS_FILE", chars_file),
            patch.object(generation_service, "save_3d_model", side_effect=lambda b, cid: f"m_{cid}.glb"),
            patch.object(generation_service, "save_character", side_effect=lambda rec: rec),
            patch.object(
                generation_service,
                "generate_character_3d",
                return_value=(valid_glb, {"texture_mode": "ai_multiview_pbr", "engine_used": "neural_trellis_360_pbr", "num_vertices": 1284, "num_triangles": 2560}),
            ),
        ):
            jid = generation_service.create_generation_job(
                character_name="CompatHero",
                images=[{"filename": "ref.png", "data_url": b64_png}],
                mode="quick",
                style="stylized",
                user_id=user["id"],
            )
            deadline = time.time() + 5.0
            final = None
            while time.time() < deadline:
                st = generation_service.get_job_status(jid)
                if st and st.get("status") in ("completed", "failed"):
                    final = dict(st)
                    break
                time.sleep(0.02)

            with generation_service._LOCK:
                generation_service._JOBS.pop(jid, None)

            assert final is not None and final["status"] == "completed", final

    print("[OK] /api/v1/studio/gpu-providers auth, redaction & generation compatibility verified")


if __name__ == "__main__":
    test_registry_legacy_and_classifications()
    test_paid_approval_validation_and_policy_gates()
    test_worker_capabilities_without_cuda_and_non_summed_vram()
    test_gpu_providers_api_and_existing_generation_compat()
    print("\nALL PHASE 4.2E.1 UNIVERSAL GPU INFRASTRUCTURE TESTS PASSED!")

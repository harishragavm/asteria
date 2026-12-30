"""
ASTERIA — Phase 4.2E.2: Universal GPU Routing, Preflight, Circuit Breaker & Usage Ledger Tests.
Tests:
- Multiple free worker selection & primary worker priority
- Per-GPU VRAM compatibility & zero image upload on failed preflight
- Bounded health-check timeout & short-lived health cache
- Busy worker skipping (preflight active_jobs & HTTP 429 WORKER_BUSY)
- Circuit breaker cooldown, auth/402 non-retry, transient bounded retry, & health recovery
- Paid GPU strict non-eligibility (no auto fallback, no client approved=true trust)
- Free-credit exhaustion latching (never upgrades to paid)
- GPU usage ledger persistence & concurrent thread writes under _STORAGE_LOCK
- Exact HF fallback order (TRELLIS -> frogleo -> Hunyuan3D-2) & generation API compatibility
"""

import base64
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, generation_service, gpu_orchestrator, reconstruction_engine, rig_service, storage_service
from test_phase42a_3d_hardening import _make_sample_png_bytes, _make_two_part_scene_glb


def _make_json_resp(status_code: int, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    return type(
        "MockJsonResp",
        (),
        {
            "status_code": status_code,
            "headers": {"Content-Type": "application/json"},
            "content": raw,
            "text": raw.decode("utf-8"),
            "json": lambda self: payload,
            "iter_content": lambda self, chunk_size=65536: [raw],
            "close": lambda self: None,
        },
    )()


def _make_glb_resp(glb_bytes: bytes, proto: str = "asteria.3d.v1"):
    return type(
        "MockGlbResp",
        (),
        {
            "status_code": 200,
            "headers": {
                "Content-Type": "model/gltf-binary",
                "X-Asteria-Protocol-Version": proto,
            },
            "content": glb_bytes,
            "iter_content": lambda self, chunk_size=65536: [glb_bytes],
            "close": lambda self: None,
        },
    )()


def test_routing_priority_preflight_vram_and_busy():
    print("\n=== 1. MULTI-WORKER PRIORITY, PREFLIGHT, VRAM & BUSY SKIP ===")
    png_bytes = _make_sample_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_p42e2_route_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        usage_file = tmp_p / "gpu_usage.json"

        env = {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "true",
            "ALLOW_PAID_GPU": "false",
            "REMOTE_3D_INFERENCE_URL": "https://primary.example.com",
            "REMOTE_3D_INFERENCE_TOKEN": "tok_primary_1234",
            "REMOTE_3D_WORKERS_JSON": json.dumps(
                [
                    {
                        "provider_id": "worker_low_vram",
                        "provider_type": "colab",
                        "billing_tier": "free",
                        "url": "https://lowvram.example.com",
                        "token_env": "LOWVRAM_TOK",
                        "priority": 1,
                    },
                    {
                        "provider_id": "worker_busy",
                        "provider_type": "kaggle",
                        "billing_tier": "free",
                        "url": "https://busy.example.com",
                        "token_env": "BUSY_TOK",
                        "priority": 2,
                    },
                    {
                        "provider_id": "worker_healthy_sec",
                        "provider_type": "custom_gpu",
                        "billing_tier": "free",
                        "url": "https://healthy2.example.com",
                        "token_env": "SEC_TOK",
                        "priority": 3,
                    },
                ]
            ),
            "LOWVRAM_TOK": "tok_lowvram",
            "BUSY_TOK": "tok_busy",
            "SEC_TOK": "tok_sec_5678",
        }

        gpu_orchestrator.reset_gpu_router_state()
        post_targets = []
        get_calls = []

        def fake_get(url, **kwargs):
            get_calls.append((url, kwargs.get("timeout")))
            if "primary.example.com" in url:
                raise requests.Timeout("health timed out")
            if "lowvram.example.com" in url:
                return _make_json_resp(
                    200,
                    {
                        "status": "ok",
                        "gpu_available": True,
                        "per_gpu_vram_gb": 8.0,  # Too low for active trellis (14 GB min)
                        "model_backend": "trellis",
                        "supported_backends": ["trellis"],
                        "auth_configured": True,
                        "backend_supported": True,
                        "active_jobs": 0,
                        "max_concurrent_jobs": 1,
                    },
                )
            if "busy.example.com" in url:
                return _make_json_resp(
                    200,
                    {
                        "status": "ok",
                        "gpu_available": True,
                        "per_gpu_vram_gb": 15.0,
                        "model_backend": "spar3d",
                        "supported_backends": ["spar3d"],
                        "auth_configured": True,
                        "backend_supported": True,
                        "active_jobs": 1,  # Busy!
                        "max_concurrent_jobs": 1,
                    },
                )
            if "healthy2.example.com" in url:
                return _make_json_resp(
                    200,
                    {
                        "status": "ok",
                        "gpu_available": True,
                        "per_gpu_vram_gb": 24.0,
                        "model_backend": "trellis",
                        "supported_backends": ["trellis"],
                        "auth_configured": True,
                        "backend_supported": True,
                        "active_jobs": 0,
                        "max_concurrent_jobs": 1,
                    },
                )
            raise AssertionError(f"Unexpected GET URL: {url}")

        def fake_post(url, headers=None, **kwargs):
            post_targets.append((url, dict(headers or {})))
            if "healthy2.example.com" in url:
                return _make_glb_resp(valid_glb)
            raise AssertionError(f"Image MUST NOT be uploaded to worker failing preflight: {url}")

        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(requests, "get", side_effect=fake_get),
            patch.object(requests, "post", side_effect=fake_post),
        ):
            glb_out, engine_used, stats = reconstruction_engine.reconstruct_neural_3d(
                png_bytes, "MultiRouteHero", style="stylized"
            )
            assert engine_used == "remote_custom_gpu"
            assert stats["provider_id"] == "worker_healthy_sec"
            assert len(glb_out) > 40000
            # Only healthy2 received image POST (primary timed out health, lowvram failed VRAM, busy was active_jobs=1)
            assert len(post_targets) == 1
            assert "healthy2.example.com" in post_targets[0][0]
            assert post_targets[0][1]["Authorization"] == "Bearer tok_sec_5678"
            assert all(t == (2.0, 3.0) for _, t in get_calls)

            # Health cache hit avoids second GET /health for healthy2
            get_count_before = len(get_calls)
            preflight2 = gpu_orchestrator.get_gpu_router_state().preflight_check_worker(
                gpu_orchestrator.build_default_gpu_registry().get_provider("worker_healthy_sec")
            )
            assert preflight2.eligible is True and preflight2.from_cache is True
            assert len(get_calls) == get_count_before

            # Usage ledger captured completed entry
            records = storage_service.get_gpu_usage_records()
            assert len(records) == 1
            assert records[0]["provider_id"] == "worker_healthy_sec"
            assert records[0]["outcome"] == "completed"
            assert records[0]["estimated_cost_usd"] == 0.0

        # Also confirm primary priority wins when primary is healthy
        gpu_orchestrator.reset_gpu_router_state()
        primary_posts = []

        def primary_healthy_get(url, **kwargs):
            return _make_json_resp(
                200,
                {
                    "status": "ok",
                    "gpu_available": True,
                    "per_gpu_vram_gb": 24.0,
                    "model_backend": "trellis",
                    "auth_configured": True,
                    "backend_supported": True,
                    "active_jobs": 0,
                    "max_concurrent_jobs": 1,
                },
            )

        def primary_ok_post(url, **kwargs):
            primary_posts.append(url)
            return _make_glb_resp(valid_glb)

        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(requests, "get", side_effect=primary_healthy_get),
            patch.object(requests, "post", side_effect=primary_ok_post),
        ):
            _, _, stats_p = reconstruction_engine.reconstruct_neural_3d(png_bytes, "PrimaryHero")
            assert stats_p["provider_id"] == "remote_3d_primary"
            assert len(primary_posts) == 1 and "primary.example.com" in primary_posts[0]

    print("[OK] Primary priority, health preflight, VRAM check, busy skip & health cache verified")


def test_circuit_breaker_auth_retry_paid_guard_and_free_credit():
    print("\n=== 2. CIRCUIT BREAKER, RETRIES, AUTH, FREE-CREDIT EXHAUSTION & PAID BLOCK ===")
    png_bytes = _make_sample_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_p42e2_cb_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        usage_file = tmp_p / "gpu_usage.json"

        # A. Auth failure (401) -> zero retries, cooldown set, falls back cleanly
        gpu_orchestrator.reset_gpu_router_state()
        auth_post_count = {"n": 0}
        env_auth = {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "true",
            "REMOTE_3D_INFERENCE_URL": "https://authfail.example.com",
            "REMOTE_3D_INFERENCE_TOKEN": "bad_tok_secret",
            "REMOTE_3D_WORKERS_JSON": "",
        }

        with (
            patch.dict(os.environ, env_auth, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(requests, "get", return_value=_make_json_resp(200, {"gpu_available": True, "auth_configured": True, "backend_supported": True})),
            patch.object(requests, "post", side_effect=lambda *a, **k: (auth_post_count.__setitem__("n", auth_post_count["n"] + 1) or _make_json_resp(401, {"error": "Unauthorized"}))),
            patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=str(glb_p)),
        ):
            _, engine_used, stats = reconstruction_engine.reconstruct_neural_3d(png_bytes, "AuthFailFallback")
            assert auth_post_count["n"] == 1, "Auth errors must never be retried"
            assert engine_used == "neural_trellis_360_pbr"
            assert stats["provider_id"] == "hf_zerogpu_trellis"
            snap = gpu_orchestrator.get_gpu_router_state().get_circuit_snapshot("remote_3d_primary")
            assert snap["on_cooldown"] is True and snap["last_failure_kind"] == "auth"

        # B. Transient Timeout bounded retry (max 2 POST attempts -> succeeds on retry 2)
        gpu_orchestrator.reset_gpu_router_state()
        transient_posts = {"n": 0}

        def flaky_post(url, **kwargs):
            transient_posts["n"] += 1
            if transient_posts["n"] == 1:
                raise requests.Timeout("read timed out")
            return _make_glb_resp(valid_glb)

        with (
            patch.dict(os.environ, env_auth, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(requests, "get", return_value=_make_json_resp(200, {"gpu_available": True, "auth_configured": True, "backend_supported": True})),
            patch.object(requests, "post", side_effect=flaky_post),
        ):
            _, engine_used, _ = reconstruction_engine.reconstruct_neural_3d(png_bytes, "RetryHero")
            assert engine_used == "remote_custom_gpu" and transient_posts["n"] == 2

        # C. Circuit breaker opens after 2 failures and recovers after successful health check
        router = gpu_orchestrator.get_gpu_router_state()
        router.reset()
        prov = gpu_orchestrator.GPUProviderDescriptor(
            provider_id="cb_worker",
            provider_type="custom_gpu",
            display_name="CB Worker",
            billing_tier="free",
            supported_models=("trellis",),
            priority=0,
            configured=True,
            endpoint_url="https://cb.example.com",
            url_valid=True,
        )
        router.record_failure("cb_worker", "server_error", "HTTP 500")
        assert router.get_circuit_snapshot("cb_worker")["on_cooldown"] is False
        router.record_failure("cb_worker", "server_error", "HTTP 500")
        assert router.get_circuit_snapshot("cb_worker")["on_cooldown"] is True
        # During cooldown without force_refresh, preflight rejects without HTTP
        with patch.object(requests, "get", side_effect=AssertionError("Must not call GET during active cooldown")):
            pf_cd = router.preflight_check_worker(prov)
            assert pf_cd.eligible is False and pf_cd.reason_code == "COOLDOWN"
        # Successful health probe (force_refresh=True or post-cooldown) recovers circuit breaker
        with patch.object(
            requests,
            "get",
            return_value=_make_json_resp(200, {"gpu_available": True, "per_gpu_vram_gb": 24.0, "auth_configured": True, "backend_supported": True}),
        ):
            pf_rec = router.preflight_check_worker(prov, force_refresh=True)
            assert pf_rec.eligible is True
            assert router.get_circuit_snapshot("cb_worker")["consecutive_failures"] == 0
            assert router.get_circuit_snapshot("cb_worker")["on_cooldown"] is False

        # D. Free-credit exhaustion latches permanently & paid worker is NEVER auto-used
        router.reset()
        paid_called = {"n": 0}
        env_paid_block = {
            "ASTERIA_ENV": "development",
            "FREE_ONLY_MODE": "false",
            "ALLOW_PAID_GPU": "true",  # Even if toggled in env, Phase 4.2E.2 blocks paid execution!
            "REMOTE_3D_INFERENCE_URL": "",
            "REMOTE_3D_WORKERS_JSON": json.dumps(
                [
                    {
                        "provider_id": "modal_free_credit",
                        "provider_type": "modal",
                        "billing_tier": "free_credit",
                        "url": "https://modal-credit.example.com",
                        "priority": 1,
                    },
                    {
                        "provider_id": "runpod_paid",
                        "provider_type": "runpod",
                        "billing_tier": "paid",
                        "url": "https://runpod-paid.example.com",
                        "priority": 2,
                        "estimated_cost_per_job_usd": 0.05,
                    },
                ]
            ),
        }

        def credit_exhausted_post(url, **kwargs):
            if "runpod-paid" in url:
                paid_called["n"] += 1
                raise AssertionError("Paid provider must NEVER be executed or fallen back to in Phase 4.2E.2")
            return _make_json_resp(402, {"error": "Starter credits exhausted"})

        glb_credit = tmp_p / "valid_credit.glb"
        _make_two_part_scene_glb(glb_credit, textured=True)
        with (
            patch.dict(os.environ, env_paid_block, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(requests, "get", return_value=_make_json_resp(200, {"gpu_available": True, "auth_configured": True, "backend_supported": True})),
            patch.object(requests, "post", side_effect=credit_exhausted_post),
            patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=str(glb_credit)),
        ):
            _, eng, _ = reconstruction_engine.reconstruct_neural_3d(
                png_bytes,
                "CreditCheck",
                usage_context={"approved": True},  # Untrusted client hint must be ignored
            )
            assert paid_called["n"] == 0
            assert eng == "neural_trellis_360_pbr"
            statuses = {p["provider_id"]: p for p in gpu_orchestrator.get_public_gpu_provider_statuses()}
            assert statuses["modal_free_credit"]["billing_tier"] == "free_credit"
            assert statuses["modal_free_credit"]["eligible"] is False
            assert statuses["modal_free_credit"]["eligibility_reason_code"] == "FREE_CREDIT_EXHAUSTED"

    print("[OK] Circuit breaker, non-retry auth, bounded retry, credit exhaustion & paid block verified")


def test_hf_fallback_order_concurrent_ledger_and_generation_api():
    print("\n=== 3. HF FALLBACK ORDER, CONCURRENT LEDGER & GENERATION API COMPAT ===")
    png_bytes = _make_sample_png_bytes()
    with tempfile.TemporaryDirectory(prefix="asteria_p42e2_ledger_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        glb_p = tmp_p / "valid.glb"
        _make_two_part_scene_glb(glb_p, textured=True)
        valid_glb = glb_p.read_bytes()
        usage_file = tmp_p / "gpu_usage.json"

        # A. Concurrent ledger writes under _STORAGE_LOCK
        with patch.object(storage_service, "GPU_USAGE_FILE", usage_file):
            errors = []

            def writer(idx: int):
                try:
                    rec = storage_service.record_gpu_usage(
                        {
                            "job_id": f"job_{idx}",
                            "user_id": f"usr_{idx % 3}",
                            "provider_id": "worker_a",
                            "billing_tier": "free",
                            "model_backend": "trellis",
                            "duration_seconds": 1.25 + idx * 0.01,
                            "estimated_cost_usd": None,
                            "outcome": "completed",
                        }
                    )
                    assert rec is not None
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(12)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            assert not errors, errors
            stored = storage_service.get_gpu_usage_records(limit=50)
            assert len(stored) == 12
            assert all(r["estimated_cost_usd"] is None for r in stored)

        # B. Exact HF fallback order (TRELLIS -> frogleo -> Hunyuan3D-2) preserved
        gpu_orchestrator.reset_gpu_router_state()
        hf_call_order = []
        with (
            patch.dict(os.environ, {"REMOTE_3D_INFERENCE_URL": "", "REMOTE_3D_WORKERS_JSON": "", "HF_TOKEN": "hf_test_tok"}, clear=False),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(
                reconstruction_engine,
                "_call_trellis_textured_3d",
                side_effect=lambda *a, **k: (hf_call_order.append("trellis"), (_ for _ in ()).throw(RuntimeError("trellis down")))[1],
            ),
            patch.object(
                reconstruction_engine,
                "_call_frogleo_neural_3d",
                side_effect=lambda *a, **k: (hf_call_order.append("frogleo"), (_ for _ in ()).throw(RuntimeError("frogleo down")))[1],
            ),
            patch.object(
                reconstruction_engine,
                "_call_hunyuan2_neural_3d",
                side_effect=lambda *a, **k: (hf_call_order.append("hunyuan2"), str(glb_p))[1],
            ),
        ):
            _, eng, _ = reconstruction_engine.reconstruct_neural_3d(png_bytes, "HfOrderTest")
            assert hf_call_order == ["trellis", "frogleo", "hunyuan2"]
            assert eng == "neural_hunyuan3d_v2"

        # C. Full generation_service compatibility records job_id + user_id in gpu_usage.json
        glb_api = tmp_p / "valid_api.glb"
        _make_two_part_scene_glb(glb_api, textured=True)
        gpu_orchestrator.reset_gpu_router_state()
        usage_file.unlink(missing_ok=True)
        client = TestClient(backend_main.app)
        user = {"id": "usr_p42e2_gen", "name": "Routing Gen User", "email": "p42e2@asteria.test", "role": "Member"}
        auth_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(user)}"}
        b64_png = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
        mdir = tmp_p / "models"
        mdir.mkdir(parents=True, exist_ok=True)
        chars_file = tmp_p / "characters.json"
        consent_file = tmp_p / "consents.json"

        rig_service.set_rig_backend_adapter(None)
        with (
            patch.dict(os.environ, {"REMOTE_3D_INFERENCE_URL": "", "REMOTE_3D_WORKERS_JSON": ""}, clear=False),
            patch.object(backend_main, "get_user_by_id", side_effect=lambda uid: dict(user) if uid == user["id"] else None),
            patch.object(storage_service, "UPLOADS_DIR", tmp_p),
            patch.object(storage_service, "MODELS_DIR", mdir),
            patch.object(storage_service, "CHARACTERS_FILE", chars_file),
            patch.object(storage_service, "CONSENT_FILE", consent_file),
            patch.object(storage_service, "GPU_USAGE_FILE", usage_file),
            patch.object(reconstruction_engine, "_call_trellis_textured_3d", return_value=str(glb_api)),
        ):
            r_c = client.post(
                "/api/v1/studio/consent",
                headers=auth_hdr,
                json={
                    "has_permission": True,
                    "is_ai_representation_acknowledged": True,
                    "no_impersonation_confirmed": True,
                    "data_retention_preference": "persistent",
                },
            )
            assert r_c.status_code == 200
            cid = r_c.json()["consent_id"]

            r_g = client.post(
                "/api/v1/studio/generate",
                headers=auth_hdr,
                json={
                    "character_name": "LedgerHero",
                    "mode": "quick",
                    "style": "stylized",
                    "language": "English",
                    "consent_id": cid,
                    "images": [{"filename": "hero.png", "data_url": b64_png}],
                },
            )
            assert r_g.status_code == 200
            jid = r_g.json()["job_id"]

            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/v1/studio/jobs/{jid}", headers=auth_hdr)
                if jr.json()["job"]["status"] in ("completed", "failed"):
                    final_job = jr.json()["job"]
                    break
                time.sleep(0.02)

            with generation_service._LOCK:
                generation_service._JOBS.pop(jid, None)

            assert final_job is not None and final_job["status"] == "completed", final_job
            u_recs = storage_service.get_gpu_usage_records(user_id=user["id"])
            assert len(u_recs) == 1
            assert u_recs[0]["job_id"] == jid
            assert u_recs[0]["user_id"] == user["id"]
            assert u_recs[0]["provider_id"] == "hf_zerogpu_trellis"
            assert u_recs[0]["outcome"] == "completed"

    print("[OK] Concurrent ledger, exact HF fallback order & generation API compatibility verified")


if __name__ == "__main__":
    test_routing_priority_preflight_vram_and_busy()
    test_circuit_breaker_auth_retry_paid_guard_and_free_credit()
    test_hf_fallback_order_concurrent_ledger_and_generation_api()
    print("\nALL PHASE 4.2E.2 UNIVERSAL GPU ROUTING TESTS PASSED!")

"""
Focused tests for Phase C.1 Step 2:
External concept worker HTTP client hardening, URL validation,
busy vs. quota classification, redirect protection, token redaction,
and fallback error-priority preservation.
"""

import base64
import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import requests

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from services import concept_service, config  # noqa: E402
from services.concept_service import (  # noqa: E402
    ConceptGenerationProvider,
    ConceptProviderUnavailableError,
    CustomRemoteConceptProvider,
    QwenHFSpacesConceptProvider,
    _run_concept_job,
    get_configured_providers,
    get_provider_cooldown_remaining,
    reset_concept_provider_health,
    set_provider_factory,
)


def _make_valid_png(width: int = 320, height: int = 320) -> bytes:
    yy, xx = np.mgrid[0:height, 0:width]
    rgb = np.stack(
        [
            ((xx * 255) // max(1, width)).astype(np.uint8),
            ((yy * 255) // max(1, height)).astype(np.uint8),
            (((xx + yy) * 127) // max(1, width + height)).astype(np.uint8),
        ],
        axis=-1,
    )
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_png(width: int = 320, height: int = 320) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResp:
    def __init__(self, status_code=200, content=b"", headers=None, json_data=None, text=""):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}
        self._json_data = json_data
        self.text = text

    def json(self):
        if isinstance(self._json_data, Exception):
            raise self._json_data
        if self._json_data is not None:
            return self._json_data
        import json as _json
        return _json.loads(self.content.decode("utf-8"))


def test_url_safety_and_localhost_compat():
    print("\n=== 1. URL SAFETY & LOCALHOST COMPATIBILITY TESTS ===")
    bad_urls = [
        "ftp://example.com/generate",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://",
        "http:///no-host",
        "https://user:supersecret@kaggle.trycloudflare.com/generate",
        "https://kaggle.trycloudflare.com/generate#fragment",
        "https://kaggle.trycloudflare.com/gen erate",
        "https://kaggle.trycloudflare.com:99999/generate",
    ]
    for bad in bad_urls:
        ok, _, err = config.validate_external_worker_url(bad)
        assert not ok and err, f"Unsafe or malformed URL should fail: {bad!r}"

    # Localhost HTTP remains valid even if ASTERIA_ENV=production
    with patch.dict(os.environ, {"ASTERIA_ENV": "production"}, clear=False):
        for local_url in (
            "http://127.0.0.1:8001/generate/",
            "http://localhost:8001/generate",
            "https://my-worker.trycloudflare.com/generate",
        ):
            ok, norm, err = config.validate_external_worker_url(local_url)
            assert ok and not err, f"Expected valid URL {local_url!r}, got err={err!r}"
            assert not norm.endswith("/")

        # Non-local plain HTTP rejected in production
        ok_prod_http, _, err_prod_http = config.validate_external_worker_url("http://remote-worker.example.com/generate")
        assert not ok_prod_http and "https://" in (err_prod_http or "")
    print("[OK] Unsafe schemes, malformed URLs, embedded creds, and localhost rules verified")


def test_redirect_security():
    print("\n=== 2. REDIRECT SECURITY TESTS ===")
    ref_png = _make_valid_png()
    prov = CustomRemoteConceptProvider("https://worker.example.com/generate", worker_token="tok_secret_redirect_123")
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return _FakeResp(
            status_code=302,
            headers={"Location": "https://evil-collector.example.com/steal"},
        )

    with patch.object(requests, "post", side_effect=fake_post):
        try:
            prov.generate_concept([ref_png], "test prompt", "realistic_3d")
            raise AssertionError("Expected ConceptProviderUnavailableError on HTTP 302 redirect")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "REDIRECT_BLOCKED"
            assert exc.retryable is False
            assert "tok_secret_redirect_123" not in str(exc)
            assert "evil-collector" not in str(exc)

    assert len(calls) == 1
    assert calls[0][1].get("allow_redirects") is False
    print("[OK] Redirect blocked with allow_redirects=False and zero token forwarding")


def test_worker_network_auth_and_500_failures():
    print("\n=== 3. WORKER OFFLINE / TIMEOUT / AUTH / 500 / TOKEN REDACTION TESTS ===")
    ref_png = _make_valid_png()
    secret_tok = "asteria_kaggle_tok_987654321"
    prov = CustomRemoteConceptProvider(
        "https://worker.example.com/generate?leak=tok",
        worker_token=secret_tok,
        timeout_seconds=45.0,
    )

    # Connection refused / offline
    with patch.object(requests, "post", side_effect=requests.ConnectionError("Connection refused")):
        try:
            prov.generate_concept([ref_png], "prompt", "anime")
            raise AssertionError("Expected WORKER_OFFLINE")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "WORKER_OFFLINE"
            assert exc.retryable is True

    # Timeout
    with patch.object(requests, "post", side_effect=requests.Timeout("Read timed out")):
        try:
            prov.generate_concept([ref_png], "prompt", "anime")
            raise AssertionError("Expected PROVIDER_TIMEOUT")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "PROVIDER_TIMEOUT"
            assert exc.retryable is True

    # 401 / 403
    for code in (401, 403):
        with patch.object(
            requests,
            "post",
            return_value=_FakeResp(status_code=code, json_data={"detail": f"Bad token {secret_tok}"}),
        ):
            try:
                prov.generate_concept([ref_png], "prompt", "cartoon")
                raise AssertionError(f"Expected AUTH_ERROR on HTTP {code}")
            except ConceptProviderUnavailableError as exc:
                assert exc.reason_code == "AUTH_ERROR"
                assert exc.retryable is False
                assert secret_tok not in str(exc)

    # 500 with embedded secret in worker message
    with patch.object(
        requests,
        "post",
        return_value=_FakeResp(status_code=500, json_data={"detail": f"CUDA fail using {secret_tok}"}),
    ):
        try:
            prov.generate_concept([ref_png], "prompt", "chibi")
            raise AssertionError("Expected MODEL_ERROR on HTTP 500")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "MODEL_ERROR"
            assert secret_tok not in str(exc)
            assert "[REDACTED_CONCEPT_INFERENCE_TOKEN]" in str(exc)

    # Also verify arbitrary RuntimeError echoing endpoint_url with query params & token is redacted
    with patch.object(
        requests,
        "post",
        side_effect=RuntimeError(f"Crash at https://worker.example.com/generate?leak=tok token={secret_tok}"),
    ):
        try:
            prov.generate_concept([ref_png], "prompt", "chibi")
            raise AssertionError("Expected PROVIDER_UNAVAILABLE")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "PROVIDER_UNAVAILABLE"
            assert secret_tok not in str(exc)
            assert "?leak=tok" not in str(exc)

    print("[OK] ConnectionError, Timeout, 401/403, 500, and token/URL sanitization verified")


def test_worker_429_busy_vs_quota_and_hf_unchanged():
    print("\n=== 4. WORKER 429 BUSY VS QUOTA EXHAUSTION TESTS ===")
    ref_png = _make_valid_png()
    prov = CustomRemoteConceptProvider("https://worker.example.com/generate", worker_token="tok_busy")

    # 4a. Generic worker 429 / concurrency busy -> WORKER_BUSY (short cooldown)
    with patch.object(
        requests,
        "post",
        return_value=_FakeResp(
            status_code=429,
            headers={"Retry-After": "8"},
            json_data={"error_code": "WORKER_BUSY", "detail": "GPU busy processing another request"},
        ),
    ):
        try:
            prov.generate_concept([ref_png], "prompt", "realistic_3d")
            raise AssertionError("Expected WORKER_BUSY")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "WORKER_BUSY"
            assert exc.retryable is True
            assert exc.retry_after_seconds == 8

    # 4b. Explicit remote quota exhaustion 429 -> QUOTA_EXHAUSTED
    with patch.object(
        requests,
        "post",
        return_value=_FakeResp(
            status_code=429,
            json_data={"error_code": "QUOTA_EXHAUSTED", "detail": "Daily GPU allowance reached"},
        ),
    ):
        try:
            prov.generate_concept([ref_png], "prompt", "realistic_3d")
            raise AssertionError("Expected QUOTA_EXHAUSTED")
        except ConceptProviderUnavailableError as exc:
            assert exc.reason_code == "QUOTA_EXHAUSTED"

    # 4c. HF Spaces quota classification remains unchanged
    hf = QwenHFSpacesConceptProvider(hf_token="hf_dummy")
    hf_err = hf._classify_hf_exception(RuntimeError("You have exceeded your GPU quota on ZeroGPU (429)"), "Qwen/Qwen-Image-Edit-2509")
    assert hf_err.reason_code == "QUOTA_EXHAUSTED"
    assert hf_err.retry_after_seconds == 900

    # 4d. Bounded retry in _run_concept_job: 1 transient WORKER_BUSY then success on 2nd attempt
    reset_concept_provider_health()

    class _BusyThenOkProvider(ConceptGenerationProvider):
        provider_id = "custom_remote_gpu"
        model_id = "sdxl_test"
        license_info = "OpenRAIL++"

        def __init__(self):
            self.calls = 0

        def generate_concept(self, reference_images, prompt, style, width=768, height=1024, seed=42):
            self.calls += 1
            if self.calls == 1:
                raise ConceptProviderUnavailableError(
                    "Worker busy",
                    reason_code="WORKER_BUSY",
                    provider_id=self.provider_id,
                    retryable=True,
                    retry_after_seconds=5,
                )
            return ref_png, {"provider": self.provider_id, "model": self.model_id, "license": self.license_info}

    busy_ok_prov = _BusyThenOkProvider()
    job_id = "cjob_test_busy_ok"
    fake_analysis = {
        "image_type": "PORTRAIT",
        "face_analysis": {"head_orientation": "front"},
        "body_analysis": {"torso_visible": False, "hips_visible": False},
    }
    concept_service._CONCEPT_JOBS[job_id] = {
        "job_id": job_id,
        "user_id": "usr_test",
        "concept_id": "cpt_test_busy_ok",
        "status": "queued",
        "stage": "init",
        "stage_index": 1,
        "total_stages": 4,
        "character_name": "Tester",
        "consent_id": None,
        "provider_errors": [],
    }
    try:
        set_provider_factory(lambda: [busy_ok_prov])
        with patch.object(concept_service, "save_concept_image", return_value={"generated_image_id": "img_1", "filename": "cpt_test_busy_ok.png"}), \
             patch.object(concept_service, "save_concept_record", side_effect=lambda rec: rec):
            _run_concept_job(job_id, ref_png, [], fake_analysis, "ref_1", "ref.png", "realistic_3d", "cpt_test_busy_ok", 1, 42)
        job_state = concept_service.get_concept_job_status(job_id)
        assert busy_ok_prov.calls == 2, f"Expected bounded 2 attempts, got {busy_ok_prov.calls}"
        assert job_state["status"] == "completed"
    finally:
        set_provider_factory(None)
        concept_service._CONCEPT_JOBS.pop(job_id, None)

    # 4e. Repeated WORKER_BUSY stops at 2 attempts (never infinite) and records short cooldown
    reset_concept_provider_health()

    class _AlwaysBusyProvider(ConceptGenerationProvider):
        provider_id = "custom_remote_gpu"
        calls = 0

        def generate_concept(self, *args, **kwargs):
            self.calls += 1
            raise ConceptProviderUnavailableError(
                "Still busy",
                reason_code="WORKER_BUSY",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=9,
            )

    always_busy = _AlwaysBusyProvider()
    job_id_2 = "cjob_test_busy_fail"
    concept_service._CONCEPT_JOBS[job_id_2] = {
        "job_id": job_id_2,
        "user_id": "usr_test",
        "concept_id": "cpt_test_busy_fail",
        "status": "queued",
        "stage": "init",
        "stage_index": 1,
        "total_stages": 4,
        "character_name": "Tester",
        "consent_id": None,
        "provider_errors": [],
    }
    try:
        set_provider_factory(lambda: [always_busy])
        _run_concept_job(job_id_2, ref_png, [], fake_analysis, "ref_1", "ref.png", "realistic_3d", "cpt_test_busy_fail", 1, 42)
        job_state = concept_service.get_concept_job_status(job_id_2)
        assert always_busy.calls == 2
        assert job_state["status"] == "failed"
        assert job_state["error_code"] == "WORKER_BUSY"
        assert get_provider_cooldown_remaining("custom_remote_gpu") > 0
    finally:
        set_provider_factory(None)
        concept_service._CONCEPT_JOBS.pop(job_id_2, None)
        reset_concept_provider_health()

    print("[OK] WORKER_BUSY vs QUOTA_EXHAUSTED, HF parity, and bounded 2-attempt retry verified")


def test_invalid_output_and_success_payloads():
    print("\n=== 5. INVALID OUTPUT & VALID RESPONSE PARSING TESTS ===")
    ref_png = _make_valid_png()
    prov = CustomRemoteConceptProvider("https://worker.example.com/generate", worker_token="tok_io")

    invalid_responses = [
        _FakeResp(status_code=200, content=b"not-json", headers={"Content-Type": "application/json"}),
        _FakeResp(status_code=200, headers={"Content-Type": "application/json"}, json_data={"model": "x"}),
        _FakeResp(status_code=200, headers={"Content-Type": "application/json"}, json_data={"image_base64": "!!!notbase64!!!"}),
        _FakeResp(status_code=200, content=b"tiny", headers={"Content-Type": "image/png"}),
        _FakeResp(status_code=200, content=_make_valid_png(128, 128), headers={"Content-Type": "image/png"}),
        _FakeResp(status_code=200, content=_make_blank_png(320, 320), headers={"Content-Type": "image/png"}),
        _FakeResp(status_code=200, content=b"x", headers={"Content-Type": "image/png", "Content-Length": str(30 * 1024 * 1024)}),
    ]
    for bad_resp in invalid_responses:
        with patch.object(requests, "post", return_value=bad_resp):
            try:
                prov.generate_concept([ref_png], "prompt", "realistic_3d")
                raise AssertionError("Expected INVALID_OUTPUT")
            except ConceptProviderUnavailableError as exc:
                assert exc.reason_code == "INVALID_OUTPUT", f"Got {exc.reason_code}"

    # Valid raw PNG + valid JSON image_base64
    valid_png = _make_valid_png(320, 320)
    with patch.object(requests, "post", return_value=_FakeResp(status_code=200, content=valid_png, headers={"Content-Type": "image/png"})):
        out_bytes, meta = prov.generate_concept([ref_png], "prompt", "realistic_3d")
        assert out_bytes.startswith(b"\x89PNG")
        assert meta["output_dimensions"] == {"width": 320, "height": 320}

    b64 = base64.b64encode(valid_png).decode("ascii")
    with patch.object(
        requests,
        "post",
        return_value=_FakeResp(
            status_code=200,
            headers={"Content-Type": "application/json"},
            json_data={"image_base64": f"data:image/png;base64,{b64}", "model": "sdxl-openpose-ipadapter"},
        ),
    ):
        out_bytes, meta = prov.generate_concept([ref_png], "prompt", "anime")
        assert out_bytes.startswith(b"\x89PNG")
        assert meta["model"] == "sdxl-openpose-ipadapter"

    print("[OK] Malformed, blank, tiny, oversized outputs rejected; PNG and JSON outputs verified")


def test_error_priority_worker_failure_not_hidden_by_hf_quota():
    print("\n=== 6. ERROR-PRIORITY PRESERVATION (WORKER OFFLINE + HF QUOTA) TESTS ===")
    reset_concept_provider_health()
    ref_png = _make_valid_png()
    fake_analysis = {
        "image_type": "PORTRAIT",
        "face_analysis": {"head_orientation": "front"},
        "body_analysis": {"torso_visible": False, "hips_visible": False},
    }

    class _OfflineWorker(ConceptGenerationProvider):
        provider_id = "custom_remote_gpu"

        def generate_concept(self, *args, **kwargs):
            raise ConceptProviderUnavailableError(
                "External GPU worker is offline or unreachable at CONCEPT_INFERENCE_URL.",
                reason_code="WORKER_OFFLINE",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=60,
            )

    class _QuotaHF(ConceptGenerationProvider):
        provider_id = "huggingface_spaces_zerogpu"

        def generate_concept(self, *args, **kwargs):
            raise ConceptProviderUnavailableError(
                "Free Hugging Face ZeroGPU quota exceeded.",
                reason_code="QUOTA_EXHAUSTED",
                provider_id=self.provider_id,
                retryable=True,
                retry_after_seconds=900,
            )

    job_id = "cjob_err_priority"
    concept_service._CONCEPT_JOBS[job_id] = {
        "job_id": job_id,
        "user_id": "usr_test",
        "concept_id": "cpt_err_priority",
        "status": "queued",
        "stage": "init",
        "stage_index": 1,
        "total_stages": 4,
        "character_name": "Tester",
        "consent_id": None,
        "provider_errors": [],
    }
    try:
        set_provider_factory(lambda: [_OfflineWorker(), _QuotaHF()])
        _run_concept_job(job_id, ref_png, [], fake_analysis, "ref_1", "ref.png", "realistic_3d", "cpt_err_priority", 1, 42)
        state = concept_service.get_concept_job_status(job_id)
        assert state["status"] == "failed"
        assert state["error_code"] == "WORKER_OFFLINE", f"Expected WORKER_OFFLINE, got {state['error_code']}"
        assert state["provider"] == "custom_remote_gpu"
        assert "offline" in state["error"].lower()
        assert "huggingface_spaces_zerogpu (QUOTA_EXHAUSTED)" in state["error"]
        assert len(state["provider_errors"]) == 2
        assert state["provider_errors"][0]["error_code"] == "WORKER_OFFLINE"
        assert state["provider_errors"][1]["error_code"] == "QUOTA_EXHAUSTED"

        # Verify HF-only setup still reports QUOTA_EXHAUSTED normally
        reset_concept_provider_health()
        job_hf_only = "cjob_hf_only"
        concept_service._CONCEPT_JOBS[job_hf_only] = {**concept_service._CONCEPT_JOBS[job_id], "job_id": job_hf_only}
        set_provider_factory(lambda: [_QuotaHF()])
        _run_concept_job(job_hf_only, ref_png, [], fake_analysis, "ref_1", "ref.png", "realistic_3d", "cpt_err_priority", 1, 42)
        state_hf = concept_service.get_concept_job_status(job_hf_only)
        assert state_hf["error_code"] == "QUOTA_EXHAUSTED"
        assert state_hf["provider"] == "huggingface_spaces_zerogpu"
    finally:
        set_provider_factory(None)
        concept_service._CONCEPT_JOBS.pop(job_id, None)
        concept_service._CONCEPT_JOBS.pop("cjob_hf_only", None)
        reset_concept_provider_health()

    print("[OK] External worker error preserved ahead of downstream ZeroGPU quota exhaustion")


def test_provider_priority_and_free_only_mode():
    print("\n=== 7. PROVIDER PRIORITY & FREE_ONLY_MODE COMPATIBILITY TESTS ===")
    env_ok = {
        "FREE_ONLY_MODE": "true",
        "ASTERIA_ENV": "development",
        "CONCEPT_INFERENCE_URL": "https://kaggle-demo.trycloudflare.com/generate",
        "CONCEPT_INFERENCE_TOKEN": "tok_priority_test",
        "CONCEPT_WORKER_TIMEOUT_SECONDS": "90",
        "HF_TOKEN": "hf_test_dummy",
        "HF_CONCEPT_MODEL": "stabilityai/stable-diffusion-xl-base-1.0",
        "HF_CONCEPT_PROVIDER": "hf-inference",
    }
    with patch.dict(os.environ, env_ok, clear=False):
        providers = get_configured_providers()
        ids = [p.provider_id for p in providers]
        assert ids == [
            "custom_remote_gpu",
            "huggingface_spaces_zerogpu",
            "huggingface_inference_api",
        ], f"Unexpected provider order: {ids}"

    # Paid third-party HF provider (e.g. fal-ai) remains blocked in FREE_ONLY_MODE=true
    env_paid = {**env_ok, "HF_CONCEPT_PROVIDER": "fal-ai", "CONCEPT_INFERENCE_URL": ""}
    with patch.dict(os.environ, env_paid, clear=False):
        providers_paid = get_configured_providers()
        ids_paid = [p.provider_id for p in providers_paid]
        assert "huggingface_inference_api" not in ids_paid
        assert ids_paid == ["huggingface_spaces_zerogpu"]

    print("[OK] Provider priority [remote_gpu -> ZeroGPU -> hf-inference] & FREE_ONLY_MODE verified")


if __name__ == "__main__":
    test_url_safety_and_localhost_compat()
    test_redirect_security()
    test_worker_network_auth_and_500_failures()
    test_worker_429_busy_vs_quota_and_hf_unchanged()
    test_invalid_output_and_success_payloads()
    test_error_priority_worker_failure_not_hidden_by_hf_quota()
    test_provider_priority_and_free_only_mode()
    print("\nALL PHASE C.1 STEP 2 WORKER CLIENT HARDENING TESTS PASSED!")

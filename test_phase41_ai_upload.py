"""
ASTERIA — Phase 4.1: Direct AI Character Image Upload Tests.
Tests stylized AI-generated full-body character validation (`mode="ai_character"`),
blank/undersized/blurry rejection, Phase 2 `mode="photo"` preservation,
and reuse of the authenticated `/api/v1/studio/generate` pipeline without
claiming conversion success when 3D generation fails.
"""

import base64
import io
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, generation_service, rig_service, storage_service
from services.image_validation import analyze_image_quality
from test_rig_service import _make_rigged_fixture_glb


def _draw_stylized_fullbody_character(
    width: int = 512,
    height: int = 768,
    bg_rgba=(248, 247, 243, 255),
    transparent: bool = False,
) -> bytes:
    """Create a crisp synthetic full-body anime/3D-style character render on a clean studio backdrop."""
    mode = "RGBA" if transparent else "RGB"
    bg = (0, 0, 0, 0) if transparent else bg_rgba[:3]
    img = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(img)

    cx = width // 2
    # Hair & spiky silhouette top (~8% to 22% height)
    draw.polygon(
        [
            (cx - 56, 130),
            (cx - 72, 85),
            (cx - 28, 62),
            (cx, 48),
            (cx + 34, 64),
            (cx + 74, 88),
            (cx + 56, 132),
        ],
        fill=(38, 48, 72, 255) if transparent else (38, 48, 72),
    )
    # Stylized head
    draw.ellipse(
        [cx - 46, 78, cx + 46, 178],
        fill=(242, 206, 182, 255) if transparent else (242, 206, 182),
        outline=(40, 32, 28, 255) if transparent else (40, 32, 28),
        width=3,
    )
    # Large anime eyes & crisp mouth features
    for ex in (cx - 18, cx + 18):
        draw.ellipse([ex - 9, 114, ex + 9, 134], fill=(255, 255, 255, 255) if transparent else (255, 255, 255))
        draw.ellipse([ex - 5, 118, ex + 5, 131], fill=(55, 105, 195, 255) if transparent else (55, 105, 195))
    draw.arc([cx - 12, 145, cx + 12, 160], start=15, end=165, fill=(140, 62, 58, 255) if transparent else (140, 62, 58), width=3)

    # Jacket / torso (~25% to 54% height) with high-contrast stripes/collar
    draw.polygon(
        [
            (cx - 64, 192),
            (cx + 64, 192),
            (cx + 52, 412),
            (cx - 52, 412),
        ],
        fill=(210, 68, 54, 255) if transparent else (210, 68, 54),
        outline=(30, 30, 35, 255) if transparent else (30, 30, 35),
    )
    draw.rectangle([cx - 16, 196, cx + 16, 408], fill=(245, 240, 225, 255) if transparent else (245, 240, 225))
    # Belt detail
    draw.rectangle([cx - 54, 388, cx + 54, 412], fill=(42, 44, 52, 255) if transparent else (42, 44, 52))

    # A-pose outstretched arms
    draw.polygon([(cx - 62, 198), (cx - 148, 360), (cx - 122, 376), (cx - 52, 246)], fill=(210, 68, 54, 255) if transparent else (210, 68, 54))
    draw.polygon([(cx + 62, 198), (cx + 148, 360), (cx + 122, 376), (cx + 52, 246)], fill=(210, 68, 54, 255) if transparent else (210, 68, 54))

    # Separate left & right legs + boots (~54% to 93% height)
    draw.rectangle([cx - 46, 414, cx - 10, 650], fill=(48, 62, 92, 255) if transparent else (48, 62, 92))
    draw.rectangle([cx + 10, 414, cx + 46, 650], fill=(48, 62, 92, 255) if transparent else (48, 62, 92))
    draw.rounded_rectangle([cx - 56, 650, cx - 6, 712], radius=8, fill=(32, 34, 40, 255) if transparent else (32, 34, 40))
    draw.rounded_rectangle([cx + 6, 650, cx + 56, 712], radius=8, fill=(32, 34, 40, 255) if transparent else (32, 34, 40))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_blank_png(width: int = 512, height: int = 512, color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_blurry_blob_png(width: int = 512, height: int = 512) -> bytes:
    img = Image.new("RGB", (width, height), (242, 242, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([190, 120, 322, 410], fill=(120, 130, 145))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=18))
    buf = io.BytesIO()
    blurred.save(buf, format="PNG")
    return buf.getvalue()


def run_phase41_tests():
    print("\n=== PHASE 4.1: DIRECT AI CHARACTER UPLOAD TESTS ===")

    # 1. Direct analyzer tests for stylized full-body character (studio backdrop & alpha cutout)
    studio_png = _draw_stylized_fullbody_character(transparent=False)
    alpha_png = _draw_stylized_fullbody_character(transparent=True)

    res_studio = analyze_image_quality(studio_png, "anime_hero.png", "image/png", upload_mode="ai_character")
    assert res_studio["is_valid"] is True, f"Expected studio AI character valid, got: {res_studio}"
    assert res_studio["image_type"] == "FULL_BODY", f"Expected FULL_BODY, got: {res_studio['image_type']}"
    assert res_studio["category"] in ("cartoon", "mascot", "human"), f"Unexpected category: {res_studio['category']}"

    res_alpha = analyze_image_quality(alpha_png, "chibi_alpha.png", "image/png", upload_mode="ai_character")
    assert res_alpha["is_valid"] is True, f"Expected alpha AI character valid, got: {res_alpha}"
    assert res_alpha["image_type"] == "FULL_BODY", f"Expected FULL_BODY for alpha cutout, got: {res_alpha['image_type']}"

    # 2. Blank, blurry, and undersized images must still be rejected in ai_character mode
    res_blank = analyze_image_quality(_make_blank_png(), "blank.png", "image/png", upload_mode="ai_character")
    assert res_blank["is_valid"] is False, f"Expected blank image rejected, got: {res_blank}"

    res_small = analyze_image_quality(_draw_stylized_fullbody_character(180, 180), "tiny.png", "image/png", upload_mode="ai_character")
    assert res_small["is_valid"] is False, f"Expected undersized image rejected, got: {res_small}"

    res_blurry = analyze_image_quality(_make_blurry_blob_png(), "blurry.png", "image/png", upload_mode="ai_character")
    assert res_blurry["is_valid"] is False, f"Expected blurry blob rejected, got: {res_blurry}"

    # 3. Existing photo upload mode stays preserved
    res_photo_blank = analyze_image_quality(_make_blank_png(), "blank_photo.jpg", "image/jpeg", upload_mode="photo")
    assert res_photo_blank["is_valid"] is False, "Photo mode must still reject blank images"
    res_photo_blurry = analyze_image_quality(_make_blurry_blob_png(), "blurry_photo.jpg", "image/jpeg", upload_mode="photo")
    assert res_photo_blurry["is_valid"] is False, "Photo mode must still reject blurry images"
    res_photo_stylized = analyze_image_quality(studio_png, "stylized_as_photo.png", "image/png", upload_mode="photo")
    assert res_photo_stylized["image_type"] != "FULL_BODY" or res_photo_stylized["face_analysis"]["face_detected"], (
        "Default photo mode must preserve Phase 2 classification rules"
    )
    print("  [PASS] image_validation unit checks (ai_character accept/reject & photo mode preservation)")

    # 4. API integration tests: /validate-image + /consent + /generate -> /jobs/{id}
    client = TestClient(backend_main.app)
    test_user = {"id": "usr_p41_owner", "name": "Phase 4.1 User", "email": "p41@asteria.test", "role": "Member"}
    auth_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(test_user)}"}
    rigged_glb = _make_rigged_fixture_glb()

    with tempfile.TemporaryDirectory(prefix="asteria_phase41_") as tmp_str:
        tdir = Path(tmp_str)
        udir = tdir / "uploads"
        mdir = tdir / "models"
        udir.mkdir(parents=True, exist_ok=True)
        mdir.mkdir(parents=True, exist_ok=True)
        chars_file = tdir / "characters.json"
        consent_file = tdir / "consents.json"
        created_jobs = []
        rig_service.set_rig_backend_adapter(None)

        with (
            patch.object(backend_main, "get_user_by_id", side_effect=lambda uid: dict(test_user) if uid == test_user["id"] else None),
            patch.object(storage_service, "UPLOADS_DIR", udir),
            patch.object(storage_service, "MODELS_DIR", mdir),
            patch.object(storage_service, "CHARACTERS_FILE", chars_file),
            patch.object(storage_service, "CONSENT_FILE", consent_file),
        ):
            # 4a. Validate endpoint requires auth and supports mode=ai_character
            r_val_unauth = client.post(
                "/api/v1/studio/validate-image",
                files={"file": ("ai_hero.png", studio_png, "image/png")},
                data={"mode": "ai_character"},
            )
            assert r_val_unauth.status_code == 401

            r_val = client.post(
                "/api/v1/studio/validate-image",
                headers=auth_hdr,
                files={"file": ("ai_hero.png", studio_png, "image/png")},
                data={"mode": "ai_character"},
            )
            assert r_val.status_code == 200, r_val.text
            val_analysis = r_val.json()["analysis"]
            assert val_analysis["is_valid"] is True and val_analysis["image_type"] == "FULL_BODY", val_analysis

            # 4b. Consent creation
            r_consent = client.post(
                "/api/v1/studio/consent",
                headers=auth_hdr,
                json={
                    "has_permission": True,
                    "is_ai_representation_acknowledged": True,
                    "no_impersonation_confirmed": True,
                    "data_retention_preference": "persistent",
                },
            )
            assert r_consent.status_code == 200, r_consent.text
            consent_id = r_consent.json()["consent_id"]

            # 4c. Unauthenticated /generate -> 401
            b64_png = f"data:image/png;base64,{base64.b64encode(studio_png).decode('ascii')}"
            img_payload = [{"filename": "ai_hero.png", "data_url": b64_png}]
            r_unauth = client.post(
                "/api/v1/studio/generate",
                json={
                    "character_name": "Kaito",
                    "mode": "quick",
                    "style": "stylized",
                    "language": "Tamil & English",
                    "consent_id": consent_id,
                    "images": img_payload,
                },
            )
            assert r_unauth.status_code == 401

            # 4d. Successful /generate reusing existing pipeline & storing user-owned character
            with patch.object(
                generation_service,
                "generate_character_3d",
                return_value=(rigged_glb, {"texture_mode": "ai_multiview_pbr", "provider": "mock_3d_worker"}),
            ):
                r_gen = client.post(
                    "/api/v1/studio/generate",
                    headers=auth_hdr,
                    json={
                        "character_name": "Kaito",
                        "mode": "quick",
                        "style": "stylized",
                        "category_override": "cartoon",
                        "language": "Tamil & English",
                        "voice_style": "Warm & Lifelike",
                        "personality": "Friendly & Conversational",
                        "consent_id": consent_id,
                        "images": img_payload,
                    },
                )
                assert r_gen.status_code == 200, r_gen.text
                job_id = r_gen.json()["job_id"]
                created_jobs.append(job_id)

                deadline = time.time() + 5.0
                done_job = None
                while time.time() < deadline:
                    jres = client.get(f"/api/v1/studio/jobs/{job_id}", headers=auth_hdr)
                    assert jres.status_code == 200
                    job_payload = jres.json()["job"]
                    if job_payload["status"] in ("completed", "failed"):
                        done_job = job_payload
                        break
                    time.sleep(0.02)

                assert done_job is not None and done_job["status"] == "completed", f"Unexpected job: {done_job}"
                assert done_job["model_url"] and done_job["model_url"].endswith(".glb")
                assert done_job["character"]["user_id"] == test_user["id"]
                assert done_job["character"]["status"] == "model_ready"

            # 4e. Failure case must report failed and never return model_url
            with patch.object(
                generation_service,
                "generate_character_3d",
                side_effect=RuntimeError("Mock 3D worker offline"),
            ):
                r_fail = client.post(
                    "/api/v1/studio/generate",
                    headers=auth_hdr,
                    json={
                        "character_name": "BrokenBot",
                        "mode": "quick",
                        "style": "stylized",
                        "language": "English",
                        "consent_id": consent_id,
                        "images": img_payload,
                    },
                )
                assert r_fail.status_code == 200
                fail_id = r_fail.json()["job_id"]
                created_jobs.append(fail_id)

                deadline = time.time() + 5.0
                fail_job = None
                while time.time() < deadline:
                    jres = client.get(f"/api/v1/studio/jobs/{fail_id}", headers=auth_hdr)
                    job_payload = jres.json()["job"]
                    if job_payload["status"] in ("completed", "failed"):
                        fail_job = job_payload
                        break
                    time.sleep(0.02)

                assert fail_job is not None and fail_job["status"] == "failed", fail_job
                assert fail_job.get("model_url") is None
                assert "Mock 3D worker offline" in (fail_job.get("error") or "")

        with generation_service._LOCK:
            for jid in created_jobs:
                generation_service._JOBS.pop(jid, None)

    print("  [PASS] /validate-image, /consent, and /generate end-to-end Phase 4.1 tests")


if __name__ == "__main__":
    run_phase41_tests()
    print("\nALL PHASE 4.1 DIRECT AI UPLOAD TESTS PASSED!")

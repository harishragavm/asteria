"""
ASTERIA — Phase D.3.9 Step 3: Approved Concept -> 3D Generation Bridge Tests.
Tests authenticated concept-to-3D job creation, ownership & approval checks,
stored concept image resolution & validation, duplicate active job guard,
failure preservation, character/concept association, and rigging fallback.
"""

import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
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

from backend import main as backend_main
from services import auth_db, concept_service, generation_service, rig_service, storage_service
from test_rig_service import _make_rigged_fixture_glb


def _make_valid_png_bytes(width: int = 128, height: int = 192) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(210, 180, 150))
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_concept_to_3d_bridge_tests():
    print("\n=== PHASE D.3.9 STEP 3: APPROVED CONCEPT -> 3D BRIDGE TESTS ===")
    client = TestClient(backend_main.app)

    static_glb = _make_rigged_fixture_glb(
        include_skin=False,
        include_weights=False,
        include_animations=False,
        include_named_morphs=False,
    )
    static_sha = hashlib.sha256(static_glb).hexdigest()
    rigged_glb = _make_rigged_fixture_glb()
    rigged_sha = hashlib.sha256(rigged_glb).hexdigest()
    valid_concept_png = _make_valid_png_bytes(128, 192)
    valid_concept_sha = hashlib.sha256(valid_concept_png).hexdigest()

    owner = {"id": "usr_c3d_owner", "name": "Owner User", "email": "c3d_owner@asteria.test", "role": "Member"}
    other = {"id": "usr_c3d_other", "name": "Other User", "email": "c3d_other@asteria.test", "role": "Member"}
    owner_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(owner)}"}
    other_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(other)}"}

    def fake_get_user_by_id(uid: str):
        if uid == owner["id"]:
            return dict(owner)
        if uid == other["id"]:
            return dict(other)
        return None

    with tempfile.TemporaryDirectory(prefix="asteria_c3d_bridge_") as tmp_str:
        tdir = Path(tmp_str)
        cdir = tdir / "concepts"
        mdir = tdir / "models"
        cdir.mkdir(parents=True, exist_ok=True)
        mdir.mkdir(parents=True, exist_ok=True)
        chars_file = tdir / "characters.json"
        concepts_file = tdir / "concepts.json"

        ok_fn = "concept_cpt_approved_111.png"
        tiny_fn = "concept_cpt_tiny_222.png"
        corrupt_fn = "concept_cpt_corrupt_333.png"
        (cdir / ok_fn).write_bytes(valid_concept_png)
        (cdir / tiny_fn).write_bytes(_make_valid_png_bytes(16, 16))
        (cdir / corrupt_fn).write_bytes(b"NOT_A_VALID_PNG_FILE_" * 10)

        concepts_seed = {
            "cpt_approved": {
                "concept_id": "cpt_approved",
                "user_id": owner["id"],
                "reference_filename": "ref_owner_01.jpg",
                "generated_filename": ok_fn,
                "preview_url": f"/api/v1/studio/concepts/images/{ok_fn}",
                "style": "anime",
                "style_label": "Anime",
                "image_type": "FULL_BODY",
                "character_name": "Kael",
                "consent_id": "cst_test_01",
                "approval_status": "approved",
                "approved_for_phase4": True,
                "updated_at": 100.0,
            },
            "cpt_unapproved": {
                "concept_id": "cpt_unapproved",
                "user_id": owner["id"],
                "reference_filename": "ref_owner_02.jpg",
                "generated_filename": ok_fn,
                "preview_url": f"/api/v1/studio/concepts/images/{ok_fn}",
                "style": "cartoon",
                "style_label": "Cartoon",
                "image_type": "PORTRAIT",
                "character_name": "DraftChar",
                "approval_status": "pending_approval",
                "approved_for_phase4": False,
                "updated_at": 90.0,
            },
            "cpt_missing_img": {
                "concept_id": "cpt_missing_img",
                "user_id": owner["id"],
                "reference_filename": "ref_owner_03.jpg",
                "generated_filename": "does_not_exist.png",
                "preview_url": "/api/v1/studio/concepts/images/does_not_exist.png",
                "style": "chibi",
                "style_label": "Chibi",
                "image_type": "PORTRAIT",
                "character_name": "MissingImg",
                "approval_status": "approved",
                "approved_for_phase4": True,
                "updated_at": 80.0,
            },
            "cpt_tiny_img": {
                "concept_id": "cpt_tiny_img",
                "user_id": owner["id"],
                "reference_filename": "ref_owner_04.jpg",
                "generated_filename": tiny_fn,
                "preview_url": f"/api/v1/studio/concepts/images/{tiny_fn}",
                "style": "anime",
                "style_label": "Anime",
                "image_type": "PORTRAIT",
                "character_name": "TinyImg",
                "approval_status": "approved",
                "approved_for_phase4": True,
                "updated_at": 70.0,
            },
            "cpt_corrupt_img": {
                "concept_id": "cpt_corrupt_img",
                "user_id": owner["id"],
                "reference_filename": "ref_owner_05.jpg",
                "generated_filename": corrupt_fn,
                "preview_url": f"/api/v1/studio/concepts/images/{corrupt_fn}",
                "style": "anime",
                "style_label": "Anime",
                "image_type": "PORTRAIT",
                "character_name": "CorruptImg",
                "approval_status": "approved",
                "approved_for_phase4": True,
                "updated_at": 60.0,
            },
        }
        concepts_file.write_text(json.dumps(concepts_seed, indent=2), encoding="utf-8")

        initial_char = {
            "id": "char_existing_from_concept",
            "user_id": owner["id"],
            "name": "Kael",
            "language": "Tamil",
            "voice": "Warm & Lifelike",
            "personality": "Friendly & Conversational",
            "concept_id": "cpt_approved",
            "concept_preview_url": f"/api/v1/studio/concepts/images/{ok_fn}",
            "style": "anime",
            "style_label": "Anime",
            "image_type": "FULL_BODY",
            "status": "concept_approved",
            "model_url": None,
            "model_filename": None,
            "reference_photo": "ref_owner_01.jpg",
        }
        chars_file.write_text(json.dumps([initial_char], indent=2), encoding="utf-8")

        created_jobs = []
        rig_service.set_rig_backend_adapter(None)

        with (
            patch.object(backend_main, "get_user_by_id", side_effect=fake_get_user_by_id),
            patch.object(storage_service, "CONCEPTS_DIR", cdir),
            patch.object(storage_service, "MODELS_DIR", mdir),
            patch.object(storage_service, "CHARACTERS_FILE", chars_file),
            patch.object(storage_service, "CONCEPT_RECORDS_FILE", concepts_file),
            patch.object(concept_service, "CONCEPTS_DIR", cdir),
        ):
            # 1. Unauthenticated request -> 401
            r_unauth = client.post("/api/v1/studio/concepts/cpt_approved/generate-3d")
            assert r_unauth.status_code == 401

            # 2. Cross-user access -> 403
            r_cross = client.post("/api/v1/studio/concepts/cpt_approved/generate-3d", headers=other_hdr)
            assert r_cross.status_code == 403

            # 3. Nonexistent concept -> 404
            r_notfound = client.post("/api/v1/studio/concepts/cpt_does_not_exist/generate-3d", headers=owner_hdr)
            assert r_notfound.status_code == 404

            # 4. Unapproved concept -> 400
            r_unappr = client.post("/api/v1/studio/concepts/cpt_unapproved/generate-3d", headers=owner_hdr)
            assert r_unappr.status_code == 400

            # 5. Missing & invalid concept images -> 404 / 400
            r_miss = client.post("/api/v1/studio/concepts/cpt_missing_img/generate-3d", headers=owner_hdr)
            assert r_miss.status_code == 404
            r_tiny = client.post("/api/v1/studio/concepts/cpt_tiny_img/generate-3d", headers=owner_hdr)
            assert r_tiny.status_code == 400
            r_corr = client.post("/api/v1/studio/concepts/cpt_corrupt_img/generate-3d", headers=owner_hdr)
            assert r_corr.status_code == 400

            # 6. Generation failure preserves approved concept & existing concept_approved character
            with (
                patch.object(generation_service, "analyze_subject", return_value={"category": "human", "category_display": "Human Character", "is_fullbody": True, "dominant_palette": ["#A5AE9B"]}),
                patch.object(generation_service, "generate_character_3d", side_effect=RuntimeError("Mock GPU unavailable")),
            ):
                r_fail = client.post("/api/v1/studio/concepts/cpt_approved/generate-3d", headers=owner_hdr)
                assert r_fail.status_code == 200
                fail_jid = r_fail.json()["job_id"]
                created_jobs.append(fail_jid)

                deadline = time.time() + 5.0
                fail_job = None
                while time.time() < deadline:
                    jres = client.get(f"/api/v1/studio/jobs/{fail_jid}", headers=owner_hdr)
                    assert jres.status_code == 200
                    if jres.json()["job"]["status"] == "failed":
                        fail_job = jres.json()["job"]
                        break
                    time.sleep(0.02)
                assert fail_job is not None and "Mock GPU unavailable" in (fail_job.get("error") or "")

                kept_concept = storage_service.get_concept_record("cpt_approved")
                assert kept_concept["approved_for_phase4"] is True
                assert (cdir / ok_fn).is_file()
                kept_char = storage_service.get_character_by_id("char_existing_from_concept")
                assert kept_char["status"] == "concept_approved" and kept_char["model_url"] is None

            # 7. Duplicate active generation request deduplicated onto single active job
            entered = threading.Event()
            release = threading.Event()
            captured_photo_hashes = []

            def slow_generate_3d(character_name, photo_bytes, style="stylized", category_override=None, extra_images=None):
                captured_photo_hashes.append(hashlib.sha256(photo_bytes).hexdigest())
                entered.set()
                release.wait(timeout=5.0)
                return static_glb, {
                    "character_name": character_name,
                    "style": style,
                    "category": "human",
                    "category_display": "Human Character",
                    "is_fullbody": True,
                    "engine_used": "mock_neural_3d",
                    "texture_mode": "ai_multiview_pbr",
                    "num_vertices": 900,
                    "num_triangles": 1300,
                    "file_size_bytes": len(static_glb),
                    "dominant_palette": ["#A5AE9B"],
                }

            with (
                patch.dict(os.environ, {"RIGGING_ENABLED": "false", "MIRROR_MODELS_TO_PUBLIC": "false"}, clear=False),
                patch.object(generation_service, "analyze_subject", return_value={"category": "human", "category_display": "Human Character", "is_fullbody": True, "dominant_palette": ["#A5AE9B"]}),
                patch.object(generation_service, "generate_character_3d", side_effect=slow_generate_3d),
            ):
                r_first = client.post("/api/v1/studio/concepts/cpt_approved/generate-3d", headers=owner_hdr)
                assert r_first.status_code == 200
                d1 = r_first.json()
                assert d1["deduplicated"] is False and d1["concept_id"] == "cpt_approved"
                created_jobs.append(d1["job_id"])

                assert entered.wait(timeout=3.0)
                r_dup = client.post("/api/v1/studio/concepts/cpt_approved/generate-3d", headers=owner_hdr)
                assert r_dup.status_code == 200
                d2 = r_dup.json()
                assert d2["deduplicated"] is True and d2["job_id"] == d1["job_id"]
                release.set()

                # Poll to completion (RIGGING_ENABLED=false -> static fallback)
                deadline = time.time() + 5.0
                done_job = None
                while time.time() < deadline:
                    jres = client.get(f"/api/v1/studio/jobs/{d1['job_id']}", headers=owner_hdr)
                    assert jres.status_code == 200
                    if jres.json()["job"]["status"] == "completed":
                        done_job = jres.json()["job"]
                        break
                    time.sleep(0.02)
                assert done_job is not None
                assert captured_photo_hashes == [valid_concept_sha]
                assert done_job["rigged"] is False
                assert done_job["rig_status"] == rig_service.RIG_STATUS_DISABLED
                assert done_job["rig_fallback_applied"] is True
                assert done_job["character_id"] == "char_existing_from_concept"

                # Verify updated character record & GLB streaming ownership
                updated_char = storage_service.get_character_by_id("char_existing_from_concept")
                assert updated_char["user_id"] == owner["id"]
                assert updated_char["concept_id"] == "cpt_approved"
                assert updated_char["language"] == "Tamil"
                assert updated_char["status"] == "model_ready"
                assert updated_char["rig_status"] == rig_service.RIG_STATUS_DISABLED
                assert hashlib.sha256((mdir / updated_char["model_filename"]).read_bytes()).hexdigest() == static_sha

                # Other user blocked from job and model asset; owner can stream model
                assert client.get(f"/api/v1/studio/jobs/{d1['job_id']}", headers=other_hdr).status_code == 403
                assert client.get(updated_char["model_url"], headers=other_hdr).status_code == 403
                owner_glb = client.get(updated_char["model_url"], headers=owner_hdr)
                assert owner_glb.status_code == 200 and hashlib.sha256(owner_glb.content).hexdigest() == static_sha

            # 8. Rigging enabled with mocked remote worker updates same concept-linked character cleanly
            with (
                patch.dict(
                    os.environ,
                    {
                        "RIGGING_ENABLED": "true",
                        "REMOTE_RIG_INFERENCE_URL": "https://worker.asteria.test/",
                        "REMOTE_RIG_INFERENCE_TOKEN": "c3d_rig_tok_secret",
                        "MIRROR_MODELS_TO_PUBLIC": "false",
                    },
                    clear=False,
                ),
                patch.object(generation_service, "analyze_subject", return_value={"category": "human", "category_display": "Human Character", "is_fullbody": True, "dominant_palette": ["#A5AE9B"]}),
                patch.object(
                    generation_service,
                    "generate_character_3d",
                    return_value=(
                        static_glb,
                        {
                            "character_name": "Kael",
                            "style": "anime",
                            "category": "human",
                            "category_display": "Human Character",
                            "is_fullbody": True,
                            "engine_used": "mock_neural_3d",
                            "texture_mode": "ai_multiview_pbr",
                            "num_vertices": 900,
                            "num_triangles": 1300,
                            "file_size_bytes": len(static_glb),
                            "dominant_palette": ["#A5AE9B"],
                        },
                    ),
                ),
                patch(
                    "requests.post",
                    return_value=SimpleNamespace(
                        status_code=200,
                        headers={"Content-Type": "model/gltf-binary"},
                        content=rigged_glb,
                        close=lambda: None,
                    ),
                ),
            ):
                r_rig = client.post(
                    "/api/v1/studio/concepts/cpt_approved/generate-3d",
                    headers=owner_hdr,
                    json={"character_name": "Kael 3D", "category_override": "human"},
                )
                assert r_rig.status_code == 200
                rig_jid = r_rig.json()["job_id"]
                created_jobs.append(rig_jid)

                deadline = time.time() + 5.0
                rig_done = None
                while time.time() < deadline:
                    jres = client.get(f"/api/v1/studio/jobs/{rig_jid}", headers=owner_hdr)
                    if jres.json()["job"]["status"] == "completed":
                        rig_done = jres.json()["job"]
                        break
                    time.sleep(0.02)
                assert rig_done is not None
                assert rig_done["rigged"] is True
                assert rig_done["rig_status"] == rig_service.RIG_STATUS_RIGGED
                final_char = storage_service.get_character_by_id("char_existing_from_concept")
                assert final_char["name"] == "Kael 3D"
                assert final_char["rigged"] is True
                assert final_char["rig_capabilities"]["has_skeleton"] is True
                assert hashlib.sha256((mdir / final_char["model_filename"]).read_bytes()).hexdigest() == rigged_sha

            with generation_service._LOCK:
                for jid in created_jobs:
                    generation_service._JOBS.pop(jid, None)

    print("[OK] Concept->3D auth, approval, storage resolution, dedup, failure preservation, rigging, and streaming verified")


if __name__ == "__main__":
    run_concept_to_3d_bridge_tests()
    print("\nALL PHASE D.3.9 STEP 3 CONCEPT-TO-3D BRIDGE TESTS PASSED!")

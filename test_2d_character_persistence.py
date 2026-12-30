"""
ASTERIA 2D Companion — Phase 1, Step 3: Secure 2D Image Persistence Tests.
Tests 2D character persistence, authenticated image retrieval, ownership isolation,
missing-file 404s, path-traversal & base64 rejection, shared-safe deletion cleanup,
legacy 3D deletion, and concept record backward compatibility.
"""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, storage_service


def _make_image_bytes(fmt: str = "PNG", color=(180, 210, 195)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format=fmt)
    return buf.getvalue()


class Test2DCharacterPersistence(unittest.TestCase):
    """Focused backend tests for ASTERIA Phase 1 Step 3."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_2d_persist_")
        self.tdir = Path(self.tmp.name)
        self.uploads_dir = self.tdir / "uploads"
        self.models_dir = self.tdir / "models"
        self.concepts_dir = self.tdir / "concepts"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.concepts_dir.mkdir(parents=True, exist_ok=True)

        self.chars_file = self.tdir / "characters.json"
        self.concepts_file = self.tdir / "concepts.json"
        self.chars_file.write_text("[]", encoding="utf-8")
        self.concepts_file.write_text("{}", encoding="utf-8")

        self.owner = {
            "id": "usr_2d_owner",
            "name": "Owner User",
            "email": "owner2d@asteria.test",
            "role": "Member",
        }
        self.other = {
            "id": "usr_2d_other",
            "name": "Other User",
            "email": "other2d@asteria.test",
            "role": "Member",
        }
        self.owner_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(self.owner)}"}
        self.other_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(self.other)}"}

        def fake_get_user_by_id(uid: str):
            if uid == self.owner["id"]:
                return dict(self.owner)
            if uid == self.other["id"]:
                return dict(self.other)
            return None

        self.patches = [
            patch.object(storage_service, "UPLOADS_DIR", self.uploads_dir),
            patch.object(storage_service, "MODELS_DIR", self.models_dir),
            patch.object(storage_service, "CONCEPTS_DIR", self.concepts_dir),
            patch.object(storage_service, "CHARACTERS_FILE", self.chars_file),
            patch.object(storage_service, "CONCEPT_RECORDS_FILE", self.concepts_file),
            patch.object(backend_main, "get_user_by_id", side_effect=fake_get_user_by_id),
        ]
        for p in self.patches:
            p.start()

        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _create_2d_character(self, name: str, category: str, filename: str, img_bytes: bytes):
        target_path = self.uploads_dir / filename
        target_path.write_bytes(img_bytes)
        res = self.client.post(
            "/api/v1/characters",
            headers=self.owner_hdr,
            json={
                "name": name,
                "character_type": "2d",
                "companion_category": category,
                "image_filename": filename,
                "language": "English",
                "voice": "Warm & Lifelike",
                "personality": "Playful & Loyal",
            },
        )
        return res

    def test_authenticated_owner_can_persist_and_retrieve_image(self):
        png_bytes = _make_image_bytes("PNG", (220, 170, 150))
        create_res = self._create_2d_character("Mochi", "pet", "ref_mochi_01.png", png_bytes)
        self.assertEqual(create_res.status_code, 200, create_res.text)
        char = create_res.json()["character"]

        self.assertEqual(char["character_type"], "2d")
        self.assertEqual(char["companion_category"], "pet")
        self.assertEqual(char["image_filename"], "ref_mochi_01.png")
        self.assertEqual(char["image_url"], f"/api/v1/characters/{char['id']}/image")

        raw_saved = self.chars_file.read_text(encoding="utf-8")
        self.assertNotIn("base64", raw_saved.lower())

        img_res = self.client.get(char["image_url"], headers=self.owner_hdr)
        self.assertEqual(img_res.status_code, 200, img_res.text)
        self.assertEqual(img_res.content, png_bytes)
        self.assertEqual(img_res.headers.get("content-type"), "image/png")
        self.assertEqual(img_res.headers.get("cache-control"), "private, no-cache")

        # Also verify JPEG MIME detection
        jpg_bytes = _make_image_bytes("JPEG", (120, 140, 210))
        jpg_res = self._create_2d_character("Sora", "anime", "ref_sora_01.jpg", jpg_bytes)
        self.assertEqual(jpg_res.status_code, 200, jpg_res.text)
        jpg_char = jpg_res.json()["character"]
        jpg_get = self.client.get(jpg_char["image_url"], headers=self.owner_hdr)
        self.assertEqual(jpg_get.status_code, 200)
        self.assertEqual(jpg_get.headers.get("content-type"), "image/jpeg")

        # Reject base64 data URI injection
        b64_res = self.client.post(
            "/api/v1/characters",
            headers=self.owner_hdr,
            json={
                "name": "BadChar",
                "character_type": "2d",
                "companion_category": "chibi",
                "image_url": "data:image/png;base64,iVBORw0KGgo=",
            },
        )
        self.assertEqual(b64_res.status_code, 400)

    def test_unauthenticated_retrieval_is_rejected(self):
        png_bytes = _make_image_bytes("PNG")
        char = self._create_2d_character("Kitsune", "chibi", "ref_kitsune.png", png_bytes).json()["character"]

        res = self.client.get(f"/api/v1/characters/{char['id']}/image")
        self.assertEqual(res.status_code, 401)

    def test_another_user_cannot_retrieve_or_claim_image(self):
        png_bytes = _make_image_bytes("PNG")
        char = self._create_2d_character("Neko", "pet", "ref_neko.png", png_bytes).json()["character"]

        res = self.client.get(f"/api/v1/characters/{char['id']}/image", headers=self.other_hdr)
        self.assertEqual(res.status_code, 403)

        hijack = self.client.post(
            "/api/v1/characters",
            headers=self.other_hdr,
            json={
                "name": "Hijacked",
                "character_type": "2d",
                "companion_category": "pet",
                "image_filename": "ref_neko.png",
            },
        )
        self.assertEqual(hijack.status_code, 403)

    def test_missing_image_returns_404(self):
        # 1. Missing character record
        r1 = self.client.get("/api/v1/characters/char_does_not_exist/image", headers=self.owner_hdr)
        self.assertEqual(r1.status_code, 404)

        # 2. Owned character without image_filename
        r_no_img_create = self.client.post(
            "/api/v1/characters",
            headers=self.owner_hdr,
            json={"name": "TextOnly", "character_type": "2d"},
        )
        self.assertEqual(r_no_img_create.status_code, 200)
        no_img_id = r_no_img_create.json()["character"]["id"]
        r2 = self.client.get(f"/api/v1/characters/{no_img_id}/image", headers=self.owner_hdr)
        self.assertEqual(r2.status_code, 404)

        # 3. File missing on disk
        png_bytes = _make_image_bytes("PNG")
        char = self._create_2d_character("Ghost", "anime", "ref_ghost.png", png_bytes).json()["character"]
        (self.uploads_dir / "ref_ghost.png").unlink()
        r3 = self.client.get(f"/api/v1/characters/{char['id']}/image", headers=self.owner_hdr)
        self.assertEqual(r3.status_code, 404)

    def test_path_traversal_is_rejected(self):
        outside_file = self.tdir / "secret.png"
        outside_file.write_bytes(_make_image_bytes("PNG"))

        for bad_name in ("../secret.png", "..\\secret.png", "nested/ref.png", "bad.exe", "a\x00b.png"):
            res = self.client.post(
                "/api/v1/characters",
                headers=self.owner_hdr,
                json={
                    "name": "Traversal",
                    "character_type": "2d",
                    "companion_category": "anime",
                    "image_filename": bad_name,
                },
            )
            self.assertEqual(res.status_code, 400, f"Expected 400 for {bad_name!r}, got {res.status_code}")

        # Tampered record in characters.json must also be rejected cleanly on GET
        self.chars_file.write_text(
            json.dumps([
                {
                    "id": "char_tampered",
                    "user_id": self.owner["id"],
                    "name": "Tampered",
                    "character_type": "2d",
                    "image_filename": "../secret.png",
                }
            ]),
            encoding="utf-8",
        )
        r_tampered = self.client.get("/api/v1/characters/char_tampered/image", headers=self.owner_hdr)
        self.assertEqual(r_tampered.status_code, 400)

        # Traversal via character_id parameter (encoded slash rejected by router 404; backslash / '..' rejected with 400)
        r_cid_slash = self.client.get("/api/v1/characters/..%2Fsecret/image", headers=self.owner_hdr)
        self.assertIn(r_cid_slash.status_code, (400, 404))
        r_cid_bslash = self.client.get("/api/v1/characters/..%5Csecret/image", headers=self.owner_hdr)
        self.assertEqual(r_cid_bslash.status_code, 400)
        r_cid_dotdot = self.client.get("/api/v1/characters/char..bad/image", headers=self.owner_hdr)
        self.assertEqual(r_cid_dotdot.status_code, 400)

    def test_deleting_2d_character_removes_only_unshared_owned_image(self):
        png_a = _make_image_bytes("PNG", (200, 100, 100))
        png_shared = _make_image_bytes("PNG", (100, 200, 100))
        unrelated_file = self.uploads_dir / "ref_unrelated.png"
        unrelated_file.write_bytes(_make_image_bytes("PNG", (50, 50, 50)))

        char_unique = self._create_2d_character("UniquePet", "pet", "ref_unique.png", png_a).json()["character"]
        char_shared_1 = self._create_2d_character("Shared1", "chibi", "ref_shared.png", png_shared).json()["character"]
        char_shared_2 = self._create_2d_character("Shared2", "chibi", "ref_shared.png", png_shared).json()["character"]

        # Deleting first character referencing shared image must NOT delete ref_shared.png or unrelated_file
        del_s1 = self.client.delete(f"/api/v1/characters/{char_shared_1['id']}", headers=self.owner_hdr)
        self.assertEqual(del_s1.status_code, 200)
        self.assertTrue((self.uploads_dir / "ref_shared.png").is_file())
        self.assertTrue(unrelated_file.is_file())

        # Deleting second (last) character referencing shared image MUST delete ref_shared.png
        del_s2 = self.client.delete(f"/api/v1/characters/{char_shared_2['id']}", headers=self.owner_hdr)
        self.assertEqual(del_s2.status_code, 200)
        self.assertFalse((self.uploads_dir / "ref_shared.png").exists())
        self.assertTrue(unrelated_file.is_file())

        # Deleting unique character removes its image
        del_u = self.client.delete(f"/api/v1/characters/{char_unique['id']}", headers=self.owner_hdr)
        self.assertEqual(del_u.status_code, 200)
        self.assertFalse((self.uploads_dir / "ref_unique.png").exists())
        self.assertTrue(unrelated_file.is_file())

        # Missing file on disk must not fail deletion
        char_missing = self._create_2d_character("MissingOnDel", "anime", "ref_gone.png", png_a).json()["character"]
        (self.uploads_dir / "ref_gone.png").unlink()
        del_m = self.client.delete(f"/api/v1/characters/{char_missing['id']}", headers=self.owner_hdr)
        self.assertEqual(del_m.status_code, 200)

    def test_deleting_legacy_3d_character_still_works(self):
        glb_name = "human_3d_char_legacy3d.glb"
        glb_path = self.models_dir / glb_name
        glb_path.write_bytes(b"glTF\x02\x00\x00\x00" + b"\x00" * 16)

        create_3d = self.client.post(
            "/api/v1/characters",
            headers=self.owner_hdr,
            json={
                "id": "char_legacy3d",
                "name": "Legacy 3D",
                "status": "model_ready",
                "model_filename": glb_name,
                "model_url": f"/api/v1/studio/models/{glb_name}",
            },
        )
        self.assertEqual(create_3d.status_code, 200)
        self.assertTrue(glb_path.is_file())

        del_3d = self.client.delete("/api/v1/characters/char_legacy3d", headers=self.owner_hdr)
        self.assertEqual(del_3d.status_code, 200)
        self.assertFalse(glb_path.exists())

    def test_existing_concept_records_remain_readable(self):
        concept_img = _make_image_bytes("PNG", (140, 180, 220))
        concept_fn = "concept_cpt_123_abc123.png"
        (self.concepts_dir / concept_fn).write_bytes(concept_img)
        self.concepts_file.write_text(
            json.dumps({
                "cpt_123": {
                    "concept_id": "cpt_123",
                    "user_id": self.owner["id"],
                    "generated_filename": concept_fn,
                    "preview_url": f"/api/v1/studio/concepts/images/{concept_fn}",
                    "style": "anime",
                    "style_label": "Anime",
                    "character_name": "ApprovedConcept",
                    "approval_status": "approved",
                    "approved_for_phase4": True,
                    "updated_at": 123.0,
                }
            }),
            encoding="utf-8",
        )
        self.chars_file.write_text(
            json.dumps([
                {
                    "id": "char_from_concept",
                    "user_id": self.owner["id"],
                    "name": "ApprovedConcept",
                    "concept_id": "cpt_123",
                    "concept_preview_url": f"/api/v1/studio/concepts/images/{concept_fn}",
                    "status": "concept_approved",
                    "model_url": None,
                }
            ]),
            encoding="utf-8",
        )

        concepts_res = self.client.get("/api/v1/studio/concepts", headers=self.owner_hdr)
        self.assertEqual(concepts_res.status_code, 200, concepts_res.text)
        self.assertEqual(len(concepts_res.json()["concepts"]), 1)

        img_res = self.client.get(f"/api/v1/studio/concepts/images/{concept_fn}", headers=self.owner_hdr)
        self.assertEqual(img_res.status_code, 200)
        self.assertEqual(img_res.content, concept_img)

        chars_res = self.client.get("/api/v1/characters", headers=self.owner_hdr)
        self.assertEqual(chars_res.status_code, 200)
        self.assertEqual(chars_res.json()["characters"][0]["id"], "char_from_concept")


if __name__ == "__main__":
    unittest.main(verbosity=2)

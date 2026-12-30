"""
ASTERIA 2D Companion — Phase 1, Step 4: Image Validation Compatibility Tests.
Tests `mode="2d_companion"` for virtual pets, anime, chibi, transparent PNG,
JPEG, WebP, corrupt/unsupported MIME/oversized rejection, and regression of
existing human-photo (`photo`) and 3D (`ai_character`) validation modes.
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from backend import main as backend_main
from services import auth_db, reconstruction_engine, storage_service
from services.image_validation import QUALITY_THRESHOLDS, analyze_image_quality


def _make_rich_illustration_bytes(
    kind: str = "pet",
    fmt: str = "PNG",
    transparent: bool = False,
    width: int = 512,
    height: int = 512,
) -> bytes:
    """Draws textured stylized pet/anime/chibi artwork >= 5KB so size thresholds remain realistic."""
    rng = np.random.default_rng(42)
    if transparent:
        base = np.zeros((height, width, 4), dtype=np.uint8)
        img = Image.fromarray(base, mode="RGBA")
    else:
        # Textured pastel/scenic backdrop (not a white studio background)
        noise = rng.integers(140, 215, size=(height, width, 3), dtype=np.uint8)
        if kind == "chibi":
            noise[:, :, 0] = rng.integers(45, 95, size=(height, width), dtype=np.uint8)
            noise[:, :, 1] = rng.integers(55, 110, size=(height, width), dtype=np.uint8)
            noise[:, :, 2] = rng.integers(90, 155, size=(height, width), dtype=np.uint8)
        img = Image.fromarray(noise, mode="RGB")

    draw = ImageDraw.Draw(img)
    cx, cy = width // 2, height // 2

    if kind == "pet":
        # Stylized fox/puppy mascot head + ears + collar
        body_col = (232, 148, 72, 255) if transparent else (232, 148, 72)
        ear_col = (180, 92, 42, 255) if transparent else (180, 92, 42)
        eye_col = (28, 28, 34, 255) if transparent else (28, 28, 34)
        draw.polygon([(cx - 90, cy - 30), (cx - 125, cy - 165), (cx - 25, cy - 95)], fill=ear_col)
        draw.polygon([(cx + 90, cy - 30), (cx + 125, cy - 165), (cx + 25, cy - 95)], fill=ear_col)
        draw.ellipse([cx - 110, cy - 105, cx + 110, cy + 95], fill=body_col, outline=eye_col, width=4)
        draw.ellipse([cx - 58, cy - 35, cx - 26, cy - 3], fill=eye_col)
        draw.ellipse([cx + 26, cy - 35, cx + 58, cy - 3], fill=eye_col)
        draw.ellipse([cx - 18, cy + 12, cx + 18, cy + 36], fill=eye_col)
        draw.rounded_rectangle([cx - 70, cy + 88, cx + 70, cy + 175], radius=24, fill=ear_col)
    elif kind == "anime":
        # Stylized anime bust portrait with bold hair + large anime eyes
        hair_col = (68, 86, 178, 255) if transparent else (68, 86, 178)
        skin_col = (248, 218, 198, 255) if transparent else (248, 218, 198)
        eye_col = (192, 64, 128, 255) if transparent else (192, 64, 128)
        draw.polygon([(cx - 120, cy - 10), (cx - 95, cy - 180), (cx, cy - 210), (cx + 100, cy - 175), (cx + 125, cy - 10)], fill=hair_col)
        draw.ellipse([cx - 78, cy - 120, cx + 78, cy + 50], fill=skin_col, outline=hair_col, width=3)
        draw.ellipse([cx - 48, cy - 52, cx - 18, cy - 12], fill=eye_col)
        draw.ellipse([cx + 18, cy - 52, cx + 48, cy - 12], fill=eye_col)
        draw.rectangle([cx - 65, cy + 55, cx + 65, cy + 190], fill=hair_col)
    else:
        # Chibi oversized head & tiny torso
        head_col = (252, 224, 206, 255) if transparent else (252, 224, 206)
        outfit_col = (94, 168, 142, 255) if transparent else (94, 168, 142)
        dark = (35, 32, 42, 255) if transparent else (35, 32, 42)
        draw.ellipse([cx - 135, cy - 170, cx + 135, cy + 55], fill=head_col, outline=dark, width=4)
        draw.ellipse([cx - 72, cy - 72, cx - 32, cy - 22], fill=dark)
        draw.ellipse([cx + 32, cy - 72, cx + 72, cy - 22], fill=dark)
        draw.rounded_rectangle([cx - 56, cy + 58, cx + 56, cy + 168], radius=16, fill=outfit_col, outline=dark, width=3)
        if transparent:
            # Add subtle hair-strand texture inside head so transparent sprite naturally exceeds 5KB
            arr = np.array(img)
            fg = arr[:, :, 3] > 0
            tex = rng.integers(-12, 13, size=(height, width, 3), dtype=np.int16)
            arr[fg, :3] = np.clip(arr[fg, :3].astype(np.int16) + tex[fg], 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="RGBA")
            draw = ImageDraw.Draw(img)

    # Add crisp texture lines inside the character
    for offset in range(-80, 81, 16):
        line_col = (255, 255, 255, 255) if transparent else (255, 255, 255)
        draw.line([(cx + offset, cy + 95), (cx + offset + 12, cy + 150)], fill=line_col, width=2)

    buf = io.BytesIO()
    save_kwargs = {"format": fmt}
    if fmt.upper() in ("JPEG", "WEBP"):
        save_kwargs["quality"] = 95
    img.save(buf, **save_kwargs)
    raw = buf.getvalue()
    if width >= 256 and height >= 256 and len(raw) < QUALITY_THRESHOLDS["min_file_size_bytes"]:
        raise AssertionError(f"Synthetic test image unexpectedly < 5KB: {len(raw)} bytes")
    return raw


class Test2DImageValidationCompatibility(unittest.TestCase):
    """Tests Phase 1 Step 4: 2d_companion validation mode and security/legacy preservation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="asteria_2d_val_")
        self.tdir = Path(self.tmp.name)
        self.uploads_dir = self.tdir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.user = {
            "id": "usr_2d_val",
            "name": "Validation User",
            "email": "val2d@asteria.test",
            "role": "Member",
        }
        self.auth_hdr = {"Authorization": f"Bearer {auth_db.create_access_token(self.user)}"}

        self.patches = [
            patch.object(storage_service, "UPLOADS_DIR", self.uploads_dir),
            patch.object(
                backend_main,
                "get_user_by_id",
                side_effect=lambda uid: dict(self.user) if uid == self.user["id"] else None,
            ),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(backend_main.app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def _post_validate(self, filename: str, content: bytes, mime: str, mode: str = "2d_companion"):
        return self.client.post(
            "/api/v1/studio/validate-image",
            headers=self.auth_hdr,
            files={"file": (filename, content, mime)},
            data={"mode": mode},
        )

    def test_valid_virtual_pet_anime_and_chibi(self):
        for kind in ("pet", "anime", "chibi"):
            raw = _make_rich_illustration_bytes(kind=kind, fmt="PNG", transparent=False)
            with patch.object(
                reconstruction_engine,
                "analyze_subject",
                side_effect=AssertionError("2d_companion must not invoke 3D reconstruction analyze_subject"),
            ):
                res = self._post_validate(f"{kind}.png", raw, "image/png", mode="2d_companion")
            self.assertEqual(res.status_code, 200, res.text)
            analysis = res.json()["analysis"]
            self.assertTrue(analysis["is_valid"], f"{kind} rejected: {analysis}")
            self.assertTrue(analysis["valid"])
            self.assertEqual(analysis["image_type"], "2D_COMPANION")
            self.assertIn("upload_data", analysis)
            saved_path = self.uploads_dir / analysis["upload_data"]["filename"]
            self.assertTrue(saved_path.is_file())
            self.assertEqual(saved_path.read_bytes(), raw)

    def test_valid_transparent_png_preserves_alpha_and_original_bytes(self):
        raw = _make_rich_illustration_bytes(kind="chibi", fmt="PNG", transparent=True)
        res = self._post_validate("chibi_sprite.png", raw, "image/png", mode="2d_companion")
        self.assertEqual(res.status_code, 200, res.text)
        analysis = res.json()["analysis"]
        self.assertTrue(analysis["is_valid"], analysis)
        self.assertTrue(analysis["has_alpha"])
        self.assertEqual(analysis["segmentation_analysis"]["status"], "alpha_preserved")

        saved_bytes = (self.uploads_dir / analysis["upload_data"]["filename"]).read_bytes()
        self.assertEqual(saved_bytes, raw)
        with Image.open(io.BytesIO(saved_bytes)) as im:
            self.assertEqual(im.mode, "RGBA")

    def test_valid_jpeg_and_webp(self):
        jpg_bytes = _make_rich_illustration_bytes(kind="pet", fmt="JPEG")
        r_jpg = self._post_validate("puppy.jpg", jpg_bytes, "image/jpeg", mode="2d_companion")
        self.assertEqual(r_jpg.status_code, 200)
        self.assertTrue(r_jpg.json()["analysis"]["is_valid"], r_jpg.json())
        self.assertEqual(r_jpg.json()["analysis"]["mime_type"], "image/jpeg")

        webp_bytes = _make_rich_illustration_bytes(kind="anime", fmt="WEBP")
        r_webp = self._post_validate("anime.webp", webp_bytes, "image/webp", mode="2d_companion")
        self.assertEqual(r_webp.status_code, 200)
        self.assertTrue(r_webp.json()["analysis"]["is_valid"], r_webp.json())
        self.assertEqual(r_webp.json()["analysis"]["mime_type"], "image/webp")
        self.assertTrue(r_webp.json()["analysis"]["upload_data"]["filename"].endswith(".webp"))

    def test_corrupt_image_rejected(self):
        valid_png = _make_rich_illustration_bytes(kind="pet", fmt="PNG")
        truncated_png = valid_png[: max(5200, len(valid_png) // 2)]
        r_trunc = self._post_validate("corrupt.png", truncated_png, "image/png", mode="2d_companion")
        self.assertEqual(r_trunc.status_code, 200)
        self.assertFalse(r_trunc.json()["analysis"]["is_valid"])
        self.assertNotIn("upload_data", r_trunc.json()["analysis"])

        garbled = b"\x89PNG\r\n\x1a\n" + (b"CORRUPT_DATA_" * 600)
        r_garb = self._post_validate("garbled.png", garbled, "image/png", mode="2d_companion")
        self.assertEqual(r_garb.status_code, 200)
        self.assertFalse(r_garb.json()["analysis"]["is_valid"])
        self.assertEqual(list(self.uploads_dir.iterdir()), [])

    def test_unsupported_mime_and_spoofed_format_rejected(self):
        valid_png = _make_rich_illustration_bytes(kind="pet", fmt="PNG")

        # Valid PNG bytes but unsupported declared MIME
        for bad_mime in ("image/gif", "image/svg+xml", "application/pdf"):
            r_mime = self._post_validate("pet.png", valid_png, bad_mime, mode="2d_companion")
            self.assertEqual(r_mime.status_code, 200)
            self.assertFalse(r_mime.json()["analysis"]["is_valid"], f"Expected rejection for MIME {bad_mime}")
            self.assertNotIn("upload_data", r_mime.json()["analysis"])

        # GIF bytes disguised with .png extension and image/png MIME
        gif_buf = io.BytesIO()
        Image.new("RGB", (320, 320), (120, 190, 220)).save(gif_buf, format="GIF")
        gif_bytes = gif_buf.getvalue().ljust(6000, b"\x00")
        r_spoof = self._post_validate("disguised.png", gif_bytes, "image/png", mode="2d_companion")
        self.assertEqual(r_spoof.status_code, 200)
        self.assertFalse(r_spoof.json()["analysis"]["is_valid"])
        self.assertEqual(list(self.uploads_dir.iterdir()), [])

    def test_oversized_and_undersized_rejected(self):
        oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (QUALITY_THRESHOLDS["max_file_size_bytes"] + 1024))
        r_over = self._post_validate("huge.png", oversized, "image/png", mode="2d_companion")
        self.assertEqual(r_over.status_code, 200)
        self.assertFalse(r_over.json()["analysis"]["is_valid"])
        self.assertNotIn("upload_data", r_over.json()["analysis"])

        small_png = _make_rich_illustration_bytes(kind="pet", fmt="PNG", width=128, height=128)
        res_small = analyze_image_quality(small_png, "tiny.png", "image/png", upload_mode="2d_companion")
        self.assertFalse(res_small["is_valid"])

    def test_existing_human_photo_and_3d_ai_character_regressions(self):
        # Human photo mode still rejects non-face anime/pet artwork and blank/small images
        pet_png = _make_rich_illustration_bytes(kind="pet", fmt="PNG")
        r_photo = self._post_validate("pet_as_photo.png", pet_png, "image/png", mode="photo")
        self.assertEqual(r_photo.status_code, 200)
        self.assertFalse(r_photo.json()["analysis"]["is_valid"])

        # 3D ai_character mode still runs reconstruction_engine classification & returns FULL_BODY for stylized AI character
        from test_phase41_ai_upload import _draw_stylized_fullbody_character

        ai_png = _draw_stylized_fullbody_character(transparent=False)
        r_ai = self._post_validate("ai_3d.png", ai_png, "image/png", mode="ai_character")
        self.assertEqual(r_ai.status_code, 200)
        ai_analysis = r_ai.json()["analysis"]
        self.assertTrue(ai_analysis["is_valid"], ai_analysis)
        self.assertEqual(ai_analysis["image_type"], "FULL_BODY")


if __name__ == "__main__":
    unittest.main(verbosity=2)

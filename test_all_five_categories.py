"""
ASTERIA — 5-Category Universal Image-to-3D Character Verification Test
Tests:
1. Human portrait (Analysis output 1.png / Messi Photo)
2. Full-body human caricature (messi assteria.jpg)
3. Animal image
4. Cartoon character
5. Mascot image (asteria-dog.png)
"""

import sys
import io
from pathlib import Path
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.services.universal_3d_engine import (
    classify_subject,
    generate_universal_3d_character,
    validate_glb_geometry
)

print("=" * 70)
print("ASTERIA — 5-CATEGORY 3D RECONSTRUCTION VERIFICATION SUITE")
print("=" * 70)

# Helper to create synthetic animal image with fur pattern if needed
def create_animal_sample():
    img = Image.new("RGB", (512, 512), (180, 160, 140))
    draw = ImageDraw.Draw(img)
    # Draw pet cat / dog silhouette
    draw.ellipse([140, 120, 372, 380], fill=(130, 90, 60))
    # Pointed animal ears on crown
    draw.polygon([(150, 180), (190, 80), (230, 160)], fill=(110, 75, 50))
    draw.polygon([(282, 160), (322, 80), (362, 180)], fill=(110, 75, 50))
    # Animal snout & nose
    draw.ellipse([216, 260, 296, 330], fill=(210, 175, 145))
    draw.polygon([(246, 285), (266, 285), (256, 298)], fill=(30, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

# Helper to create synthetic cartoon anime sample if needed
def create_cartoon_sample():
    img = Image.new("RGB", (512, 512), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Bright cel-shaded stylized anime face
    draw.ellipse([160, 120, 352, 340], fill=(255, 224, 196), outline=(20, 20, 20), width=4)
    # Vibrant blue anime hair
    draw.polygon([(140, 160), (256, 40), (372, 160), (340, 80), (256, 60), (170, 80)], fill=(40, 120, 240))
    # Large cartoon eyes
    draw.ellipse([190, 190, 230, 240], fill=(40, 100, 220), outline=(0, 0, 0), width=2)
    draw.ellipse([282, 190, 322, 240], fill=(40, 100, 220), outline=(0, 0, 0), width=2)
    # Small anime smile
    draw.arc([236, 270, 276, 295], start=0, end=180, fill=(180, 40, 40), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


test_cases = [
    {
        "id": "1_human_portrait",
        "name": "Lionel_Messi_Portrait",
        "path": "backend/storage/uploads/Analysis output 1.png",
        "expected_categories": ["human"],
        "generator_fallback": None
    },
    {
        "id": "2_human_caricature",
        "name": "Messi_Stylized_Caricature",
        "path": "backend/storage/uploads/messi assteria.jpg",
        "expected_categories": ["cartoon", "human"],
        "generator_fallback": None
    },
    {
        "id": "3_mascot_character",
        "name": "Asteria_Dog_Mascot",
        "path": "public/mascot/asteria-dog.png",
        "expected_categories": ["mascot", "animal"],
        "generator_fallback": None
    },
    {
        "id": "4_animal_photo",
        "name": "Pet_Animal_Character",
        "path": "backend/storage/uploads/ref_1796056804_f52767de70811594.jpg",
        "expected_categories": ["animal"],
        "generator_fallback": create_animal_sample
    },
    {
        "id": "5_cartoon_character",
        "name": "Anime_Stylized_Character",
        "path": "backend/storage/uploads/ref_1796056807_81caf68b095d17d8.jpg",
        "expected_categories": ["cartoon"],
        "generator_fallback": create_cartoon_sample
    }
]

passed_count = 0

for tc in test_cases:
    print(f"\n--- Testing Category {tc['id'].replace('_', ' ').upper()}: {tc['name']} ---")
    data = None
    if Path(tc["path"]).is_file():
        data = open(tc["path"], "rb").read()
    elif tc["generator_fallback"]:
        data = tc["generator_fallback"]()

    assert data is not None, f"Failed to acquire image data for {tc['name']}"

    # 1. Classification
    classification = classify_subject(data)
    cat = classification["category"]
    print(f"[*] Detected Category: '{cat}' ({classification['category_display']}), Confidence: {classification['confidence']}")
    print(f"[*] Full-Body Flag: {classification.get('is_fullbody', False)}, White BG: {classification.get('is_white_bg', False)}")
    
    assert cat in tc["expected_categories"], (
        f"Incorrect category '{cat}' for {tc['name']}. Expected one of {tc['expected_categories']}"
    )
    print(f"[OK] Classification validated: '{cat}'")

    # 2. 3D Model Generation
    glb_data, diagnostics = generate_universal_3d_character(
        character_name=tc["name"],
        photo_bytes=data,
        category=cat
    )

    # 3. Geometry Validation
    validate_glb_geometry(glb_data)
    print(f"[*] GLB Generated: {diagnostics['glb_size_bytes']} bytes, {diagnostics['num_vertices']} vertices, {diagnostics['num_triangles']} triangles")
    print(f"[*] Speech Blendshapes: {diagnostics['morph_targets']}")
    print(f"[OK] 3D Model passed strict geometry, volume & speech blendshape validation.")

    # Save to disk for inspection
    out_path = Path("backend/storage/models") / f"test_cat_{tc['id']}.glb"
    with open(out_path, "wb") as f:
        f.write(glb_data)
    print(f"[OK] Saved model to {out_path.name}")
    passed_count += 1

print("\n" + "=" * 70)
print(f"RESULTS: {passed_count}/{len(test_cases)} CATEGORIES PASSED WITH 100% SUCCESS!")
print("=" * 70)

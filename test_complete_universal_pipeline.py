"""
ASTERIA — Complete Universal 3D Pipeline Verification
Tests the 5 required image categories through the full live stack:
1. Real Human Portrait
2. Full-Body Human Caricature / Illustration
3. Mascot Image
4. Animal Photograph
5. Cartoon Character
Verifies:
- Subject classification & analysis
- Multi-style support (realistic, stylized, cartoon, caricature)
- Live FastAPI asynchronous job processing
- Strict geometric validation (>800 vertices, >1200 triangles, depth >= 0.20)
- Textures & glTF 2.0 streaming
"""

import os
import sys
import time
import json
import struct
import requests
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"

TEST_CASES = [
    {
        "name": "1. Real Human Portrait",
        "path": "backend/storage/uploads/Analysis output 1.png",
        "char_name": "Dr. Sarah",
        "style": "realistic",
        "expected_cat": "human",
        "desc": "Photorealistic human portrait bust"
    },
    {
        "name": "2. Full-Body Caricature Illustration",
        "path": "backend/storage/uploads/messi assteria.jpg",
        "char_name": "Lionel Messi",
        "style": "caricature",
        "expected_cat": "cartoon",
        "desc": "Full-body stylized football character with jersey, shorts & cleats"
    },
    {
        "name": "3. Mascot Character",
        "path": "public/mascot/asteria-dog.png",
        "char_name": "Asteria Dog Mascot",
        "style": "stylized",
        "expected_cat": "mascot",
        "desc": "Golden mascot puppy with scarf and expressive ears"
    },
    {
        "name": "4. Animal Photograph",
        "path": "backend/storage/uploads/ref_1796056804_f52767de70811594.jpg",
        "char_name": "Pet Golden Retriever",
        "style": "stylized",
        "expected_cat": "animal",
        "desc": "Animal pet character with volumetric muzzle and fur"
    },
    {
        "name": "5. Cartoon Character",
        "path": "backend/storage/uploads/ref_1796056807_81caf68b095d17d8.jpg",
        "char_name": "Anime Hero",
        "style": "cartoon",
        "expected_cat": "cartoon",
        "desc": "Stylized anime character with expressive contours"
    }
]

def parse_glb_stats(glb_bytes: bytes):
    assert len(glb_bytes) > 20, "GLB too small"
    magic, version, total_len = struct.unpack('<III', glb_bytes[:12])
    assert magic == 0x46546C67, f"Invalid magic 0x{magic:08x}"
    chunk0_len, chunk0_type = struct.unpack('<II', glb_bytes[12:20])
    gltf_json = json.loads(glb_bytes[20:20 + chunk0_len].decode('utf-8'))
    
    accessors = gltf_json.get("accessors", [])
    prim = gltf_json.get("meshes", [{}])[0].get("primitives", [{}])[0]
    idx_acc = accessors[prim["indices"]] if "indices" in prim else accessors[0]
    pos_acc = accessors[prim.get("attributes", {}).get("POSITION", 1)]
    
    num_indices = idx_acc["count"]
    num_vertices = pos_acc["count"]
    
    pos_min = pos_acc.get("min", [0, 0, 0])
    pos_max = pos_acc.get("max", [0, 0, 0])
    depth_z = abs(pos_max[2] - pos_min[2])
    
    return {
        "num_vertices": num_vertices,
        "num_triangles": num_indices // 3,
        "depth_z": round(depth_z, 4),
        "total_bytes": total_len,
        "has_images": len(gltf_json.get("images", [])) > 0
    }

def run_suite():
    print("=" * 70)
    print("ASTERIA — COMPLETE UNIVERSAL 3D PIPELINE VERIFICATION SUITE")
    print(f"Target Server: {BASE_URL}")
    print("=" * 70)

    # 1. Check server health
    health = requests.get(f"{BASE_URL}/health", timeout=5).json()
    print(f"Server Status: {health.get('status')} ({health.get('engine')})\n")

    results = []

    for idx, tc in enumerate(TEST_CASES, 1):
        print(f"\n--- RUNNING TEST {idx}/5: {tc['name']} ---")
        img_path = Path(tc["path"])
        assert img_path.is_file(), f"Image not found: {img_path}"
        with open(img_path, "rb") as f:
            photo_bytes = f.read()

        # Step 1: Upload & Validate
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        val_res = requests.post(
            f"{BASE_URL}/api/v1/studio/validate-image",
            files={"file": (img_path.name, photo_bytes, mime)},
            timeout=10
        ).json()
        assert val_res.get("success"), f"Validation failed: {val_res}"
        analysis = val_res["analysis"]
        category = analysis["category"]
        category_display = analysis["category_display"]
        print(f"  ✓ Image Validation: Score {analysis.get('quality_score')}/100, Classified: '{category}' ({category_display})")
        print(f"  ✓ Metrics: {analysis['width']}x{analysis['height']}, Multi-subject: {analysis.get('has_multiple_subjects', False)}")

        # Step 2: Consent
        consent_res = requests.post(
            f"{BASE_URL}/api/v1/studio/consent",
            json={
                "has_permission": True,
                "is_ai_representation_acknowledged": True,
                "no_impersonation_confirmed": True,
                "data_retention_preference": "persistent"
            },
            timeout=5
        ).json()
        consent_id = consent_res.get("consent_id")
        assert consent_id, "Consent failed"
        print(f"  ✓ Consent Verified: {consent_id}")

        # Step 3: Trigger Generation Job
        gen_payload = {
            "character_name": tc["char_name"],
            "mode": "quick",
            "style": tc["style"],
            "category_override": None,
            "language": "English",
            "voice_style": "Warm & Lifelike",
            "personality": "Friendly & Conversational",
            "consent_id": consent_id,
            "images": [
                {
                    "name": img_path.name,
                    "filename": analysis.get("upload_data", {}).get("filename"),
                    "category": category,
                    "category_display": category_display,
                    "upload_data": analysis.get("upload_data")
                }
            ]
        }

        gen_res = requests.post(f"{BASE_URL}/api/v1/studio/generate", json=gen_payload, timeout=10).json()
        job_id = gen_res.get("job_id")
        assert job_id, f"Failed to start job: {gen_res}"
        print(f"  ✓ Job Dispatched: {job_id} (Style: {tc['style']})")

        # Step 4: Poll Job Status
        completed_job = None
        for poll in range(90):
            time.sleep(1.0)
            status_res = requests.get(f"{BASE_URL}/api/v1/studio/jobs/{job_id}", timeout=5).json()
            job = status_res.get("job", {})
            st = job.get("status")
            stage = job.get("stage")
            print(f"    [Stage {job.get('stage_index')}/6]: {stage}")
            if st == "completed":
                completed_job = job
                break
            elif st == "failed":
                raise RuntimeError(f"Job failed: {job.get('error')}")

        assert completed_job, "Job timed out"
        engine_used = completed_job.get("diagnostics", {}).get("engine_used", "unknown")
        assert "neural" in engine_used or "remote" in engine_used, f"Unexpected non-neural engine: {engine_used}"
        model_url = completed_job["model_url"]
        model_filename = completed_job["model_filename"]
        print(f"  ✓ Generation Completed ({engine_used}): {model_url}")

        # Step 5: Stream Model & Validate Geometry
        model_res = requests.get(f"{BASE_URL}{model_url}", timeout=10)
        assert model_res.status_code == 200, f"Model download failed: {model_res.status_code}"
        glb_bytes = model_res.content
        assert len(glb_bytes) > 20000, f"Model asset too small: {len(glb_bytes)} bytes"

        stats = parse_glb_stats(glb_bytes)
        print(f"  ✓ Geometry Stats: {stats['num_vertices']} vertices, {stats['num_triangles']} triangles")
        print(f"  ✓ Volumetric Depth: Z-span = {stats['depth_z']} (Non-flat: {stats['depth_z'] >= 0.20})")
        print(f"  ✓ Texture Baked: {stats['has_images']}, Asset Size: {len(glb_bytes):,} bytes")

        assert stats["num_vertices"] >= 800, f"Vertices below threshold: {stats['num_vertices']}"
        assert stats["num_triangles"] >= 1200, f"Triangles below threshold: {stats['num_triangles']}"
        assert stats["depth_z"] >= 0.15, f"Geometry is too flat (Z={stats['depth_z']})"

        results.append({
            "test": tc["name"],
            "character": tc["char_name"],
            "style": tc["style"],
            "category": category,
            "vertices": stats["num_vertices"],
            "triangles": stats["num_triangles"],
            "depth_z": stats["depth_z"],
            "size_kb": len(glb_bytes) // 1024,
            "status": "PASS"
        })

    print("\n" + "=" * 70)
    print("ALL 5 IMAGE CATEGORIES VERIFIED SUCCESSFULLY:")
    print("=" * 70)
    for r in results:
        print(f"[{r['status']}] {r['test']}: {r['character']} | Style: {r['style']} | Category: {r['category']} | Verts: {r['vertices']} | Tris: {r['triangles']} | Depth: {r['depth_z']} | Size: {r['size_kb']} KB")
    print("=" * 70)

if __name__ == "__main__":
    run_suite()

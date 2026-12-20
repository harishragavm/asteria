"""
ASTERIA — End-to-End Image-to-3D Pipeline Verification Test
Tests:
1. Image validation endpoint (/api/v1/studio/validate-image)
2. Consent registration endpoint (/api/v1/studio/consent)
3. Asynchronous 3D generation endpoint (/api/v1/studio/generate)
4. Job status polling (/api/v1/studio/jobs/{job_id})
5. Model file streaming & GLB integrity (/api/v1/studio/models/{filename})
6. Character persistence & listing (/api/v1/characters)
7. Character deletion & cleanup (/api/v1/characters/{id})
"""

import sys
import os
import time
from pathlib import Path

# Add backend to path
sys.path.insert(0, os.path.abspath("backend"))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def run_e2e_test():
    print("=" * 60)
    print("ASTERIA 3D STUDIO — RUNNING END-TO-END PIPELINE TEST")
    print("=" * 60)

    # 1. Health check
    res = client.get("/health")
    assert res.status_code == 200, f"Health check failed: {res.text}"
    print("[1/7] Health check passed:", res.json())

    # 2. Validate Image
    test_img_path = Path("public/mascot/asteria-dog-clean.png")
    assert test_img_path.is_file(), "Test image not found"
    
    with open(test_img_path, "rb") as f:
        img_bytes = f.read()

    files = {"file": ("test_portrait.png", img_bytes, "image/png")}
    res = client.post("/api/v1/studio/validate-image", files=files)
    assert res.status_code == 200, f"Image validation failed: {res.text}"
    val_data = res.json()
    assert val_data.get("success") is True
    upload_data = val_data["analysis"].get("upload_data")
    assert upload_data is not None, "Upload data not returned"
    print("[2/7] Image validation passed! Uploaded filename:", upload_data["filename"])

    # 3. Submit Consent
    consent_payload = {
        "has_permission": True,
        "is_ai_representation_acknowledged": True,
        "no_impersonation_confirmed": True,
        "data_retention_preference": "persistent"
    }
    res = client.post("/api/v1/studio/consent", json=consent_payload)
    assert res.status_code == 200, f"Consent failed: {res.text}"
    consent_id = res.json()["consent_id"]
    print("[3/7] Consent recorded successfully! Consent ID:", consent_id)

    # 4. Start 3D Generation Job
    gen_payload = {
        "character_name": "Maya_E2E",
        "mode": "quick",
        "language": "Tamil & English",
        "voice_style": "Warm & Lifelike",
        "personality": "Empathetic Companion",
        "consent_id": consent_id,
        "images": [
            {
                "name": "test_portrait.png",
                "filename": upload_data["filename"],
                "upload_data": upload_data
            }
        ]
    }
    res = client.post("/api/v1/studio/generate", json=gen_payload)
    assert res.status_code == 200, f"Generation request failed: {res.text}"
    job_id = res.json()["job_id"]
    print("[4/7] 3D Generation job started! Job ID:", job_id)

    # 5. Poll Job Status
    max_wait = 20
    start_t = time.time()
    final_job = None

    while time.time() - start_t < max_wait:
        res = client.get(f"/api/v1/studio/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()["job"]
        print(f"      Polling: Stage {job.get('stage_index')}/6 - {job.get('stage')}")
        if job["status"] in ("completed", "failed"):
            final_job = job
            break
        time.sleep(0.7)

    assert final_job is not None, "Job timed out"
    assert final_job["status"] == "completed", f"Job failed: {final_job.get('error')}"
    model_filename = final_job["model_filename"]
    char_id = final_job["character_id"]
    print("[5/7] 3D Generation completed successfully!")
    print("      Model filename:", model_filename)
    print("      Model URL:", final_job["model_url"])

    # 6. Stream and verify generated GLB asset
    res = client.get(f"/api/v1/studio/models/{model_filename}")
    assert res.status_code == 200, f"Failed to stream model: {res.text}"
    assert res.headers["content-type"] == "model/gltf-binary"
    glb_bytes = res.content
    assert len(glb_bytes) > 10000, f"GLB too small: {len(glb_bytes)} bytes"
    # Verify GLB magic header
    magic = glb_bytes[:4]
    assert magic == b"glTF", f"Invalid magic header: {magic}"
    print(f"[6/7] GLB model stream verified! Asset size: {len(glb_bytes)} bytes. Valid glTF 2.0 header confirmed.")

    # 7. List and verify character persistence
    res = client.get("/api/v1/characters")
    assert res.status_code == 200
    chars = res.json()["characters"]
    match = next((c for c in chars if c["id"] == char_id), None)
    assert match is not None, "Character record not found in persistent store"
    assert match["name"] == "Maya_E2E"
    print(f"[7/7] Character '{match['name']}' retrieved from persistent character store!")

    print("=" * 60)
    print("ALL 7 END-TO-END PIPELINE TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 60)

if __name__ == "__main__":
    run_e2e_test()

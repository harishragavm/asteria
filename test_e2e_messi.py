"""
ASTERIA — Live End-to-End Messi Caricature & Portrait 3D Generation Test
Tests the full API flow against the running FastAPI daemon.
"""

import time
import requests

BASE_URL = "http://127.0.0.1:8000"

print("=" * 65)
print("ASTERIA — LIVE E2E MESSI 3D GENERATION TEST")
print("=" * 65)

# Test 1: Upload and validate messi assteria.jpg
print("\n--- 1. Validating Messi Caricature Image ---")
with open("backend/storage/uploads/messi assteria.jpg", "rb") as f:
    files = {"file": ("messi_caricature.jpg", f, "image/jpeg")}
    res_val = requests.post(f"{BASE_URL}/api/v1/studio/validate-image", files=files)

assert res_val.status_code == 200, f"Validation failed: {res_val.text}"
val_data = res_val.json()["analysis"]
print(f"[*] Validated! Category: {val_data['category']} ({val_data['category_display']})")
print(f"[*] Quality Score: {val_data['quality_score']}")
assert val_data["category"] in ["cartoon", "human"], f"Expected cartoon or human, got {val_data['category']}"
assert "Animal" not in val_data["category_display"], f"Incorrectly classified as animal: {val_data['category_display']}"
print("[OK] Messi caricature correctly classified as Stylized Character / Caricature (NOT Animal).")

upload_data = val_data["upload_data"]

# Test 2: Record Consent
print("\n--- 2. Recording Consent ---")
res_consent = requests.post(f"{BASE_URL}/api/v1/studio/consent", json={
    "has_permission": True,
    "is_ai_representation_acknowledged": True,
    "no_impersonation_confirmed": True,
    "data_retention_preference": "persistent"
})
assert res_consent.status_code == 200
consent_id = res_consent.json()["consent_id"]
print(f"[OK] Consent recorded: {consent_id}")

# Test 3: Start 3D Generation Job
print("\n--- 3. Starting 3D Reconstruction Job ---")
res_gen = requests.post(f"{BASE_URL}/api/v1/studio/generate", json={
    "character_name": "Lionel Messi",
    "mode": "quick",
    "language": "English",
    "voice_style": "Warm & Lifelike",
    "personality": "Playful & Charismatic",
    "consent_id": consent_id,
    "images": [
        {
            "id": upload_data["image_id"],
            "name": upload_data["filename"],
            "upload_data": upload_data
        }
    ]
})
assert res_gen.status_code == 200
job_id = res_gen.json()["job_id"]
print(f"[*] Generation job dispatched: {job_id}")

# Test 4: Poll Job Until Completion
print("\n--- 4. Polling Asynchronous Milestones ---")
start_t = time.time()
completed_job = None
while time.time() - start_t < 20:
    res_status = requests.get(f"{BASE_URL}/api/v1/studio/jobs/{job_id}")
    assert res_status.status_code == 200
    job_info = res_status.json()["job"]
    print(f"  [Stage {job_info.get('stage_index', 0)}/6] Status: {job_info['status']} | {job_info['stage']}")
    if job_info["status"] == "completed":
        completed_job = job_info
        break
    elif job_info["status"] == "failed":
        raise RuntimeError(f"Job failed: {job_info.get('error')}")
    time.sleep(0.8)

assert completed_job is not None, "Job timed out"
print(f"[OK] Job completed successfully in {time.time() - start_t:.1f}s!")
print(f"[*] Model URL: {completed_job['model_url']}")
print(f"[*] Model Filename: {completed_job['model_filename']}")

# Test 5: Stream & Verify Generated GLB
print("\n--- 5. Streaming and Validating Generated 3D Asset ---")
res_model = requests.get(f"{BASE_URL}{completed_job['model_url']}")
assert res_model.status_code == 200, f"Failed to download model: {res_model.status_code}"
assert res_model.headers.get("content-type") == "model/gltf-binary"
glb_bytes = res_model.content
print(f"[OK] Downloaded GLB binary: {len(glb_bytes)} bytes")
assert len(glb_bytes) > 80000, f"Model size too small ({len(glb_bytes)} bytes)"

# Verify magic bytes
assert glb_bytes[:4] == b"glTF", "Invalid glTF header"
print("[OK] Binary glTF 2.0 asset validated.")

print("\n" + "=" * 65)
print("LIVE E2E TEST PASSED WITH 100% SUCCESS!")
print("=" * 65)

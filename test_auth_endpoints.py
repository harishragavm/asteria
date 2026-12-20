"""
ASTERIA — Authentication Endpoints Verification Test
Tests registration, login, JWT validation, and /api/v1/auth/me using FastAPI TestClient.
"""

import sys
from pathlib import Path

# Set up paths
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient
from backend.main import app
from backend.services.auth_db import get_user_by_email

client = TestClient(app)

print("=" * 65)
print("ASTERIA — AUTHENTICATION ENDPOINTS VERIFICATION SUITE")
print("=" * 65)

# 1. Test Existing Default Account Login
print("\n--- 1. Testing Existing Account Login (user@asteria.app) ---")
res_existing = client.post("/api/v1/auth/login", json={
    "username": "user@asteria.app",
    "password": "Password123!"
})
assert res_existing.status_code == 200, f"Expected 200, got {res_existing.status_code}: {res_existing.text}"
data_existing = res_existing.json()
assert "access_token" in data_existing, "Missing access_token in login response"
assert data_existing["user"]["email"] == "user@asteria.app", "User email mismatch"
token_existing = data_existing["access_token"]
print("[OK] Existing account logged in successfully. Token acquired.")

# 2. Test /api/v1/auth/me with Existing Token
print("\n--- 2. Testing /api/v1/auth/me for Existing Account ---")
res_me_existing = client.get("/api/v1/auth/me", headers={
    "Authorization": f"Bearer {token_existing}"
})
assert res_me_existing.status_code == 200, f"Expected 200, got {res_me_existing.status_code}: {res_me_existing.text}"
me_existing_data = res_me_existing.json()
assert me_existing_data["email"] == "user@asteria.app"
print(f"[OK] /api/v1/auth/me verified: {me_existing_data['name']} ({me_existing_data['email']})")

# 3. Test New Account Registration
import time
test_email = f"student_{int(time.time())}@asteria.io"
print(f"\n--- 3. Testing New Account Registration ({test_email}) ---")
res_reg = client.post("/api/v1/auth/register", json={
    "name": "Jane Editorial",
    "email": test_email,
    "password": "StrongPassword2026!"
})
assert res_reg.status_code == 200, f"Expected 200, got {res_reg.status_code}: {res_reg.text}"
reg_data = res_reg.json()
assert "access_token" in reg_data, "Missing access_token in register response"
assert reg_data["user"]["email"] == test_email
token_new = reg_data["access_token"]
print(f"[OK] New account registered successfully: id={reg_data['user']['id']}")

# 4. Test Duplicate Registration Rejection
print("\n--- 4. Testing Duplicate Email Prevention ---")
res_dup = client.post("/api/v1/auth/register", json={
    "name": "Duplicate User",
    "email": test_email,
    "password": "AnotherPassword123!"
})
assert res_dup.status_code == 400, f"Expected 400 for duplicate, got {res_dup.status_code}"
print("[OK] Duplicate email correctly rejected with HTTP 400.")

# 5. Test Logging In with the New Account
print("\n--- 5. Testing Login with Newly Created Account ---")
res_login_new = client.post("/api/v1/auth/login", json={
    "email": test_email,
    "password": "StrongPassword2026!"
})
assert res_login_new.status_code == 200, f"Expected 200, got {res_login_new.status_code}: {res_login_new.text}"
login_new_data = res_login_new.json()
assert login_new_data["user"]["email"] == test_email
print("[OK] Newly created account logged in successfully.")

# 6. Test /api/v1/auth/me with Newly Created User's Token
print("\n--- 6. Testing /api/v1/auth/me for Newly Created User ---")
res_me_new = client.get("/api/v1/auth/me", headers={
    "Authorization": f"Bearer {token_new}"
})
assert res_me_new.status_code == 200, f"Expected 200, got {res_me_new.status_code}"
me_new_data = res_me_new.json()
assert me_new_data["email"] == test_email
assert me_new_data["name"] == "Jane Editorial"
print(f"[OK] /api/v1/auth/me returned correct profile: {me_new_data['name']}")

# 7. Test Bad Password Rejection
print("\n--- 7. Testing Bad Password Rejection ---")
res_bad_pwd = client.post("/api/v1/auth/login", json={
    "email": test_email,
    "password": "IncorrectPassword!"
})
assert res_bad_pwd.status_code == 401, f"Expected 401, got {res_bad_pwd.status_code}"
print("[OK] Bad password correctly rejected with HTTP 401.")

# 8. Test Invalid/Expired Token on /api/v1/auth/me
print("\n--- 8. Testing Invalid Token Rejection on /api/v1/auth/me ---")
res_bad_token = client.get("/api/v1/auth/me", headers={
    "Authorization": "Bearer invalid.jwt.token"
})
assert res_bad_token.status_code == 401, f"Expected 401, got {res_bad_token.status_code}"
print("[OK] Invalid token correctly rejected with HTTP 401.")

# 9. Test Logout and Forgot Password Endpoints
print("\n--- 9. Testing Logout and Forgot-Password Endpoints ---")
res_logout = client.post("/api/v1/auth/logout")
assert res_logout.status_code == 200
res_fp = client.post("/api/v1/auth/forgot-password", json={"email": test_email})
assert res_fp.status_code == 200
print("[OK] Logout and forgot-password endpoints respond successfully.")

print("\n" + "=" * 65)
print("ALL AUTHENTICATION TESTS PASSED WITH 100% SUCCESS!")
print("=" * 65)

"""
ASTERIA — Phase D.3.2: GLB Rig Inspector & Rig Service Foundation Verification Tests
Tests pure-Python GLB capability inspection, skin/joint/weight/clip/morph validation,
malformed GLB handling, configuration security, and static-GLB fallbacks.
"""

import hashlib
import json
import os
import struct
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from services import config, rig_service, universal_3d_engine


def _build_glb_from_json_and_bin(gltf: dict, bin_size: int = 16384) -> bytes:
    """Constructs a minimal valid glTF 2.0 binary buffer purely in memory for controlled fixture tests."""
    json_bytes = json.dumps(gltf).encode("utf-8")
    j_pad = (4 - (len(json_bytes) % 4)) % 4
    json_padded = json_bytes + (b" " * j_pad)

    bin_bytes = b"\x00" * bin_size
    b_pad = (4 - (len(bin_bytes) % 4)) % 4
    bin_padded = bin_bytes + (b"\x00" * b_pad)

    total_len = 12 + 8 + len(json_padded) + 8 + len(bin_padded)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_padded), 0x4E4F534A) + json_padded
    bin_chunk = struct.pack("<II", len(bin_padded), 0x004E4942) + bin_padded
    return header + json_chunk + bin_chunk


def _make_rigged_fixture_glb(
    include_skin: bool = True,
    include_weights: bool = True,
    include_animations: bool = True,
    include_named_morphs: bool = True,
    invalid_joint_ref: bool = False,
    unbound_skin: bool = False,
    vertex_count: int = 900,
    tri_count: int = 1300,
) -> bytes:
    # Build accessors:
    # 0: POSITION (VEC3, vert_count)
    # 1: indices (SCALAR, tri_count*3)
    # 2: JOINTS_0 (VEC4, vert_count)
    # 3: WEIGHTS_0 (VEC4, vert_count)
    # 4: inverseBindMatrices (MAT4, 3)
    # 5: morph POSITION (VEC3, vert_count)
    # 6: anim input (SCALAR, 2)
    # 7: anim output (VEC3, 2)
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC3", "min": [-0.5, 0.0, -0.25], "max": [0.5, 1.8, 0.25]},
        {"bufferView": 1, "componentType": 5123, "count": tri_count * 3, "type": "SCALAR"},
    ]
    attrs = {"POSITION": 0}
    if include_weights:
        attrs["JOINTS_0"] = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5121, "count": vertex_count, "type": "VEC4"})
        attrs["WEIGHTS_0"] = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC4"})

    ibm_idx = None
    if include_skin:
        ibm_idx = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5126, "count": 3, "type": "MAT4"})

    prim = {"attributes": attrs, "indices": 1, "material": 0}
    mesh = {"name": "TestMascot", "primitives": [prim]}

    if include_named_morphs:
        m_acc_idx = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5126, "count": vertex_count, "type": "VEC3"})
        prim["targets"] = [{"POSITION": m_acc_idx}] * 4
        mesh["extras"] = {"targetNames": ["jawOpen", "mouthSmile", "eyeBlinkLeft", "eyeBlinkRight"]}

    nodes = [
        {"name": "MeshNode", "mesh": 0},
        {"name": "Hips", "children": [2]},
        {"name": "Spine", "children": [3]},
        {"name": "Head"},
    ]
    if include_skin and not unbound_skin:
        nodes[0]["skin"] = 0

    gltf = {
        "asset": {"version": "2.0", "generator": "TestFixture"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "meshes": [mesh],
        "materials": [{"name": "Mat0"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 16000},
            {"buffer": 0, "byteOffset": 0, "byteLength": 8000},
        ],
        "accessors": accessors,
        "buffers": [{"byteLength": 45000}],
    }

    if include_skin:
        joints = [1, 2, 99] if invalid_joint_ref else [1, 2, 3]
        gltf["skins"] = [{"joints": joints, "inverseBindMatrices": ibm_idx}]

    if include_animations:
        t_in = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR"})
        t_out = len(accessors)
        accessors.append({"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"})
        gltf["animations"] = [
            {
                "name": "idle",
                "samplers": [{"input": t_in, "output": t_out, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}],
            },
            {
                "name": "speaking",
                "samplers": [{"input": t_in, "output": t_out, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}],
            },
        ]

    # Ensure total bytes >= 40KB for validate_glb_geometry
    return _build_glb_from_json_and_bin(gltf, bin_size=45000)


def test_real_static_and_legacy_glbs():
    print("=== 1. REAL LOCAL GLB INSPECTION TESTS ===")
    neural_path = BASE_DIR / "backend" / "storage" / "models" / "hunyuan_messi_textured.glb"
    legacy_path = BASE_DIR / "backend" / "storage" / "models" / "test_messi_fullbody.glb"
    missing = [str(p.relative_to(BASE_DIR)) for p in (neural_path, legacy_path) if not p.is_file()]
    if missing:
        raise unittest.SkipTest(
            f"Optional local runtime GLB fixture(s) unavailable in clean worktree: {', '.join(missing)}"
        )

    neural_bytes = neural_path.read_bytes()
    neural_sha = hashlib.sha256(neural_bytes).hexdigest()

    caps = universal_3d_engine.inspect_glb_rig_capabilities(neural_bytes)
    assert caps["valid_glb"] is True
    assert caps["has_skeleton"] is False
    assert caps["bone_count"] == 0
    assert caps["bone_names"] == []
    assert caps["has_skin_weights"] is False
    assert caps["has_animations"] is False
    assert caps["animation_clip_names"] == []
    assert caps["has_morph_targets"] is False
    assert caps["morph_target_names"] == []
    assert caps["supports_facial_animation"] is False
    assert caps["supports_skeletal_animation"] is False
    assert hashlib.sha256(neural_path.read_bytes()).hexdigest() == neural_sha

    legacy_caps = universal_3d_engine.inspect_glb_rig_capabilities(legacy_path.read_bytes())
    assert legacy_caps["valid_glb"] is True
    assert legacy_caps["has_skeleton"] is False
    assert legacy_caps["has_morph_targets"] is True
    assert legacy_caps["morph_target_names"] == []
    assert legacy_caps["supports_facial_animation"] is False
    print("[OK] Static neural GLB & legacy unnamed-morph GLB inspected accurately without modifying bytes")


def test_rigged_skin_weights_clips_and_morph_inspection():
    print("\n=== 2. CONTROLLED RIGGED GLB INSPECTION TESTS ===")
    rigged_glb = _make_rigged_fixture_glb()
    caps = universal_3d_engine.inspect_glb_rig_capabilities(rigged_glb)
    assert caps["valid_glb"] is True
    assert caps["has_skeleton"] is True
    assert caps["bone_count"] == 3
    assert caps["bone_names"] == ["Hips", "Spine", "Head"]
    assert caps["has_skin_weights"] is True
    assert caps["has_animations"] is True
    assert caps["animation_clip_names"] == ["idle", "speaking"]
    assert caps["has_morph_targets"] is True
    assert caps["morph_target_names"] == ["jawOpen", "mouthSmile", "eyeBlinkLeft", "eyeBlinkRight"]
    assert caps["supports_facial_animation"] is True
    assert caps["supports_skeletal_animation"] is True

    # Invalid skin joint reference -> must NOT report usable skeleton
    bad_joint_glb = _make_rigged_fixture_glb(invalid_joint_ref=True)
    bad_joint_caps = universal_3d_engine.inspect_glb_rig_capabilities(bad_joint_glb)
    assert bad_joint_caps["has_skeleton"] is False
    assert bad_joint_caps["bone_count"] == 0
    assert bad_joint_caps["supports_skeletal_animation"] is False

    # Skin object present but NOT bound to a mesh with JOINTS_0/WEIGHTS_0 -> must NOT report usable skeleton
    unbound_glb = _make_rigged_fixture_glb(unbound_skin=True, include_weights=False)
    unbound_caps = universal_3d_engine.inspect_glb_rig_capabilities(unbound_glb)
    assert unbound_caps["has_skeleton"] is False
    assert unbound_caps["has_skin_weights"] is False
    print("[OK] Skin, valid/invalid joints, JOINTS_0/WEIGHTS_0, animation clips, and named morph inspection verified")


def test_malformed_glb_handling():
    print("\n=== 3. MALFORMED GLB HANDLING TESTS ===")
    for bad in [b"", b"short", b"NOPE\x02\x00\x00\x00\x20\x00\x00\x00" + b"\x00" * 20, b"glTF\x02\x00\x00\x00\xff\x00\x00\x00\x10\x00\x00\x00JSON{bad"]:
        caps = universal_3d_engine.inspect_glb_rig_capabilities(bad)
        assert caps["valid_glb"] is False
        assert caps["has_skeleton"] is False
        assert caps["supports_skeletal_animation"] is False
        res = rig_service.process_rig_stage(bad, category="human")
        assert res["rigged"] is False
        assert res["rig_status"] == rig_service.RIG_STATUS_FAILED
        assert res["glb_bytes"] == bad
    print("[OK] Empty, wrong-magic, truncated, and corrupt JSON GLBs handled safely")


def test_rig_config_and_fallbacks():
    print("\n=== 4. RIG SERVICE CONFIG, FALLBACKS & BYTE PRESERVATION ===")
    static_glb = _make_rigged_fixture_glb(include_skin=False, include_weights=False, include_animations=False, include_named_morphs=False)
    static_sha = hashlib.sha256(static_glb).hexdigest()

    # A. Default disabled (RIGGING_ENABLED=false)
    with patch.dict(os.environ, {"RIGGING_ENABLED": "false", "REMOTE_RIG_INFERENCE_TOKEN": "topsecret_rig_tok"}, clear=False):
        cfg = config.get_rig_config()
        assert cfg["rigging_enabled"] is False
        assert "topsecret_rig_tok" not in str(cfg)
        assert "topsecret_rig_tok" not in config.sanitize_sensitive_text("leak topsecret_rig_tok here")

        res = rig_service.process_rig_stage(static_glb, character_name="Test", category="human")
        assert res["rigged"] is False
        assert res["rig_status"] == rig_service.RIG_STATUS_DISABLED
        assert res["fallback_applied"] is True
        assert hashlib.sha256(res["glb_bytes"]).hexdigest() == static_sha

    # B. Unsupported animal category fallback
    with patch.dict(os.environ, {"RIGGING_ENABLED": "true"}, clear=False):
        res_animal = rig_service.process_rig_stage(static_glb, character_name="Doggy", category="animal")
        assert res_animal["rigged"] is False
        assert res_animal["rig_status"] == rig_service.RIG_STATUS_UNSUPPORTED_TOPOLOGY
        assert res_animal["fallback_applied"] is True
        assert hashlib.sha256(res_animal["glb_bytes"]).hexdigest() == static_sha

    # C. Missing Blender configuration fallback
    with patch.dict(os.environ, {"RIGGING_ENABLED": "true", "BLENDER_EXECUTABLE": r"Z:\nonexistent\blender.exe", "REMOTE_RIG_INFERENCE_URL": ""}, clear=False):
        readiness = rig_service.evaluate_rigging_readiness(category="human")
        assert readiness["ready"] is False and readiness["status"] == rig_service.RIG_STATUS_BLENDER_NOT_FOUND
        res_nob = rig_service.process_rig_stage(static_glb, character_name="Human", category="human")
        assert res_nob["rigged"] is False
        assert res_nob["rig_status"] == rig_service.RIG_STATUS_BLENDER_NOT_FOUND
        assert hashlib.sha256(res_nob["glb_bytes"]).hexdigest() == static_sha

    # D. Injected adapter returning rigged GLB vs adapter returning unrigged GLB
    rigged_out = _make_rigged_fixture_glb()

    class MockSuccessAdapter(rig_service.RigBackendAdapter):
        adapter_id = "mock_blender"

        def rig_glb(self, glb_bytes, character_name, category, style, landmarks=None, timeout_seconds=60.0):
            return rigged_out

    class MockFakeAdapter(rig_service.RigBackendAdapter):
        adapter_id = "mock_fake"

        def rig_glb(self, glb_bytes, character_name, category, style, landmarks=None, timeout_seconds=60.0):
            return static_glb  # returns unrigged mesh!

    try:
        with patch.dict(os.environ, {"RIGGING_ENABLED": "true"}, clear=False):
            rig_service.set_rig_backend_adapter(MockSuccessAdapter())
            ok_res = rig_service.process_rig_stage(static_glb, category="human")
            assert ok_res["rigged"] is True
            assert ok_res["rig_status"] == rig_service.RIG_STATUS_RIGGED
            assert ok_res["rig_capabilities"]["bone_count"] == 3
            assert ok_res["fallback_applied"] is False

            rig_service.set_rig_backend_adapter(MockFakeAdapter())
            fake_res = rig_service.process_rig_stage(static_glb, category="human")
            assert fake_res["rigged"] is False
            assert fake_res["rig_status"] == rig_service.RIG_STATUS_UNRIGGED
            assert fake_res["fallback_applied"] is True
            assert hashlib.sha256(fake_res["glb_bytes"]).hexdigest() == static_sha
    finally:
        rig_service.set_rig_backend_adapter(None)

    print("[OK] Config redaction, disabled fallback, animal fallback, missing Blender fallback, and byte preservation verified")


def test_blender_subprocess_adapter_and_cleanup():
    print("\n=== 5. PHASE D.3.3 BLENDER SUBPROCESS WORKER & CLEANUP TESTS ===")
    import ast
    import subprocess
    import tempfile
    from types import SimpleNamespace

    # A. Syntax & canonical structure check on backend/workers/blender_autorig.py (without requiring bpy)
    worker_path = BASE_DIR / "backend" / "workers" / "blender_autorig.py"
    assert worker_path.is_file(), f"Missing worker script: {worker_path}"
    worker_src = worker_path.read_text(encoding="utf-8")
    tree = ast.parse(worker_src, filename=str(worker_path))
    compile(tree, str(worker_path), "exec")
    assert "CANONICAL_HUMANOID_BONES" in worker_src
    assert "--input" in worker_src and "--output" in worker_src and "--status-json" in worker_src

    static_glb = _make_rigged_fixture_glb(
        include_skin=False,
        include_weights=False,
        include_animations=False,
        include_named_morphs=False,
    )
    static_sha = hashlib.sha256(static_glb).hexdigest()
    rigged_glb = _make_rigged_fixture_glb()
    rigged_sha = hashlib.sha256(rigged_glb).hexdigest()

    with tempfile.TemporaryDirectory(prefix="asteria_fake_blender_") as exe_dir:
        fake_blender = Path(exe_dir) / "blender.exe"
        fake_blender.write_bytes(b"MZ_FAKE_BLENDER_BINARY")

        env_overrides = {
            "RIGGING_ENABLED": "true",
            "BLENDER_EXECUTABLE": str(fake_blender),
            "REMOTE_RIG_INFERENCE_URL": "",
            "REMOTE_RIG_INFERENCE_TOKEN": "rig_test_secret_token_987654",
            "RIGGING_TIMEOUT_SECONDS": "15",
        }
        rig_service.set_rig_backend_adapter(None)
        created_workdirs = []

        def _extract_arg(cmd, flag):
            return Path(cmd[cmd.index(flag) + 1])

        with patch.dict(os.environ, env_overrides, clear=False):
            # B. Timeout handling + temp dir cleanup
            def mock_timeout(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                assert kwargs.get("shell") is False
                assert kwargs.get("timeout") == 15.0
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=15.0)

            with patch("services.rig_service.subprocess.run", side_effect=mock_timeout):
                res_to = rig_service.process_rig_stage(static_glb, character_name="TimeoutTest", category="human")
                assert res_to["rigged"] is False
                assert res_to["rig_status"] == rig_service.RIG_STATUS_TIMEOUT
                assert res_to["fallback_applied"] is True
                assert hashlib.sha256(res_to["glb_bytes"]).hexdigest() == static_sha

            # C. Nonzero exit with UNSUPPORTED_TOPOLOGY status.json
            def mock_unsupported(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                status_path = _extract_arg(cmd, "--status-json")
                status_path.write_text(
                    json.dumps({"success": False, "reason_code": "UNSUPPORTED_TOPOLOGY", "error": "Arms fused with torso."}),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=2, stdout="", stderr="unsupported mesh")

            with patch("services.rig_service.subprocess.run", side_effect=mock_unsupported):
                res_unsup = rig_service.process_rig_stage(static_glb, character_name="FusedTest", category="human")
                assert res_unsup["rigged"] is False
                assert res_unsup["rig_status"] == rig_service.RIG_STATUS_UNSUPPORTED_TOPOLOGY
                assert res_unsup["fallback_applied"] is True
                assert hashlib.sha256(res_unsup["glb_bytes"]).hexdigest() == static_sha

            # D. Nonzero exit + secret redaction
            def mock_fail_secret(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                return SimpleNamespace(returncode=1, stdout="", stderr="Fatal crash with rig_test_secret_token_987654")

            with patch("services.rig_service.subprocess.run", side_effect=mock_fail_secret):
                res_fail = rig_service.process_rig_stage(static_glb, character_name="CrashTest", category="human")
                assert res_fail["rigged"] is False
                assert res_fail["rig_status"] == rig_service.RIG_STATUS_FAILED
                assert "rig_test_secret_token_987654" not in (res_fail.get("error") or "")
                assert "[REDACTED_REMOTE_RIG_INFERENCE_TOKEN]" in (res_fail.get("error") or "")
                assert hashlib.sha256(res_fail["glb_bytes"]).hexdigest() == static_sha

            # E. Missing output GLB despite returncode 0
            def mock_missing_out(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                _extract_arg(cmd, "--status-json").write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("services.rig_service.subprocess.run", side_effect=mock_missing_out):
                res_miss = rig_service.process_rig_stage(static_glb, character_name="MissingOut", category="human")
                assert res_miss["rigged"] is False
                assert res_miss["rig_status"] == rig_service.RIG_STATUS_FAILED
                assert hashlib.sha256(res_miss["glb_bytes"]).hexdigest() == static_sha

            # F. Corrupt output GLB
            def mock_corrupt_out(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                _extract_arg(cmd, "--output").write_bytes(b"NOT_A_VALID_GLB_CHUNK")
                _extract_arg(cmd, "--status-json").write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("services.rig_service.subprocess.run", side_effect=mock_corrupt_out):
                res_bad = rig_service.process_rig_stage(static_glb, character_name="CorruptOut", category="human")
                assert res_bad["rigged"] is False
                assert res_bad["rig_status"] == rig_service.RIG_STATUS_FAILED
                assert hashlib.sha256(res_bad["glb_bytes"]).hexdigest() == static_sha

            # G. Valid static GLB without skin weights (rigged=False -> unrigged)
            def mock_unweighted_out(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                _extract_arg(cmd, "--output").write_bytes(static_glb)
                _extract_arg(cmd, "--status-json").write_text(json.dumps({"success": True}), encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("services.rig_service.subprocess.run", side_effect=mock_unweighted_out):
                res_unw = rig_service.process_rig_stage(static_glb, character_name="StaticOut", category="human")
                assert res_unw["rigged"] is False
                assert res_unw["rig_status"] == rig_service.RIG_STATUS_UNRIGGED
                assert hashlib.sha256(res_unw["glb_bytes"]).hexdigest() == static_sha

            # H. Successful mocked Blender output verified by inspect_glb_rig_capabilities
            def mock_success_out(cmd, cwd=None, **kwargs):
                created_workdirs.append(Path(cwd))
                in_path = _extract_arg(cmd, "--input")
                assert in_path.is_file() and hashlib.sha256(in_path.read_bytes()).hexdigest() == static_sha
                _extract_arg(cmd, "--output").write_bytes(rigged_glb)
                _extract_arg(cmd, "--status-json").write_text(
                    json.dumps({"success": True, "bone_count": 16}),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="ASTERIA_RIG_RESULT:{}", stderr="")

            with patch("services.rig_service.subprocess.run", side_effect=mock_success_out):
                res_ok = rig_service.process_rig_stage(static_glb, character_name="SuccessHuman", category="human")
                assert res_ok["rigged"] is True
                assert res_ok["rig_status"] == rig_service.RIG_STATUS_RIGGED
                assert res_ok["backend_used"] == "blender_local_subprocess"
                assert res_ok["fallback_applied"] is False
                assert res_ok["rig_capabilities"]["bone_count"] == 3
                assert res_ok["rig_capabilities"]["supports_skeletal_animation"] is True
                assert hashlib.sha256(res_ok["glb_bytes"]).hexdigest() == rigged_sha

        assert len(created_workdirs) == 7
        for wd in created_workdirs:
            assert not wd.exists(), f"Temp rigging directory was not cleaned up: {wd}"

    print("[OK] Blender worker syntax, timeout, error mapping, secret redaction, output validation, and temp cleanup verified")


def test_remote_first_rig_worker_and_priority():
    print("\n=== 6. PHASE D.3.4 REMOTE-FIRST RIG WORKER & PRIORITY TESTS ===")
    import base64
    import subprocess
    import tempfile
    from types import SimpleNamespace
    import requests

    static_glb = _make_rigged_fixture_glb(
        include_skin=False,
        include_weights=False,
        include_animations=False,
        include_named_morphs=False,
    )
    static_sha = hashlib.sha256(static_glb).hexdigest()
    rigged_glb = _make_rigged_fixture_glb()
    rigged_sha = hashlib.sha256(rigged_glb).hexdigest()

    secret_token = "asteria_remote_rig_secret_xyz789"
    remote_url = "https://mock-worker.asteria.local/rig"
    rig_service.set_rig_backend_adapter(None)

    # 1. Existing already-rigged GLB reused immediately without remote/local calls
    with patch.dict(
        os.environ,
        {
            "RIGGING_ENABLED": "true",
            "REMOTE_RIG_INFERENCE_URL": remote_url,
            "REMOTE_RIG_INFERENCE_TOKEN": secret_token,
        },
        clear=False,
    ):
        with patch("requests.post", side_effect=AssertionError("requests.post must not be called for pre-rigged GLB")):
            res_pre = rig_service.process_rig_stage(rigged_glb, character_name="AlreadyRigged", category="human")
            assert res_pre["rigged"] is True
            assert res_pre["rig_status"] == rig_service.RIG_STATUS_RIGGED
            assert res_pre["backend_used"] == "pre_rigged_input"
            assert res_pre["fallback_applied"] is False
            assert hashlib.sha256(res_pre["glb_bytes"]).hexdigest() == rigged_sha

    # 2. Remote worker disabled when RIGGING_ENABLED=false
    with patch.dict(
        os.environ,
        {
            "RIGGING_ENABLED": "false",
            "REMOTE_RIG_INFERENCE_URL": remote_url,
            "REMOTE_RIG_INFERENCE_TOKEN": secret_token,
        },
        clear=False,
    ):
        with patch("requests.post", side_effect=AssertionError("requests.post must not be called when disabled")):
            res_dis = rig_service.process_rig_stage(static_glb, character_name="DisabledRemote", category="human")
            assert res_dis["rigged"] is False
            assert res_dis["rig_status"] == rig_service.RIG_STATUS_DISABLED
            assert hashlib.sha256(res_dis["glb_bytes"]).hexdigest() == static_sha

    # 3. Remote URL missing -> no remote request; missing Blender fallback
    with patch.dict(
        os.environ,
        {
            "RIGGING_ENABLED": "true",
            "REMOTE_RIG_INFERENCE_URL": "",
            "BLENDER_EXECUTABLE": "",
        },
        clear=False,
    ):
        with patch("requests.post", side_effect=AssertionError("requests.post must not be called when URL missing")):
            res_miss_url = rig_service.process_rig_stage(static_glb, character_name="NoRemoteNoBlender", category="human")
            assert res_miss_url["rigged"] is False
            assert res_miss_url["rig_status"] == rig_service.RIG_STATUS_BLENDER_NOT_FOUND
            assert hashlib.sha256(res_miss_url["glb_bytes"]).hexdigest() == static_sha

    # 4. Remote URL configured without token -> fails safely without calling network
    with patch.dict(
        os.environ,
        {
            "RIGGING_ENABLED": "true",
            "REMOTE_RIG_INFERENCE_URL": remote_url,
            "REMOTE_RIG_INFERENCE_TOKEN": "",
        },
        clear=False,
    ):
        readiness_notok = rig_service.evaluate_rigging_readiness(category="human")
        assert readiness_notok["ready"] is False and readiness_notok["status"] == rig_service.RIG_STATUS_FAILED
        with patch("requests.post", side_effect=AssertionError("requests.post must not be called without auth token")):
            res_notok = rig_service.process_rig_stage(static_glb, character_name="NoToken", category="human")
            assert res_notok["rigged"] is False
            assert res_notok["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert hashlib.sha256(res_notok["glb_bytes"]).hexdigest() == static_sha

    # 5. Remote active tests with mocked requests.post
    base_remote_env = {
        "RIGGING_ENABLED": "true",
        "REMOTE_RIG_INFERENCE_URL": remote_url,
        "REMOTE_RIG_INFERENCE_TOKEN": secret_token,
        "RIGGING_TIMEOUT_SECONDS": "25",
    }

    with patch.dict(os.environ, base_remote_env, clear=False):
        readiness_ok = rig_service.evaluate_rigging_readiness(category="human")
        assert readiness_ok["ready"] is True and readiness_ok["backend"] == "remote_rig_worker"

        # 5a. Auth header construction without token leakage + PII stripping + binary GLB success
        adapter_repr = repr(rig_service.RemoteRigInferenceAdapter(remote_url, secret_token))
        assert secret_token not in adapter_repr
        assert secret_token not in str(config.get_rig_config())

        captured = {}

        def mock_ok_binary(url, headers=None, files=None, data=None, timeout=None, allow_redirects=None, stream=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["data"] = data
            captured["files"] = files
            captured["allow_redirects"] = allow_redirects
            captured["timeout"] = timeout
            return SimpleNamespace(
                status_code=200,
                headers={"Content-Type": "model/gltf-binary"},
                content=rigged_glb,
                close=lambda: None,
            )

        dirty_landmarks = {
            "image_type": "FULL_BODY",
            "aspect_ratio": 2.15,
            "user_email": "private@example.com",
            "photo_bytes": "data:image/png;base64,AAAA",
            "character_name": "SecretRealPerson",
        }
        with patch("requests.post", side_effect=mock_ok_binary):
            res_ok = rig_service.process_rig_stage(
                static_glb,
                character_name="PrivateUserName",
                category="human",
                style="anime",
                landmarks=dirty_landmarks,
            )
            assert res_ok["rigged"] is True
            assert res_ok["rig_status"] == rig_service.RIG_STATUS_RIGGED
            assert res_ok["backend_used"] == "remote_rig_worker"
            assert res_ok["fallback_applied"] is False
            assert res_ok["rig_capabilities"]["bone_count"] == 3
            assert hashlib.sha256(res_ok["glb_bytes"]).hexdigest() == rigged_sha

            assert captured["url"] == remote_url
            assert captured["allow_redirects"] is False
            assert captured["headers"]["Authorization"] == f"Bearer {secret_token}"
            assert captured["headers"]["X-Asteria-Worker-Token"] == secret_token
            assert captured["data"]["protocol_version"] == "asteria.rig.v1"
            assert "user_email" not in (captured["data"].get("landmarks_json") or "")
            assert "photo_bytes" not in (captured["data"].get("landmarks_json") or "")
            assert "PrivateUserName" not in str(captured["data"])
            assert "FULL_BODY" in (captured["data"].get("landmarks_json") or "")

        # 5b. Successful JSON envelope response (glb_base64)
        def mock_ok_json(url, **kwargs):
            payload = {"success": True, "glb_base64": base64.b64encode(rigged_glb).decode("ascii")}
            return SimpleNamespace(
                status_code=200,
                headers={"Content-Type": "application/json"},
                content=json.dumps(payload).encode("utf-8"),
                close=lambda: None,
            )

        with patch("requests.post", side_effect=mock_ok_json):
            res_json_ok = rig_service.process_rig_stage(static_glb, category="cartoon", style="cartoon")
            assert res_json_ok["rigged"] is True
            assert res_json_ok["rig_status"] == rig_service.RIG_STATUS_RIGGED
            assert hashlib.sha256(res_json_ok["glb_bytes"]).hexdigest() == rigged_sha

        # 5c. HTTP 401 and 403
        for code in (401, 403):
            with patch(
                "requests.post",
                return_value=SimpleNamespace(status_code=code, headers={}, content=b"", close=lambda: None),
            ):
                res_auth = rig_service.process_rig_stage(static_glb, category="human")
                assert res_auth["rigged"] is False
                assert res_auth["rig_status"] == rig_service.RIG_STATUS_FAILED
                assert secret_token not in (res_auth.get("error") or "")
                assert hashlib.sha256(res_auth["glb_bytes"]).hexdigest() == static_sha

        # 5d. HTTP 302 redirect blocked
        with patch(
            "requests.post",
            return_value=SimpleNamespace(status_code=302, headers={"Location": "https://evil.example/"}, content=b"", close=lambda: None),
        ):
            res_redir = rig_service.process_rig_stage(static_glb, category="human")
            assert res_redir["rigged"] is False
            assert res_redir["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert hashlib.sha256(res_redir["glb_bytes"]).hexdigest() == static_sha

        # 5e. HTTP 500 with token echo redaction
        err_body = json.dumps({"success": False, "error": f"Worker crashed with {secret_token}"}).encode("utf-8")
        with patch(
            "requests.post",
            return_value=SimpleNamespace(status_code=500, headers={"Content-Type": "application/json"}, content=err_body, close=lambda: None),
        ):
            res_500 = rig_service.process_rig_stage(static_glb, category="human")
            assert res_500["rigged"] is False
            assert res_500["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert secret_token not in (res_500.get("error") or "")
            assert "[REDACTED_REMOTE_RIG_INFERENCE_TOKEN]" in (res_500.get("error") or "")
            assert hashlib.sha256(res_500["glb_bytes"]).hexdigest() == static_sha

        # 5f. Timeout & Connection failure
        with patch("requests.post", side_effect=requests.Timeout("read timed out")):
            res_to = rig_service.process_rig_stage(static_glb, category="human")
            assert res_to["rigged"] is False
            assert res_to["rig_status"] == rig_service.RIG_STATUS_TIMEOUT
            assert hashlib.sha256(res_to["glb_bytes"]).hexdigest() == static_sha

        with patch("requests.post", side_effect=requests.ConnectionError("dns failure")):
            res_conn = rig_service.process_rig_stage(static_glb, category="human")
            assert res_conn["rigged"] is False
            assert res_conn["rig_status"] == rig_service.RIG_STATUS_WORKER_OFFLINE
            assert hashlib.sha256(res_conn["glb_bytes"]).hexdigest() == static_sha

        # 5g. Invalid JSON / missing glb_base64 / empty body
        for bad_resp in (
            SimpleNamespace(status_code=200, headers={"Content-Type": "application/json"}, content=b"{bad json", close=lambda: None),
            SimpleNamespace(status_code=200, headers={"Content-Type": "application/json"}, content=b'{"success": true}', close=lambda: None),
            SimpleNamespace(status_code=200, headers={"Content-Type": "model/gltf-binary"}, content=b"", close=lambda: None),
        ):
            with patch("requests.post", return_value=bad_resp):
                res_inv = rig_service.process_rig_stage(static_glb, category="human")
                assert res_inv["rigged"] is False
                assert res_inv["rig_status"] == rig_service.RIG_STATUS_FAILED
                assert hashlib.sha256(res_inv["glb_bytes"]).hexdigest() == static_sha

        # 5h. Oversized output via Content-Length and via streaming chunks
        with patch(
            "requests.post",
            return_value=SimpleNamespace(
                status_code=200,
                headers={"Content-Length": str(rig_service.MAX_RIG_OUTPUT_BYTES + 1024)},
                content=b"tiny",
                close=lambda: None,
            ),
        ):
            res_big_hdr = rig_service.process_rig_stage(static_glb, category="human")
            assert res_big_hdr["rigged"] is False
            assert res_big_hdr["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert hashlib.sha256(res_big_hdr["glb_bytes"]).hexdigest() == static_sha

        class OversizedStreamResp:
            status_code = 200
            headers = {"Content-Type": "model/gltf-binary"}

            def iter_content(self, chunk_size=65536):
                chunk = b"X" * (1024 * 1024)
                for _ in range(70):  # 70MB > 64MB limit
                    yield chunk

            def close(self):
                pass

        with patch("requests.post", return_value=OversizedStreamResp()):
            res_big_stream = rig_service.process_rig_stage(static_glb, category="human")
            assert res_big_stream["rigged"] is False
            assert res_big_stream["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert hashlib.sha256(res_big_stream["glb_bytes"]).hexdigest() == static_sha

        # 5i. Invalid GLB bytes returned
        with patch(
            "requests.post",
            return_value=SimpleNamespace(status_code=200, headers={"Content-Type": "model/gltf-binary"}, content=b"NOT_A_VALID_GLB", close=lambda: None),
        ):
            res_bad_glb = rig_service.process_rig_stage(static_glb, category="human")
            assert res_bad_glb["rigged"] is False
            assert res_bad_glb["rig_status"] == rig_service.RIG_STATUS_FAILED
            assert hashlib.sha256(res_bad_glb["glb_bytes"]).hexdigest() == static_sha

        # 5j. Valid static GLB without skeleton or skin weights -> unrigged
        with patch(
            "requests.post",
            return_value=SimpleNamespace(status_code=200, headers={"Content-Type": "model/gltf-binary"}, content=static_glb, close=lambda: None),
        ):
            res_unrig = rig_service.process_rig_stage(static_glb, category="human")
            assert res_unrig["rigged"] is False
            assert res_unrig["rig_status"] == rig_service.RIG_STATUS_UNRIGGED
            assert hashlib.sha256(res_unrig["glb_bytes"]).hexdigest() == static_sha

    # 6. Priority check: local Blender fallback selected ONLY when remote URL is unset and Blender exists
    with tempfile.TemporaryDirectory(prefix="asteria_prio_blender_") as exe_dir:
        fake_blender = Path(exe_dir) / "blender.exe"
        fake_blender.write_bytes(b"MZ_FAKE")

        def mock_local_blender(cmd, cwd=None, **kwargs):
            Path(cmd[cmd.index("--output") + 1]).write_bytes(rigged_glb)
            Path(cmd[cmd.index("--status-json") + 1]).write_text(json.dumps({"success": True}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with patch.dict(
            os.environ,
            {
                "RIGGING_ENABLED": "true",
                "REMOTE_RIG_INFERENCE_URL": "",
                "BLENDER_EXECUTABLE": str(fake_blender),
            },
            clear=False,
        ):
            assert rig_service.evaluate_rigging_readiness(category="human")["backend"] == "blender_local_subprocess"
            with patch("requests.post", side_effect=AssertionError("requests.post must not be called for local fallback")):
                with patch("services.rig_service.subprocess.run", side_effect=mock_local_blender):
                    res_local = rig_service.process_rig_stage(static_glb, category="human")
                    assert res_local["rigged"] is True
                    assert res_local["backend_used"] == "blender_local_subprocess"
                    assert hashlib.sha256(res_local["glb_bytes"]).hexdigest() == rigged_sha

    print("[OK] Remote-first adapter contract, auth hygiene, failure modes, oversized limits, and 4-tier priority verified")


def test_apose_torso_isolation_and_bone_placement():
    print("\n=== 7. PHASE D.3.8 STEP 3 A-POSE TORSO ISOLATION & BONE SLICING TESTS ===")
    from workers import blender_autorig

    def _build_synthetic_humanoid(apose_hands_in_waist: bool = True, fused_arms: bool = False, fused_legs: bool = False):
        pts = []
        # Head (Z: 1.50..1.80)
        for zi in range(8):
            z = 1.50 + zi * 0.04
            for xi in range(-3, 4):
                pts.append((xi * 0.03, 0.0, z))
                pts.append((xi * 0.03, 0.05, z))
        # Torso core (Z: 0.72..1.48, X: -0.20..+0.20)
        for zi in range(20):
            z = 0.72 + zi * 0.04
            for xi in range(-5, 6):
                x = xi * 0.04
                pts.append((x, -0.06, z))
                pts.append((x, 0.06, z))
        # Fused arm mass inside waist band if fused_arms=True
        if fused_arms:
            for zi in range(10):
                z = 0.74 + zi * 0.06
                for xi in range(-11, 12):
                    pts.append((xi * 0.04, 0.0, z))
        else:
            # Separated upper arms (Z: 0.94..1.34)
            for zi in range(11):
                z = 0.94 + zi * 0.04
                t = (1.34 - z) / 0.40  # 0 at shoulder, 1 at elbow
                arm_x = 0.24 + t * 0.16
                for dx in (-0.02, 0.0, 0.02):
                    pts.append((arm_x + dx, 0.0, z))
                    pts.append((-arm_x + dx, 0.0, z))
            # Separated hands/forearms hanging into 42%-50% waist height (Z: 0.74..0.92)
            if apose_hands_in_waist:
                for zi in range(6):
                    z = 0.74 + zi * 0.035
                    for dx in (-0.02, 0.0, 0.02):
                        pts.append((0.46 + dx, 0.0, z))
                        pts.append((-0.46 + dx, 0.0, z))
        # Legs (Z: 0.0..0.70)
        for zi in range(18):
            z = zi * 0.04
            if fused_legs:
                for xi in range(-2, 3):
                    pts.append((xi * 0.02, 0.0, z))
            else:
                for lx in (0.11, 0.14):
                    pts.append((lx, 0.0, z))
                    pts.append((-lx, 0.0, z))
        return pts

    # A. True A-pose with low-hanging hands in 42%-50% waist slice MUST PASS
    apose_pts = _build_synthetic_humanoid(apose_hands_in_waist=True, fused_arms=False, fused_legs=False)
    ok_a, msg_a, m_a = blender_autorig._evaluate_humanoid_apose(apose_pts)
    assert ok_a is True, f"Expected A-pose to pass, got: {msg_a}"
    assert m_a["torso_core_width"] <= 0.45, f"Torso core inflated by hands: {m_a['torso_core_width']}"
    assert m_a["arm_span"] >= m_a["torso_core_width"] * 1.15

    bones = blender_autorig._compute_bone_positions(apose_pts, m_a)
    assert len(bones) == len(blender_autorig.CANONICAL_HUMANOID_BONES) == 16
    l_hip_x = bones["LeftThigh"][0][0]
    r_hip_x = bones["RightThigh"][0][0]
    l_wrist_x = bones["LeftForearm"][1][0]
    assert 0.05 <= l_hip_x <= 0.22, f"LeftThigh head pulled outward by hands: {l_hip_x}"
    assert -0.22 <= r_hip_x <= -0.05, f"RightThigh head pulled outward by hands: {r_hip_x}"
    assert l_wrist_x >= 0.35, f"LeftForearm wrist did not reach outer arm/hand: {l_wrist_x}"

    # B. Fused arms MUST FAIL with arm-separation rejection
    fused_pts = _build_synthetic_humanoid(apose_hands_in_waist=False, fused_arms=True, fused_legs=False)
    ok_f, msg_f, _ = blender_autorig._evaluate_humanoid_apose(fused_pts)
    assert ok_f is False and "Arms are not sufficiently separated" in msg_f

    # C. Fused legs MUST FAIL with leg-separation rejection
    fused_leg_pts = _build_synthetic_humanoid(apose_hands_in_waist=True, fused_arms=False, fused_legs=True)
    ok_l, msg_l, _ = blender_autorig._evaluate_humanoid_apose(fused_leg_pts)
    assert ok_l is False and "Legs appear fused" in msg_l

    # D. Coarse sparse grid guard in _isolate_central_torso_span (cannot collapse waist to ~0)
    sparse_waist = [(-0.34, 0.0, 0.8), (-0.26, 0.0, 0.8), (0.0, 0.0, 0.8), (0.0, 0.0, 0.81), (0.26, 0.0, 0.8), (0.34, 0.0, 0.8)] * 2
    _, _, iso_span = blender_autorig._isolate_central_torso_span(sparse_waist, mid_x=0.0, total_width=0.68)
    assert iso_span >= 0.60, f"Sparse waist collapsed falsely to {iso_span}"

    print("[OK] A-pose central torso isolation, fused-arm/leg rejection, sparse guard, and hip/wrist bones verified")


def test_generation_pipeline_rigging_wiring():
    print("\n=== 8. PHASE D.3.9 STEP 2 PRODUCTION PIPELINE RIGGING WIRING TESTS ===")
    import base64
    import tempfile
    from types import SimpleNamespace
    import requests
    from services import generation_service, storage_service

    static_glb = _make_rigged_fixture_glb(
        include_skin=False,
        include_weights=False,
        include_animations=False,
        include_named_morphs=False,
    )
    static_sha = hashlib.sha256(static_glb).hexdigest()
    rigged_glb = _make_rigged_fixture_glb()
    rigged_sha = hashlib.sha256(rigged_glb).hexdigest()

    fake_photo_b64 = base64.b64encode(b"VALID_TEST_IMAGE_BYTES_" * 16).decode("ascii")
    images_payload = [{"name": "apose_ref.png", "dataUrl": f"data:image/png;base64,{fake_photo_b64}"}]

    def _run_job_sync(
        char_name: str,
        category: str = "human",
        style: str = "realistic_3d",
        recorded_stages=None,
    ):
        orig_update = generation_service._update_job_stage

        def spy_update(jid, status, stage, stage_index, **kwargs):
            if recorded_stages is not None:
                recorded_stages.append((status, stage_index))
            return orig_update(jid, status, stage, stage_index, **kwargs)

        fake_analysis = {
            "category": category,
            "category_display": "Human Character" if category == "human" else "Animal Character",
            "is_fullbody": True,
            "dominant_palette": ["#A5AE9B"],
        }
        fake_diag = {
            "character_name": char_name,
            "style": style,
            "category": category,
            "category_display": fake_analysis["category_display"],
            "is_fullbody": True,
            "engine_used": "mock_neural_3d",
            "texture_mode": "ai_multiview_pbr",
            "num_vertices": 900,
            "num_triangles": 1300,
            "file_size_bytes": len(static_glb),
            "dominant_palette": ["#A5AE9B"],
        }

        with (
            patch.object(generation_service, "analyze_subject", return_value=fake_analysis),
            patch.object(generation_service, "generate_character_3d", return_value=(static_glb, dict(fake_diag))),
            patch.object(generation_service, "_update_job_stage", side_effect=spy_update),
        ):
            job_id = generation_service.create_generation_job(
                character_name=char_name,
                images=images_payload,
                mode="quick",
                style=style,
                category_override=category,
                user_id="usr_pipeline_owner",
            )
            # Wait briefly for daemon thread completion
            import time
            deadline = time.time() + 10.0
            while time.time() < deadline:
                st = generation_service.get_job_status(job_id)
                if st and st.get("status") in ("completed", "failed"):
                    return st
                time.sleep(0.02)
            raise AssertionError(f"Job {job_id} did not finish in time.")

    rig_service.set_rig_backend_adapter(None)

    with tempfile.TemporaryDirectory(prefix="asteria_pipe_store_") as tmp_store_str:
        tmp_store = Path(tmp_store_str)
        tmp_models = tmp_store / "models"
        tmp_models.mkdir(parents=True, exist_ok=True)
        tmp_chars_file = tmp_store / "characters.json"
        tmp_chars_file.write_text("[]", encoding="utf-8")

        created_job_ids = []
        with (
            patch.object(storage_service, "MODELS_DIR", tmp_models),
            patch.object(storage_service, "CHARACTERS_FILE", tmp_chars_file),
        ):
            # A. Mocked successful remote rigging end-to-end through generation_service
            remote_tok = "pipeline_rig_secret_token_7788"
            stages_ok = []
            with patch.dict(
                os.environ,
                {
                    "ASTERIA_ENV": "production",
                    "JWT_SECRET": "prod_test_jwt_secret_at_least_32_characters_long",
                    "RIGGING_ENABLED": "true",
                    "REMOTE_RIG_INFERENCE_URL": "https://worker.asteria.test/",
                    "REMOTE_RIG_INFERENCE_TOKEN": remote_tok,
                },
                clear=False,
            ):
                with patch(
                    "requests.post",
                    return_value=SimpleNamespace(
                        status_code=200,
                        headers={"Content-Type": "model/gltf-binary"},
                        content=rigged_glb,
                        close=lambda: None,
                    ),
                ):
                    job_ok = _run_job_sync("Rigged Hero", category="human", recorded_stages=stages_ok)
                    created_job_ids.append(job_ok["job_id"])

            assert job_ok["status"] == "completed"
            assert job_ok["total_stages"] == 8 and job_ok["stage_index"] == 8
            stage_names_ok = [s[0] for s in stages_ok]
            for req_st in ("validating", "preparing_data", "generating_geometry", "applying_textures", "preparing_rig", "rigging", "validating_rig", "completed"):
                assert req_st in stage_names_ok, f"Missing stage '{req_st}' in {stage_names_ok}"

            saved_model = tmp_models / job_ok["model_filename"]
            assert saved_model.is_file()
            assert hashlib.sha256(saved_model.read_bytes()).hexdigest() == rigged_sha

            # Verify production safeguard never leaked into public/models
            pub_copy = BASE_DIR / "public" / "models" / job_ok["model_filename"]
            assert not pub_copy.exists(), f"Production model leaked into public/models: {pub_copy}"

            # Verify persisted character record & rig metadata
            persisted = storage_service.get_character_by_id(job_ok["character_id"])
            assert persisted is not None
            assert persisted["user_id"] == "usr_pipeline_owner"
            assert persisted["rigged"] is True
            assert persisted["rig_status"] == rig_service.RIG_STATUS_RIGGED
            assert persisted["rig_backend"] == "remote_rig_worker"
            assert persisted["rig_fallback_applied"] is False
            assert persisted["rig_capabilities"]["has_skeleton"] is True
            assert persisted["rig_capabilities"]["bone_count"] == 3
            assert persisted["rig_notice"] is None

            # Verify delete_character removes stored GLB cleanly
            assert storage_service.delete_character(job_ok["character_id"]) is True
            assert not saved_model.exists()

            # B. Disabled rigging -> completed with exact original static GLB preserved
            stages_dis = []
            with patch.dict(
                os.environ,
                {"RIGGING_ENABLED": "false", "MIRROR_MODELS_TO_PUBLIC": "false"},
                clear=False,
            ):
                job_dis = _run_job_sync("Static Disabled", category="human", recorded_stages=stages_dis)
                created_job_ids.append(job_dis["job_id"])
            assert job_dis["status"] == "completed"
            assert job_dis["rigged"] is False
            assert job_dis["rig_status"] == rig_service.RIG_STATUS_DISABLED
            assert job_dis["rig_fallback_applied"] is True
            assert "rigging" not in [s[0] for s in stages_dis]
            assert hashlib.sha256((tmp_models / job_dis["model_filename"]).read_bytes()).hexdigest() == static_sha

            # C. Worker offline, timeout, and unsupported topology -> all complete cleanly with static fallback
            fallback_cases = [
                ("offline", requests.ConnectionError("unreachable"), "human", rig_service.RIG_STATUS_WORKER_OFFLINE),
                ("timeout", requests.Timeout("timed out"), "human", rig_service.RIG_STATUS_TIMEOUT),
                (
                    "unsupported",
                    SimpleNamespace(
                        status_code=422,
                        headers={"Content-Type": "application/json"},
                        content=json.dumps({"success": False, "reason_code": "UNSUPPORTED_TOPOLOGY", "error": f"Bad arms {remote_tok}"}).encode("utf-8"),
                        close=lambda: None,
                    ),
                    "human",
                    rig_service.RIG_STATUS_UNSUPPORTED_TOPOLOGY,
                ),
            ]
            with patch.dict(
                os.environ,
                {
                    "RIGGING_ENABLED": "true",
                    "REMOTE_RIG_INFERENCE_URL": "https://worker.asteria.test/",
                    "REMOTE_RIG_INFERENCE_TOKEN": remote_tok,
                    "MIRROR_MODELS_TO_PUBLIC": "false",
                },
                clear=False,
            ):
                for cname, side_eff, cat, expected_rig_st in fallback_cases:
                    patch_kwargs = {"side_effect": side_eff} if isinstance(side_eff, Exception) else {"return_value": side_eff}
                    with patch("requests.post", **patch_kwargs):
                        job_fb = _run_job_sync(f"Fallback_{cname}", category=cat)
                        created_job_ids.append(job_fb["job_id"])
                    assert job_fb["status"] == "completed"
                    assert job_fb["rigged"] is False
                    assert job_fb["rig_status"] == expected_rig_st
                    assert job_fb["rig_fallback_applied"] is True
                    assert remote_tok not in json.dumps(job_fb)
                    saved_fb = storage_service.get_character_by_id(job_fb["character_id"])
                    assert saved_fb["rig_status"] == expected_rig_st
                    assert hashlib.sha256((tmp_models / job_fb["model_filename"]).read_bytes()).hexdigest() == static_sha

            with generation_service._LOCK:
                for jid in created_job_ids:
                    generation_service._JOBS.pop(jid, None)

    print("[OK] Production generation_service rigging stages, persistence, security safeguard, and static fallbacks verified")


if __name__ == "__main__":
    try:
        test_real_static_and_legacy_glbs()
    except unittest.SkipTest as skip_exc:
        print(f"[SKIP] {skip_exc}")
    test_rigged_skin_weights_clips_and_morph_inspection()
    test_malformed_glb_handling()
    test_rig_config_and_fallbacks()
    test_blender_subprocess_adapter_and_cleanup()
    test_remote_first_rig_worker_and_priority()
    test_apose_torso_isolation_and_bone_placement()
    test_generation_pipeline_rigging_wiring()
    print("\nALL PHASE D.3.2 - D.3.9 RIG SERVICE & PIPELINE TESTS PASSED!")

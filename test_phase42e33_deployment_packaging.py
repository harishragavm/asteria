"""
ASTERIA — Phase 4.2E.3.3: Deployment Adapter Packaging Tests.
Verifies without touching live Docker, Modal, or RunPod accounts:
1. RunPod / container PORT fallback & /ping + /health + /healthz parity.
2. modal_app.py safe CPU import without `modal`, deploy spec defaults, Volume/Secret/ASGI wrapping with mocked `modal`.
3. Docker Compose, Dockerfile, runpod.template.json, and env.worker.example structural & secret-hygiene checks.
"""

import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent
WORKER_DIR = BASE_DIR / "backend" / "remote_3d_worker"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(BASE_DIR / "backend") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "backend"))

from remote_3d_worker import app as worker_app_module
from remote_3d_worker import configuration as worker_cfg
from remote_3d_worker import modal_app, worker_service


def test_port_env_and_ping_health_parity():
    print("\n=== 1. CONTAINER PORT PRECEDENCE & /ping HEALTH PARITY ===")
    with patch.dict(os.environ, {"REMOTE_3D_WORKER_PORT": "", "PORT": "5000"}, clear=False):
        cfg_port = worker_cfg.get_worker_config()
        assert cfg_port.port == 5000

    with patch.dict(os.environ, {"REMOTE_3D_WORKER_PORT": "8099", "PORT": "5000"}, clear=False):
        cfg_override = worker_cfg.get_worker_config()
        assert cfg_override.port == 8099

    client = TestClient(worker_app_module.app)
    worker_service.set_inference_adapter(
        worker_service.Mock3DInferenceAdapter(model_backend="trellis", gpu_available=True, ready=True)
    )
    try:
        tok = "p42e33_ping_secret_1234"
        with patch.dict(os.environ, {"REMOTE_3D_WORKER_TOKEN": tok, "REMOTE_3D_MODEL_BACKEND": "trellis"}, clear=False):
            r_h = client.get("/health")
            r_hz = client.get("/healthz")
            r_p = client.get("/ping")
            assert r_h.status_code == 200 and r_hz.status_code == 200 and r_p.status_code == 200
            assert r_p.json()["status"] == "ok"
            assert r_p.json()["protocol_version"] == "asteria.3d.v1"
            assert r_p.json() == r_h.json() == r_hz.json()
            assert tok not in r_p.text
    finally:
        worker_service.set_inference_adapter(None)

    print("[OK] PORT env fallback & /ping == /health == /healthz parity verified")


def test_modal_asgi_wrapper_and_spec():
    print("\n=== 2. MODAL @modal.asgi_app() WRAPPER, VOLUME & SECRET SPEC ===")
    # Safe defaults for TRELLIS (L4) and SPAR3D/TripoSR (T4)
    with patch.dict(os.environ, {"REMOTE_3D_MODEL_BACKEND": "trellis", "ASTERIA_MODAL_GPU": ""}, clear=False):
        spec_t = modal_app.get_modal_deploy_spec()
        assert spec_t["gpu"] == "L4"
        assert spec_t["max_containers"] == 1
        assert spec_t["volume_mount_path"] == "/cache/hf"
        assert spec_t["container_env"]["HF_HOME"] == "/cache/hf"

    with patch.dict(os.environ, {"REMOTE_3D_MODEL_BACKEND": "spar3d", "ASTERIA_MODAL_GPU": ""}, clear=False):
        spec_s = modal_app.get_modal_deploy_spec()
        assert spec_s["gpu"] == "T4"

    # Build against mocked `modal` SDK without network or Modal CLI login
    recorded = {"dockerfiles": [], "envs": [], "mounted_dirs": [], "volumes": [], "secrets": [], "func_kwargs": None}

    class FakeImageObj:
        def env(self, env_dict):
            recorded["envs"].append(dict(env_dict))
            return self

        def add_local_dir(self, local_path, remote_path, ignore=None):
            recorded["mounted_dirs"].append((Path(local_path).name, remote_path, list(ignore or [])))
            return self

    class FakeImageCls:
        @staticmethod
        def from_dockerfile(path, context_dir=None):
            recorded["dockerfiles"].append((Path(path).name, Path(context_dir).name))
            return FakeImageObj()

    class FakeVolumeCls:
        @staticmethod
        def from_name(name, create_if_missing=True):
            recorded["volumes"].append((name, create_if_missing))
            return {"volume": name}

    class FakeSecretCls:
        @staticmethod
        def from_name(name):
            recorded["secrets"].append(name)
            return {"secret": name}

    class FakeApp:
        def __init__(self, name):
            self.name = name

        def function(self, **kwargs):
            recorded["func_kwargs"] = dict(kwargs)
            return lambda fn: fn

    fake_modal = types.SimpleNamespace(
        Image=FakeImageCls,
        Volume=FakeVolumeCls,
        Secret=FakeSecretCls,
        App=FakeApp,
        asgi_app=lambda: (lambda fn: fn),
    )

    bundle = modal_app.build_modal_asgi_app(fake_modal)
    assert bundle["app"].name == "asteria-remote-3d-worker"
    assert recorded["dockerfiles"] == [("Dockerfile", "backend")]
    assert recorded["mounted_dirs"] == [("remote_3d_worker", "/app/remote_3d_worker", ["__pycache__", "*.pyc"])]
    assert recorded["volumes"] == [("asteria-3d-hf-cache", True)]
    assert recorded["secrets"] == ["asteria-3d-worker-secrets"]
    assert recorded["func_kwargs"]["max_containers"] == 1
    assert recorded["func_kwargs"]["volumes"] == {"/cache/hf": {"volume": "asteria-3d-hf-cache"}}
    assert bundle["fastapi_app"]() is worker_app_module.app

    print("[OK] Modal ASGI packaging, Volume cache & Secret binding verified")


def test_compose_runpod_and_dockerfile_hygiene():
    print("\n=== 3. DOCKER COMPOSE, RUNPOD TEMPLATE & DOCKERFILE VALIDATION ===")
    dockerfile_txt = (WORKER_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["python", "-m", "remote_3d_worker.app"]' in dockerfile_txt
    assert "USER asteria" in dockerfile_txt
    assert "REMOTE_3D_WORKER_PORT" in dockerfile_txt

    compose_txt = (WORKER_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "asteria-3d-worker:" in compose_txt
    assert '127.0.0.1:${REMOTE_3D_WORKER_PORT:-8081}:${REMOTE_3D_WORKER_PORT:-8081}' in compose_txt
    assert "driver: nvidia" in compose_txt
    assert "asteria_3d_hf_cache:/cache/hf" in compose_txt
    assert "${REMOTE_3D_WORKER_TOKEN:?REMOTE_3D_WORKER_TOKEN must be set}" in compose_txt

    rp = json.loads((WORKER_DIR / "runpod.template.json").read_text(encoding="utf-8"))
    assert rp["protocol_version"] == "asteria.3d.v1"
    assert rp["env"]["PORT"] == rp["env"]["PORT_HEALTH"] == "8081"
    assert rp["env"]["HEALTH_CHECK_PATH"] == "/ping"
    assert "RUNPOD_SECRET_" in rp["env"]["REMOTE_3D_WORKER_TOKEN"]
    assert "modal_app.py" in (WORKER_DIR / "README.md").read_text(encoding="utf-8")

    env_tmpl = (WORKER_DIR / "env.worker.example").read_text(encoding="utf-8")
    assert "REMOTE_3D_WORKER_TOKEN=replace_with_long_random_token" in env_tmpl
    hf_lines = [ln.strip() for ln in env_tmpl.splitlines() if ln.strip().startswith("HF_TOKEN=")]
    assert hf_lines == ["HF_TOKEN="], f"Expected empty HF_TOKEN placeholder, got {hf_lines}"

    print("[OK] Docker Compose, RunPod template, Dockerfile & env template hygiene verified")


if __name__ == "__main__":
    test_port_env_and_ping_health_parity()
    test_modal_asgi_wrapper_and_spec()
    test_compose_runpod_and_dockerfile_hygiene()
    print("\nALL PHASE 4.2E.3.3 DEPLOYMENT PACKAGING TESTS PASSED!")

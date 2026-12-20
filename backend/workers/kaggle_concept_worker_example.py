"""
ASTERIA — Experimental External Free GPU Concept Worker (Reference Template)

Intended environment:
  User-started Kaggle (T4 x2, 16GB VRAM x2, ~30h/week free) or Google Colab GPU runtime.
  NOT for execution on low-spec 4GB RAM CPU laptops.

Feasibility & Security Notes:
  1. Ephemeral session: Kaggle/Colab sessions expire after idle/max runtime and do NOT provide
     a permanent public URL. Keep CONCEPT_INFERENCE_URL optional in ASTERIA.
  2. Authentication required: Set CONCEPT_INFERENCE_TOKEN to a strong random secret in both
     this worker and backend/.env so an authenticated tunnel cannot be abused anonymously.
  3. VRAM & Disk: SDXL + IP-Adapter / ControlNet fits comfortably in ~8-11 GB VRAM (~10-15 GB disk).
     Full bf16 Qwen/Qwen-Image-Edit (~20B MMDiT) exceeds single-T4 16GB and requires 4-bit/CPU
     offload across dual T4s (~25-40 GB disk cache).
  4. Never fabricates outputs: Returns HTTP 503 if CUDA GPU / model pipeline is unavailable.

ASTERIA Request/Response Contract (consumed by CustomRemoteConceptProvider):
  POST <CONCEPT_INFERENCE_URL>
    Headers:
      Authorization: Bearer <CONCEPT_INFERENCE_TOKEN>
      X-Asteria-Worker-Token: <CONCEPT_INFERENCE_TOKEN>
    Multipart Form Data:
      - image: primary reference PNG/JPEG bytes
      - extra_image_1..3: optional extra reference views
      - prompt: text guidance string
      - style: realistic_3d | anime | cartoon | chibi
      - width, height, seed
    Response (200 OK):
      image/png binary stream OR JSON {"image_base64": "...", "model": "..."}
"""

import io
import os
import secrets
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image

app = FastAPI(title="ASTERIA Experimental GPU Concept Worker", version="1.0.0")

WORKER_TOKEN = (os.getenv("CONCEPT_INFERENCE_TOKEN") or "").strip()
MODEL_ID = (os.getenv("WORKER_MODEL_ID") or "stabilityai/stable-diffusion-xl-base-1.0").strip()

_PIPELINE = None


def verify_worker_auth(
    authorization: Optional[str] = Header(None),
    x_asteria_worker_token: Optional[str] = Header(None),
) -> None:
    """Requires matching CONCEPT_INFERENCE_TOKEN when configured (fail-closed if token is missing)."""
    if not WORKER_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Worker authentication token (CONCEPT_INFERENCE_TOKEN) is not configured.",
        )

    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    elif x_asteria_worker_token:
        supplied = x_asteria_worker_token.strip()

    if not supplied or not secrets.compare_digest(supplied, WORKER_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid or missing worker token.")


def _get_gpu_pipeline():
    """Lazy-loads open-source diffusion pipeline strictly on CUDA GPU."""
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU device is not available on this worker.")

    from diffusers import AutoPipelineForImage2Image

    pipe = AutoPipelineForImage2Image.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe.enable_model_cpu_offload()
    _PIPELINE = pipe
    return _PIPELINE


@app.get("/health")
def worker_health():
    has_gpu = False
    try:
        import torch

        has_gpu = bool(torch.cuda.is_available())
    except Exception:
        has_gpu = False
    return {
        "status": "ready" if (has_gpu and bool(WORKER_TOKEN)) else "degraded",
        "cuda_available": has_gpu,
        "auth_configured": bool(WORKER_TOKEN),
        "model_id": MODEL_ID,
    }


@app.post("/generate", dependencies=[Depends(verify_worker_auth)])
async def generate_concept_image(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    style: str = Form("realistic_3d"),
    width: int = Form(768),
    height: int = Form(1024),
    seed: int = Form(42),
):
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Missing reference image payload.")

    try:
        ref_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        ref_img = ref_img.resize((max(256, min(1024, width)), max(256, min(1024, height))))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid reference image: {exc}")

    try:
        import torch

        pipe = _get_gpu_pipeline()
        gen = torch.Generator(device="cuda").manual_seed(int(seed))
        result = pipe(
            prompt=prompt,
            image=ref_img,
            strength=0.65,
            num_inference_steps=28,
            guidance_scale=6.5,
            generator=gen,
        )
        out_img = result.images[0]
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")
    except RuntimeError as gpu_err:
        raise HTTPException(status_code=503, detail=str(gpu_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Worker inference failed: {type(exc).__name__}")

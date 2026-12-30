"""
ASTERIA — True Image-to-3D Neural Character Reconstruction Engine
Generates subject-specific 3D character geometry and textures directly from the uploaded image:
1. Zero predefined templates, zero base meshes, zero primitive mannequins/ellipsoids.
2. Remote GPU Neural 3D Shape Reconstruction (frogleo/Image-to-3D / Hunyuan3D + optional REMOTE_3D_INFERENCE_URL).
3. Intelligent Foreground Segmentation, Floor-Shadow Removal & Silhouette-Aligned Texture Projection.
4. Dual-Hemisphere 1024x1024 PBR Texture Atlas (crisp front detail + hair/clothing-consistent back synthesis).
5. Strict Geometric & Structural GLB Validation (fails honestly if neural reconstruction is unavailable).
"""

import base64
import io
import os
import json
import time
import struct
import logging
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

_USAGE_CONTEXT_LOCAL = threading.local()


@contextmanager
def reconstruction_usage_context(
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
):
    """Binds per-thread job_id/user_id metadata for GPU ledger logging without changing generate_character_3d call args."""
    prev = getattr(_USAGE_CONTEXT_LOCAL, "ctx", None)
    _USAGE_CONTEXT_LOCAL.ctx = {"job_id": job_id, "user_id": user_id}
    try:
        yield
    finally:
        _USAGE_CONTEXT_LOCAL.ctx = prev

MAX_REMOTE_3D_OUTPUT_BYTES = 100 * 1024 * 1024  # 100 MB GLB safety cap
REMOTE_3D_PROTOCOL_VERSION = "asteria.3d.v1"

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageEnhance, ImageStat

logger = logging.getLogger("asteria.reconstruction")

# Remote GPU endpoints (loaded from backend/.env via main.py or os.environ)
TRELLIS_TEXTURED_SPACE = "trellis-community/TRELLIS"
DEDICATED_NEURAL_SPACE = "frogleo/Image-to-3D"
SECONDARY_NEURAL_SPACE = "Tencent/Hunyuan3D-2"

# Local CPU ONNX vision model cache (OpenCV Zoo MediaPipe + YuNet + PP-HumanSeg)
VISION_MODELS_DIR = Path(__file__).resolve().parent.parent / "storage" / "vision_models"
_VISION_LOCK = threading.Lock()
_VISION_MODELS_CACHE: Dict[str, Any] = {}

_VISION_MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "person_detection_mediapipe_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx"
    ),
    "pose_estimation_mediapipe_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "pose_estimation_mediapipe/pose_estimation_mediapipe_2023mar.onnx"
    ),
    "human_segmentation_pphumanseg_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx"
    ),
}


def _ensure_vision_model(filename: str) -> Optional[Path]:
    """Ensures a lightweight CPU ONNX vision model is cached locally."""
    VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = VISION_MODELS_DIR / filename
    if target.is_file() and target.stat().st_size > 10_000:
        return target

    url = _VISION_MODEL_URLS.get(filename)
    if not url:
        return None
    try:
        import requests
        with _VISION_LOCK:
            if target.is_file() and target.stat().st_size > 10_000:
                return target
            logger.info(f"Downloading lightweight CPU vision model: {filename}")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            target.write_bytes(resp.content)
            return target
    except Exception as exc:
        logger.warning(f"Could not acquire vision model {filename}: {exc}")
        return None


def _build_blazepose_anchors() -> np.ndarray:
    """Generates exact 2,254 SSD anchors for OpenCV Zoo MediaPipe Person Detector."""
    parts = []
    for g, rep in ((28, 2), (14, 2), (7, 6)):
        ys, xs = np.mgrid[0:g, 0:g]
        pts = np.column_stack([(xs.ravel() + 0.5) / g, (ys.ravel() + 0.5) / g])
        parts.append(np.repeat(pts, rep, axis=0))
    return np.vstack(parts).astype(np.float32)


def _get_dnn_net(key: str, filename: str) -> Optional[Any]:
    """Thread-safe lazy loader for OpenCV DNN ONNX networks."""
    with _VISION_LOCK:
        if key in _VISION_MODELS_CACHE:
            return _VISION_MODELS_CACHE[key]
    model_path = _ensure_vision_model(filename)
    if not model_path:
        return None
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path))
        with _VISION_LOCK:
            _VISION_MODELS_CACHE[key] = net
        return net
    except Exception as exc:
        logger.warning(f"Failed loading ONNX model {filename}: {exc}")
        return None


# ------------------------------------------------------------------------------
# 1. Face Detection, Pose Estimation & Subject Intelligence
# ------------------------------------------------------------------------------
def _detect_faces_haar_fallback(bgr: np.ndarray) -> Tuple[int, Optional[Tuple[int, int, int, int]]]:
    """Haar cascade fallback (frontal + profile) when CNN/MediaPipe face detectors miss or are unavailable."""
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        cascade_dir = cv2.data.haarcascades
        for xml_name in (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ):
            xml_path = os.path.join(cascade_dir, xml_name)
            if os.path.isfile(xml_path):
                clf = cv2.CascadeClassifier(xml_path)
                faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
                if len(faces) > 0:
                    areas = [w_f * h_f for (_, _, w_f, h_f) in faces]
                    max_a = max(areas)
                    sig = [f for f, a in zip(faces, areas) if a >= max_a * 0.25]
                    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
                    return len(sig), (int(x), int(y), int(fw), int(fh))
    except Exception:
        pass
    return 0, None


def _describe_face_position(fx: float, fy: float, fw: float, fh: float, w: int, h: int) -> str:
    """Summarizes primary face placement inside the frame without exposing raw coordinates."""
    cx = (fx + fw * 0.5) / max(1.0, float(w))
    cy = (fy + fh * 0.5) / max(1.0, float(h))
    if cx < 0.34:
        return "left"
    if cx > 0.66:
        return "right"
    if cy < 0.25:
        return "top"
    if cy > 0.72:
        return "bottom"
    return "centered"


def _estimate_head_orientation(landmarks_5pt: np.ndarray) -> str:
    """
    Estimates approximate head orientation from 5-point facial landmarks:
    [right_eye(x,y), left_eye(x,y), nose(x,y), right_mouth(x,y), left_mouth(x,y)].
    Note: Raw landmark coordinates are never persisted or exposed in API responses.
    """
    rx, ry = landmarks_5pt[0]
    lx, ly = landmarks_5pt[1]
    nx, ny = landmarks_5pt[2]
    rmx, rmy = landmarks_5pt[3]
    lmx, lmy = landmarks_5pt[4]

    eye_dx = lx - rx
    eye_dy = ly - ry
    eye_dist = float(np.hypot(eye_dx, eye_dy))
    if eye_dist < 4.0:
        return "unknown"

    roll_deg = abs(float(np.degrees(np.arctan2(eye_dy, eye_dx))))
    if roll_deg > 22.0:
        return "tilted"

    horiz_ratio = float((nx - rx) / max(1e-3, eye_dx))
    if horiz_ratio < 0.28:
        return "right"
    if horiz_ratio > 0.72:
        return "left"

    eye_mid_y = 0.5 * (ry + ly)
    mouth_mid_y = 0.5 * (rmy + lmy)
    vert_span = mouth_mid_y - eye_mid_y
    if vert_span > 4.0:
        vert_ratio = float((ny - eye_mid_y) / vert_span)
        if vert_ratio < 0.30:
            return "up"
        if vert_ratio > 0.78:
            return "down"

    return "front"


def analyze_face(bgr: np.ndarray) -> Dict[str, Any]:
    """
    Analyzes human face presence, multiplicity, landmarks, orientation, and framing.
    Uses OpenCV YuNet CNN (5 landmarks) with optional MediaPipe FaceLandmarker if
    supported on host OS, and explicit Haar cascade fallback (landmarks_available=False).
    """
    h, w = bgr.shape[:2]

    # Try YuNet CNN face + 5-landmark detector (runs natively in cv2 without blocked DLLs)
    yunet_path = _ensure_vision_model("face_detection_yunet_2023mar.onnx")
    if yunet_path and hasattr(cv2, "FaceDetectorYN"):
        try:
            det = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.55, 0.3, 5000)
            _, raw_faces = det.detect(bgr)
            if raw_faces is not None and len(raw_faces) > 0:
                # Keep faces with non-trivial size relative to primary face (avoids distant bokeh crowd noise)
                areas = [max(1.0, float(f[2] * f[3])) for f in raw_faces]
                max_area = max(areas)
                primary_idx = int(np.argmax(areas))
                significant_faces = [f for f, a in zip(raw_faces, areas) if a >= max_area * 0.25]

                pf = raw_faces[primary_idx]
                fx, fy, fw, fh = float(pf[0]), float(pf[1]), float(pf[2]), float(pf[3])
                lm5 = pf[4:14].reshape(5, 2)

                orientation = _estimate_head_orientation(lm5)
                face_area_ratio = (fw * fh) / max(1.0, float(w * h))
                face_too_small = bool((fh / max(1.0, float(h))) < 0.055 or face_area_ratio < 0.004)
                margin_x = max(2.0, fw * 0.04)
                margin_y = max(2.0, fh * 0.04)
                face_cropped = bool(
                    fx < -margin_x
                    or fy < -margin_y
                    or (fx + fw) > (w + margin_x)
                    or (fy + fh) > (h + margin_y)
                )
                partially_visible = bool(face_cropped or orientation in ("left", "right"))

                px0 = max(0, int(fx))
                py0 = max(0, int(fy))
                px1 = min(w, int(fx + fw))
                py1 = min(h, int(fy + fh))

                return {
                    "face_detected": True,
                    "multiple_faces": bool(len(significant_faces) > 1),
                    "face_count": int(len(significant_faces)),
                    "landmarks_available": True,
                    "head_orientation": orientation,
                    "face_size_ratio": round(float(face_area_ratio), 3),
                    "face_position": _describe_face_position(fx, fy, fw, fh, w, h),
                    "partially_visible": partially_visible,
                    "face_too_small": face_too_small,
                    "face_cropped": face_cropped,
                    "primary_face_box": (px0, py0, max(1, px1 - px0), max(1, py1 - py0)),
                    "detector_used": "yunet_cnn_5pt",
                }
        except Exception as exc:
            logger.warning(f"YuNet face analysis failed, falling back to Haar: {exc}")

    # Explicit Haar fallback (never claims landmarks_available=True)
    haar_count, haar_box = _detect_faces_haar_fallback(bgr)
    face_too_small = False
    face_cropped = False
    face_size_ratio = 0.0
    face_position = "unknown"
    if haar_box:
        hx, hy, hw, hh = haar_box
        face_size_ratio = (hw * hh) / max(1.0, float(w * h))
        face_too_small = bool((hh / max(1.0, float(h))) < 0.055)
        face_cropped = bool(hx <= 1 or hy <= 1 or (hx + hw) >= (w - 1) or (hy + hh) >= (h - 1))
        face_position = _describe_face_position(float(hx), float(hy), float(hw), float(hh), w, h)

    return {
        "face_detected": bool(haar_count > 0),
        "multiple_faces": bool(haar_count > 1),
        "face_count": int(haar_count),
        "landmarks_available": False,
        "head_orientation": "unknown",
        "face_size_ratio": round(float(face_size_ratio), 3),
        "face_position": face_position,
        "partially_visible": bool(face_cropped),
        "face_too_small": face_too_small,
        "face_cropped": face_cropped,
        "primary_face_box": haar_box,
        "detector_used": "opencv_haar_fallback" if haar_count > 0 else "yunet_and_haar",
    }


def _infer_blazepose_persons(bgr: np.ndarray) -> List[np.ndarray]:
    """Runs OpenCV Zoo MediaPipe Person Detector ONNX and returns person RoI rows."""
    pdet = _get_dnn_net("mp_persondet", "person_detection_mediapipe_2023mar.onnx")
    if pdet is None:
        return []

    h, w = bgr.shape[:2]
    input_size = np.array([224, 224])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) * 2.0
    ratio = float(min(input_size / rgb.shape[:2]))
    pad_bias = np.array([0.0, 0.0])

    if rgb.shape[0] != 224 or rgb.shape[1] != 224:
        rs = (np.array(rgb.shape[:2]) * ratio).astype(np.int32)
        rgb = cv2.resize(rgb, (int(rs[1]), int(rs[0])))
        pad_h = int(224 - rs[0])
        pad_w = int(224 - rs[1])
        left, top = pad_w // 2, pad_h // 2
        pad_bias[0], pad_bias[1] = left, top
        rgb = cv2.copyMakeBorder(rgb, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, None, (0, 0, 0))

    blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, :, :, :]
    pad_bias = (pad_bias / max(1e-6, ratio)).astype(np.int32)

    pdet.setInput(blob)
    out_boxes, out_scores = pdet.forward(["Identity:0", "Identity_1:0"])

    anchors = _VISION_MODELS_CACHE.get("blazepose_anchors")
    if anchors is None:
        anchors = _build_blazepose_anchors()
        _VISION_MODELS_CACHE["blazepose_anchors"] = anchors

    scores = np.clip(out_scores[0, :, 0].astype(np.float64), -100, 100)
    scores = 1.0 / (1.0 + np.exp(-scores))

    scale = float(max(w, h))
    box_delta = out_boxes[0, :, 0:4]
    lm_delta = out_boxes[0, :, 4:]
    cxy = box_delta[:, :2] / 224.0
    wh = box_delta[:, 2:] / 224.0
    xy1 = (cxy - wh / 2.0 + anchors) * scale
    xy2 = (cxy + wh / 2.0 + anchors) * scale
    boxes_xyxy = np.concatenate([xy1, xy2], axis=1)
    boxes_xyxy -= [pad_bias[0], pad_bias[1], pad_bias[0], pad_bias[1]]
    boxes_xywh = np.column_stack([
        boxes_xyxy[:, 0],
        boxes_xyxy[:, 1],
        np.maximum(1.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0]),
        np.maximum(1.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]),
    ])

    keep_idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), 0.45, 0.25, top_k=20)
    if len(keep_idx) == 0:
        return []
    keep_idx = np.array(keep_idx).reshape(-1)
    sel_boxes = boxes_xyxy[keep_idx]
    sel_scores = scores[keep_idx]
    sel_lms = lm_delta[keep_idx].reshape(-1, 4, 2) / 224.0
    sel_anchors = anchors[keep_idx]
    for i in range(len(sel_lms)):
        sel_lms[i] += sel_anchors[i]
    sel_lms = sel_lms * scale - pad_bias

    # Filter tiny or heavily overlapping duplicate detections
    box_areas = np.maximum(1.0, (sel_boxes[:, 2] - sel_boxes[:, 0]) * (sel_boxes[:, 3] - sel_boxes[:, 1]))
    max_area = float(box_areas.max())
    rows = []
    accepted_boxes = []
    for i in np.argsort(-sel_scores):
        if box_areas[i] < max_area * 0.22:
            continue
        bx = sel_boxes[i]
        # Extra center-proximity / IoU dedup on person proposals
        is_dup = False
        for ab in accepted_boxes:
            ix1, iy1 = max(bx[0], ab[0]), max(bx[1], ab[1])
            ix2, iy2 = min(bx[2], ab[2]), min(bx[3], ab[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = box_areas[i] + max(1.0, (ab[2] - ab[0]) * (ab[3] - ab[1])) - inter
            if union > 0 and (inter / union) > 0.25:
                is_dup = True
                break
        if not is_dup:
            accepted_boxes.append(bx)
            rows.append(np.concatenate([bx, sel_lms[i].reshape(-1), [sel_scores[i]]]))
    return rows


def _infer_blazepose_landmarks(bgr: np.ndarray, person: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Runs MediaPipe BlazePose 39-landmark ONNX estimation on a detected person RoI."""
    mpose = _get_dnn_net("mp_pose", "pose_estimation_mediapipe_2023mar.onnx")
    if mpose is None:
        return None

    h, w = bgr.shape[:2]
    pad_bias = np.array([0, 0], dtype=np.int32)
    person_kps = person[4:12].reshape(-1, 2)
    mid_hip = person_kps[0].copy()
    full_pt = person_kps[1].copy()

    full_dist = float(np.linalg.norm(mid_hip - full_pt))
    if full_dist < 4.0:
        return None
    full_bbox = np.array([mid_hip - full_dist, mid_hip + full_dist], np.int32)

    p_bbox = full_bbox.copy()
    p_bbox[:, 0] = np.clip(p_bbox[:, 0], 0, w)
    p_bbox[:, 1] = np.clip(p_bbox[:, 1], 0, h)
    if p_bbox[1, 1] <= p_bbox[0, 1] or p_bbox[1, 0] <= p_bbox[0, 0]:
        return None

    crop = bgr[p_bbox[0, 1]:p_bbox[1, 1], p_bbox[0, 0]:p_bbox[1, 0], :]
    left, top = p_bbox[0] - full_bbox[0]
    right, bottom = full_bbox[1] - p_bbox[1]
    padded = cv2.copyMakeBorder(crop, int(top), int(bottom), int(left), int(right), cv2.BORDER_CONSTANT, None, (0, 0, 0))
    pad_bias += p_bbox[0] - np.array([left, top], dtype=np.int32)

    mid_hip_local = mid_hip - pad_bias
    full_local = full_pt - pad_bias
    radians = np.pi / 2.0 - np.arctan2(-(full_local[1] - mid_hip_local[1]), full_local[0] - mid_hip_local[0])
    radians = radians - 2.0 * np.pi * np.floor((radians + np.pi) / (2.0 * np.pi))
    angle = float(np.rad2deg(radians))

    rot_mat = cv2.getRotationMatrix2D((float(mid_hip_local[0]), float(mid_hip_local[1])), angle, 1.0)
    rotated = cv2.warpAffine(padded, rot_mat, (padded.shape[1], padded.shape[0]))
    rot_bbox = np.array([[0, 0], [padded.shape[1], padded.shape[0]]], dtype=np.int32)

    blob_img = cv2.resize(rotated, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    blob_img = cv2.cvtColor(blob_img, cv2.COLOR_BGR2RGB) / 255.0
    mpose.setInput(blob_img[np.newaxis, :, :, :])
    landmarks_raw, conf_raw, mask_raw, _, _ = mpose.forward(["Identity", "Identity_1", "Identity_2", "Identity_3", "Identity_4"])

    conf = float(conf_raw[0][0])
    if conf < 0.35:
        return None

    lm = landmarks_raw[0].reshape(-1, 5).copy()
    lm[:, 3:] = 1.0 / (1.0 + np.exp(-np.clip(lm[:, 3:], -30.0, 30.0)))

    wh_rot = rot_bbox[1] - rot_bbox[0]
    scale_f = wh_rot / np.array([256.0, 256.0])
    lm[:, :2] = (lm[:, :2] - 128.0) * scale_f
    coords_rot = cv2.getRotationMatrix2D((0.0, 0.0), angle, 1.0)
    rot_xy = np.dot(lm[:, :2], coords_rot[:, :2])
    lm[:, :2] = rot_xy

    rot_comp = np.array([[rot_mat[0][0], rot_mat[1][0]], [rot_mat[0][1], rot_mat[1][1]]])
    trans_comp = np.array([rot_mat[0][2], rot_mat[1][2]])
    inv_trans = np.array([-np.dot(rot_comp[0], trans_comp), -np.dot(rot_comp[1], trans_comp)])
    inv_rot_mat = np.c_[rot_comp, inv_trans]

    center = np.append(np.sum(rot_bbox, axis=0) / 2.0, 1.0)
    orig_center = np.array([np.dot(center, inv_rot_mat[0]), np.dot(center, inv_rot_mat[1])])
    lm[:, :2] = lm[:, :2] + orig_center + pad_bias

    # Recover segmentation mask in original image coordinates
    mask_2d = mask_raw[0].reshape(256, 256)
    inv_mask_rot = cv2.getRotationMatrix2D((128.0, 128.0), -angle, 1.0)
    mask_unrot = cv2.warpAffine(mask_2d, inv_mask_rot, (256, 256))
    mask_unrot = cv2.resize(mask_unrot, (max(1, int(wh_rot[0])), max(1, int(wh_rot[1]))))
    min_w, min_h = -np.minimum(pad_bias, 0)
    left_p, top_p = np.maximum(pad_bias, 0)
    pad_over = np.array([w, h]) - np.array([mask_unrot.shape[1], mask_unrot.shape[0]]) - pad_bias
    max_w, max_h = np.minimum(pad_over, 0) + np.array([mask_unrot.shape[1], mask_unrot.shape[0]])
    right_p, bottom_p = np.maximum(pad_over, 0)
    mask_cropped = mask_unrot[int(min_h):int(max_h), int(min_w):int(max_w)]
    if mask_cropped.size > 0:
        pose_mask = cv2.copyMakeBorder(
            mask_cropped, int(top_p), int(bottom_p), int(left_p), int(right_p), cv2.BORDER_CONSTANT, None, 0
        )
        pose_mask = np.where(pose_mask > 0, 255, 0).astype(np.uint8)
        if pose_mask.shape[:2] != (h, w):
            pose_mask = cv2.resize(pose_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        pose_mask = np.zeros((h, w), dtype=np.uint8)

    return lm, pose_mask, conf


def _prepare_pose_input(bgr: np.ndarray) -> np.ndarray:
    """
    Produces a tonal-normalized copy strictly for neural pose detection so
    underexposure or washed-out highlights do not distort anatomical framing.
    Never modifies the raw pixel buffer used for quality scoring.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_g, std_g = float(gray.mean()), float(gray.std())
    if mean_g < 85.0 or (std_g < 28.0 and mean_g < 140.0):
        p1, p99 = np.percentile(gray, (1.0, 99.0))
        if p99 - p1 > 6.0:
            return np.clip((bgr.astype(np.float32) - p1) * (235.0 / (p99 - p1)) + 10.0, 0, 255).astype(np.uint8)
    elif mean_g > 205.0 and std_g < 45.0:
        p1, p98 = np.percentile(gray, (1.0, 98.0))
        if p98 - p1 > 8.0:
            lin = np.clip((bgr.astype(np.float32) - p1) / (p98 - p1), 0.0, 1.0)
            return np.clip((lin ** 1.35) * 245.0 + 5.0, 0, 255).astype(np.uint8)
    return bgr


def analyze_body_pose(bgr: np.ndarray) -> Dict[str, Any]:
    """
    Classifies uploaded photograph into PORTRAIT, FULL_BODY, PARTIAL_BODY, or UNKNOWN
    using MediaPipe BlazePose 33-keypoint landmark visibility and frame coordinates.
    """
    h, w = bgr.shape[:2]
    pose_bgr = _prepare_pose_input(bgr)

    def _in_frame_visible(lm: np.ndarray, idx: int, vis_thresh: float = 0.50, pres_thresh: float = 0.45) -> bool:
        x, y, _, vis, pres = lm[idx]
        in_x = (-0.03 * w) <= x <= (1.03 * w)
        in_y = (-0.03 * h) <= y <= (1.03 * h)
        return bool(in_x and in_y and vis >= vis_thresh and pres >= pres_thresh)

    try:
        persons = _infer_blazepose_persons(pose_bgr)
    except Exception as exc:
        logger.warning(f"Pose person detection error: {exc}")
        persons = []

    # Fallback for heavily blurred shots so framing can still be classified if pose structure survives
    if not persons:
        gray_p = cv2.cvtColor(pose_bgr, cv2.COLOR_BGR2GRAY)
        if float(cv2.Laplacian(gray_p, cv2.CV_64F).var()) < 60.0:
            try:
                soft = cv2.GaussianBlur(pose_bgr, (0, 0), 3.0)
                sharp_bgr = cv2.addWeighted(pose_bgr, 1.8, soft, -0.8, 0)
                cand = _infer_blazepose_persons(sharp_bgr)
                if cand:
                    chk = _infer_blazepose_landmarks(sharp_bgr, cand[0])
                    if chk is not None and chk[2] >= 0.45:
                        persons = cand
                        pose_bgr = sharp_bgr
            except Exception:
                pass

    if not persons:
        return {
            "classification": "UNKNOWN",
            "head_visible": False,
            "shoulders_visible": False,
            "torso_visible": False,
            "hips_visible": False,
            "knees_visible": False,
            "ankles_visible": False,
            "legs_visible": False,
            "pose_confidence": 0.0,
            "person_count": 0,
            "multiple_people": False,
            "framing_notes": "No clear human body pose detected.",
            "pose_mask": None,
        }

    # Evaluate primary person landmarks (largest detected person)
    lm, pose_mask, conf = None, None, 0.0
    try:
        res = _infer_blazepose_landmarks(pose_bgr, persons[0])
        if res is not None:
            lm, pose_mask, conf = res
    except Exception as exc:
        logger.warning(f"Pose landmark inference error: {exc}")

    if lm is None:
        return {
            "classification": "UNKNOWN",
            "head_visible": False,
            "shoulders_visible": False,
            "torso_visible": False,
            "hips_visible": False,
            "knees_visible": False,
            "ankles_visible": False,
            "legs_visible": False,
            "pose_confidence": 0.0,
            "person_count": int(len(persons)),
            "multiple_people": bool(len(persons) > 1),
            "framing_notes": "Subject detected, but pose landmarks could not be resolved clearly.",
            "pose_mask": None,
        }

    head_visible = any(_in_frame_visible(lm, idx, 0.45, 0.45) for idx in (0, 2, 5))
    shoulders_visible = _in_frame_visible(lm, 11, 0.50, 0.45) or _in_frame_visible(lm, 12, 0.50, 0.45)
    raw_hips_visible = _in_frame_visible(lm, 23, 0.55, 0.50) or _in_frame_visible(lm, 24, 0.55, 0.50)
    knees_visible = _in_frame_visible(lm, 25, 0.55, 0.50) or _in_frame_visible(lm, 26, 0.55, 0.50)
    ankles_visible = (
        _in_frame_visible(lm, 27, 0.50, 0.50)
        or _in_frame_visible(lm, 28, 0.50, 0.50)
        or _in_frame_visible(lm, 31, 0.50, 0.50)
        or _in_frame_visible(lm, 32, 0.50, 0.50)
    )

    # Check anatomical torso & leg separation so collapsed low-contrast hallucinations cannot flip framing
    mid_shoulder = (lm[11, :2] + lm[12, :2]) * 0.5
    mid_hip = (lm[23, :2] + lm[24, :2]) * 0.5
    torso_span = float(np.linalg.norm(mid_hip - mid_shoulder))
    hips_visible = bool(raw_hips_visible and (not shoulders_visible or torso_span >= 0.06 * max(w, h)))

    hip_y = float(min(lm[23, 1], lm[24, 1]))
    ankle_y = float(max(lm[27, 1], lm[28, 1]))
    torso_visible = bool(shoulders_visible and (hips_visible or lm[11, 1] < h * 0.78))
    legs_visible = bool(knees_visible and ankles_visible and (ankle_y > hip_y + h * 0.08))

    if head_visible and shoulders_visible and hips_visible and legs_visible:
        classification = "FULL_BODY"
        framing_notes = "Full body clearly framed from head to feet."
    elif head_visible and shoulders_visible and (hips_visible or knees_visible) and not legs_visible:
        classification = "PARTIAL_BODY"
        if hips_visible and knees_visible and not ankles_visible:
            framing_notes = "Lower legs or feet appear cropped out of frame."
        else:
            framing_notes = "Torso visible, but lower body/legs are cropped."
    elif head_visible and shoulders_visible and not hips_visible and not legs_visible:
        classification = "PORTRAIT"
        framing_notes = "Upper-body portrait framing detected."
    elif head_visible and not shoulders_visible and not hips_visible:
        classification = "PORTRAIT"
        framing_notes = "Close-up facial portrait framing detected."
    else:
        classification = "PARTIAL_BODY" if torso_visible else "UNKNOWN"
        framing_notes = (
            "Partial framing detected; some body regions are outside the frame."
            if torso_visible
            else "Pose landmarks were insufficient to establish clear portrait or body framing."
        )

    # Verify if a second person truly exists (avoids false positives on bokeh/VFX backgrounds)
    verified_people = 1
    if len(persons) > 1:
        for extra_p in persons[1:3]:
            try:
                extra_res = _infer_blazepose_landmarks(pose_bgr, extra_p)
                if extra_res is not None:
                    e_lm, _, e_conf = extra_res
                    e_nose_dist = float(np.linalg.norm(e_lm[0, :2] - lm[0, :2]))
                    if e_conf >= 0.75 and e_nose_dist > max(w, h) * 0.12:
                        verified_people += 1
            except Exception:
                pass

    return {
        "classification": classification,
        "head_visible": bool(head_visible),
        "shoulders_visible": bool(shoulders_visible),
        "torso_visible": bool(torso_visible),
        "hips_visible": bool(hips_visible),
        "knees_visible": bool(knees_visible),
        "ankles_visible": bool(ankles_visible),
        "legs_visible": bool(legs_visible),
        "pose_confidence": round(float(conf), 3),
        "person_count": int(verified_people),
        "multiple_people": bool(verified_people > 1),
        "framing_notes": framing_notes,
        "pose_mask": pose_mask,
    }


def _detect_human_face_opencv(bgr: np.ndarray) -> bool:
    """Checks human face presence via YuNet CNN with Haar fallback."""
    return bool(analyze_face(bgr).get("face_detected", False))


def _detect_stylized_character_silhouette(
    bgr: np.ndarray,
    raw_img: np.ndarray,
    has_alpha: bool,
    edge_density: float,
) -> Dict[str, Any]:
    """
    Detects whether an uploaded illustration or AI render (e.g., anime, cartoon, 3D mascot
    from ChatGPT/Gemini) depicts an isolated standing character on a clean or studio backdrop,
    without falsely misclassifying random scenery or blank frames as a character.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    total_std = float(np.std(gray))

    # Reject completely blank or flat-color images immediately
    if total_std < 6.0:
        return {
            "stylized_character_detected": False,
            "stylized_fullbody": False,
            "is_clean_backdrop": True,
            "foreground_ratio": 0.0,
            "vertical_span_ratio": 0.0,
        }

    # Check border / corner uniformity to detect studio or solid/soft-gradient AI backgrounds
    corners = np.array(
        [
            bgr[0:max(2, h // 20), 0:max(2, w // 20)].reshape(-1, 3),
            bgr[0:max(2, h // 20), w - max(2, w // 20):w].reshape(-1, 3),
            bgr[h - max(2, h // 20):h, 0:max(2, w // 20)].reshape(-1, 3),
            bgr[h - max(2, h // 20):h, w - max(2, w // 20):w].reshape(-1, 3),
        ],
        dtype=object,
    )
    corner_samples = np.vstack([c.astype(np.float32) for c in corners])
    bg_color = np.median(corner_samples, axis=0)
    corner_spread = float(np.mean(np.std(corner_samples, axis=0)))
    is_clean_backdrop = bool(has_alpha or corner_spread < 24.0)

    if has_alpha and raw_img.ndim == 3 and raw_img.shape[2] == 4:
        fg_mask = (raw_img[:, :, 3] > 20).astype(np.uint8)
    elif is_clean_backdrop:
        diff = np.linalg.norm(bgr.astype(np.float32) - bg_color[None, None, :], axis=2)
        fg_mask = (diff > 22.0).astype(np.uint8)
    else:
        # Fallback foreground separation using GrabCut on central subject rectangle
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        try:
            gc_mask = np.zeros((h, w), dtype=np.uint8)
            rect = (max(1, int(w * 0.08)), max(1, int(h * 0.04)), max(4, int(w * 0.84)), max(4, int(h * 0.92)))
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(bgr, gc_mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        except Exception:
            fg_mask = np.zeros((h, w), dtype=np.uint8)

    fg_ratio = float(np.sum(fg_mask > 0) / max(1, h * w))
    ys, xs = np.where(fg_mask > 0)
    if len(ys) < max(32, int(h * w * 0.03)):
        return {
            "stylized_character_detected": False,
            "stylized_fullbody": False,
            "is_clean_backdrop": is_clean_backdrop,
            "foreground_ratio": round(fg_ratio, 3),
            "vertical_span_ratio": 0.0,
        }

    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    vert_span = float((y_max - y_min + 1) / max(1, h))
    horiz_span = float((x_max - x_min + 1) / max(1, w))
    center_x = float(((x_min + x_max) * 0.5) / max(1, w))

    # A valid standalone stylized character occupies bounded foreground (not empty, not full-wall noise),
    # has meaningful visual structure (edge_density >= 0.01), and sits plausibly upright/centered.
    plausible_character = bool(
        0.04 <= fg_ratio <= 0.85
        and vert_span >= 0.35
        and horiz_span >= 0.12
        and edge_density >= 0.008
        and 0.20 <= center_x <= 0.80
        and (is_clean_backdrop or vert_span >= 0.48)
    )
    stylized_fullbody = bool(
        plausible_character
        and vert_span >= 0.52
        and y_min <= int(h * 0.32)
        and y_max >= int(h * 0.72)
    )

    return {
        "stylized_character_detected": plausible_character,
        "stylized_fullbody": stylized_fullbody,
        "is_clean_backdrop": is_clean_backdrop,
        "foreground_ratio": round(fg_ratio, 3),
        "vertical_span_ratio": round(vert_span, 3),
    }


def analyze_subject(photo_bytes: bytes) -> Dict[str, Any]:
    """
    Analyzes an uploaded photograph or illustration:
    - Identifies primary subject category: human, cartoon, animal, mascot
    - Detects multiple subjects via face + pose detectors
    - Classifies full-body vs portrait vs partial_body via BlazePose landmarks
    - Extracts dominant palette
    """
    try:
        nparr = np.frombuffer(photo_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("Invalid image bytes")

        h, w = img.shape[:2]
        has_alpha = (img.shape[2] == 4) if len(img.shape) > 2 else False

        if has_alpha:
            bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif len(img.shape) == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            bgr = img

        # Background check (uniform light/white studio background)
        corners = [bgr[0, 0], bgr[0, w - 1], bgr[h - 1, 0], bgr[h - 1, w - 1]]
        corner_means = [float(np.mean(c)) for c in corners]
        is_white_bg = bool(np.mean(corner_means) > 230)

        # Facial region chroma & edge cues (distinguish photo vs flat illustration vs fur mascot)
        y_top, y_bot = int(h * 0.08), int(h * 0.55)
        x_left, x_right = int(w * 0.15), int(w * 0.85)
        face_roi = bgr[y_top:y_bot, x_left:x_right]
        fh, fw = face_roi.shape[:2]

        hsv_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 55], dtype=np.uint8)
        upper_skin = np.array([25, 190, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv_roi, lower_skin, upper_skin)
        skin_ratio = float(np.sum(skin_mask > 0) / max(1, fh * fw))

        lower_gold_fur = np.array([12, 80, 80], dtype=np.uint8)
        upper_gold_fur = np.array([32, 255, 255], dtype=np.uint8)
        gold_fur_mask = cv2.inRange(hsv_roi, lower_gold_fur, upper_gold_fur)
        gold_fur_ratio = float(np.sum(gold_fur_mask > 0) / max(1, fh * fw))

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 160)
        edge_density = float(np.sum(edges > 0) / max(1, h * w))

        face_info = analyze_face(bgr)
        pose_info = analyze_body_pose(bgr)
        has_human_face = bool(face_info["face_detected"])
        silhouette_info = _detect_stylized_character_silhouette(bgr, img, has_alpha, edge_density)

        is_fullbody = bool(pose_info["classification"] == "FULL_BODY")
        if pose_info["classification"] == "UNKNOWN":
            if silhouette_info.get("stylized_fullbody"):
                is_fullbody = True
            elif is_white_bg or has_alpha:
                bottom_strip = bgr[int(h * 0.85):h, :]
                if has_alpha:
                    alpha_strip = img[int(h * 0.85):h, :, 3]
                    bottom_fg = float(np.sum(alpha_strip > 20) / max(1, alpha_strip.size))
                else:
                    bottom_fg = float(
                        np.sum(np.mean(bottom_strip, axis=2) < 220)
                        / max(1, bottom_strip.shape[0] * bottom_strip.shape[1])
                    )
                is_fullbody = bool(bottom_fg > 0.04)

        has_multiple_subjects = bool(face_info["multiple_faces"] or pose_info["multiple_people"])

        # Categorization
        if gold_fur_ratio > 0.35 and has_alpha and not has_human_face:
            cat = "mascot"
            display = "Mascot Character"
        elif has_human_face and not is_white_bg and not silhouette_info.get("is_clean_backdrop") and edge_density > 0.03:
            cat = "human"
            display = "Human Digital Character"
        elif gold_fur_ratio > 0.35 and not has_human_face and (skin_ratio < 0.20 or float(np.median(hsv_roi[:, :, 1])) > 120):
            cat = "animal"
            display = "Animal Character"
        elif skin_ratio > 0.22 and not is_white_bg and not silhouette_info.get("is_clean_backdrop") and edge_density > 0.05:
            cat = "human"
            display = "Human Digital Character"
        elif (is_white_bg or silhouette_info.get("is_clean_backdrop")) and (
            silhouette_info.get("stylized_character_detected") or skin_ratio > 0.12 or is_fullbody
        ):
            cat = "cartoon"
            display = "Stylized Character (Anime / Cartoon / 3D)"
        elif silhouette_info.get("stylized_fullbody") and gold_fur_ratio < 0.25:
            cat = "cartoon"
            display = "Stylized Character (Anime / Cartoon / 3D)"
        elif skin_ratio > 0.25 or has_human_face:
            cat = "human"
            display = "Human Digital Character"
        elif (gold_fur_ratio > 0.20 or skin_ratio < 0.10) and not has_human_face:
            cat = "animal"
            display = "Animal Character"
        else:
            cat = "cartoon"
            display = "Cartoon / Anime Character"

        pil_img = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
        small = pil_img.resize((32, 32))
        avg_r, avg_g, avg_b = [int(x) for x in ImageStat.Stat(small).mean[:3]]
        palette = [f"#{avg_r:02x}{avg_g:02x}{avg_b:02x}", "#3155DB", "#FF573D"]

        return {
            "category": str(cat),
            "category_display": str(display),
            "confidence": 0.94 if has_human_face else 0.88,
            "is_fullbody": bool(is_fullbody),
            "is_white_bg": bool(is_white_bg),
            "has_multiple_subjects": bool(has_multiple_subjects),
            "skin_ratio": float(round(skin_ratio, 3)),
            "edge_density": float(round(edge_density, 3)),
            "dominant_palette": palette,
            "width": int(w),
            "height": int(h),
            "face_info": face_info,
            "pose_info": pose_info,
            "character_silhouette": silhouette_info,
        }
    except Exception as e:
        logger.warning(f"Subject analysis failed: {e}")
        return {
            "category": "human",
            "category_display": "Human Digital Character",
            "confidence": 0.85,
            "is_fullbody": False,
            "is_white_bg": False,
            "has_multiple_subjects": False,
            "dominant_palette": ["#D8DFD2", "#252623"],
            "width": 512,
            "height": 512,
            "face_info": {
                "face_detected": False,
                "multiple_faces": False,
                "face_count": 0,
                "landmarks_available": False,
                "head_orientation": "unknown",
                "face_too_small": False,
                "face_cropped": False,
                "primary_face_box": None,
                "detector_used": "unavailable",
            },
            "pose_info": {
                "classification": "UNKNOWN",
                "head_visible": False,
                "shoulders_visible": False,
                "torso_visible": False,
                "hips_visible": False,
                "knees_visible": False,
                "ankles_visible": False,
                "legs_visible": False,
                "pose_confidence": 0.0,
                "person_count": 0,
                "multiple_people": False,
                "framing_notes": "Pose analysis unavailable.",
                "pose_mask": None,
            },
        }


# ------------------------------------------------------------------------------
# 2. Pure-NumPy Geometry & Silhouette-Aligned PBR Texture Projection
# ------------------------------------------------------------------------------
def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes smooth area-weighted vertex normals and face normals without scipy."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)

    vn = np.zeros_like(vertices, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn_raw)
    np.add.at(vn, faces[:, 1], fn_raw)
    np.add.at(vn, faces[:, 2], fn_raw)

    vn_norm = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.maximum(vn_norm, 1e-8)

    fn_norm = np.linalg.norm(fn_raw, axis=1, keepdims=True)
    fn = fn_raw / np.maximum(fn_norm, 1e-8)
    return vn, fn


def _rasterize_mesh_mask(mesh: trimesh.Trimesh, size: int = 256) -> np.ndarray:
    """Renders the +Z orthographic silhouette of a neural 3D mesh."""
    v = mesh.vertices
    min_b, max_b = v.min(axis=0), v.max(axis=0)
    span = np.maximum(max_b - min_b, 1e-5)
    uv = np.column_stack([
        (v[:, 0] - min_b[0]) / span[0],
        1.0 - (v[:, 1] - min_b[1]) / span[1],
    ])
    pts = (uv * (size - 1)).astype(np.int32)
    mask = np.zeros((size, size), dtype=np.uint8)
    for tri in pts[mesh.faces]:
        cv2.fillConvexPoly(mask, tri, 255)
    return mask


def _infer_pphumanseg_prob(img_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Runs OpenCV Zoo PP-HumanSeg ONNX on CPU to get foreground probability map [0..1]."""
    seg_net = _get_dnn_net("pphumanseg", "human_segmentation_pphumanseg_2023mar.onnx")
    if seg_net is None:
        return None
    try:
        h, w = img_bgr.shape[:2]
        resized = cv2.resize(img_bgr, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        resized = (resized - 0.5) / 0.5
        rgb_blob = np.transpose(resized[:, :, ::-1], (2, 0, 1))[np.newaxis, :, :, :]
        seg_net.setInput(rgb_blob)
        out = seg_net.forward()
        fg_prob = cv2.resize(out[0, 1], (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(fg_prob, 0.0, 1.0)
    except Exception as exc:
        logger.warning(f"PP-HumanSeg inference failed: {exc}")
        return None


def _extract_foreground_mask(
    img_bgr: np.ndarray,
    img_bgra: Optional[np.ndarray] = None,
    mesh_mask: Optional[np.ndarray] = None,
    pose_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Separates primary person/subject from studio, transparent, or complex backgrounds:
    - Reuses explicit RGBA alpha mask when present.
    - Uses LAB color distance + flood-fill from image borders for uniform/studio backdrops.
    - Combines PP-HumanSeg + BlazePose mask + GrabCut + morphological refinement on complex scenes
      to preserve hair, hands, clothing edges, and feet without unwanted background artifacts.
    """
    h, w = img_bgr.shape[:2]

    # 1. Explicit alpha channel
    if img_bgra is not None and img_bgra.ndim == 3 and img_bgra.shape[2] == 4:
        alpha = img_bgra[:, :, 3]
        if alpha.min() < 245 and alpha.max() > 30:
            fg = (alpha > 25).astype(np.uint8) * 255
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            return cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)

    # 2. Check border uniformity in LAB perceptual color space
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_lab = np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
    border_med = np.median(border_lab, axis=0)
    dist_lab = np.linalg.norm(lab - border_med, axis=2)
    border_dist = np.concatenate([dist_lab[0, :], dist_lab[-1, :], dist_lab[:, 0], dist_lab[:, -1]])
    uniform_ratio = float(np.mean(border_dist < 22.0))

    if uniform_ratio > 0.70:
        fg = (dist_lab > 18.0).astype(np.uint8) * 255
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)
    else:
        # Complex photographic background: combine PP-HumanSeg / BlazePose prior + GrabCut
        scale = 256.0 / max(h, w)
        sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
        small = cv2.resize(img_bgr, (sw, sh))
        gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[:2, :] = cv2.GC_BGD
        gc_mask[:, :2] = cv2.GC_BGD
        gc_mask[:, -2:] = cv2.GC_BGD

        seg_prob = _infer_pphumanseg_prob(img_bgr)
        if seg_prob is not None:
            prob_small = cv2.resize(seg_prob, (sw, sh), interpolation=cv2.INTER_LINEAR)
            if pose_mask is not None and pose_mask.shape[:2] == (h, w):
                pm_small = cv2.resize(pose_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
                prob_small = np.maximum(prob_small, pm_small.astype(np.float32) * 0.70)
            gc_mask[prob_small < 0.08] = cv2.GC_BGD
            gc_mask[(prob_small >= 0.08) & (prob_small < 0.38)] = cv2.GC_PR_BGD
            gc_mask[(prob_small >= 0.38) & (prob_small < 0.85)] = cv2.GC_PR_FGD
            gc_mask[prob_small >= 0.85] = cv2.GC_FGD
        elif mesh_mask is not None:
            mm = cv2.resize(mesh_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
            eroded = cv2.erode(mm.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=2) > 0
            dilated = cv2.dilate(mm.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=2) > 0
            gc_mask[~dilated] = cv2.GC_PR_BGD
            gc_mask[mm] = cv2.GC_PR_FGD
            gc_mask[eroded] = cv2.GC_FGD
        else:
            gc_mask[int(sh * 0.04):sh, int(sw * 0.12):int(sw * 0.88)] = cv2.GC_PR_FGD
            gc_mask[int(sh * 0.12):int(sh * 0.85), int(sw * 0.30):int(sw * 0.70)] = cv2.GC_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            # Ensure both BG and FG seeds exist so GrabCut never raises on edge-to-edge portraits
            if not np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
                gc_mask[:2, :] = cv2.GC_BGD
            if not np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)):
                gc_mask[sh // 4 : (3 * sh) // 4, sw // 3 : (2 * sw) // 3] = cv2.GC_FGD

            cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
            fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            fg = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_NEAREST)
        except Exception:
            fg = np.full((h, w), 255, dtype=np.uint8)

    # Morphological refinement & largest component retention (preserves hands/feet, removes stray specks)
    k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_clean)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        if len(areas) > 0:
            max_area = areas.max()
            clean = np.zeros_like(fg)
            for idx in range(1, num):
                if stats[idx, cv2.CC_STAT_AREA] >= max_area * 0.20:
                    clean[labels == idx] = 255
            fg = clean
    return fg


def extract_subject_mask_with_status(
    photo_bytes: bytes,
    pose_mask: Optional[np.ndarray] = None,
    image_type: Optional[str] = None,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Returns foreground mask along with segmentation status, method diagnostics,
    and background leakage / subject isolation checks.
    """
    empty_diag = {
        "status": "unavailable",
        "method": "none",
        "foreground_ratio": 0.0,
        "subject_isolated": False,
        "background_leakage": False,
        "warning": "Foreground segmentation could not be completed for this image.",
    }
    try:
        nparr = np.frombuffer(photo_bytes, np.uint8)
        raw = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None, empty_diag

        if raw.ndim == 3 and raw.shape[2] == 4:
            bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
            bgra = raw
        elif raw.ndim == 2:
            bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            bgra = None
        else:
            bgr = raw
            bgra = None

        method = "grabcut"
        if bgra is not None and bgra.shape[2] == 4 and bgra[:, :, 3].min() < 245 and bgra[:, :, 3].max() > 30:
            method = "rgba_alpha"
        else:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            border_lab = np.vstack([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])
            border_med = np.median(border_lab, axis=0)
            dist_lab = np.linalg.norm(lab - border_med, axis=2)
            border_dist = np.concatenate([dist_lab[0, :], dist_lab[-1, :], dist_lab[:, 0], dist_lab[:, -1]])
            if float(np.mean(border_dist < 22.0)) > 0.70:
                method = "studio_floodfill"
            elif _get_dnn_net("pphumanseg", "human_segmentation_pphumanseg_2023mar.onnx") is not None:
                method = "pphumanseg_grabcut"

        fg = _extract_foreground_mask(bgr, img_bgra=bgra, pose_mask=pose_mask)
        fg_ratio = float(np.mean(fg > 0)) if fg is not None else 0.0

        # Inspect spatial leakage indicators (borders, top edge, corners, and framing ratio bounds)
        background_leakage = False
        warning_msg: Optional[str] = None
        img_type_upper = str(image_type or "").upper()

        if fg is None or fg_ratio <= 0.0:
            return None, empty_diag

        top_fg = float(np.mean(fg[0, :] > 0))
        border_fg = float(np.mean(np.concatenate([fg[0, :] > 0, fg[-1, :] > 0, fg[:, 0] > 0, fg[:, -1] > 0])))
        corners_fg = float(np.mean([fg[0, 0] > 0, fg[0, -1] > 0, fg[-1, 0] > 0, fg[-1, -1] > 0]))

        pp_fg = None
        if method == "studio_floodfill":
            pp_prob = _infer_pphumanseg_prob(bgr)
            if pp_prob is not None:
                pp_fg = float(np.mean(pp_prob > 0.5))

        body_overflow = bool(img_type_upper in ("FULL_BODY", "PARTIAL_BODY") and fg_ratio > 0.55)
        excessive_fg = bool(fg_ratio > 0.80 or body_overflow)
        border_leak = bool(
            top_fg > 0.45
            or corners_fg >= 0.75
            or (border_fg > 0.60 and fg_ratio > 0.55)
            or (pp_fg is not None and (fg_ratio - pp_fg) > 0.22 and fg_ratio > 0.48)
        )

        if fg_ratio < 0.04:
            isolated = False
            status = "partial"
            warning_msg = "Detected subject foreground area is very small; framing the subject larger improves isolation."
        elif excessive_fg or border_leak:
            background_leakage = True
            isolated = False
            status = "partial"
            warning_msg = (
                "Background separation appears partial; complex or high-contrast background details "
                "may be included in the foreground mask."
            )
        else:
            isolated = True
            status = "completed"

        return fg, {
            "status": status,
            "method": method,
            "foreground_ratio": round(fg_ratio, 3),
            "subject_isolated": isolated,
            "background_leakage": background_leakage,
            "warning": warning_msg,
        }
    except Exception:
        return None, empty_diag


def extract_subject_mask(photo_bytes: bytes, pose_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Public helper returning a 0/255 foreground mask for subject-masked quality metrics."""
    mask, _ = extract_subject_mask_with_status(photo_bytes, pose_mask=pose_mask)
    return mask


def _align_crop_to_mesh(fg_mask: np.ndarray, mesh: trimesh.Trimesh) -> Tuple[int, int, int, int]:
    """Computes tight subject crop matching the neural 3D mesh's proportions while trimming floor shadows."""
    h_img, w_img = fg_mask.shape
    ys, xs = np.where(fg_mask > 0)
    if len(ys) == 0:
        return 0, 0, w_img, h_img

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    fg_h = y1 - y0

    row_widths = []
    for y in range(y0, y1):
        rxs = np.where(fg_mask[y] > 0)[0]
        row_widths.append((y, int(rxs.max() - rxs.min() + 1) if len(rxs) else 0))

    # Trim wide flat floor shadows near the bottom 15% (where width spikes > 1.45x upper body max)
    upper = [rw for y, rw in row_widths if y < y0 + int(fg_h * 0.85) and rw > 0]
    if upper:
        max_body_w = float(np.percentile(upper, 90))
        for y, rw in row_widths:
            if y >= y0 + int(fg_h * 0.85) and rw > max_body_w * 1.45:
                y1 = y
                break

    sub_ys, sub_xs = np.where(fg_mask[y0:y1] > 0)
    if len(sub_xs) == 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
    else:
        x0, x1 = int(sub_xs.min()), int(sub_xs.max()) + 1

    mesh_aspect = float(mesh.extents[0] / max(1e-5, mesh.extents[1]))
    crop_aspect = (x1 - x0) / max(1, y1 - y0)
    if crop_aspect > mesh_aspect * 1.25:
        upper_xs = np.where(fg_mask[y0:y0 + max(1, int((y1 - y0) * 0.8))] > 0)[1]
        cx = int(np.median(upper_xs)) if len(upper_xs) else (x0 + x1) // 2
        target_w = max(8, int((y1 - y0) * mesh_aspect))
        x0 = max(0, cx - target_w // 2)
        x1 = min(w_img, cx + target_w // 2)

    return x0, y0, x1, y1


def _build_dual_hemisphere_atlas(
    bgr: np.ndarray,
    fg_mask: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    style: str,
) -> Image.Image:
    """
    Creates a 1024x1024 dual-panel PBR baseColor texture atlas:
    - Left panel (512x1024): Silhouette-aligned front texture with background-halo inpainting.
    - Right panel (512x1024): Crown/hair/clothing-consistent back synthesis (prevents face-on-back artifacts).
    """
    x0, y0, x1, y1 = crop_box
    crop_bgr = bgr[y0:y1, x0:x1]
    crop_mask = fg_mask[y0:y1, x0:x1]
    crop_aspect = (x1 - x0) / max(1, y1 - y0)

    fg_bool = crop_mask > 0
    if np.any(~fg_bool) and np.any(fg_bool):
        inpaint_mask = (~fg_bool).astype(np.uint8) * 255
        clean_bgr = cv2.inpaint(crop_bgr, inpaint_mask, 5, cv2.INPAINT_TELEA)
    else:
        clean_bgr = crop_bgr

    front_rgb = cv2.cvtColor(cv2.resize(clean_bgr, (512, 1024), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_BGR2RGB)
    mask_resized = cv2.resize(crop_mask, (512, 1024), interpolation=cv2.INTER_NEAREST) > 0

    back_rgb = np.zeros_like(front_rgb)
    top_fg = front_rgb[:120][mask_resized[:120]]
    hair_color = np.median(top_fg, axis=0) if len(top_fg) > 20 else np.array([75, 55, 42])
    head_end_row = 320 if crop_aspect < 0.50 else 510

    for r in range(1024):
        row_fg_idx = np.where(mask_resized[r])[0]
        if len(row_fg_idx) < 4:
            back_rgb[r, :] = np.clip(hair_color * 0.94, 0, 255) if r < head_end_row else np.median(front_rgb[r], axis=0)
            continue
        row_px = front_rgb[r, row_fg_idx]
        if r < head_end_row:
            edge_n = max(2, len(row_px) // 6)
            outer_px = np.vstack([row_px[:edge_n], row_px[-edge_n:]])
            w_crown = 0.75 if r < int(head_end_row * 0.82) else 0.50
            row_col = np.median(outer_px, axis=0) * (1.0 - w_crown) + hair_color * w_crown
            back_rgb[r, :] = np.clip(row_col * 0.93, 0, 255)
        else:
            sampled = cv2.resize(row_px.reshape(1, -1, 3), (512, 1), interpolation=cv2.INTER_LINEAR)[0]
            smoothed = cv2.GaussianBlur(sampled.reshape(1, 512, 3), (71, 1), 0)[0]
            back_rgb[r, :] = np.clip(smoothed * 0.93, 0, 255)

    back_rgb = cv2.GaussianBlur(back_rgb, (1, 15), 0)
    atlas_img = Image.fromarray(np.hstack([front_rgb, back_rgb]).astype(np.uint8))

    if style in ("cartoon", "caricature"):
        atlas_img = ImageEnhance.Color(atlas_img).enhance(1.10)
        atlas_img = ImageEnhance.Contrast(atlas_img).enhance(1.05)

    return atlas_img


def _geom_has_uv_texture(geom: trimesh.Trimesh) -> bool:
    """Returns True when a Trimesh geometry includes matching UVs and an embedded base texture."""
    mat = getattr(getattr(geom, "visual", None), "material", None)
    has_tex = getattr(mat, "baseColorTexture", None) is not None or getattr(mat, "image", None) is not None
    uv = getattr(getattr(geom, "visual", None), "uv", None)
    return uv is not None and len(uv) == len(geom.vertices) and has_tex


def _apply_neural_texture_and_export_glb(
    mesh_path: str,
    photo_bytes: bytes,
    style: str = "stylized",
) -> Tuple[bytes, Dict[str, int]]:
    """
    Loads the subject-specific neural 3D mesh or Scene, centers/normalizes it without
    dropping sub-meshes, preserves native AI PBR textures or projects a dual-hemisphere
    silhouette-aligned PBR texture atlas, and exports binary glTF 2.0 (.glb).
    """
    loaded = trimesh.load(mesh_path)
    if isinstance(loaded, trimesh.Scene):
        geoms = [
            g for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0
        ]
        if not geoms:
            raise ValueError("Neural 3D scene contained no geometry.")

        combined = loaded.to_geometry()
        total_verts = len(combined.vertices)
        total_faces = len(combined.faces)
        if total_verts < 800 or total_faces < 1200:
            raise ValueError(
                f"Neural reconstruction mesh resolution too low ({total_verts} vertices, {total_faces} faces)."
            )

        if any(_geom_has_uv_texture(g) for g in geoms):
            sc = loaded.copy()
            bounds = sc.bounds if sc.bounds is not None else combined.bounds
            extents = sc.extents if sc.extents is not None else combined.extents
            min_b, max_b = bounds[0], bounds[1]
            center = (min_b + max_b) / 2.0
            scale = 1.8 / max(1e-5, float(max(extents)))
            sc.apply_translation(-center)
            sc.apply_scale(scale)
            glb_bytes = sc.export(file_type="glb")
            return glb_bytes, {
                "num_vertices": total_verts,
                "num_triangles": total_faces,
                "texture_mode": "ai_multiview_pbr",
            }

        mesh = combined
    else:
        mesh = loaded

    if len(mesh.vertices) < 800 or len(mesh.faces) < 1200:
        raise ValueError(
            f"Neural reconstruction mesh resolution too low ({len(mesh.vertices)} vertices, {len(mesh.faces)} faces)."
        )

    # Check if the single mesh already includes genuine UV texture visuals (e.g. TRELLIS / Hunyuan3D-2 / custom GPU)
    has_existing_uv_texture = _geom_has_uv_texture(mesh)

    # Center and normalize scale cleanly for CharacterViewer3D
    m = mesh.copy()
    min_b, max_b = m.bounds[0], m.bounds[1]
    center = (min_b + max_b) / 2.0
    m.vertices -= center
    scale = 1.8 / max(1e-5, float(max(m.extents)))
    m.vertices *= scale

    if has_existing_uv_texture:
        # Preserve native AI-generated 360° PBR texture & UVs (never overwrite with 2D photo projection!)
        glb_bytes = m.export(file_type="glb")
        return glb_bytes, {
            "num_vertices": len(m.vertices),
            "num_triangles": len(m.faces),
            "texture_mode": "ai_multiview_pbr",
        }

    # Decode original image for foreground alignment & dual-hemisphere projection
    nparr = np.frombuffer(photo_bytes, np.uint8)
    raw = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Failed to decode reference image for texture projection.")

    if raw.ndim == 3 and raw.shape[2] == 4:
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        bgra = raw
    elif raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        bgra = None
    else:
        bgr = raw
        bgra = None

    mesh_mask = _rasterize_mesh_mask(m, size=256)
    fg_mask = _extract_foreground_mask(bgr, bgra, mesh_mask=mesh_mask)
    crop_box = _align_crop_to_mesh(fg_mask, m)
    atlas_img = _build_dual_hemisphere_atlas(bgr, fg_mask, crop_box, style=style)

    # Split faces into front hemisphere and back hemisphere with unshared seam vertices & smooth normals
    v = m.vertices
    f = m.faces
    vn, fn = _compute_vertex_normals(v, f)
    min_b, max_b = m.bounds[0], m.bounds[1]
    span = np.maximum(max_b - min_b, 1e-5)

    front_face_mask = fn[:, 2] >= -0.05
    new_verts, new_norms, new_uvs, new_faces = [], [], [], []
    vert_offset = 0

    for faces_sub, is_front in ((f[front_face_mask], True), (f[~front_face_mask], False)):
        if len(faces_sub) == 0:
            continue
        unique_vi, inverse = np.unique(faces_sub.flatten(), return_inverse=True)
        pts = v[unique_vi]
        norms = vn[unique_vi]
        u_local = np.clip((pts[:, 0] - min_b[0]) / span[0], 0.01, 0.99)
        v_coord = np.clip((pts[:, 1] - min_b[1]) / span[1], 0.01, 0.99)
        u_coord = (0.01 + u_local * 0.48) if is_front else (0.51 + (1.0 - u_local) * 0.48)
        new_verts.append(pts)
        new_norms.append(norms)
        new_uvs.append(np.column_stack([u_coord, v_coord]))
        new_faces.append(inverse.reshape(-1, 3) + vert_offset)
        vert_offset += len(pts)

    V_out = np.vstack(new_verts)
    N_out = np.vstack(new_norms)
    UV_out = np.vstack(new_uvs)
    F_out = np.vstack(new_faces)

    roughness = 0.72 if style == "realistic" else 0.48 if style == "cartoon" else 0.62
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=atlas_img,
        metallicFactor=0.03,
        roughnessFactor=roughness,
    )
    tex_mesh = trimesh.Trimesh(vertices=V_out, faces=F_out, vertex_normals=N_out, process=False)
    tex_mesh.visual = trimesh.visual.texture.TextureVisuals(uv=UV_out, material=material)

    glb_bytes = tex_mesh.export(file_type="glb")
    return glb_bytes, {
        "num_vertices": len(V_out),
        "num_triangles": len(F_out),
        "texture_mode": "reference_projected_fallback",
    }


# ------------------------------------------------------------------------------
# 3. Remote GPU Neural 3D Reconstruction Dispatchers (Zero Template Fallback)
# ------------------------------------------------------------------------------
def _call_trellis_textured_3d(
    temp_img_paths: list,
    hf_token: Optional[str],
    style: str = "stylized",
) -> str:
    """
    Primary AI-Textured 3D Mascot Generator via trellis-community/TRELLIS.
    Generates complete 360-degree geometry and native AI-painted 1024x1024 PBR textures
    (preserving character likeness across front, sides, and back views).
    """
    from gradio_client import Client, handle_file

    client = Client(TRELLIS_TEXTURED_SPACE, token=hf_token)
    client.predict(api_name="/start_session")

    # Style-aware diffusion guidance
    ss_guidance = 8.0 if style in ("realistic", "caricature") else 7.5
    slat_guidance = 3.5 if style in ("cartoon", "caricature") else 3.0
    mesh_simplify = 0.94 if style == "realistic" else 0.95

    if len(temp_img_paths) > 1:
        gallery_input = [{"image": handle_file(str(p)), "caption": None} for p in temp_img_paths]
        prep_gallery = client.predict(images=gallery_input, api_name="/preprocess_images")
        multiimages_payload = []
        for item in (prep_gallery or []):
            img_info = item.get("image") if isinstance(item, dict) else item
            img_p = img_info.get("path") if isinstance(img_info, dict) else str(img_info)
            if img_p:
                multiimages_payload.append({"image": handle_file(img_p), "caption": None})
        primary_prep = multiimages_payload[0]["image"] if multiimages_payload else handle_file(str(temp_img_paths[0]))
        algo = "multidiffusion"
    else:
        prep = client.predict(image=handle_file(str(temp_img_paths[0])), api_name="/preprocess_image")
        prep_path = prep.get("path") if isinstance(prep, dict) else str(prep)
        primary_prep = handle_file(prep_path)
        multiimages_payload = []
        algo = "stochastic"

    job = client.submit(
        image=primary_prep,
        multiimages=multiimages_payload,
        seed=42,
        ss_guidance_strength=ss_guidance,
        ss_sampling_steps=12,
        slat_guidance_strength=slat_guidance,
        slat_sampling_steps=12,
        multiimage_algo=algo,
        mesh_simplify=mesh_simplify,
        texture_size=1024,
        api_name="/generate_and_extract_glb",
    )
    res = job.result(timeout=135)
    glb_info = res[2] if len(res) > 2 else res[1]
    glb_path = glb_info.get("value") if isinstance(glb_info, dict) else str(glb_info)
    if not glb_path or not os.path.exists(glb_path):
        raise RuntimeError(f"TRELLIS returned invalid GLB path: {glb_path}")
    return glb_path
def _read_bounded_3d_response_bytes(resp: Any, max_bytes: int) -> bytes:
    """Reads an HTTP response body cleanly using bounded streaming chunks."""
    iter_fn = getattr(resp, "iter_content", None)
    if callable(iter_fn):
        chunks: List[bytes] = []
        total = 0
        for chunk in iter_fn(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError(
                    f"Remote 3D worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit."
                )
            chunks.append(chunk)
        if chunks:
            return b"".join(chunks)

    raw_content = getattr(resp, "content", b"") or b""
    if len(raw_content) > max_bytes:
        raise RuntimeError(
            f"Remote 3D worker output exceeds maximum {max_bytes // (1024 * 1024)}MB limit."
        )
    return raw_content


def _extract_remote_3d_error_info(resp: Any, max_bytes: int = 64 * 1024) -> Tuple[str, str]:
    """Extracts sanitized (reason_code, detail) from a failed remote 3D HTTP response."""
    from services.config import sanitize_sensitive_text

    reason_code = ""
    detail = ""
    try:
        raw_err = _read_bounded_3d_response_bytes(resp, max_bytes)
        if raw_err:
            try:
                parsed = json.loads(raw_err.decode("utf-8", errors="replace"))
                if isinstance(parsed, dict):
                    reason_code = str(parsed.get("reason_code") or "").strip().upper()[:48]
                    detail = str(parsed.get("error") or parsed.get("detail") or parsed.get("message") or "")[:200]
            except Exception:
                detail = raw_err.decode("utf-8", errors="replace")[:160]
    except Exception:
        try:
            detail = str(getattr(resp, "text", "") or "")[:160]
        except Exception:
            detail = ""
    return sanitize_sensitive_text(reason_code), sanitize_sensitive_text(detail.strip())


def _extract_remote_3d_error(resp: Any, max_bytes: int = 64 * 1024) -> str:
    """Backward-compatible wrapper returning sanitized error text."""
    _, detail = _extract_remote_3d_error_info(resp, max_bytes=max_bytes)
    return detail


def _call_remote_custom_gpu(
    remote_url: str,
    temp_img_path: Path,
    style: str,
    extra_images: Optional[list] = None,
    category: str = "human",
    output_format: str = "glb",
    texture_size: int = 1024,
    remove_background: bool = True,
    seed: int = 42,
    worker_token: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> Optional[str]:
    """Optional hardened custom GPU server endpoint configured via REMOTE_3D_INFERENCE_URL (asteria.3d.v1)."""
    import requests
    from services.config import (
        get_3d_worker_config,
        get_env_var,
        is_free_only_mode,
        sanitize_sensitive_text,
        validate_external_worker_url,
    )

    url_ok, normalized_url, url_err = validate_external_worker_url(
        remote_url,
        env_var_name="REMOTE_3D_INFERENCE_URL",
        require_https_in_production=True,
    )
    if not url_ok:
        raise RuntimeError(url_err or "REMOTE_3D_INFERENCE_URL is invalid.")

    cfg = get_3d_worker_config()
    read_timeout = float(timeout_seconds if timeout_seconds is not None else cfg["timeout_seconds"])
    connect_timeout = min(10.0, read_timeout)

    token = (worker_token if worker_token is not None else (get_env_var("REMOTE_3D_INFERENCE_TOKEN") or "")).strip()
    headers: Dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-Asteria-Worker-Token"] = token

    primary_bytes = Path(temp_img_path).read_bytes()
    files: List[Tuple[str, Tuple[str, bytes, str]]] = [
        ("image", (Path(temp_img_path).name, primary_bytes, "image/png"))
    ]
    for idx, extra in enumerate((extra_images or [])[:3], start=1):
        if extra and len(extra) > 100:
            files.append((f"extra_image_{idx}", (f"extra_{idx}.png", extra, "image/png")))

    form_data = {
        "protocol_version": REMOTE_3D_PROTOCOL_VERSION,
        "style": str(style or "stylized"),
        "category": str(category or "human"),
        "output_format": str(output_format or "glb"),
        "texture_size": str(max(256, min(2048, int(texture_size)))),
        "remove_background": "true" if remove_background else "false",
        "seed": str(int(seed)),
    }

    resp = None
    try:
        resp = requests.post(
            normalized_url,
            headers=headers,
            files=files,
            data=form_data,
            timeout=(connect_timeout, read_timeout),
            allow_redirects=False,
            stream=True,
        )
        status = int(getattr(resp, "status_code", 0) or 0)
        headers_norm = {str(k).lower(): str(v) for k, v in (getattr(resp, "headers", None) or {}).items()}
        resp_proto = headers_norm.get("x-asteria-protocol-version", "").strip()
        if resp_proto and resp_proto != REMOTE_3D_PROTOCOL_VERSION:
            raise RuntimeError(
                f"Remote 3D worker protocol mismatch ('{resp_proto}'); expected '{REMOTE_3D_PROTOCOL_VERSION}'."
            )

        if 300 <= status < 400:
            raise RuntimeError("Remote 3D worker attempted an HTTP redirect, which is blocked for security.")
        if status in (401, 403):
            raise RuntimeError(f"Remote 3D worker rejected authentication (HTTP {status}).")
        if status == 402:
            if is_free_only_mode():
                raise RuntimeError("Remote 3D worker reported payment required (blocked under FREE_ONLY_MODE=true).")
            raise RuntimeError("Remote 3D worker reported payment required (HTTP 402).")
        if status == 429:
            reason_code, detail = _extract_remote_3d_error_info(resp)
            is_busy = reason_code == "WORKER_BUSY" or ("busy" in detail.lower() and "quota" not in detail.lower())
            code_tag = "WORKER_BUSY" if is_busy else (reason_code or "RATE_LIMITED")
            msg = f"Remote 3D worker busy [{code_tag}]" if is_busy else f"Remote 3D worker rate-limited [{code_tag}]"
            if detail:
                msg = f"{msg}: {detail}"
            raise RuntimeError(msg)
        if status >= 400 or status < 200:
            reason_code, detail = _extract_remote_3d_error_info(resp)
            tag = f"{status}/{reason_code}" if reason_code else f"{status}"
            msg = f"Remote 3D worker failed (HTTP {tag})"
            if detail:
                msg = f"{msg}: {detail}"
            raise RuntimeError(msg)

        raw_bytes = _read_bounded_3d_response_bytes(resp, MAX_REMOTE_3D_OUTPUT_BYTES)
        if not raw_bytes:
            raise RuntimeError("Remote 3D worker returned an empty response body.")

        ctype = headers_norm.get("content-type", "").lower()

        if "application/json" in ctype or (not raw_bytes.startswith(b"glTF") and raw_bytes.lstrip().startswith(b"{")):
            try:
                payload = json.loads(raw_bytes.decode("utf-8"))
            except Exception as jexc:
                raise RuntimeError(f"Remote 3D worker returned invalid JSON response: {jexc}") from jexc

            if not isinstance(payload, dict):
                raise RuntimeError("Remote 3D worker JSON response must be an object.")
            if payload.get("success") is False:
                reason = sanitize_sensitive_text(str(payload.get("reason_code") or "").strip().upper())
                err_txt = sanitize_sensitive_text(
                    str(payload.get("error") or payload.get("detail") or "Remote 3D worker reported failure.")[:200]
                )
                raise RuntimeError(f"[{reason}] {err_txt}".strip() if reason else err_txt)

            b64_val = payload.get("glb_base64")
            if not isinstance(b64_val, str) or not b64_val.strip():
                raise RuntimeError("Remote 3D worker JSON response missing 'glb_base64'.")
            if "base64," in b64_val:
                b64_val = b64_val.split("base64,", 1)[1]
            try:
                raw_bytes = base64.b64decode(b64_val.strip(), validate=True)
            except Exception as bexc:
                raise RuntimeError("Remote 3D worker returned malformed base64 GLB payload.") from bexc
            if not raw_bytes:
                raise RuntimeError("Remote 3D worker decoded GLB payload is empty.")
            if len(raw_bytes) > MAX_REMOTE_3D_OUTPUT_BYTES:
                raise RuntimeError(
                    f"Remote 3D worker decoded GLB exceeds maximum {MAX_REMOTE_3D_OUTPUT_BYTES // (1024 * 1024)}MB limit."
                )

        out_glb = temp_img_path.with_suffix(".remote.glb")
        with open(out_glb, "wb") as f:
            f.write(raw_bytes)
        return str(out_glb)

    except RuntimeError:
        raise
    except requests.Timeout as texc:
        raise RuntimeError(f"Remote 3D worker timed out after {int(read_timeout)}s.") from texc
    except requests.ConnectionError as cexc:
        raise RuntimeError("Remote 3D worker is offline or unreachable.") from cexc
    except Exception as exc:
        raise RuntimeError(sanitize_sensitive_text(f"Remote 3D request failed: {exc}")) from exc
    finally:
        close_fn = getattr(resp, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _call_frogleo_neural_3d(temp_img_path: Path, hf_token: Optional[str], style: str) -> str:
    """Calls dedicated quota-free Hunyuan3D neural shape inference (frogleo/Image-to-3D)."""
    from gradio_client import Client, handle_file

    steps = 8 if style in ("realistic", "stylized") else 7
    target_faces = 14000 if style == "realistic" else 12000

    client = Client(DEDICATED_NEURAL_SPACE, token=hf_token)
    job = client.submit(
        image=handle_file(str(temp_img_path)),
        steps=steps,
        guidance_scale=5.5,
        seed=1234,
        octree_resolution=256,
        num_chunks=8000,
        target_face_num=target_faces,
        randomize_seed=False,
        api_name="/gen_shape",
    )
    res = job.result(timeout=95)
    mesh_info = res[1]
    mesh_path = mesh_info.get("value") if isinstance(mesh_info, dict) else str(mesh_info)
    if not mesh_path or not os.path.exists(mesh_path):
        raise RuntimeError(f"Remote neural worker returned invalid mesh path: {mesh_path}")
    return mesh_path


def _call_hunyuan2_neural_3d(temp_img_path: Path, hf_token: Optional[str], character_name: str, style: str) -> str:
    """Secondary remote GPU neural reconstruction via Tencent/Hunyuan3D-2."""
    from gradio_client import Client, handle_file

    client = Client(SECONDARY_NEURAL_SPACE, token=hf_token)
    job = client.submit(
        caption=f"{character_name} {style} 3D character",
        image=handle_file(str(temp_img_path)),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=20,
        guidance_scale=5.0,
        seed=1234,
        octree_resolution=192,
        check_box_rembg=True,
        num_chunks=4000,
        randomize_seed=False,
        api_name="/shape_generation",
    )
    res = job.result(timeout=75)
    mesh_info = res[0]
    mesh_path = mesh_info.get("value") if isinstance(mesh_info, dict) else str(mesh_info)
    if not mesh_path or not os.path.exists(mesh_path):
        raise RuntimeError(f"Secondary neural worker returned invalid mesh path: {mesh_path}")
    return mesh_path


def _is_temp_artifact_path(candidate: Path, uploads_dir: Path) -> bool:
    """Returns True only when candidate resides inside ASTERIA's UPLOADS_DIR or OS temp directory."""
    try:
        resolved = candidate.resolve()
        temp_roots = [uploads_dir.resolve(), Path(tempfile.gettempdir()).resolve()]
        return any(resolved.is_relative_to(root) for root in temp_roots)
    except Exception:
        return False


def reconstruct_neural_3d(
    photo_bytes: bytes,
    character_name: str,
    style: str = "stylized",
    extra_images: Optional[list] = None,
    category: str = "human",
    usage_context: Optional[Dict[str, Any]] = None,
) -> Tuple[bytes, str, Dict[str, Any]]:
    """
    Executes true image-to-3D neural reconstruction using the uploaded photo(s) as reference.
    Tier 0: Eligible free / free-credit remote GPU workers (REMOTE_3D_INFERENCE_URL first, then
            configured secondary workers) with health preflight & circuit-breaker protection.
            Paid GPU workers are strictly blocked in Phase 4.2E.2.
    Tier 1: TRELLIS (true 360-degree AI-generated PBR textured 3D character mesh).
    Tier 2: Dedicated Hunyuan3D neural shape + silhouette-aligned texture fallback.
    Tier 3: Secondary Hunyuan3D-2 HF fallback (requires HF_TOKEN).
    Raises RuntimeError if no neural GPU provider succeeds (never substitutes a template mesh).
    """
    if not photo_bytes or len(photo_bytes) < 100:
        raise ValueError("Valid photograph bytes are required for 3D neural reconstruction.")

    from services.config import sanitize_sensitive_text
    from services.gpu_orchestrator import (
        BILLING_TIER_PAID,
        build_default_gpu_registry,
        classify_worker_failure,
        get_gpu_router_state,
        resolve_provider_token,
    )
    from services.storage_service import UPLOADS_DIR, record_gpu_usage

    hf_token = os.getenv("HF_TOKEN")
    registry = build_default_gpu_registry()
    router = get_gpu_router_state()
    thread_ctx = getattr(_USAGE_CONTEXT_LOCAL, "ctx", None)
    u_ctx = usage_context if isinstance(usage_context, dict) else (thread_ctx if isinstance(thread_ctx, dict) else {})

    temp_dir = Path(UPLOADS_DIR)
    temp_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)

    all_image_bytes = [photo_bytes] + [b for b in (extra_images or []) if b and len(b) > 100]
    temp_img_paths = []
    for idx, img_b in enumerate(all_image_bytes[:4]):
        p = temp_dir / f"neural_input_{ts}_{idx}.png"
        Image.open(io.BytesIO(img_b)).save(p, format="PNG")
        temp_img_paths.append(p)
    temp_img_path = temp_img_paths[0]

    mesh_path: Optional[str] = None
    gradio_temp_meshes: List[Path] = []
    engine_used = "neural_trellis_pbr"
    errors: List[str] = []
    selected_provider_id = "unknown"
    selected_billing_tier = "free"
    selected_model_backend = "trellis"
    selected_cost_usd: Optional[float] = 0.0
    job_started_at = time.monotonic()

    try:
        # Provider Tier 0: Configured custom remote GPU workers (strictly free / free_credit only)
        custom_workers = [
            p for p in registry.list_providers()
            if p.provider_type != "hf_zerogpu" and p.configured
        ]
        for worker in custom_workers:
            if worker.billing_tier == BILLING_TIER_PAID or worker.requires_explicit_approval:
                errors.append(f"{worker.provider_id}: Paid GPU execution disabled.")
                continue

            if not worker.url_valid:
                err_txt = sanitize_sensitive_text(worker.url_error or "Worker URL is invalid.")
                errors.append(f"Custom GPU bridge ({worker.provider_id}): {err_txt}")
                logger.warning("Custom GPU worker %s skipped: %s", worker.provider_id, err_txt)
                continue

            preflight = router.preflight_check_worker(worker)
            if not preflight.eligible:
                skip_msg = sanitize_sensitive_text(f"{preflight.reason_code}: {preflight.reason}")
                errors.append(f"Custom GPU bridge ({worker.provider_id}): {skip_msg}")
                logger.info("Skipping custom GPU worker %s (%s)", worker.provider_id, skip_msg)
                continue

            preflight_caps = preflight.capabilities if isinstance(preflight.capabilities, dict) else {}
            worker_model = str(
                preflight_caps.get("model_backend")
                or (worker.supported_models[0] if worker.supported_models else "trellis")
            )
            worker_token = resolve_provider_token(worker)

            attempt = 0
            while attempt < 2 and not mesh_path:
                attempt += 1
                attempt_start = time.monotonic()
                try:
                    logger.info("Dispatching to remote GPU worker '%s' (attempt %d)...", worker.provider_id, attempt)
                    mesh_path = _call_remote_custom_gpu(
                        worker.endpoint_url,
                        temp_img_path,
                        style,
                        extra_images=all_image_bytes[1:4],
                        category=category,
                        worker_token=worker_token,
                        timeout_seconds=worker.timeout_seconds,
                    )
                    router.record_success(worker.provider_id, capabilities=preflight_caps or None)
                    engine_used = "remote_custom_gpu"
                    selected_provider_id = worker.provider_id
                    selected_billing_tier = worker.billing_tier
                    selected_model_backend = worker_model
                    selected_cost_usd = 0.0 if worker.billing_tier == "free" else None
                    break
                except Exception as exc:
                    safe_exc = sanitize_sensitive_text(str(exc))
                    failure_kind, retryable, is_busy, _ = classify_worker_failure(safe_exc)
                    router.record_failure(
                        worker.provider_id,
                        failure_kind=failure_kind,
                        error_msg=safe_exc,
                        billing_tier=worker.billing_tier,
                    )
                    record_gpu_usage(
                        {
                            "job_id": u_ctx.get("job_id"),
                            "user_id": u_ctx.get("user_id"),
                            "provider_id": worker.provider_id,
                            "billing_tier": worker.billing_tier,
                            "model_backend": worker_model,
                            "duration_seconds": time.monotonic() - attempt_start,
                            "estimated_cost_usd": 0.0 if worker.billing_tier == "free" else None,
                            "outcome": f"failed:{failure_kind}",
                        }
                    )
                    errors.append(f"Custom GPU bridge ({worker.provider_id}): {safe_exc}")
                    logger.warning("Custom GPU worker %s failed [%s]: %s", worker.provider_id, failure_kind, safe_exc)
                    if is_busy or not retryable:
                        break

            if mesh_path:
                break

        # Provider 1: Native 360° AI-Textured 3D Mascot Generator (trellis-community/TRELLIS)
        if not mesh_path:
            try:
                logger.info(f"Dispatching 360° textured 3D mascot reconstruction to {TRELLIS_TEXTURED_SPACE}...")
                mesh_path = _call_trellis_textured_3d(temp_img_paths, hf_token, style)
                if mesh_path:
                    gradio_temp_meshes.append(Path(mesh_path))
                engine_used = "neural_trellis_360_pbr"
                selected_provider_id = "hf_zerogpu_trellis"
                selected_billing_tier = "free"
                selected_model_backend = "trellis"
                selected_cost_usd = 0.0
            except Exception as exc:
                safe_exc = sanitize_sensitive_text(str(exc))
                errors.append(f"{TRELLIS_TEXTURED_SPACE}: {safe_exc}")
                logger.warning(f"TRELLIS 360° textured reconstruction unavailable: {safe_exc}")

        # Provider 2: Dedicated quota-free neural shape reconstruction (frogleo/Image-to-3D)
        if not mesh_path:
            try:
                logger.info(f"Dispatching neural 3D shape reconstruction to {DEDICATED_NEURAL_SPACE}...")
                mesh_path = _call_frogleo_neural_3d(temp_img_path, hf_token, style)
                if mesh_path:
                    gradio_temp_meshes.append(Path(mesh_path))
                engine_used = "neural_hunyuan3d_dedicated"
                selected_provider_id = "hf_zerogpu_frogleo"
                selected_billing_tier = "free"
                selected_model_backend = "hunyuan3d"
                selected_cost_usd = 0.0
            except Exception as exc:
                safe_exc = sanitize_sensitive_text(str(exc))
                errors.append(f"{DEDICATED_NEURAL_SPACE}: {safe_exc}")
                logger.warning(f"Dedicated neural reconstruction failed: {safe_exc}")

        # Provider 3: Secondary neural fallback (Tencent/Hunyuan3D-2)
        if not mesh_path and hf_token:
            try:
                logger.info(f"Attempting secondary neural reconstruction on {SECONDARY_NEURAL_SPACE}...")
                mesh_path = _call_hunyuan2_neural_3d(temp_img_path, hf_token, character_name, style)
                if mesh_path:
                    gradio_temp_meshes.append(Path(mesh_path))
                engine_used = "neural_hunyuan3d_v2"
                selected_provider_id = "hf_zerogpu_hunyuan2"
                selected_billing_tier = "free"
                selected_model_backend = "hunyuan3d"
                selected_cost_usd = 0.0
            except Exception as exc:
                safe_exc = sanitize_sensitive_text(str(exc))
                errors.append(f"{SECONDARY_NEURAL_SPACE}: {safe_exc}")
                logger.warning(f"Secondary neural reconstruction failed: {safe_exc}")

        if not mesh_path or not os.path.exists(mesh_path):
            detail = sanitize_sensitive_text("; ".join(errors)) if errors else "No remote neural GPU worker responded."
            record_gpu_usage(
                {
                    "job_id": u_ctx.get("job_id"),
                    "user_id": u_ctx.get("user_id"),
                    "provider_id": "none",
                    "billing_tier": "free",
                    "model_backend": selected_model_backend,
                    "duration_seconds": time.monotonic() - job_started_at,
                    "estimated_cost_usd": 0.0,
                    "outcome": "failed",
                }
            )
            raise RuntimeError(
                f"Neural 3D reconstruction failed — refusing to substitute a generic template mesh. ({detail})"
            )

        logger.info(f"Neural 3D asset acquired via {engine_used} ({os.path.getsize(mesh_path)} bytes). Exporting GLB...")
        glb_bytes, mesh_stats = _apply_neural_texture_and_export_glb(mesh_path, photo_bytes, style=style)
        elapsed_s = time.monotonic() - job_started_at
        record_gpu_usage(
            {
                "job_id": u_ctx.get("job_id"),
                "user_id": u_ctx.get("user_id"),
                "provider_id": selected_provider_id,
                "billing_tier": selected_billing_tier,
                "model_backend": selected_model_backend,
                "duration_seconds": elapsed_s,
                "estimated_cost_usd": selected_cost_usd,
                "outcome": "completed",
            }
        )
        mesh_stats["provider_id"] = selected_provider_id
        mesh_stats["billing_tier"] = selected_billing_tier
        mesh_stats["model_backend"] = selected_model_backend
        mesh_stats["gpu_duration_seconds"] = round(elapsed_s, 3)
        mesh_stats["estimated_cost_usd"] = selected_cost_usd
        return glb_bytes, engine_used, mesh_stats

    finally:
        cleanup_targets = list(temp_img_paths) + [temp_img_path.with_suffix(".remote.glb")]
        for gp in gradio_temp_meshes:
            if _is_temp_artifact_path(gp, temp_dir):
                cleanup_targets.append(gp)
        for cleanup_path in cleanup_targets:
            try:
                if cleanup_path.exists():
                    cleanup_path.unlink()
            except Exception:
                pass


# ------------------------------------------------------------------------------
# 4. Master Universal Neural 3D Generation Entry Point
# ------------------------------------------------------------------------------
def generate_character_3d(
    character_name: str,
    photo_bytes: bytes,
    style: str = "stylized",
    category_override: Optional[str] = None,
    extra_images: Optional[list] = None,
    usage_context: Optional[Dict[str, Any]] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """
    Executes the True Image-to-Mascot 3D Generation Pipeline:
    1. Analyzes uploaded image & detects subject category.
    2. Generates a genuine 360° AI-textured 3D mascot (TRELLIS) or neural shape mesh (zero templates).
    3. Strictly validates GLB binary structure, vertex/triangle density, PBR textures, and 3D depth.
    """
    if not photo_bytes or len(photo_bytes) < 100:
        raise ValueError("Reference image is missing or empty. Please upload a valid photograph or illustration.")

    subject_info = analyze_subject(photo_bytes)
    category = category_override or subject_info["category"]
    is_fullbody = subject_info["is_fullbody"]

    logger.info(
        f"Reconstructing 3D character '{character_name}' "
        f"(Category: {category}, Style: {style}, Views: {1 + len(extra_images or [])})"
    )

    glb_bytes, engine_used, mesh_stats = reconstruct_neural_3d(
        photo_bytes=photo_bytes,
        character_name=character_name,
        style=style,
        extra_images=extra_images,
        category=category,
        usage_context=usage_context,
    )

    # Strict geometric and volumetric validation
    from services.universal_3d_engine import validate_glb_geometry
    validate_glb_geometry(glb_bytes)

    diagnostics = {
        "character_name": character_name,
        "style": style,
        "category": category,
        "category_display": subject_info["category_display"],
        "is_fullbody": is_fullbody,
        "engine_used": engine_used,
        "provider_id": mesh_stats.get("provider_id"),
        "billing_tier": mesh_stats.get("billing_tier"),
        "model_backend": mesh_stats.get("model_backend"),
        "texture_mode": mesh_stats.get("texture_mode", "ai_multiview_pbr"),
        "num_vertices": mesh_stats["num_vertices"],
        "num_triangles": mesh_stats["num_triangles"],
        "file_size_bytes": len(glb_bytes),
        "dominant_palette": subject_info["dominant_palette"],
    }

    return glb_bytes, diagnostics

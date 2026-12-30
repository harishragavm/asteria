"""
ASTERIA — Phase 2: Image Intelligence & Validation Service
Performs decoded-pixel image quality analysis, face/landmark inspection,
and pose-based portrait/full-body classification before 3D mascot synthesis.
"""

import io
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

SUPPORTED_FORMATS = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

# Configurable image quality thresholds (Phase 2)
QUALITY_THRESHOLDS: Dict[str, Any] = {
    "min_file_size_bytes": 5 * 1024,          # 5 KB
    "max_file_size_bytes": 15 * 1024 * 1024,  # 15 MB
    "min_width": 256,
    "min_height": 256,
    "recommended_width": 512,
    "recommended_height": 512,
    "blur_laplacian_min": 42.0,               # Below -> blurry
    "blur_laplacian_good": 110.0,             # Above -> crisp
    "underexposed_luma_max": 55.0,            # Mean V < 55 -> too dark
    "overexposed_luma_min": 205.0,            # Subject/face mean V > 205 -> blown out
    "overexposed_clipped_ratio": 0.40,        # >40% of subject pixels near 242+
    "low_contrast_std_min": 18.0,             # Subject luma std < 18 -> flat/washed
    "low_contrast_range_min": 45.0,           # p95 - p5 < 45 -> low contrast
}

# Preserve backward-compatible module constants
MAX_FILE_SIZE_BYTES = QUALITY_THRESHOLDS["max_file_size_bytes"]
MIN_RESOLUTION = (QUALITY_THRESHOLDS["min_width"], QUALITY_THRESHOLDS["min_height"])
RECOMMENDED_RESOLUTION = (QUALITY_THRESHOLDS["recommended_width"], QUALITY_THRESHOLDS["recommended_height"])


def get_image_dimensions(data: bytes) -> Tuple[int, int, str]:
    """Extract accurate image width, height and MIME format using Pillow."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            fmt = (im.format or "").upper()
            mime_map = {
                "JPEG": "image/jpeg",
                "JPG": "image/jpeg",
                "PNG": "image/png",
                "WEBP": "image/webp",
            }
            detected = mime_map.get(fmt, f"image/{fmt.lower()}" if fmt else "application/octet-stream")
            return int(w), int(h), detected
    except Exception:
        return 0, 0, "application/octet-stream"


def _decode_bgr_for_analysis(file_bytes: bytes) -> Tuple[Optional[np.ndarray], bool]:
    """Decodes uploaded bytes via Pillow integrity verification + OpenCV into BGR and reports alpha presence."""
    alpha_mask: Optional[np.ndarray] = None
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_im:
            pil_im.load()
            has_alpha = pil_im.mode in ("RGBA", "LA", "PA")
            if has_alpha:
                rgba = pil_im.convert("RGBA")
                arr = np.array(rgba)
                alpha_mask = (arr[:, :, 3] > 16).astype(np.uint8)
                rgb = arr[:, :, :3]
            else:
                rgb = np.array(pil_im.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr, has_alpha
    except Exception:
        return None, False


def _extract_alpha_mask(file_bytes: bytes) -> Optional[np.ndarray]:
    """Extracts a foreground mask from non-transparent pixels when an image has an alpha channel."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_im:
            if pil_im.mode not in ("RGBA", "LA", "PA"):
                return None
            rgba = pil_im.convert("RGBA")
            arr = np.array(rgba)
            return (arr[:, :, 3] > 16).astype(np.uint8)
    except Exception:
        return None


def _extract_dominant_hex_palette(bgr: np.ndarray, mask: Optional[np.ndarray] = None, max_colors: int = 3) -> List[str]:
    """Extracts a lightweight dominant hex color palette from the subject without GPU/ML models."""
    try:
        small = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
        pixels = small.reshape(-1, 3)
        if mask is not None:
            m_small = cv2.resize(mask, (48, 48), interpolation=cv2.INTER_NEAREST).reshape(-1)
            fg = pixels[m_small > 0]
            if fg.size >= 15:
                pixels = fg
        if pixels.size == 0:
            return []
        med = np.median(pixels, axis=0).astype(int)
        b, g, r = int(med[0]), int(med[1]), int(med[2])
        return [f"#{r:02X}{g:02X}{b:02X}"][:max_colors]
    except Exception:
        return []


def _compute_sharpness_metrics(
    bgr: np.ndarray,
    face_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[int, bool, float]:
    """
    Computes Laplacian variance sharpness score on normalized resolution.
    Prioritizes face ROI / central subject ROI so DSLR bokeh backgrounds are not penalized.
    """
    h, w = bgr.shape[:2]
    scale = 512.0 / max(1, max(h, w))
    if scale < 1.0:
        work = cv2.resize(bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = bgr
        scale = 1.0

    wh, ww = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    lap_global = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    center_roi = gray[int(wh * 0.15):int(wh * 0.80), int(ww * 0.20):int(ww * 0.80)]
    lap_center = float(cv2.Laplacian(center_roi, cv2.CV_64F).var()) if center_roi.size > 100 else lap_global

    lap_face = 0.0
    if face_box is not None:
        fx, fy, fw, fh = [int(v * scale) for v in face_box]
        fx0, fy0 = max(0, fx), max(0, fy)
        fx1, fy1 = min(ww, fx + max(8, fw)), min(wh, fy + max(8, fh))
        if fx1 > fx0 + 8 and fy1 > fy0 + 8:
            face_roi = gray[fy0:fy1, fx0:fx1]
            lap_face = float(cv2.Laplacian(face_roi, cv2.CV_64F).var())

    effective_lap = max(lap_global, lap_center, lap_face)
    is_blurry = bool(effective_lap < QUALITY_THRESHOLDS["blur_laplacian_min"])

    # Smooth 0-100 score
    if effective_lap <= 10.0:
        score = int(max(5, effective_lap * 2))
    elif effective_lap < QUALITY_THRESHOLDS["blur_laplacian_min"]:
        score = int(20 + 28 * (effective_lap - 10.0) / max(1.0, QUALITY_THRESHOLDS["blur_laplacian_min"] - 10.0))
    else:
        score = int(min(100, 50 + 50 * min(1.0, (effective_lap - QUALITY_THRESHOLDS["blur_laplacian_min"]) / 140.0)))

    return score, is_blurry, round(effective_lap, 2)


def _compute_exposure_and_contrast(
    bgr: np.ndarray,
    subject_mask: Optional[np.ndarray] = None,
    face_box: Optional[Tuple[int, int, int, int]] = None,
    stylized_character: bool = False,
) -> Dict[str, Any]:
    """
    Computes brightness and contrast from decoded HSV luminance (V-channel),
    focusing on the foreground subject / face region so white studio backdrops
    never trigger false overexposure alerts.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v_chan = hsv[:, :, 2].astype(np.float32)

    if subject_mask is not None and subject_mask.shape[:2] == (h, w):
        fg_pixels = v_chan[subject_mask > 0]
    else:
        fg_pixels = np.array([], dtype=np.float32)

    if fg_pixels.size >= (h * w * 0.05):
        vals = fg_pixels
    else:
        vals = v_chan[int(h * 0.12):int(h * 0.88), int(w * 0.15):int(w * 0.85)].ravel()

    mean_luma = float(np.mean(vals))
    std_luma = float(np.std(vals))
    p5, p95 = np.percentile(vals, [5, 95])
    dyn_range = float(p95 - p5)
    clipped_white = float(np.mean(vals > 240.0))
    clipped_black = float(np.mean(vals < 16.0))

    # Also check primary face ROI if detected (catches washed-out overexposed faces reliably)
    face_luma = mean_luma
    face_clipped_white = clipped_white
    if face_box is not None:
        fx, fy, fw, fh = face_box
        f_vals = v_chan[max(0, fy):min(h, fy + max(4, fh)), max(0, fx):min(w, fx + max(4, fw))]
        if f_vals.size > 16:
            face_luma = float(np.mean(f_vals))
            face_clipped_white = float(np.mean(f_vals > 240.0))

    is_underexposed = bool(
        mean_luma < QUALITY_THRESHOLDS["underexposed_luma_max"]
        or face_luma < QUALITY_THRESHOLDS["underexposed_luma_max"]
        or (p95 < 75.0 and clipped_black > 0.50)
    )
    if stylized_character:
        # AI anime/cartoon/3D renders commonly use bright stylized skin tones & highlights
        # against clean studio backdrops; only reject when foreground tonal range is washed out.
        is_overexposed = bool(
            mean_luma > 240.0
            or (clipped_white > 0.65 and std_luma < 32.0)
        )
    else:
        is_overexposed = bool(
            mean_luma > QUALITY_THRESHOLDS["overexposed_luma_min"]
            or face_luma > QUALITY_THRESHOLDS["overexposed_luma_min"]
            or (max(clipped_white, face_clipped_white) > QUALITY_THRESHOLDS["overexposed_clipped_ratio"] and std_luma < 42.0)
        )
    is_low_contrast = bool(
        std_luma < QUALITY_THRESHOLDS["low_contrast_std_min"]
        or dyn_range < QUALITY_THRESHOLDS["low_contrast_range_min"]
    )

    # Brightness score peaks around balanced mid-tone luma (~125-150)
    if is_underexposed:
        brightness_score = int(max(10, (mean_luma / QUALITY_THRESHOLDS["underexposed_luma_max"]) * 45))
    elif is_overexposed:
        brightness_score = int(max(15, 45 - max(0.0, mean_luma - QUALITY_THRESHOLDS["overexposed_luma_min"])))
    else:
        dist_from_ideal = abs(mean_luma - 135.0) / 95.0
        brightness_score = int(max(55, min(100, 100 - dist_from_ideal * 35)))

    # Contrast score from std + dynamic range
    contrast_raw = (std_luma / 55.0) * 50.0 + (dyn_range / 180.0) * 50.0
    contrast_score = int(max(10, min(100, contrast_raw)))

    return {
        "brightness_score": brightness_score,
        "contrast_score": contrast_score,
        "is_underexposed": is_underexposed,
        "is_overexposed": is_overexposed,
        "is_low_contrast": is_low_contrast,
        "mean_luma": round(mean_luma, 1),
        "std_luma": round(std_luma, 1),
    }


def analyze_image_quality(
    file_bytes: bytes,
    filename: str,
    mime_type: str = "image/jpeg",
    upload_mode: str = "photo",
) -> Dict[str, Any]:
    """
    Phase 2 & Phase 4.1 Image Intelligence pipeline:
    - Decoded pixel quality analysis (resolution, blur, exposure, contrast)
    - CNN + landmark face inspection (presence, multiplicity, orientation, cropping)
    - MediaPipe BlazePose ONNX framing classification (portrait, full_body, partial_body, unknown)
    - Stylized AI character silhouette awareness (anime/cartoon/3D renders for direct 3D mode)
    - Subject segmentation mask refinement
    Returns unified schema plus backward-compatible keys for studioService & CharacterCreatorModal.
    """
    issues: List[str] = []
    warnings: List[str] = []

    size_bytes = len(file_bytes)
    if size_bytes > QUALITY_THRESHOLDS["max_file_size_bytes"]:
        issues.append(f"File size ({size_bytes / (1024 * 1024):.1f}MB) exceeds 15MB limit.")
    elif size_bytes < QUALITY_THRESHOLDS["min_file_size_bytes"]:
        issues.append("File is corrupt or too small (< 5KB).")

    declared_mime = (mime_type or "").split(";")[0].strip().lower()
    if declared_mime and declared_mime not in SUPPORTED_FORMATS:
        issues.append(f"Unsupported MIME type ({declared_mime}). Please upload JPG, JPEG, PNG, or WebP.")

    width, height, detected_format = get_image_dimensions(file_bytes)
    bgr, has_alpha = _decode_bgr_for_analysis(file_bytes)

    if detected_format not in SUPPORTED_FORMATS:
        issues.append(f"Unsupported image format ({detected_format}). Please upload JPG, JPEG, PNG, or WebP.")

    if bgr is None or width <= 0 or height <= 0:
        if not issues:
            issues.append("Unable to decode image file. Please upload a valid JPG, PNG, or WebP photograph.")
        return {
            "valid": False,
            "is_valid": False,
            "image_type": "UNKNOWN",
            "dimensions": {"width": 0, "height": 0},
            "width": 0,
            "height": 0,
            "file_size": size_bytes,
            "file_size_bytes": size_bytes,
            "mime_type": detected_format,
            "filename": filename,
            "quality_score": 0,
            "face_analysis": {
                "face_detected": False,
                "multiple_faces": False,
                "face_count": 0,
                "landmarks_available": False,
                "head_orientation": "unknown",
                "face_size_ratio": 0.0,
                "face_position": "unknown",
                "partially_visible": False,
                "face_too_small": False,
                "face_cropped": False,
            },
            "body_analysis": {
                "classification": "UNKNOWN",
                "head_visible": False,
                "shoulders_visible": False,
                "torso_visible": False,
                "hips_visible": False,
                "knees_visible": False,
                "ankles_visible": False,
                "legs_visible": False,
                "pose_confidence": 0.0,
            },
            "segmentation_analysis": {
                "status": "unavailable",
                "method": "none",
                "foreground_ratio": 0.0,
                "subject_isolated": False,
                "background_leakage": False,
                "warning": None,
            },
            "quality_analysis": {
                "sharpness_score": 0,
                "brightness_score": 0,
                "contrast_score": 0,
                "is_blurry": False,
                "is_overexposed": False,
                "is_underexposed": False,
                "is_low_contrast": False,
                "quality_status": "poor",
                "validation_messages": issues,
            },
            "issues": issues,
            "warnings": warnings,
            "recommendation": "Invalid image file. Please upload a valid JPG, PNG, or WebP photograph.",
            "feedback_summary": "Invalid image file.",
        }

    # Resolution checks
    if width < QUALITY_THRESHOLDS["min_width"] or height < QUALITY_THRESHOLDS["min_height"]:
        issues.append(
            f"Resolution {width}x{height} is too low. Minimum required is "
            f"{QUALITY_THRESHOLDS['min_width']}x{QUALITY_THRESHOLDS['min_height']}."
        )
    elif width < QUALITY_THRESHOLDS["recommended_width"] or height < QUALITY_THRESHOLDS["recommended_height"]:
        warnings.append(
            f"Resolution {width}x{height} is acceptable, though 512x512+ yields sharper mascot textures."
        )

    raw_mode = str(upload_mode or "photo").strip().lower()
    if raw_mode == "2d_companion":
        normalized_mode = "2d_companion"
    elif raw_mode == "ai_character":
        normalized_mode = "ai_character"
    else:
        normalized_mode = "photo"

    if normalized_mode == "2d_companion":
        alpha_mask = _extract_alpha_mask(file_bytes) if has_alpha else None
        if alpha_mask is not None and not np.any(alpha_mask > 0):
            issues.append("Transparent image has no visible pixels. Please upload a visible 2D character sprite.")

        sharpness_score, is_blurry, lap_var = _compute_sharpness_metrics(bgr)
        exp_metrics = _compute_exposure_and_contrast(
            bgr,
            subject_mask=alpha_mask,
            stylized_character=True,
        )
        brightness_score = exp_metrics["brightness_score"]
        contrast_score = exp_metrics["contrast_score"]
        is_underexposed = exp_metrics["is_underexposed"]
        is_overexposed = exp_metrics["is_overexposed"]
        is_low_contrast = exp_metrics["is_low_contrast"]

        is_valid = len(issues) == 0
        if not is_valid:
            quality_status = "poor"
        elif warnings or is_low_contrast or sharpness_score < 60:
            quality_status = "acceptable"
        else:
            quality_status = "good"

        overall_score = int(
            0.40 * sharpness_score
            + 0.30 * brightness_score
            + 0.20 * contrast_score
            + (10 if is_valid else 0)
        )

        recommendation = (
            issues[0]
            if not is_valid
            else "2D companion image accepted. Ready for lightweight 2D companion studio."
        )
        validation_messages = issues + warnings
        palette = _extract_dominant_hex_palette(bgr, mask=alpha_mask)
        fg_ratio = round(float(np.mean(alpha_mask > 0)), 3) if alpha_mask is not None else 1.0

        return {
            "valid": is_valid,
            "image_type": "2D_COMPANION",
            "dimensions": {"width": width, "height": height},
            "file_size": size_bytes,
            "face_analysis": {
                "face_detected": False,
                "multiple_faces": False,
                "face_count": 0,
                "landmarks_available": False,
                "head_orientation": "unknown",
                "face_size_ratio": 0.0,
                "face_position": "unknown",
                "partially_visible": False,
                "face_too_small": False,
                "face_cropped": False,
            },
            "body_analysis": {
                "classification": "2D_COMPANION",
                "head_visible": True,
                "shoulders_visible": False,
                "torso_visible": False,
                "hips_visible": False,
                "knees_visible": False,
                "ankles_visible": False,
                "legs_visible": False,
                "pose_confidence": 0.0,
            },
            "quality_analysis": {
                "sharpness_score": sharpness_score,
                "brightness_score": brightness_score,
                "contrast_score": contrast_score,
                "is_blurry": is_blurry,
                "is_overexposed": is_overexposed,
                "is_underexposed": is_underexposed,
                "is_low_contrast": is_low_contrast,
                "quality_status": quality_status,
                "validation_messages": validation_messages,
            },
            "segmentation_analysis": {
                "status": "alpha_preserved" if has_alpha else "not_required",
                "method": "alpha_channel" if has_alpha else "none_2d",
                "foreground_ratio": fg_ratio,
                "subject_isolated": bool(has_alpha),
                "background_leakage": False,
                "warning": None,
            },
            "recommendation": recommendation,
            "is_valid": is_valid,
            "width": width,
            "height": height,
            "file_size_bytes": size_bytes,
            "mime_type": detected_format,
            "filename": filename,
            "has_alpha": has_alpha,
            "quality_score": overall_score,
            "subject_classification": {
                "category": "2d_companion",
                "category_display": "2D Companion Character",
                "confidence": 1.0,
                "is_fullbody": False,
                "has_multiple_subjects": False,
                "dominant_palette": palette,
            },
            "category": "2d_companion",
            "category_display": "2D Companion Character",
            "has_multiple_subjects": False,
            "is_fullbody": False,
            "dominant_palette": palette,
            "metrics": {
                "lighting_score": brightness_score,
                "brightness_score": brightness_score,
                "sharpness_score": sharpness_score,
                "contrast_score": contrast_score,
                "laplacian_variance": lap_var,
                "resolution_check": (
                    "Optimal"
                    if (width >= QUALITY_THRESHOLDS["recommended_width"] and height >= QUALITY_THRESHOLDS["recommended_height"])
                    else "Acceptable"
                    if (width >= QUALITY_THRESHOLDS["min_width"] and height >= QUALITY_THRESHOLDS["min_height"])
                    else "Too Low"
                ),
                "subject_detected": "2D Companion Character",
                "image_type": "2D_COMPANION",
                "head_orientation": "unknown",
                "single_subject": True,
                "has_multiple_subjects": False,
            },
            "issues": issues,
            "warnings": warnings,
            "feedback_summary": recommendation,
        }

    # Subject, Face & Pose Analysis via reconstruction_engine
    from services.reconstruction_engine import analyze_subject, extract_subject_mask_with_status
    classification = analyze_subject(file_bytes)
    face_info = classification.get("face_info") or {}
    pose_info = classification.get("pose_info") or {}
    silhouette_info = classification.get("character_silhouette") or {}
    pose_mask = pose_info.get("pose_mask")

    # Classify body framing independently of quality checks before evaluating segmentation ratio bounds
    face_detected = bool(face_info.get("face_detected", False))
    cat = classification.get("category", "human")
    is_transparent_mascot = bool(has_alpha and cat == "mascot")
    is_stylized_character = bool(
        silhouette_info.get("stylized_character_detected")
        and (normalized_mode == "ai_character" or (silhouette_info.get("stylized_fullbody") and cat in ("cartoon", "mascot")))
    )

    image_type = str(pose_info.get("classification", "UNKNOWN")).upper()
    pose_confidence = float(pose_info.get("pose_confidence", 0.0))
    if (
        silhouette_info.get("stylized_fullbody")
        and (normalized_mode == "ai_character" or cat in ("cartoon", "mascot"))
        and (image_type == "UNKNOWN" or (image_type == "PORTRAIT" and pose_confidence < 0.25))
    ):
        image_type = "FULL_BODY"
    elif image_type == "UNKNOWN" and normalized_mode == "ai_character" and silhouette_info.get("stylized_character_detected"):
        image_type = "PARTIAL_BODY"
    elif image_type == "UNKNOWN" and face_detected:
        # Clear close-up face without detectable torso/shoulders is still a valid PORTRAIT
        image_type = "PORTRAIT"

    # Compute foreground mask + segmentation diagnostics (never rejects solely for complex backgrounds)
    subject_mask, segmentation_analysis = extract_subject_mask_with_status(
        file_bytes, pose_mask=pose_mask, image_type=image_type
    )

    # Decoded-pixel quality checks
    sharpness_score, is_blurry, lap_var = _compute_sharpness_metrics(
        bgr, face_box=face_info.get("primary_face_box")
    )
    exp_metrics = _compute_exposure_and_contrast(
        bgr,
        subject_mask=subject_mask,
        face_box=face_info.get("primary_face_box"),
        stylized_character=is_stylized_character,
    )
    brightness_score = exp_metrics["brightness_score"]
    contrast_score = exp_metrics["contrast_score"]
    is_underexposed = exp_metrics["is_underexposed"]
    is_overexposed = exp_metrics["is_overexposed"]
    is_low_contrast = exp_metrics["is_low_contrast"]

    # Avoid mislabeling dark crisp images as blurry solely from attenuated pixel scale
    if is_underexposed and lap_var >= 15.0:
        is_blurry = False

    # Face & Multi-Person Checks
    multiple_faces = bool(face_info.get("multiple_faces", False))
    face_count = int(face_info.get("face_count", 1 if face_detected else 0))
    landmarks_available = bool(face_info.get("landmarks_available", False))
    head_orientation = str(face_info.get("head_orientation", "unknown"))
    face_size_ratio = float(face_info.get("face_size_ratio", 0.0))
    face_position = str(face_info.get("face_position", "unknown"))
    partially_visible = bool(face_info.get("partially_visible", False))
    face_too_small = bool(face_info.get("face_too_small", False))
    face_cropped = bool(face_info.get("face_cropped", False))

    multiple_people = bool(multiple_faces or pose_info.get("multiple_people", False))

    if not face_detected and not is_transparent_mascot and not is_stylized_character:
        if normalized_mode == "ai_character":
            issues.append(
                "Could not isolate a clear character figure. Upload a clean PNG or JPG character image against a plain or contrasting backdrop."
            )
        else:
            issues.append("No detectable human face found. Please upload a clear front-facing portrait or full-body photo.")
    elif image_type == "UNKNOWN" and not is_transparent_mascot:
        pose_reason = pose_info.get("framing_notes") or "Pose landmarks were not clear enough."
        issues.append(f"Subject framing could not be classified ({pose_reason}) Please upload a clear portrait or full-body photograph.")
    if multiple_people:
        issues.append("Multiple people detected. Please upload a photograph containing a single person.")
    if is_blurry:
        issues.append(f"Image appears blurry (sharpness score {sharpness_score}/100). Please upload a sharper photo.")
    if is_underexposed:
        issues.append("Lighting is too dark (underexposed). Please upload a well-lit photograph.")
    if is_overexposed:
        issues.append("Image is overexposed (washed-out highlights). Please upload a photo with balanced lighting.")
    if is_low_contrast and not is_underexposed and not is_overexposed:
        warnings.append("Low tonal contrast detected; clear separation between subject and background helps quality.")

    if face_detected:
        if face_cropped:
            warnings.append("Face appears partially cropped or close to the image edge.")
        if face_too_small and image_type != "FULL_BODY":
            warnings.append("Face appears relatively small in the frame; a closer shot improves facial detail.")
        if head_orientation not in ("front", "unknown"):
            warnings.append(f"Head appears angled ({head_orientation}); front-facing photos yield best mascot likeness.")
        if not landmarks_available:
            warnings.append("Face detected via fallback detector; detailed facial landmarks could not be resolved.")

    # Partial-body cropping guidance (do NOT reject portrait images!)
    if image_type == "PARTIAL_BODY":
        framing_note = pose_info.get("framing_notes", "Some body regions appear cropped.")
        warnings.append(f"Partial body detected: {framing_note}")

    if segmentation_analysis.get("warning"):
        warnings.append(segmentation_analysis["warning"])

    # Determine quality_status & overall validity
    is_valid = len(issues) == 0
    if not is_valid or is_blurry or is_underexposed or is_overexposed:
        quality_status = "poor"
    elif warnings or is_low_contrast or sharpness_score < 60 or brightness_score < 65:
        quality_status = "acceptable"
    else:
        quality_status = "good"

    overall_score = int(
        0.40 * sharpness_score
        + 0.30 * brightness_score
        + 0.20 * contrast_score
        + (10 if is_valid else 0)
    )

    # Clear user recommendation
    if not is_valid:
        recommendation = issues[0]
    elif normalized_mode == "ai_character":
        recommendation = (
            "AI character image accepted for direct image-to-3D conversion."
            if image_type == "FULL_BODY"
            else "AI character image accepted. Full-body character images produce the clearest complete 3D mascots."
        )
    elif image_type == "PORTRAIT":
        recommendation = (
            "Portrait image accepted. A clear face/upper body was detected; "
            "missing body details will need to be inferred in a future AI generation stage."
        )
    elif image_type == "FULL_BODY":
        recommendation = (
            "Full-body photograph accepted. Head, torso, and legs are clearly visible for mascot creation."
        )
    elif image_type == "PARTIAL_BODY":
        recommendation = (
            f"Partial-body photograph accepted with warning: {pose_info.get('framing_notes', 'Lower body is cropped.')} "
            "You can continue, or upload a photo with feet visible for complete body reference."
        )
    else:
        recommendation = "Reference image accepted. Proceed to continue."

    validation_messages = issues + warnings

    # Public face & body summaries (NEVER expose raw facial landmark coordinates or embeddings)
    face_analysis = {
        "face_detected": face_detected,
        "multiple_faces": multiple_faces,
        "face_count": face_count,
        "landmarks_available": landmarks_available,
        "head_orientation": head_orientation,
        "face_size_ratio": face_size_ratio,
        "face_position": face_position,
        "partially_visible": partially_visible,
        "face_too_small": face_too_small,
        "face_cropped": face_cropped,
    }

    body_analysis = {
        "classification": image_type,
        "head_visible": bool(pose_info.get("head_visible", face_detected)),
        "shoulders_visible": bool(pose_info.get("shoulders_visible", False)),
        "torso_visible": bool(pose_info.get("torso_visible", False)),
        "hips_visible": bool(pose_info.get("hips_visible", False)),
        "knees_visible": bool(pose_info.get("knees_visible", False)),
        "ankles_visible": bool(pose_info.get("ankles_visible", False)),
        "legs_visible": bool(pose_info.get("legs_visible", False)),
        "pose_confidence": float(pose_info.get("pose_confidence", 0.0)),
    }

    quality_analysis = {
        "sharpness_score": sharpness_score,
        "brightness_score": brightness_score,
        "contrast_score": contrast_score,
        "is_blurry": is_blurry,
        "is_overexposed": is_overexposed,
        "is_underexposed": is_underexposed,
        "is_low_contrast": is_low_contrast,
        "quality_status": quality_status,
        "validation_messages": validation_messages,
    }

    # Build lightweight public subject classification without internal face boxes/masks
    public_classification = {
        "category": classification.get("category", "human"),
        "category_display": classification.get("category_display", "Human Digital Character"),
        "confidence": classification.get("confidence", 0.9),
        "is_fullbody": bool(image_type == "FULL_BODY" or classification.get("is_fullbody", False)),
        "has_multiple_subjects": multiple_people,
        "dominant_palette": classification.get("dominant_palette", []),
    }

    return {
        # Unified Phase 2 schema
        "valid": is_valid,
        "image_type": image_type,
        "dimensions": {"width": width, "height": height},
        "file_size": size_bytes,
        "face_analysis": face_analysis,
        "body_analysis": body_analysis,
        "quality_analysis": quality_analysis,
        "segmentation_analysis": segmentation_analysis,
        "recommendation": recommendation,
        # Backward-compatible fields for existing studio UI & 3D pipeline
        "is_valid": is_valid,
        "width": width,
        "height": height,
        "file_size_bytes": size_bytes,
        "mime_type": detected_format,
        "filename": filename,
        "quality_score": overall_score,
        "subject_classification": public_classification,
        "category": public_classification["category"],
        "category_display": public_classification["category_display"],
        "has_multiple_subjects": multiple_people,
        "is_fullbody": public_classification["is_fullbody"],
        "dominant_palette": public_classification["dominant_palette"],
        "metrics": {
            "lighting_score": brightness_score,
            "brightness_score": brightness_score,
            "sharpness_score": sharpness_score,
            "contrast_score": contrast_score,
            "laplacian_variance": lap_var,
            "resolution_check": (
                "Optimal"
                if (width >= QUALITY_THRESHOLDS["recommended_width"] and height >= QUALITY_THRESHOLDS["recommended_height"])
                else "Acceptable"
                if (width >= QUALITY_THRESHOLDS["min_width"] and height >= QUALITY_THRESHOLDS["min_height"])
                else "Too Low"
            ),
            "subject_detected": public_classification["category_display"],
            "image_type": image_type,
            "head_orientation": head_orientation,
            "single_subject": not multiple_people,
            "has_multiple_subjects": multiple_people,
        },
        "issues": issues,
        "warnings": warnings,
        "feedback_summary": recommendation,
    }

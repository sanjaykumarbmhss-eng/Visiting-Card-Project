"""Image validation and OpenCV/Pillow preprocessing for visiting card OCR."""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from flask import current_app, has_app_context
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)


class ImageValidationError(Exception):
    """Raised when an uploaded image fails size, MIME, magic-byte, or decode checks."""


@dataclass(frozen=True)
class ValidatedImage:
    """Container for a validated image ready for OCR and storage."""

    raw_bytes: bytes
    extension: str
    mime_type: str
    width: int
    height: int


def _detect_magic_format(data: bytes) -> tuple[str, str] | None:
    """Identify image format from magic bytes rather than trusting file extension."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return ("jpg", "image/jpeg")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ("png", "image/png")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("webp", "image/webp")
    return None


def validate_uploaded_image(
    file_bytes: bytes,
    claimed_mime: str | None = None,
    max_bytes: int | None = None,
) -> ValidatedImage:
    """Validate image size, MIME type, magic bytes, and Pillow structural integrity."""
    default_limit = (
        current_app.config.get("MAX_IMAGE_SIZE_BYTES", 5 * 1024 * 1024)
        if has_app_context()
        else 5 * 1024 * 1024
    )
    limit = max_bytes or default_limit
    if not file_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    if len(file_bytes) > limit:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {limit // (1024 * 1024)} MB."
        )

    detected = _detect_magic_format(file_bytes)
    if detected is None:
        raise ImageValidationError(
            "Unsupported or corrupted image file. Only JPG, PNG, and WEBP are allowed."
        )

    ext, actual_mime = detected
    allowed_mimes = {"image/jpeg", "image/png", "image/webp"}
    if claimed_mime:
        norm_mime = claimed_mime.split(";")[0].strip().lower()
        if norm_mime == "image/jpg":
            norm_mime = "image/jpeg"
        if norm_mime not in allowed_mimes:
            raise ImageValidationError(f"Unsupported MIME type: {claimed_mime}")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Pillow failed to verify uploaded image: %s", exc)
        raise ImageValidationError("Image file is corrupted or unreadable.") from exc

    if width < 50 or height < 50:
        raise ImageValidationError("Image resolution is too small to read a visiting card.")

    return ValidatedImage(
        raw_bytes=file_bytes,
        extension=ext,
        mime_type=actual_mime,
        width=width,
        height=height,
    )


def _resize_max_dim(img: np.ndarray, max_dim: int = 1600) -> np.ndarray:
    """Resize image proportionally so its longest edge is at most max_dim pixels."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _upscale_min_side(img: np.ndarray, min_short_side: int = 1000) -> np.ndarray:
    """Upscale small images so the shortest side is at least min_short_side pixels."""
    h, w = img.shape[:2]
    shortest = min(h, w)
    if shortest <= 0 or shortest >= min_short_side:
        return img
    scale = min_short_side / float(shortest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 contour points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _correct_perspective(img_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Detect a clear 4-corner card contour and apply perspective warp if >=30% of frame.

    Returns (warped_or_original_rgb, was_cropped).
    """
    h, w = img_rgb.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    edged = cv2.dilate(edged, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.30 * img_area or area > 0.96 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            rect = _order_quad_points(approx.reshape(4, 2).astype("float32"))
            (tl, tr, br, bl) = rect
            width_a = np.linalg.norm(br - bl)
            width_b = np.linalg.norm(tr - tl)
            max_w = max(int(width_a), int(width_b))
            height_a = np.linalg.norm(tr - br)
            height_b = np.linalg.norm(tl - bl)
            max_h = max(int(height_a), int(height_b))
            if max_w < 200 or max_h < 120:
                continue
            aspect = max(max_w, max_h) / float(max(1, min(max_w, max_h)))
            if aspect > 3.0:
                continue
            dst = np.array(
                [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
                dtype="float32",
            )
            matrix = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(img_rgb, matrix, (max_w, max_h)), True

    return img_rgb, False


def _enhance_contrast_brightness(img_rgb: np.ndarray) -> np.ndarray:
    """Enhance local contrast and brightness via LAB CLAHE."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate small skew angle from foreground text (returns 0.0 if <0.5 or >15 deg)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 100:
        return 0.0

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5 or abs(angle) > 15.0:
        return 0.0
    return float(angle)


def _rotate_by_angle(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by a small deskew angle using cubic interpolation."""
    if abs(angle) < 0.5:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _deskew_gray(gray: np.ndarray) -> np.ndarray:
    """Estimate small skew angle from foreground text and deskew if between 0.5 and 15 deg."""
    return _rotate_by_angle(gray, _estimate_skew_angle(gray))


def rotate_image_90(img: np.ndarray, k: int) -> np.ndarray:
    """Rotate image by 90 * k degrees clockwise."""
    k_mod = k % 4
    if k_mod == 0:
        return img
    if k_mod == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k_mod == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def _sharpen_gray(gray: np.ndarray) -> np.ndarray:
    """Apply light unsharp-mask sharpening to make small card text crisper."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(gray, 1.35, blurred, -0.35, 0)


def build_enhanced_gray(img_rgb: np.ndarray) -> np.ndarray:
    """Produce grayscale -> CLAHE -> denoise -> light sharpen copy from an RGB array."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(
        contrasted, None, h=8, templateWindowSize=7, searchWindowSize=21
    )
    return _sharpen_gray(denoised)


def encode_image_data_url(img: np.ndarray, max_dim: int = 900) -> str:
    """Encode an RGB or grayscale numpy image as a compact JPEG data URL for debug preview."""
    resized = _resize_max_dim(img, max_dim=max_dim)
    bgr = (
        cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        if len(resized.shape) == 2
        else cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    )
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def preprocess_for_ocr_passes(
    image_bytes: bytes,
    max_dim: int = 2000,
    min_short_side: int = 1000,
) -> dict[str, Any]:
    """Run EXIF rotate, upscale (<1000px short side) / cap max dim, deskew, and build enhanced copy."""
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        original_rgb = np.array(pil_img)

    h, w = original_rgb.shape[:2]
    if min(h, w) < min_short_side:
        prepared_rgb = _upscale_min_side(original_rgb, min_short_side=min_short_side)
        prepared_rgb = _resize_max_dim(prepared_rgb, max_dim=max(max_dim, 2400))
    else:
        prepared_rgb = _resize_max_dim(original_rgb, max_dim=max_dim)

    gray_for_skew = cv2.cvtColor(prepared_rgb, cv2.COLOR_RGB2GRAY)
    skew_angle = _estimate_skew_angle(gray_for_skew)
    if abs(skew_angle) >= 0.5:
        prepared_rgb = _rotate_by_angle(prepared_rgb, skew_angle)

    enhanced_rgb = _enhance_contrast_brightness(prepared_rgb)
    deskewed_gray = build_enhanced_gray(prepared_rgb)
    adaptive = cv2.adaptiveThreshold(
        deskewed_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=21,
        C=10,
    )

    return {
        "original_rgb": prepared_rgb,
        "enhanced_rgb": enhanced_rgb,
        "deskewed_gray": deskewed_gray,
        "adaptive_binary": adaptive,
        "was_cropped": False,
        "skew_angle": skew_angle,
    }


def preprocess_for_ocr(
    image_bytes: bytes, max_dim: int = 1600
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run EXIF rotate, resize, perspective correction, grayscale, denoise, sharpen, CLAHE, deskew.

    Returns (enhanced_rgb_resized, sharpened_gray, processed_binary_gray) for multi-pass OCR.
    """
    passes = preprocess_for_ocr_passes(image_bytes, max_dim=max_dim)
    return passes["enhanced_rgb"], passes["deskewed_gray"], passes["adaptive_binary"]

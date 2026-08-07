"""Extract a clean skin patch from a cropped face region."""

from typing import Optional, Tuple

import cv2
import numpy as np

from src.utils.config import IMG_SIZE


def extract_clean_patch(
    cropped_face: np.ndarray,
    skin_mask: np.ndarray,
    target_size: int = IMG_SIZE,
    min_area_ratio: float = 0.01,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], bool]:
    """Extract a clean forehead/cheek skin patch from a cropped face.

    The method avoids the lower face (mouth/facial hair), the central eye/nose
    strip, and small noisy regions. If no suitable patch is found, it falls back
    to resizing the full cropped face.

    Args:
        cropped_face: RGB cropped face image.
        skin_mask: Binary skin mask for the cropped face.
        target_size: Size to resize the extracted patch to (square).
        min_area_ratio: Minimum contour area relative to image area.

    Returns:
        A tuple of (patch_image, patch_bbox_or_None, used_fallback).
    """
    if cropped_face is None or cropped_face.size == 0:
        fallback = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        return fallback, None, True

    h, w = cropped_face.shape[:2]

    # Build a region-of-interest mask for the upper face / cheek area.
    roi_mask = np.zeros_like(skin_mask)
    y_top = int(h * 0.05)   # skip hairline
    y_bottom = int(h * 0.55)  # avoid eyes, nose, mouth, beard
    roi_mask[y_top:y_bottom, :] = 255

    # Exclude the central vertical strip to avoid eyes and nose bridge.
    x_center_start = int(w * 0.35)
    x_center_end = int(w * 0.65)
    roi_mask[:, x_center_start:x_center_end] = 0

    candidate_mask = cv2.bitwise_and(skin_mask, roi_mask)

    contours, _ = cv2.findContours(
        candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best_bbox = None
    best_area = 0.0
    min_area = min_area_ratio * (h * w)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw == 0 or bh == 0:
            continue
        aspect_ratio = bw / bh
        if aspect_ratio < 0.25 or aspect_ratio > 4.0:
            continue
        if area > best_area:
            best_area = area
            best_bbox = (x, y, bw, bh)

    if best_bbox is None:
        # Fallback: resize the entire cropped face.
        patch = cv2.resize(cropped_face, (target_size, target_size))
        return patch, None, True

    x, y, bw, bh = best_bbox
    patch = cropped_face[y : y + bh, x : x + bw]
    patch = cv2.resize(patch, (target_size, target_size))
    return patch, best_bbox, False

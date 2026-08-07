"""Classical skin pixel segmentation using YCbCr color space."""

from typing import Tuple

import cv2
import numpy as np


# Default skin thresholds in YCrCb color space.
# OpenCV's COLOR_RGB2YCrCb returns channels in the order (Y, Cr, Cb).
# These can be overridden via parameters if needed.
DEFAULT_YCrCb_LOWER = np.array([0, 133, 77], dtype=np.uint8)
DEFAULT_YCrCb_UPPER = np.array([255, 173, 127], dtype=np.uint8)


def extract_skin_mask(
    image: np.ndarray,
    ycrcb_lower: np.ndarray = DEFAULT_YCrCb_LOWER,
    ycrcb_upper: np.ndarray = DEFAULT_YCrCb_UPPER,
    morph_kernel_size: int = 5,
) -> np.ndarray:
    """Extract a binary skin mask from an RGB image.

    Args:
        image: RGB image as a NumPy array (H, W, 3).
        ycbcr_lower: Lower YCbCr threshold.
        ycbcr_upper: Upper YCbCr threshold.
        morph_kernel_size: Size of the morphological kernel.

    Returns:
        Binary mask (uint8) with skin pixels as 255 and background as 0.
    """
    if image is None or image.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, ycrcb_lower, ycrcb_upper)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
    )
    # Opening removes small noise; closing fills small holes.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def mask_coverage(mask: np.ndarray) -> float:
    """Return the fraction of the image covered by skin pixels."""
    if mask is None or mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask) / mask.size)


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply the binary mask to an RGB image."""
    return cv2.bitwise_and(image, image, mask=mask)

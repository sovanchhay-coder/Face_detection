"""Side-by-side visualization of original image, skin mask, and predicted color."""

from typing import Dict

import numpy as np
import streamlit as st

from src.detection.face_detector import FaceDetector


def _hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def render_visualizations(image: np.ndarray, result: Dict) -> None:
    """Render original+bbox, skin mask, and predicted color swatch."""
    bbox = result.get("bbox")
    hex_color = result["hex"]

    if bbox is not None:
        annotated = FaceDetector.draw_bbox(image, bbox)
    else:
        annotated = image

    mask = result.get("mask")
    if mask is not None and mask.size > 0:
        mask_display = mask
    else:
        mask_display = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    rgb = _hex_to_rgb(hex_color)
    swatch = np.full((image.shape[0], image.shape[1], 3), rgb, dtype=np.uint8)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(annotated, caption="Detected Face", use_container_width=True)
    with col2:
        st.image(mask_display, caption="Skin Mask", use_container_width=True)
    with col3:
        st.image(swatch, caption="Predicted Tone", use_container_width=True)

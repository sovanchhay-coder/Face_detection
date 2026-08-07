"""Streamlit file upload component."""

from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image


def render_uploader() -> Optional[np.ndarray]:
    """Render an image uploader and return the uploaded RGB image."""
    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a face photo (JPG/PNG).",
    )
    if uploaded is None:
        return None
    image = Image.open(uploaded).convert("RGB")
    return np.array(image)

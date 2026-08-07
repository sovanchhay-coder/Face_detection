"""Streamlit webcam snapshot component."""

from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image


def render_camera_input() -> Optional[np.ndarray]:
    """Render a camera snapshot widget and return the captured RGB image."""
    captured = st.camera_input("Take a snapshot")
    if captured is None:
        return None
    image = Image.open(captured).convert("RGB")
    return np.array(image)

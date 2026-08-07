"""Display the prediction result (label, HEX, confidence, top-k)."""

from typing import Dict

import numpy as np
import streamlit as st

from src.utils.constants import DISPLAY_NAMES


def _hex_to_rgb(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def render_result(result: Dict) -> None:
    """Render the predicted skin tone result card."""
    label = result["label"]
    display_name = DISPLAY_NAMES.get(label, label)
    confidence = result["confidence"]
    hex_color = result["hex"]

    st.subheader(f"Predicted Tone: {display_name}")
    st.markdown(f"**HEX:** `{hex_color}`")
    st.progress(confidence, text=f"Confidence: {result['confidence_pct']}%")

    # Color swatch image.
    rgb = _hex_to_rgb(hex_color)
    swatch = np.full((100, 200, 3), rgb, dtype=np.uint8)
    st.image(swatch, caption="Predicted Skin Tone", use_container_width=True)

    # Top-k predictions.
    st.write("**Top predictions**")
    for name, prob in result["top_k"]:
        display = DISPLAY_NAMES.get(name, name)
        st.write(f"- {display}: {prob * 100:.1f}%")

    # Warnings.
    if result.get("no_face"):
        st.warning("No face detected — result may be unreliable.")
    elif result.get("fallback"):
        st.info("Skin patch extraction fell back to full face crop.")

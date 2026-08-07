"""Streamlit app for Face Detection + Skin Tone Classification."""

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `app` and `src` can be imported
# regardless of where Streamlit is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
from PIL import Image

from app.components.camera_input import render_camera_input
from app.components.result_card import render_result
from app.components.uploader import render_uploader
from app.components.visualizer import render_visualizations
from src.models.inference import SkinTonePredictor

st.set_page_config(
    page_title="Skin Tone Classifier",
    page_icon="",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_predictor() -> SkinTonePredictor:
    """Load the face detector and ONNX model once and cache them."""
    return SkinTonePredictor()


def main():
    st.title("Face Detection + Skin Tone Classification")
    st.markdown(
        "Upload a photo or take a snapshot to detect the face, extract the skin region, "
        "and classify the skin tone."
    )

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info(
            "Train and export the model first, or copy models/final/best_model.onnx and "
            "models/final/label_map.json into the project."
        )
        st.stop()

    input_mode = st.sidebar.radio("Input mode", ["Upload Image", "Webcam Snapshot"])

    image = None
    if input_mode == "Upload Image":
        image = render_uploader()
    else:
        image = render_camera_input()

    if image is None:
        st.info("Please upload an image or take a webcam snapshot to begin.")
        return

    # Use a session key to avoid re-running inference on every UI rerun.
    session_key = "last_result"
    image_id = id(image)
    if (
        session_key not in st.session_state
        or st.session_state.get("last_image_id") != image_id
    ):
        with st.spinner("Analyzing..."):
            result = predictor.predict(image)
        st.session_state[session_key] = result
        st.session_state["last_image_id"] = image_id

    result = st.session_state[session_key]

    render_result(result)
    st.divider()
    render_visualizations(image, result)


if __name__ == "__main__":
    main()

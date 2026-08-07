"""End-to-end inference pipeline: detect face, extract patch, classify skin tone."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from src.detection.face_detector import FaceDetector
from src.preprocessing.patch_extractor import extract_clean_patch
from src.preprocessing.skin_mask import extract_skin_mask
from src.utils.config import FACE_DETECTOR_MODEL, FINAL_DIR, IMG_SIZE
from src.utils.constants import CLASS_HEX, CLASS_NAMES, IDX_TO_CLASS

# ImageNet normalization.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _create_onnx_session(onnx_path: Path) -> ort.InferenceSession:
    providers = ort.get_available_providers()
    # Prefer CUDA if available, otherwise CPU.
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    selected = [p for p in preferred if p in providers]
    if not selected:
        selected = providers
    return ort.InferenceSession(str(onnx_path), providers=selected)


def _preprocess_for_onnx(image: np.ndarray) -> np.ndarray:
    """Prepare an RGB image for the ONNX model.

    Returns a float32 NCHW tensor of shape (1, 3, IMG_SIZE, IMG_SIZE).
    """
    if image.shape[:2] != (IMG_SIZE, IMG_SIZE):
        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return np.expand_dims(image, axis=0)


class SkinTonePredictor:
    """Full inference pipeline using MediaPipe + ONNX."""

    def __init__(
        self,
        onnx_path: Path = FINAL_DIR / "best_model.onnx",
        face_detector_model: Path = FACE_DETECTOR_MODEL,
        min_detection_confidence: float = 0.5,
    ):
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(
                f"ONNX model not found: {self.onnx_path}\n"
                "Export a trained model first with: python scripts/export_model.py"
            )
        self.session = _create_onnx_session(self.onnx_path)
        self.detector = FaceDetector(
            model_path=face_detector_model,
            min_detection_confidence=min_detection_confidence,
        )

    def predict(self, image: np.ndarray) -> Dict:
        """Run the full pipeline on a single RGB image.

        Returns:
            Dict with keys: label, confidence, hex, bbox, mask, patch,
            top_k, fallback, no_face.
        """
        if image is None or image.size == 0:
            raise ValueError("Empty image provided.")

        detection = self.detector.detect(image)
        no_face = detection is None

        if detection:
            bbox, det_conf = detection
            cropped = self.detector.crop_face(image, bbox, margin=0.2)
        else:
            bbox, det_conf = None, 0.0
            cropped = image.copy()

        mask = extract_skin_mask(cropped)
        patch, patch_bbox, fallback = extract_clean_patch(
            cropped, mask, target_size=IMG_SIZE
        )

        input_tensor = _preprocess_for_onnx(patch)
        outputs = self.session.run(None, {"input": input_tensor})[0]
        probs = self._softmax(outputs[0])

        pred_idx = int(np.argmax(probs))
        label = IDX_TO_CLASS[pred_idx]
        confidence = float(probs[pred_idx])

        top_k = self._format_top_k(probs)

        return {
            "label": label,
            "confidence": confidence,
            "confidence_pct": round(confidence * 100, 2),
            "hex": CLASS_HEX[label],
            "bbox": bbox,
            "mask": mask,
            "patch": patch,
            "cropped": cropped,
            "top_k": top_k,
            "fallback": fallback,
            "no_face": no_face,
            "detection_confidence": float(det_conf),
        }

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()

    @staticmethod
    def _format_top_k(probs: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        top_indices = np.argsort(probs)[-k:][::-1]
        return [(IDX_TO_CLASS[int(idx)], float(probs[idx])) for idx in top_indices]

    def close(self):
        self.detector.close()

    def __del__(self):
        self.close()

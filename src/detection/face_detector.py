"""MediaPipe Tasks face detection and cropping utilities."""

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceDetector as MpFaceDetector,
    FaceDetectorOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision.core.image import Image as MpImage, ImageFormat


class FaceDetector:
    """Wrapper around MediaPipe Tasks Face Detector.

    Expects RGB NumPy images (H, W, 3) and returns absolute pixel bounding boxes.
    """

    def __init__(
        self,
        model_path: str | Path,
        min_detection_confidence: float = 0.5,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe face detector model not found: {self.model_path}\n"
                "Download it with:\n"
                "Invoke-WebRequest -Uri 'https://storage.googleapis.com/"
                "mediapipe-models/face_detector/blaze_face_short_range/"
                "float16/1/blaze_face_short_range.tflite' "
                f"-OutFile '{self.model_path}'"
            )

        base_options = BaseOptions(model_asset_path=str(self.model_path))
        options = FaceDetectorOptions(
            base_options=base_options,
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
            min_suppression_threshold=0.3,
        )
        self.detector = MpFaceDetector.create_from_options(options)

    def detect(
        self, image: np.ndarray
    ) -> Optional[Tuple[Tuple[int, int, int, int], float]]:
        """Detect the most prominent face in an RGB image.

        Args:
            image: RGB image as a NumPy array, uint8.

        Returns:
            A tuple ((x, y, w, h), confidence) or None if no face is found.
        """
        if image is None or image.size == 0:
            return None

        rgb = np.ascontiguousarray(image)
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=rgb)
        results = self.detector.detect(mp_image)

        if not results.detections:
            return None

        best_detection = max(
            results.detections,
            key=lambda d: d.categories[0].score,
        )

        bbox = best_detection.bounding_box
        img_h, img_w = image.shape[:2]
        x = max(0, bbox.origin_x)
        y = max(0, bbox.origin_y)
        w = min(bbox.width, img_w - x)
        h = min(bbox.height, img_h - y)

        return (x, y, w, h), float(best_detection.categories[0].score)

    def crop_face(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        margin: float = 0.2,
    ) -> np.ndarray:
        """Crop a face region with an optional margin.

        Args:
            image: RGB image as a NumPy array.
            bbox: Tuple (x, y, w, h).
            margin: Fraction of the bbox to expand on each side.

        Returns:
            Cropped RGB face image.
        """
        x, y, w, h = bbox
        dx = int(margin * w)
        dy = int(margin * h)

        x1 = max(0, x - dx)
        y1 = max(0, y - dy)
        x2 = min(image.shape[1], x + w + dx)
        y2 = min(image.shape[0], y + h + dy)

        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def draw_bbox(
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw a bounding box on a copy of the image."""
        out = image.copy()
        x, y, w, h = bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        return out

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, "detector") and self.detector is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

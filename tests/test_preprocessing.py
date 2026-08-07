"""Unit tests for skin mask and patch extraction."""

import glob
import unittest

import numpy as np
from PIL import Image

from src.detection.face_detector import FaceDetector
from src.preprocessing.patch_extractor import extract_clean_patch
from src.preprocessing.skin_mask import extract_skin_mask, mask_coverage
from src.utils.config import FACE_DETECTOR_MODEL, IMG_SIZE


class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = FaceDetector(model_path=FACE_DETECTOR_MODEL)
        cls.image = np.array(
            Image.open(glob.glob("dataset/train/*/*.jpg")[0]).convert("RGB")
        )
        result = cls.detector.detect(cls.image)
        assert result is not None
        cls.bbox, _ = result
        cls.cropped = cls.detector.crop_face(cls.image, cls.bbox)

    @classmethod
    def tearDownClass(cls):
        cls.detector.close()

    def test_skin_mask_shape_and_coverage(self):
        mask = extract_skin_mask(self.cropped)
        self.assertEqual(mask.shape[:2], self.cropped.shape[:2])
        coverage = mask_coverage(mask)
        self.assertGreater(coverage, 0.1)

    def test_extract_clean_patch(self):
        mask = extract_skin_mask(self.cropped)
        patch, bbox, fallback = extract_clean_patch(
            self.cropped, mask, target_size=IMG_SIZE
        )
        self.assertEqual(patch.shape, (IMG_SIZE, IMG_SIZE, 3))
        self.assertIsInstance(fallback, bool)


if __name__ == "__main__":
    unittest.main()

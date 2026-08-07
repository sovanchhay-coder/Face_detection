"""Unit tests for the MediaPipe face detector."""

import glob
import unittest

import numpy as np
from PIL import Image

from src.detection.face_detector import FaceDetector
from src.utils.config import FACE_DETECTOR_MODEL


class TestFaceDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = FaceDetector(model_path=FACE_DETECTOR_MODEL)

    @classmethod
    def tearDownClass(cls):
        cls.detector.close()

    def test_detects_face_in_sample(self):
        paths = glob.glob("dataset/train/*/*.jpg")
        self.assertTrue(paths, "No training images found")

        image = np.array(Image.open(paths[0]).convert("RGB"))
        result = self.detector.detect(image)
        self.assertIsNotNone(result)
        bbox, conf = result
        self.assertEqual(len(bbox), 4)
        self.assertGreater(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

    def test_crop_face(self):
        paths = glob.glob("dataset/train/*/*.jpg")
        image = np.array(Image.open(paths[0]).convert("RGB"))
        result = self.detector.detect(image)
        self.assertIsNotNone(result)
        bbox, _ = result
        cropped = self.detector.crop_face(image, bbox)
        self.assertGreater(cropped.shape[0], 0)
        self.assertGreater(cropped.shape[1], 0)

    def test_empty_image(self):
        result = self.detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()

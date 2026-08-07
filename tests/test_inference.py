"""Unit tests for the end-to-end inference pipeline."""

import glob
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.export_onnx import export_to_onnx
from src.models.inference import SkinTonePredictor
from src.models.model_factory import build_model
from src.utils.config import FINAL_DIR, IMG_SIZE


class TestInference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FINAL_DIR.mkdir(parents=True, exist_ok=True)
        cls.onnx_path = FINAL_DIR / "best_model.onnx"

        # Create a dummy ONNX model if a real one does not exist.
        if not cls.onnx_path.exists():
            dummy_model = build_model("resnet50", pretrained=False)
            dummy_checkpoint = FINAL_DIR / "dummy_resnet50.pth"
            torch.save(dummy_model.state_dict(), dummy_checkpoint)
            export_to_onnx(
                "resnet50",
                dummy_checkpoint,
                cls.onnx_path,
                input_size=(1, 3, IMG_SIZE, IMG_SIZE),
            )
            dummy_checkpoint.unlink()

        cls.predictor = SkinTonePredictor()
        cls.image = np.array(
            Image.open(glob.glob("dataset/train/*/*.jpg")[0]).convert("RGB")
        )

    @classmethod
    def tearDownClass(cls):
        cls.predictor.close()

    def test_predict_output(self):
        result = self.predictor.predict(self.image)
        self.assertIn("label", result)
        self.assertIn("confidence", result)
        self.assertIn("hex", result)
        self.assertIn("top_k", result)
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_label_map_exists(self):
        label_map_path = FINAL_DIR / "label_map.json"
        self.assertTrue(label_map_path.exists())
        with open(label_map_path) as f:
            data = json.load(f)
        self.assertIn("class_names", data)


if __name__ == "__main__":
    unittest.main()

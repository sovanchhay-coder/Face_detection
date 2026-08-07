"""Preprocess the entire dataset: detect faces, extract skin masks and patches."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.detection.face_detector import FaceDetector
from src.preprocessing.skin_mask import extract_skin_mask
from src.preprocessing.patch_extractor import extract_clean_patch
from src.utils.config import (
    DATASET_CSV,
    FACE_DETECTOR_MODEL,
    IMG_SIZE,
    PROCESSED_DIR,
)


def _save_image(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.ndim == 2:
        cv2.imwrite(str(path), image)
    else:
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def preprocess_dataset():
    df = pd.read_csv(DATASET_CSV)
    detector = FaceDetector(model_path=FACE_DETECTOR_MODEL)

    records = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing"):
        image_path = Path(row["image_path"])
        split = row["split"]
        cls = row["class"]
        label = row["label"]
        filename = image_path.name
        name = image_path.stem

        rel_dir = Path(split) / cls
        crop_dir = PROCESSED_DIR / "crops" / rel_dir
        mask_dir = PROCESSED_DIR / "masks" / rel_dir
        patch_dir = PROCESSED_DIR / "patches" / rel_dir

        crop_path = crop_dir / filename
        mask_path = mask_dir / f"{name}.png"
        patch_path = patch_dir / filename

        try:
            image = np.array(Image.open(image_path).convert("RGB"))
        except Exception as exc:
            print(f"Failed to load {image_path}: {exc}")
            continue

        detection = detector.detect(image)
        no_face = detection is None

        if detection:
            bbox, conf = detection
            cropped = detector.crop_face(image, bbox, margin=0.2)
        else:
            bbox, conf = None, 0.0
            cropped = image.copy()

        mask = extract_skin_mask(cropped)
        patch, patch_bbox, fallback = extract_clean_patch(
            cropped, mask, target_size=IMG_SIZE
        )

        _save_image(cropped, crop_path)
        _save_image(mask, mask_path)
        _save_image(patch, patch_path)

        records.append(
            {
                "split": split,
                "class": cls,
                "label": label,
                "filename": filename,
                "image_path": str(image_path),
                "crop_path": str(crop_path),
                "mask_path": str(mask_path),
                "patch_path": str(patch_path),
                "no_face": no_face,
                "fallback": fallback,
                "detection_confidence": float(conf),
                "bbox": json.dumps(bbox) if bbox else "",
            }
        )

    detector.close()
    out_df = pd.DataFrame(records)
    out_csv = PROCESSED_DIR / "preprocessed.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)

    print(f"\nPreprocessing complete. Saved metadata to {out_csv}")
    print("Fallback stats:")
    print(out_df.groupby("split")["fallback"].mean())
    print("No-face stats:")
    print(out_df.groupby("split")["no_face"].sum())


if __name__ == "__main__":
    preprocess_dataset()

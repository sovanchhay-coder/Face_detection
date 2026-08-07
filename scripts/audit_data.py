"""Build metadata CSV, report class distribution, and compute class weights."""

import os
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



import pandas as pd

from src.utils.config import RAW_DIRS, METADATA_DIR, DATASET_CSV, CLASS_WEIGHTS_JSON
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX


def build_metadata():
    """Scan raw train/validation/test folders and write a unified CSV."""
    rows = []
    for split, dir_path in RAW_DIRS.items():
        if not dir_path.exists():
            continue
        for cls in sorted(os.listdir(dir_path)):
            cls_dir = dir_path / cls
            if not cls_dir.is_dir():
                continue
            for filename in sorted(os.listdir(cls_dir)):
                if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    rows.append(
                        {
                            "split": split,
                            "class": cls,
                            "filename": filename,
                            "image_path": str(cls_dir / filename),
                            "label": CLASS_TO_IDX[cls],
                        }
                    )

    df = pd.DataFrame(rows)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_CSV, index=False)
    return df


def compute_class_weights(df):
    """Inverse-frequency weights computed on the training split."""
    train_df = df[df["split"] == "train"]
    counts = train_df["class"].value_counts().reindex(CLASS_NAMES, fill_value=0)
    inv = 1.0 / counts
    weights = inv / inv.sum()
    return weights.to_dict()


def main():
    df = build_metadata()

    print("=" * 50)
    print(f"Total images: {len(df)}")
    print("=" * 50)

    print("\nSplit distribution:")
    print(df.groupby("split").size())

    print("\nClass distribution per split:")
    print(pd.crosstab(df["split"], df["class"], margins=True))

    weights = compute_class_weights(df)
    print("\nClass weights (train set):")
    for cls in CLASS_NAMES:
        print(f"  {cls}: {weights[cls]:.6f}")

    with open(CLASS_WEIGHTS_JSON, "w") as f:
        json.dump(weights, f, indent=2)
    print(f"\nSaved class weights to: {CLASS_WEIGHTS_JSON}")


if __name__ == "__main__":
    main()

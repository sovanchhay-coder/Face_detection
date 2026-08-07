"""PyTorch dataset, transforms, and dataloader builders."""

import json
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.utils.config import (
    BATCH_SIZE,
    CLASS_WEIGHTS_JSON,
    DATASET_CSV,
    DEVICE,
    IMG_SIZE,
    NUM_WORKERS,
    PROCESSED_DIR,
)
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX


# ImageNet normalization used by pretrained torchvision models.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms() -> transforms.Compose:
    """Training transforms with mild augmentation + regularization."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.RandomResizedCrop(
                size=IMG_SIZE, scale=(0.9, 1.0), ratio=(0.95, 1.05)
            ),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_val_transforms() -> transforms.Compose:
    """Validation/test transforms."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SkinToneDataset(Dataset):
    """PyTorch dataset for skin tone classification.

    Loads preprocessed skin patches by default. Falls back to the raw image if
    the preprocessed patch is missing.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[transforms.Compose] = None,
        use_patch: bool = True,
    ):
        self.records = df.reset_index(drop=True)
        self.transform = transform
        self.use_patch = use_patch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.records.iloc[idx]
        path = (
            row["patch_path"]
            if self.use_patch and pd.notna(row.get("patch_path"))
            else row["image_path"]
        )
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = int(row["label"])
        return image, label


def get_class_weights_tensor(device: torch.device) -> torch.Tensor:
    """Load class weights as a tensor ordered by CLASS_TO_IDX."""
    with open(CLASS_WEIGHTS_JSON, "r") as f:
        weights_dict = json.load(f)
    weights = [weights_dict[cls] for cls in CLASS_NAMES]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def load_split_dataframes() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/validation/test dataframes from the preprocessed CSV."""
    preprocessed_csv = PROCESSED_DIR / "preprocessed.csv"
    if preprocessed_csv.exists():
        df = pd.read_csv(preprocessed_csv)
    else:
        df = pd.read_csv(DATASET_CSV)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df


def build_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    use_patch: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test dataloaders."""
    train_df, val_df, test_df = load_split_dataframes()

    class_counts = train_df["label"].value_counts().to_dict()
    sample_weights = train_df["label"].map(lambda y: 1.0 / class_counts[y]).to_list()
    train_sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_ds = SkinToneDataset(
        train_df, transform=get_train_transforms(), use_patch=use_patch
    )
    val_ds = SkinToneDataset(
        val_df, transform=get_val_transforms(), use_patch=use_patch
    )
    test_ds = SkinToneDataset(
        test_df, transform=get_val_transforms(), use_patch=use_patch
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    return train_loader, val_loader, test_loader

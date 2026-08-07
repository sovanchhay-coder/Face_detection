"""Train ResNet50 and EfficientNet-B3 and report the best checkpoint paths."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.models.model_factory import build_model
from src.models.train import train_model
from src.utils.config import DEVICE, MODEL_NAMES
from src.utils.data_utils import build_dataloaders, get_class_weights_tensor


def main():
    train_loader, val_loader, _ = build_dataloaders()
    class_weights = get_class_weights_tensor(DEVICE)

    results = {}
    for model_name in MODEL_NAMES:
        print(f"\n{'=' * 50}")
        print(f"Training model: {model_name}")
        print(f"{'=' * 50}")
        model = build_model(model_name, pretrained=True)
        model = model.to(DEVICE)
        history = train_model(
            model,
            model_name,
            train_loader,
            val_loader,
            class_weights=class_weights,
            device=DEVICE,
        )
        results[model_name] = history

    print("\n\n=== Training summary ===")
    for model_name, history in results.items():
        print(f"{model_name}: {history['best_checkpoint']}")


if __name__ == "__main__":
    main()

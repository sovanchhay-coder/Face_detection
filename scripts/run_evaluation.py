"""Evaluate a trained skin tone classifier on the held-out test set."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



import torch

from src.models.evaluate import evaluate_model, plot_confusion_matrix, save_evaluation_report
from src.models.model_factory import build_model
from src.utils.config import CHECKPOINT_DIR, DEVICE
from src.utils.constants import CLASS_NAMES
from src.utils.data_utils import build_dataloaders


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained skin tone model.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet50", "efficientnet_b3"],
        help="Model architecture to evaluate (resnet50 or efficientnet_b3).",
    )
    args = parser.parse_args()

    # Allow any model name supported by the factory.
    model_name = args.model
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first with: python scripts/run_training.py"
        )

    _, _, test_loader = build_dataloaders()

    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model = model.to(DEVICE)

    print(f"Evaluating {model_name} from {checkpoint_path}")
    metrics = evaluate_model(model, test_loader, device=DEVICE)

    print(f"\nTest accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1:      {metrics['macro_f1']:.4f}")
    print(f"Top-2 accuracy:{metrics['top2_accuracy']:.4f}")
    print("\nPer-class metrics:")
    for cls, scores in metrics["per_class"].items():
        print(
            f"  {cls:12s} "
            f"precision={scores['precision']:.3f} "
            f"recall={scores['recall']:.3f} "
            f"f1={scores['f1-score']:.3f}"
        )

    plot_confusion_matrix(metrics["y_true"], metrics["y_pred"])
    save_evaluation_report(metrics)


if __name__ == "__main__":
    main()

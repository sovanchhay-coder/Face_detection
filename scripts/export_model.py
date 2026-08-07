"""Export the trained best model to ONNX for inference."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))



from src.models.export_onnx import export_best_model


def main():
    parser = argparse.ArgumentParser(description="Export best checkpoint to ONNX.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet50", "efficientnet_b3"],
        help="Model architecture to export.",
    )
    args = parser.parse_args()
    export_best_model(args.model)


if __name__ == "__main__":
    main()

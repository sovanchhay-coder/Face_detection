"""Export a trained PyTorch model to ONNX format."""

import json
from pathlib import Path

import torch

from src.models.model_factory import build_model
from src.utils.config import CHECKPOINT_DIR, FINAL_DIR, IMG_SIZE
from src.utils.constants import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS


def export_to_onnx(
    model_name: str,
    checkpoint_path: Path,
    onnx_path: Path,
    input_size: tuple = (1, 3, IMG_SIZE, IMG_SIZE),
) -> None:
    """Load a trained checkpoint and export it to ONNX."""
    model = build_model(model_name, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(input_size)

    FINAL_DIR.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        opset_version=11,
        dynamo=False,
    )

    label_map = {
        "class_names": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "idx_to_class": IDX_TO_CLASS,
    }
    label_map_path = FINAL_DIR / "label_map.json"
    with open(label_map_path, "w") as f:
        json.dump(label_map, f, indent=2)

    print(f"Exported ONNX model to: {onnx_path}")
    print(f"Saved label map to: {label_map_path}")


def export_best_model(model_name: str = "resnet50") -> Path:
    """Export the best checkpoint for a given model architecture."""
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first with: python scripts/run_training.py"
        )
    onnx_path = FINAL_DIR / "best_model.onnx"
    export_to_onnx(model_name, checkpoint_path, onnx_path)
    return onnx_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export a trained model to ONNX.")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet50", "efficientnet_b3"],
        help="Model architecture to export.",
    )
    args = parser.parse_args()
    export_best_model(args.model)

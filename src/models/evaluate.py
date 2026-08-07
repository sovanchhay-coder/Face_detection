"""Model evaluation utilities."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.config import DEVICE, EVAL_DIR
from src.utils.constants import CLASS_NAMES


def _collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect true labels, predictions, and probabilities from a loader."""
    model.eval()
    y_true = []
    y_pred = []
    y_probs = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    return np.array(y_true), np.array(y_pred), np.array(y_probs)


def _top_k_accuracy(y_true: np.ndarray, y_probs: np.ndarray, k: int) -> float:
    """Compute top-k accuracy."""
    top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
    match = np.any(top_k_preds == y_true[:, None], axis=1)
    return float(match.mean())


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device = DEVICE,
    class_names: List[str] = CLASS_NAMES,
) -> Dict:
    """Evaluate a trained model on the test set and return metrics."""
    y_true, y_pred, y_probs = _collect_predictions(model, test_loader, device)

    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    top2_acc = _top_k_accuracy(y_true, y_probs, k=2)

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "top2_accuracy": float(top2_acc),
        "per_class": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1-score": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in class_names
        },
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
    save_path: Path = EVAL_DIR / "confusion_matrix.png",
) -> None:
    """Plot and save a confusion matrix."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells.
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_evaluation_report(metrics: Dict, save_path: Path = EVAL_DIR / "metrics.json") -> None:
    """Save metrics (excluding large arrays) to JSON."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        k: v
        for k, v in metrics.items()
        if k not in ("y_true", "y_pred")
    }
    with open(save_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved metrics to {save_path}")

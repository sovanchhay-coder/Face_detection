"""PyTorch training utilities for skin tone classification."""

import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.model_factory import get_trainable_params, set_fine_tune
from src.utils.config import (
    CHECKPOINT_DIR,
    DEVICE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS_FINE,
    EPOCHS_HEAD,
    FP16,
    FORCE_FULL_EPOCHS,
    LABEL_SMOOTHING,
    LR_FINE,
    LR_HEAD,
    UNFREEZE_LAYERS,
    WEIGHT_DECAY,
)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    desc: str,
) -> Tuple[float, float]:
    """Run one training or validation epoch.

    Returns:
        (average_loss, accuracy)
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad if is_train else torch.no_grad
    pbar = tqdm(loader, desc=desc)

    with context():
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            if scaler is not None and is_train:
                with torch.amp.autocast(device_type=device.type):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                if is_train:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(loss=loss.item(), acc=correct / total)

    avg_loss = total_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def _train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    checkpoint_path: Path,
    scheduler: Optional[ReduceLROnPlateau] = None,
    patience: int = EARLY_STOPPING_PATIENCE,
) -> Dict[str, list]:
    """Train a model stage with early stopping."""
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    effective_patience = 0 if FORCE_FULL_EPOCHS else patience

    if FORCE_FULL_EPOCHS:
        print("Full-epoch mode enabled: early stopping is disabled.")

    for epoch in range(epochs):
        start = time.time()
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            desc=f"Epoch {epoch + 1}/{epochs} [train]",
        )
        val_loss, val_acc = _run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            scaler,
            desc=f"Epoch {epoch + 1}/{epochs} [val]",
        )
        elapsed = time.time() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if scheduler is not None:
            scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Saved best checkpoint to {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        if effective_patience > 0 and epochs_without_improvement >= effective_patience:
            print(f"Early stopping after {epoch + 1} epochs.")
            break

    return history


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: Optional[torch.Tensor] = None,
    device: torch.device = DEVICE,
) -> Dict[str, list]:
    """Train a model end-to-end: head first, then fine-tune."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"

    scaler = torch.amp.GradScaler("cuda") if FP16 and device.type == "cuda" else None
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=LABEL_SMOOTHING
    )

    # Stage 1: Train the classification head.
    print(f"\n=== Training head of {model_name} ===")
    optimizer = AdamW(
        get_trainable_params(model), lr=LR_HEAD, weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    history_head = _train_stage(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        EPOCHS_HEAD,
        device,
        scaler,
        checkpoint_path,
        scheduler=scheduler,
    )

    # Stage 2: Fine-tune the last few feature blocks.
    print(f"\n=== Fine-tuning {model_name} ===")
    set_fine_tune(model, UNFREEZE_LAYERS)
    optimizer = AdamW(
        get_trainable_params(model), lr=LR_FINE, weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-7
    )
    history_fine = _train_stage(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        EPOCHS_FINE,
        device,
        scaler,
        checkpoint_path,
        scheduler=scheduler,
    )

    # Load best weights.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    return {
        "head": history_head,
        "fine": history_fine,
        "best_checkpoint": str(checkpoint_path),
    }

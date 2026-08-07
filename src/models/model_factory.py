"""Model factory for transfer-learning skin tone classifiers."""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models.efficientnet import EfficientNet_B3_Weights
from torchvision.models.resnet import ResNet50_Weights

from src.utils.config import DROPOUT, NUM_CLASSES, UNFREEZE_LAYERS


def _build_head(in_features: int, num_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Dropout(DROPOUT),
        nn.Linear(in_features, num_classes),
    )


def _freeze_all(model: nn.Module) -> None:
    """Freeze every trainable parameter in the backbone."""
    for param in model.parameters():
        param.requires_grad = False


def _get_feature_blocks(model: nn.Module) -> list:
    """Return the list of backbone blocks that can be progressively unfrozen."""
    if hasattr(model, "features"):
        # EfficientNet-style: sequential features.
        return list(model.features.children())
    elif hasattr(model, "layer1"):
        # ResNet-style: residual stages.
        return [model.layer1, model.layer2, model.layer3, model.layer4]
    else:
        raise ValueError("Unsupported backbone architecture for progressive unfreezing.")


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build a pretrained CNN with a custom classification head.

    Supported model_name values: 'resnet50', 'efficientnet_b3'.
    """
    if model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        _freeze_all(model)
        in_features = model.fc.in_features
        model.fc = _build_head(in_features, num_classes)

    elif model_name == "efficientnet_b3":
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b3(weights=weights)
        for param in model.features.parameters():
            param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = _build_head(in_features, num_classes)

    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    return model


def set_fine_tune(model: nn.Module, unfreeze_blocks: int = UNFREEZE_LAYERS) -> None:
    """Unfreeze the last N feature blocks for fine-tuning."""
    feature_blocks = _get_feature_blocks(model)
    if unfreeze_blocks >= len(feature_blocks):
        unfreeze_blocks = len(feature_blocks)

    for block in feature_blocks[-unfreeze_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def get_trainable_params(model: nn.Module):
    """Return parameters that currently require gradients."""
    return (p for p in model.parameters() if p.requires_grad)

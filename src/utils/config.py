"""Central configuration and hyperparameters."""

from pathlib import Path
import torch

from src.utils.constants import NUM_CLASSES

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "dataset"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_DIRS = {
    "train": DATA_DIR / "train",
    "validation": DATA_DIR / "validation",
    "test": DATA_DIR / "test",
}

METADATA_DIR = DATA_DIR / "metadata"
DATASET_CSV = METADATA_DIR / "dataset.csv"
CLASS_WEIGHTS_JSON = METADATA_DIR / "class_weights.json"

MODELS_DIR = ROOT_DIR / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
FINAL_DIR = MODELS_DIR / "final"
EVAL_DIR = MODELS_DIR / "eval"
FACE_DETECTOR_MODEL = MODELS_DIR / "face_detector.tflite"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_SIZE = 224
# Default tuned for Google Colab Pro (L4, ~24 GB VRAM).
# For a local 4 GB GPU, lower this to 16 and reduce epochs.
BATCH_SIZE = 64
NUM_WORKERS = 0

MODEL_NAMES = ["resnet50", "efficientnet_b3"]

# Two-stage transfer-learning schedule.
# Tuned for Colab Pro: 150 epochs total per model (100 head + 50 fine-tune).
LR_HEAD = 2e-4
LR_FINE = 2e-5
EPOCHS_HEAD = 100
EPOCHS_FINE = 50
# Set to 0 to disable early stopping and always run all epochs.
EARLY_STOPPING_PATIENCE = 0
# Hard safety switch: when True, always run all configured epochs.
FORCE_FULL_EPOCHS = True

# Number of final feature blocks to unfreeze during fine-tuning.
# ResNet50: layer3 + layer4 (last 2 residual stages).
# EfficientNet-B3: last 4 MBConv blocks.
UNFREEZE_LAYERS = 4

# Regularization.
DROPOUT = 0.3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05

# Enable mixed precision automatically when a CUDA GPU is available.
FP16 = torch.cuda.is_available()

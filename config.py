"""
Central settings for the project.

Musculoskeletal Abnormality Detection using pretrained CNN models
and ensemble learning (MURA dataset).

Edit DATASET_PATH below if you unzip MURA somewhere else.
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset location
# Point this at the folder that CONTAINS "train" and "valid".
# The official download unzips to ".../MURA-v1.1/train", ".../MURA-v1.1/valid".
# Both "data/MURA-v1.1" and "data/MURA" are detected automatically.
# ---------------------------------------------------------------------------
DATASET_PATH = PROJECT_DIR / "data" / "MURA-v1.1"

# ---------------------------------------------------------------------------
# Output folders
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_DIR / "models"          # trained .pth files
OUTPUTS_DIR = PROJECT_DIR / "outputs"        # metrics, plots, confusion matrices

# ---------------------------------------------------------------------------
# Training settings (same as the original notebook unless noted)
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 264
EPOCHS = 20
PATIENCE = 5                 # early stopping on validation AUC
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# The notebook used batch 64 on a 40 GB H100.
# An RTX 4060 Laptop GPU has 8 GB, so these are smaller.
# If you get "CUDA out of memory", halve the number for that model.
BATCH_SIZES = {
    "resnet50": 32,
    "vgg16": 16,
    "xception": 32,
}

# Windows works best with a few workers. Set to 0 if training freezes.
NUM_WORKERS = 2

# ---------------------------------------------------------------------------
# Models and ensemble
# ---------------------------------------------------------------------------
MODEL_NAMES = ["resnet50", "vgg16", "xception"]

MODEL_LABELS = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "xception": "Xception",
}

# Weighted soft voting weights from the original study (best ensemble).
ENSEMBLE_WEIGHTS = {
    "resnet50": 0.43,
    "vgg16": 0.37,
    "xception": 0.20,
}

THRESHOLD = 0.5

# File names the original notebook produced. If you copy those files into
# the models folder, the app and evaluate.py will pick them up too.
LEGACY_FILENAMES = {
    "resnet50": "resnetimprove.pth",
    "vgg16": "vggimprove.pth",
    "xception": "xceptionimprove.pth",
}

# Results reported in the original notebook (validation set), for comparison.
ORIGINAL_RESULTS = {
    "ResNet50": {"Accuracy": 0.8273, "Precision": 0.8434, "Recall": 0.7850, "F1 Score": 0.8131, "ROC AUC": 0.8894},
    "VGG16": {"Accuracy": 0.8273, "Precision": 0.8498, "Recall": 0.7765, "F1 Score": 0.8115, "ROC AUC": 0.8876},
    "Xception": {"Accuracy": 0.8123, "Precision": 0.8849, "Recall": 0.6987, "F1 Score": 0.7809, "ROC AUC": 0.8789},
    "Soft Voting": {"Accuracy": 0.8370, "Precision": 0.8842, "Recall": 0.7588, "F1 Score": 0.8167, "ROC AUC": 0.9000},
    "Hard Voting": {"Accuracy": 0.8352, "Precision": 0.8814, "Recall": 0.7575, "F1 Score": 0.8148, "ROC AUC": 0.8320},
    "Weighted Soft Voting": {"Accuracy": 0.8386, "Precision": 0.8778, "Recall": 0.7699, "F1 Score": 0.8203, "ROC AUC": 0.9000},
}


def resolve_dataset_path() -> Path:
    """Find the folder that holds train/ and valid/."""
    candidates = [
        DATASET_PATH,
        PROJECT_DIR / "data" / "MURA-v1.1",
        PROJECT_DIR / "data" / "MURA",
        PROJECT_DIR / "data",
        PROJECT_DIR / "MURA-v1.1",
        PROJECT_DIR / "MURA",
    ]
    for c in candidates:
        if (c / "train").is_dir() and (c / "valid").is_dir():
            return c
    return DATASET_PATH


def model_path(name: str) -> Path:
    return MODELS_DIR / f"{name}.pth"


def find_weights(name: str):
    """Return the trained weights file for a model, or None."""
    for p in (model_path(name), MODELS_DIR / LEGACY_FILENAMES[name], PROJECT_DIR / LEGACY_FILENAMES[name]):
        if p.is_file():
            return p
    return None

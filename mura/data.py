"""
Dataset loading and preprocessing (Gaussian blur + CLAHE), as in the notebook.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import IMG_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}

# ---------------------------------------------------------------------------
# Building the image table
# ---------------------------------------------------------------------------

def create_dataframe(split_path: Path, split_name: str) -> pd.DataFrame:
    """
    Walk MURA's folder layout:
        <split>/XR_<BODYPART>/<patient>/<studyN_positive|negative>/imageN.png
    A study folder name containing "positive" means abnormal (label 1).
    """
    records = []
    split_path = Path(split_path)
    for body_part in sorted(split_path.iterdir()):
        if not body_part.is_dir():
            continue
        body_name = body_part.name.replace("XR_", "")
        for patient in sorted(body_part.iterdir()):
            if not patient.is_dir():
                continue
            for study in sorted(patient.iterdir()):
                if not study.is_dir():
                    continue
                label = 1 if "positive" in study.name else 0
                for image_path in sorted(study.iterdir()):
                    # skip macOS "._" resource files that ship in some MURA zips
                    if image_path.name.startswith(".") or image_path.suffix.lower() not in IMAGE_EXTS:
                        continue
                    records.append({
                        "image_path": str(image_path),
                        "label": label,
                        "study_label": "Positive" if label else "Negative",
                        "body_part": body_name,
                        "patient_id": patient.name,
                        "study_id": study.name,
                        "split": split_name,
                    })
    return pd.DataFrame(records)


def load_dataframes(dataset_path: Path):
    train_df = create_dataframe(Path(dataset_path) / "train", "train")
    valid_df = create_dataframe(Path(dataset_path) / "valid", "valid")
    return train_df, valid_df

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def apply_gaussian(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(gray, (5, 5), 0)


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    return _clahe.apply(gray)


def preprocess_gray(gray: np.ndarray) -> np.ndarray:
    """Grayscale uint8 -> Gaussian blur -> CLAHE -> 3-channel RGB."""
    gray = apply_clahe(apply_gaussian(gray))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def load_image(path) -> np.ndarray:
    gray = np.array(Image.open(path).convert("L"))
    return preprocess_gray(gray)

# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.Rotate(limit=5, border_mode=cv2.BORDER_CONSTANT, p=0.5),
    # same as the notebook's ShiftScaleRotate(shift 0.02, scale 0.05, rotate 0)
    A.Affine(
        translate_percent=(-0.02, 0.02),
        scale=(0.95, 1.05),
        rotate=0,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.3,
    ),
    A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.3),
    A.GaussianBlur(blur_limit=(3, 5), p=0.15),
    A.GaussNoise(std_range=(0.01, 0.03), p=0.15),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])


class MURADataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = load_image(row["image_path"])
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image, torch.tensor(row["label"], dtype=torch.float32)

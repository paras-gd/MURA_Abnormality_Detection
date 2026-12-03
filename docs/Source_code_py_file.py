# Source code exported from: Mura Study Final.ipynb
# Original notebook contains 113 code cells.

# %% [Cell 1]
import os
import random
import warnings


import cv2
import timm
import torch
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from PIL import Image

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    cohen_kappa_score
)

import albumentations as A
from albumentations.pytorch import ToTensorV2


warnings.filterwarnings("ignore")

# %% [Cell 2]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device)

print(torch.cuda.get_device_name(0))

# %% [Cell 3]
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)

torch.cuda.manual_seed(SEED)

torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True

torch.backends.cudnn.benchmark = False

# %% [Cell 4]
folders = [
    "models",
    "outputs",
    "outputs/checkpoints",
    "outputs/confusion_matrices",
    "outputs/plots",
    "outputs/predictions",
    "outputs/metrics"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# %% [Cell 5]
x = torch.randn(4, 3, 384, 384).to(device)

print(x.shape)
print(x.device)

# %% [Cell 6]
import os
import glob
import pandas as pd

# %% [Cell 7]
from pathlib import Path
DATASET_PATH = Path("/workspace/MURA")

TRAIN_PATH = DATASET_PATH / "train"
VALID_PATH = DATASET_PATH / "valid"

print(TRAIN_PATH.exists())
print(VALID_PATH.exists())

# %% [Cell 8]
from pathlib import Path
import pandas as pd


def create_dataframe(split_path: Path, split_name: str):

    records = []

    for body_part in sorted(split_path.iterdir()):

        if not body_part.is_dir():
            continue

        body_name = body_part.name.replace("XR_", "")

        for patient in sorted(body_part.iterdir()):

            if not patient.is_dir():
                continue

            patient_name = patient.name

            for study in sorted(patient.iterdir()):

                if not study.is_dir():
                    continue

                study_name = study.name

                label = 1 if "positive" in study_name else 0

                study_label = "Positive" if label else "Negative"

                for image_path in sorted(study.glob("*.png")):

                    records.append({
                        "image_path": image_path,
                        "label": label,
                        "study_label": study_label,
                        "body_part": body_name,
                        "patient_id": patient_name,
                        "study_id": study_name,
                        "split": split_name
                    })

    return pd.DataFrame(records)

# %% [Cell 9]
train_df = create_dataframe(TRAIN_PATH, "train")
valid_df = create_dataframe(VALID_PATH, "valid")

# %% [Cell 10]
print("Training Images :", len(train_df))
print("Validation Images :", len(valid_df))

train_df.head()

# %% [Cell 11]
print(train_df["label"].value_counts())

print()

print(valid_df["label"].value_counts())

# %% [Cell 12]
train_df["body_part"].value_counts().sort_index()

# %% [Cell 13]
print(train_df.info())

# %% [Cell 14]
def apply_gaussian(image):
    return cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

# %% [Cell 15]
clahe_processor = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

def apply_clahe(image):
    return clahe_processor.apply(image)

# %% [Cell 16]
from PIL import Image

def load_image(path):

    image = Image.open(path).convert("L")

    image = np.array(image)

    image = apply_gaussian(image)

    image = apply_clahe(image)

    image = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB
    )

    return image

# %% [Cell 17]
sample_path = train_df.iloc[0]["image_path"]

original = np.array(Image.open(sample_path).convert("L"))

gaussian = apply_gaussian(original)

clahe_image = apply_clahe(gaussian)

plt.figure(figsize=(18,6))

plt.subplot(1,3,1)
plt.imshow(original, cmap="gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(gaussian, cmap="gray")
plt.title("Gaussian Blur")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(clahe_image, cmap="gray")
plt.title("Gaussian + CLAHE")
plt.axis("off")

plt.show()

# %% [Cell 18]
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

IMG_SIZE = 264

train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),

    A.HorizontalFlip(p=0.5),

    A.Rotate(
        limit=5,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.5
    ),

    A.ShiftScaleRotate(
        shift_limit=0.02,
        scale_limit=0.05,
        rotate_limit=0,
        border_mode=cv2.BORDER_CONSTANT,
        p=0.3
    ),

    A.RandomBrightnessContrast(
        brightness_limit=0.05,
        contrast_limit=0.05,
        p=0.3
    ),

    A.GaussianBlur(
        blur_limit=(3, 5),
        p=0.15
    ),

    A.GaussNoise(
        std_range=(0.01, 0.03),
        p=0.15
    ),

    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),

    ToTensorV2()
])

# %% [Cell 19]
val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),

    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),

    ToTensorV2()
])

# %% [Cell 20]
from torch.utils.data import Dataset

class MURADataset(Dataset):

    def __init__(self, dataframe, transform=None):

        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, idx):

        row = self.dataframe.iloc[idx]

        image = load_image(row["image_path"])

        label = row["label"]

        if self.transform is not None:

            image = self.transform(image=image)["image"]

        return image, torch.tensor(label, dtype=torch.float32)

# %% [Cell 21]
train_dataset = MURADataset(
    train_df,
    transform=train_transform
)

valid_dataset = MURADataset(
    valid_df,
    transform=val_transform
)

# %% [Cell 22]
print(len(train_dataset))
print(len(valid_dataset))

# %% [Cell 23]
print(len(train_dataset))
print(len(valid_dataset))

# %% [Cell 24]
image, label = train_dataset[0]

print(image.shape)
print(image.dtype)
print(label)

# %% [Cell 25]
image, label = train_dataset[0]

image = image.permute(1, 2, 0).numpy()

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

image = image * std + mean

image = np.clip(image, 0, 1)

plt.figure(figsize=(6,6))
plt.imshow(image)
plt.title(f"Label : {label.item()}")
plt.axis("off")
plt.show()

# %% [Cell 26]
wrist_df = valid_df[valid_df["body_part"] == "WRIST"]

wrist_dataset = MURADataset(
    wrist_df,
    transform=val_transform
)

# %% [Cell 27]
BATCH_SIZE = 64
NUM_WORKERS = min(8, os.cpu_count())
PIN_MEMORY = torch.cuda.is_available()

# %% [Cell 28]
from torch.utils.data import Dataset, DataLoader
train_dataset = MURADataset(train_df, transform=train_transform)
valid_dataset = MURADataset(valid_df, transform=val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    persistent_workers=NUM_WORKERS > 0
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    persistent_workers=NUM_WORKERS > 0
)

# %% [Cell 29]
images, labels = next(iter(train_loader))

print("Images :", images.shape)
print("Labels :", labels.shape)

print(images.dtype)
print(labels.dtype)

# %% [Cell 30]
images = images.to(device, non_blocking=True)
labels = labels.float().to(device, non_blocking=True)

print(images.device)
print(labels.device)

# %% [Cell 31]
print("Training Batches :", len(train_loader))
print("Validation Batches :", len(valid_loader))

# %% [Cell 32]
import torch.nn as nn

from torchvision.models import resnet50, ResNet50_Weights

# %% [Cell 33]
weights = ResNet50_Weights.DEFAULT

model = resnet50(weights=weights)

# %% [Cell 34]
print(model)

# %% [Cell 35]
for param in model.parameters():
    param.requires_grad = True

# %% [Cell 36]
num_features = model.fc.in_features

model.fc = nn.Sequential(
   
    nn.Dropout(0.4),
    
    nn.Linear(num_features, 1)
)

# %% [Cell 37]
model = model.to(device)

print(model)

# %% [Cell 38]
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable Parameters : {trainable:,}")
print(f"Total Parameters     : {total:,}")

# %% [Cell 39]
criterion = nn.BCEWithLogitsLoss()

# %% [Cell 40]
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

# %% [Cell 41]
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# %% [Cell 42]
scaler = torch.amp.GradScaler("cuda")

# %% [Cell 43]
EPOCHS = 20

best_auc = 0.0

history = {
    "train_loss": [],
    "valid_loss": [],
    "train_acc": [],
    "valid_acc": [],
    "valid_auc": []
}

# %% [Cell 44]
from sklearn.metrics import accuracy_score

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0

    predictions = []
    targets = []

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        preds = (torch.sigmoid(outputs) > 0.5).float()

        predictions.extend(preds.cpu().numpy())

        targets.extend(labels.cpu().numpy())

    accuracy = accuracy_score(targets, predictions)

    loss = running_loss / len(loader)

    return loss, accuracy

# %% [Cell 45]
from sklearn.metrics import roc_auc_score

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    predictions = []
    probabilities = []
    targets = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast("cuda"):

                outputs = model(images)

                loss = criterion(outputs, labels)

            running_loss += loss.item()

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            predictions.extend(preds.cpu().numpy())

            probabilities.extend(probs.cpu().numpy())

            targets.extend(labels.cpu().numpy())

    loss = running_loss / len(loader)

    accuracy = accuracy_score(targets, predictions)

    auc = roc_auc_score(targets, probabilities)

    return loss, accuracy, auc

# %% [Cell 46]
PATIENCE = 5

best_auc = 0.0
patience_counter = 0

# %% [Cell 47]
for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion
    )

    valid_loss, valid_acc, valid_auc = validate(
        model,
        valid_loader,
        criterion
    )

    scheduler.step(valid_auc)

    history["train_loss"].append(train_loss)
    history["valid_loss"].append(valid_loss)
    history["train_acc"].append(train_acc)
    history["valid_acc"].append(valid_acc)
    history["valid_auc"].append(valid_auc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Valid Loss: {valid_loss:.4f} | "
        f"Valid Acc: {valid_acc:.4f} | "
        f"Valid AUC: {valid_auc:.4f}"
    )

    if valid_auc > best_auc:

        best_auc = valid_auc
        patience_counter = 0

        torch.save(model.state_dict(), "resnetimprove.pth")

        print("Best model saved.")

    else:

        patience_counter += 1
        

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")

        break

# %% [Cell 48]
model.load_state_dict(torch.load("resnetimprove.pth"))

model.eval()

# %% [Cell 49]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs).squeeze()

            predictions = (probabilities >= 0.5).float()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities.cpu().numpy())

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC AUC": roc_auc_score(y_true, y_prob)
    }

    return results, y_true, y_pred

# %% [Cell 50]
results, y_true, y_pred = evaluate_model(
    model,
    valid_loader
)

results

# %% [Cell 51]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.show()

# %% [Cell 52]
print(classification_report(y_true, y_pred))

# %% [Cell 53]
body_parts = sorted(valid_df["body_part"].unique())

all_results = []

for body_part in body_parts:

    body_df = valid_df[valid_df["body_part"] == body_part]

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    metrics, _, _ = evaluate_model(
        model,
        body_loader
    )

    metrics["Body Part"] = body_part

    all_results.append(metrics)

# %% [Cell 54]
results_df = pd.DataFrame(all_results)

results_df

# %% [Cell 55]
from torchvision.models import vgg16, VGG16_Weights
import torch.nn as nn

# %% [Cell 56]
weights = VGG16_Weights.DEFAULT

model = vgg16(weights=weights)

# %% [Cell 57]
for param in model.features.parameters():
    param.requires_grad = True

# %% [Cell 58]
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(25088, 1)
)

# %% [Cell 59]
model = model.to(device)

print(model)

# %% [Cell 60]
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())

print(f"Trainable Parameters : {trainable:,}")
print(f"Total Parameters     : {total:,}")

# %% [Cell 61]
criterion = nn.BCEWithLogitsLoss()

# %% [Cell 62]
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

# %% [Cell 63]
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# %% [Cell 64]
scaler = torch.amp.GradScaler("cuda")

# %% [Cell 65]
EPOCHS = 20

best_auc = 0.0

history = {
    "train_loss": [],
    "valid_loss": [],
    "train_acc": [],
    "valid_acc": [],
    "valid_auc": []
}

# %% [Cell 66]
from sklearn.metrics import accuracy_score

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0

    predictions = []
    targets = []

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        preds = (torch.sigmoid(outputs) > 0.5).float()

        predictions.extend(preds.cpu().numpy())

        targets.extend(labels.cpu().numpy())

    accuracy = accuracy_score(targets, predictions)

    loss = running_loss / len(loader)

    return loss, accuracy

# %% [Cell 67]
from sklearn.metrics import roc_auc_score

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    predictions = []
    probabilities = []
    targets = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast("cuda"):

                outputs = model(images)

                loss = criterion(outputs, labels)

            running_loss += loss.item()

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            predictions.extend(preds.cpu().numpy())

            probabilities.extend(probs.cpu().numpy())

            targets.extend(labels.cpu().numpy())

    loss = running_loss / len(loader)

    accuracy = accuracy_score(targets, predictions)

    auc = roc_auc_score(targets, probabilities)

    return loss, accuracy, auc

# %% [Cell 68]
PATIENCE = 5

best_auc = 0.0
patience_counter = 0

# %% [Cell 69]
for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion
    )

    valid_loss, valid_acc, valid_auc = validate(
        model,
        valid_loader,
        criterion
    )

    scheduler.step(valid_auc)

    history["train_loss"].append(train_loss)
    history["valid_loss"].append(valid_loss)
    history["train_acc"].append(train_acc)
    history["valid_acc"].append(valid_acc)
    history["valid_auc"].append(valid_auc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Valid Loss: {valid_loss:.4f} | "
        f"Valid Acc: {valid_acc:.4f} | "
        f"Valid AUC: {valid_auc:.4f}"
    )

    if valid_auc > best_auc:

        best_auc = valid_auc
        patience_counter = 0

        torch.save(model.state_dict(), "vggimprove.pth")

        print("Best model saved.")

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")

        break

# %% [Cell 70]
model.load_state_dict(torch.load("vggimprove.pth"))

model.eval()

# %% [Cell 71]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs).squeeze()

            predictions = (probabilities >= 0.5).float()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities.cpu().numpy())

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC AUC": roc_auc_score(y_true, y_prob)
    }

    return results, y_true, y_pred

# %% [Cell 72]
results, y_true, y_pred = evaluate_model(
    model,
    valid_loader
)

results

# %% [Cell 73]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.show()

# %% [Cell 74]
print(classification_report(y_true, y_pred))

# %% [Cell 75]
body_parts = sorted(valid_df["body_part"].unique())

all_results = []

for body_part in body_parts:

    body_df = valid_df[valid_df["body_part"] == body_part]

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    metrics, _, _ = evaluate_model(
        model,
        body_loader
    )

    metrics["Body Part"] = body_part

    all_results.append(metrics)

# %% [Cell 76]
results_df = pd.DataFrame(all_results)

results_df

# %% [Cell 77]
import timm
import torch.nn as nn

model = timm.create_model(
    "xception",
    pretrained=True,
    num_classes=0
)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.num_features, 1)
)

# %% [Cell 78]
print(model)

# %% [Cell 79]
model = model.to(device)

# %% [Cell 80]
criterion = nn.BCEWithLogitsLoss()

# %% [Cell 81]
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

# %% [Cell 82]
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# %% [Cell 83]
best_auc = 0.0
patience_counter = 0

history = {
    "train_loss": [],
    "valid_loss": [],
    "train_acc": [],
    "valid_acc": [],
    "valid_auc": []
}

# %% [Cell 84]
scaler = torch.amp.GradScaler("cuda")

# %% [Cell 85]
EPOCHS = 20
PATIENCE = 5

best_auc = 0.0
patience_counter = 0

history = {
    "train_loss": [],
    "valid_loss": [],
    "train_acc": [],
    "valid_acc": [],
    "valid_auc": []
}

# %% [Cell 86]
import timm
import torch.nn as nn

# %% [Cell 87]
from sklearn.metrics import accuracy_score

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()

    running_loss = 0.0

    predictions = []
    targets = []

    for images, labels in loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item()

        preds = (torch.sigmoid(outputs) > 0.5).float()

        predictions.extend(preds.cpu().numpy())

        targets.extend(labels.cpu().numpy())

    accuracy = accuracy_score(targets, predictions)

    loss = running_loss / len(loader)

    return loss, accuracy

# %% [Cell 88]
from sklearn.metrics import roc_auc_score

def validate(model, loader, criterion):

    model.eval()

    running_loss = 0.0

    predictions = []
    probabilities = []
    targets = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)

            with torch.amp.autocast("cuda"):

                outputs = model(images)

                loss = criterion(outputs, labels)

            running_loss += loss.item()

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.5).float()

            predictions.extend(preds.cpu().numpy())

            probabilities.extend(probs.cpu().numpy())

            targets.extend(labels.cpu().numpy())

    loss = running_loss / len(loader)

    accuracy = accuracy_score(targets, predictions)

    auc = roc_auc_score(targets, probabilities)

    return loss, accuracy, auc

# %% [Cell 89]
PATIENCE = 5

best_auc = 0.0
patience_counter = 0

# %% [Cell 90]
for epoch in range(EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion
    )

    valid_loss, valid_acc, valid_auc = validate(
        model,
        valid_loader,
        criterion
    )

    scheduler.step(valid_auc)

    history["train_loss"].append(train_loss)
    history["valid_loss"].append(valid_loss)
    history["train_acc"].append(train_acc)
    history["valid_acc"].append(valid_acc)
    history["valid_auc"].append(valid_auc)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Valid Loss: {valid_loss:.4f} | "
        f"Valid Acc: {valid_acc:.4f} | "
        f"Valid AUC: {valid_auc:.4f}"
    )

    if valid_auc > best_auc:

        best_auc = valid_auc
        patience_counter = 0

        torch.save(model.state_dict(), "xceptionimprove.pth")

        print("Best model saved.")

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("Early stopping triggered.")

        break

# %% [Cell 91]
model.load_state_dict(torch.load("xceptionimprove.pth"))

model.eval()

# %% [Cell 92]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

def evaluate_model(model, loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs).squeeze()

            predictions = (probabilities >= 0.5).float()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predictions.cpu().numpy())
            y_prob.extend(probabilities.cpu().numpy())

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC AUC": roc_auc_score(y_true, y_prob)
    }

    return results, y_true, y_pred

# %% [Cell 93]
results, y_true, y_pred = evaluate_model(
    model,
    valid_loader
)

results

# %% [Cell 94]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.show()

# %% [Cell 95]
print(classification_report(y_true, y_pred))

# %% [Cell 96]
body_parts = sorted(valid_df["body_part"].unique())

all_results = []

for body_part in body_parts:

    body_df = valid_df[valid_df["body_part"] == body_part]

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    metrics, _, _ = evaluate_model(
        model,
        body_loader
    )

    metrics["Body Part"] = body_part

    all_results.append(metrics)

# %% [Cell 97]
results_df = pd.DataFrame(all_results)

results_df

# %% [Cell 98]
from torchvision.models import resnet50, ResNet50_Weights
import torch.nn as nn

resnet_model = resnet50(weights=ResNet50_Weights.DEFAULT)

num_features = resnet_model.fc.in_features

resnet_model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(num_features, 1)
)

resnet_model.load_state_dict(torch.load("resnetimprove.pth", map_location=device))
resnet_model.to(device)
resnet_model.eval()

# %% [Cell 99]
from torchvision.models import vgg16, VGG16_Weights

vgg_model = vgg16(weights=VGG16_Weights.DEFAULT)

vgg_model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(25088, 1)
)

vgg_model.load_state_dict(torch.load("vggimprove.pth", map_location=device))
vgg_model.to(device)
vgg_model.eval()

# %% [Cell 100]
import timm
import torch.nn as nn

model = timm.create_model(
    "xception",
    pretrained=True,
    num_classes=0
)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.num_features, 1)
)

# %% [Cell 101]
model.load_state_dict(
    torch.load("xceptionimprove.pth", map_location=device)
)

model.to(device)
model.eval()

# %% [Cell 102]
import numpy as np
import torch

def get_predictions(model, dataloader):

    model.eval()

    probs = []
    preds = []
    labels = []

    with torch.no_grad():

        for images, targets in dataloader:

            images = images.to(device)

            outputs = model(images)

            probabilities = torch.sigmoid(outputs)

            predictions = (probabilities >= 0.5).float()

            probs.extend(probabilities.cpu().numpy().ravel())
            preds.extend(predictions.cpu().numpy().ravel())
            labels.extend(targets.numpy().ravel())

    return (
        np.array(probs),
        np.array(preds),
        np.array(labels)
    )

# %% [Cell 103]
resnet_probs, resnet_preds, labels = get_predictions(
    resnet_model,
    valid_loader
)

vgg_probs, vgg_preds, _ = get_predictions(
    vgg_model,
    valid_loader
)

xception_probs, xception_preds, _ = get_predictions(
    model,
    valid_loader
)

# %% [Cell 104]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

soft_probs = (
    resnet_probs +
    vgg_probs +
    xception_probs
) / 3.0

soft_preds = (soft_probs >= 0.5).astype(int)

soft_metrics = {
    "Accuracy": accuracy_score(labels, soft_preds),
    "Precision": precision_score(labels, soft_preds),
    "Recall": recall_score(labels, soft_preds),
    "F1 Score": f1_score(labels, soft_preds),
    "ROC AUC": roc_auc_score(labels, soft_probs)
}

print(pd.DataFrame([soft_metrics]).round(4))

# %% [Cell 105]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(labels, soft_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    cmap="viridis",
    values_format="d"
)

plt.title("Soft Voting Confusion Matrix")
plt.show()

# %% [Cell 106]
body_parts = sorted(valid_df["body_part"].unique())

body_results = []

for body_part in body_parts:

    body_df = valid_df[
        valid_df["body_part"] == body_part
    ].reset_index(drop=True)

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    res_prob, _, y_true = get_predictions(
        resnet_model,
        body_loader
    )

    vgg_prob, _, _ = get_predictions(
        vgg_model,
        body_loader
    )

    x_prob, _, _ = get_predictions(
        model,
        body_loader
    )

    soft_prob = (
        res_prob +
        vgg_prob +
        x_prob
    ) / 3.0

    soft_pred = (soft_prob >= 0.5).astype(int)

    body_results.append({
        "Body Part": body_part,
        "Accuracy": accuracy_score(y_true, soft_pred),
        "Precision": precision_score(y_true, soft_pred),
        "Recall": recall_score(y_true, soft_pred),
        "F1 Score": f1_score(y_true, soft_pred),
        "ROC AUC": roc_auc_score(y_true, soft_prob)
    })

soft_results_df = (
    pd.DataFrame(body_results)
    .round(4)
)

display(soft_results_df)

# %% [Cell 107]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

votes = np.stack([
    resnet_preds,
    vgg_preds,
    xception_preds
], axis=1)

hard_preds = (votes.sum(axis=1) >= 2).astype(int)

hard_metrics = {
    "Accuracy": accuracy_score(labels, hard_preds),
    "Precision": precision_score(labels, hard_preds),
    "Recall": recall_score(labels, hard_preds),
    "F1 Score": f1_score(labels, hard_preds),
    "ROC AUC": roc_auc_score(labels, hard_preds)
}

print(pd.DataFrame([hard_metrics]).round(4))

# %% [Cell 108]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(labels, hard_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    cmap="viridis",
    values_format="d"
)

plt.title("Hard Voting Confusion Matrix")
plt.show()

# %% [Cell 109]
body_parts = sorted(valid_df["body_part"].unique())

hard_results = []

for body_part in body_parts:

    body_df = valid_df[
        valid_df["body_part"] == body_part
    ].reset_index(drop=True)

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    _, res_pred, y_true = get_predictions(
        resnet_model,
        body_loader
    )

    _, vgg_pred, _ = get_predictions(
        vgg_model,
        body_loader
    )

    _, x_pred, _ = get_predictions(
        model,
        body_loader
    )

    votes = np.stack([
        res_pred,
        vgg_pred,
        x_pred
    ], axis=1)

    hard_pred = (votes.sum(axis=1) >= 2).astype(int)

    hard_results.append({
        "Body Part": body_part,
        "Accuracy": accuracy_score(y_true, hard_pred),
        "Precision": precision_score(y_true, hard_pred),
        "Recall": recall_score(y_true, hard_pred),
        "F1 Score": f1_score(y_true, hard_pred),
        "ROC AUC": roc_auc_score(y_true, hard_pred)
    })

hard_results_df = (
    pd.DataFrame(hard_results)
    .round(4)
)

display(hard_results_df)

# %% [Cell 110]
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

w_resnet = 0.43
w_vgg = 0.37
w_xception = 0.20

weighted_probs = (
    w_resnet * resnet_probs +
    w_vgg * vgg_probs +
    w_xception * xception_probs
)

weighted_preds = (weighted_probs >= 0.5).astype(int)

weighted_metrics = {
    "Accuracy": accuracy_score(labels, weighted_preds),
    "Precision": precision_score(labels, weighted_preds),
    "Recall": recall_score(labels, weighted_preds),
    "F1 Score": f1_score(labels, weighted_preds),
    "ROC AUC": roc_auc_score(labels, weighted_probs)
}

print(pd.DataFrame([weighted_metrics]).round(4))

# %% [Cell 111]
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

cm = confusion_matrix(labels, weighted_preds)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    cmap="viridis",
    values_format="d"
)

plt.title("Weighted Soft Voting Confusion Matrix")
plt.show()

# %% [Cell 112]
body_parts = sorted(valid_df["body_part"].unique())

weighted_results = []

for body_part in body_parts:

    body_df = valid_df[
        valid_df["body_part"] == body_part
    ].reset_index(drop=True)

    body_dataset = MURADataset(
        body_df,
        transform=val_transform
    )

    body_loader = DataLoader(
        body_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    res_prob, _, y_true = get_predictions(
        resnet_model,
        body_loader
    )

    vgg_prob, _, _ = get_predictions(
        vgg_model,
        body_loader
    )

    x_prob, _, _ = get_predictions(
        model,
        body_loader
    )

    weighted_prob = (
        w_resnet * res_prob +
        w_vgg * vgg_prob +
        w_xception * x_prob
    )

    weighted_pred = (weighted_prob >= 0.5).astype(int)

    weighted_results.append({
        "Body Part": body_part,
        "Accuracy": accuracy_score(y_true, weighted_pred),
        "Precision": precision_score(y_true, weighted_pred),
        "Recall": recall_score(y_true, weighted_pred),
        "F1 Score": f1_score(y_true, weighted_pred),
        "ROC AUC": roc_auc_score(y_true, weighted_prob)
    })

weighted_results_df = (
    pd.DataFrame(weighted_results)
    .round(4)
)

display(weighted_results_df)

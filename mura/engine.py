"""
Training / validation loops (mixed precision on GPU), as in the notebook.
"""
import random

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score, confusion_matrix,
)
from tqdm import tqdm


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, desc="train"):
    model.train()
    use_amp = device.type == "cuda"
    running_loss, preds_all, targets_all = 0.0, [], []

    bar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for images, labels in bar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        preds_all.append((outputs.detach() > 0).float().cpu())
        targets_all.append(labels.cpu())
        bar.set_postfix(loss=f"{loss.item():.4f}")

    preds = torch.cat(preds_all).numpy().ravel()
    targets = torch.cat(targets_all).numpy().ravel()
    return running_loss / len(loader), accuracy_score(targets, preds)


@torch.no_grad()
def predict(model, loader, device, criterion=None, desc="valid"):
    """Returns (mean loss or None, probabilities, true labels)."""
    model.eval()
    use_amp = device.type == "cuda"
    running_loss, probs_all, targets_all = 0.0, [], []

    for images, labels in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).unsqueeze(1)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            if criterion is not None:
                running_loss += criterion(outputs, labels).item()
        probs_all.append(torch.sigmoid(outputs.float()).cpu())
        targets_all.append(labels.cpu())

    probs = torch.cat(probs_all).numpy().ravel()
    targets = torch.cat(targets_all).numpy().ravel().astype(int)
    loss = running_loss / len(loader) if criterion is not None else None
    return loss, probs, targets


def compute_metrics(y_true, y_prob=None, y_pred=None, threshold=0.5):
    """Accuracy, precision, recall, F1, ROC AUC, Cohen's kappa."""
    if y_pred is None:
        y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    auc_input = y_prob if y_prob is not None else y_pred
    try:
        auc = roc_auc_score(y_true, auc_input)
    except ValueError:            # only one class present (tiny subsets)
        auc = float("nan")
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC AUC": auc,
        "Cohen Kappa": cohen_kappa_score(y_true, y_pred),
    }, confusion_matrix(y_true, y_pred, labels=[0, 1])

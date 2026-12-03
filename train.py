"""
Train one or all of the CNN models on MURA.

Examples:
    python train.py --model resnet50
    python train.py --model all
    python train.py --model vgg16 --batch-size 8
    python train.py --model all --epochs 1 --quick 2000     (fast test run)
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from mura.data import MURADataset, load_dataframes, train_transform, val_transform
from mura.engine import compute_metrics, get_device, predict, seed_everything, train_one_epoch
from mura.models import build_model


def make_loaders(train_df, valid_df, batch_size, workers, device):
    common = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )
    train_loader = DataLoader(MURADataset(train_df, train_transform), shuffle=True, drop_last=True, **common)
    valid_loader = DataLoader(MURADataset(valid_df, val_transform), shuffle=False, **common)
    return train_loader, valid_loader


def plot_history(history, name):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(epochs, history["train_loss"], label="train"); ax[0].plot(epochs, history["valid_loss"], label="valid")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(epochs, history["train_acc"], label="train"); ax[1].plot(epochs, history["valid_acc"], label="valid")
    ax[1].set_title("Accuracy"); ax[1].legend()
    ax[2].plot(epochs, history["valid_auc"], color="tab:green"); ax[2].set_title("Validation ROC AUC")
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=0.3)
    fig.suptitle(f"{config.MODEL_LABELS[name]} training curves")
    fig.tight_layout()
    out = config.OUTPUTS_DIR / "plots" / f"{name}_training_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def train_model(name, train_df, valid_df, args, device):
    seed_everything(config.SEED)
    batch_size = args.batch_size or config.BATCH_SIZES[name]
    epochs = args.epochs or config.EPOCHS
    train_loader, valid_loader = make_loaders(train_df, valid_df, batch_size, args.workers, device)

    print(f"\n=== Training {config.MODEL_LABELS[name]} | epochs={epochs} batch={batch_size} "
          f"| {len(train_loader)} train batches, {len(valid_loader)} valid batches ===")

    model = build_model(name, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = {"train_loss": [], "valid_loss": [], "train_acc": [], "valid_acc": [], "valid_auc": []}
    best_auc, patience_counter = -1.0, 0
    save_path = config.model_path(name)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, desc=f"{name} epoch {epoch}/{epochs}")
        valid_loss, probs, targets = predict(model, valid_loader, device, criterion, desc="validating")
        metrics, _ = compute_metrics(targets, probs)
        valid_acc, valid_auc = metrics["Accuracy"], metrics["ROC AUC"]
        scheduler.step(valid_auc)

        for k, v in zip(history, (train_loss, valid_loss, train_acc, valid_acc, valid_auc)):
            history[k].append(float(v))

        took = time.time() - t0
        msg = (f"Epoch [{epoch}/{epochs}] | Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} | "
               f"Valid Loss {valid_loss:.4f} | Valid Acc {valid_acc:.4f} | Valid AUC {valid_auc:.4f} | {took/60:.1f} min")

        if valid_auc > best_auc:
            best_auc, patience_counter = valid_auc, 0
            torch.save(model.state_dict(), save_path)
            msg += "  <- best, saved"
        else:
            patience_counter += 1
        print(msg)
        if epoch == 1 and epochs > 1:
            print(f"   (about {took * (epochs - 1) / 60:.0f} more minutes for this model at most; "
                  f"early stopping may finish sooner)")

        if patience_counter >= config.PATIENCE:
            print(f"Early stopping: no AUC improvement for {config.PATIENCE} epochs.")
            break

    total_min = (time.time() - start) / 60
    print(f"Finished {config.MODEL_LABELS[name]} in {total_min:.1f} min. Best valid AUC {best_auc:.4f} -> {save_path}")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    history["best_valid_auc"] = best_auc
    history["minutes"] = total_min
    with open(config.OUTPUTS_DIR / f"history_{name}.json", "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, name)

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Train CNNs on MURA")
    parser.add_argument("--model", default="all", choices=config.MODEL_NAMES + ["all"])
    parser.add_argument("--epochs", type=int, default=None, help=f"default {config.EPOCHS}")
    parser.add_argument("--batch-size", type=int, default=None, help="default depends on model, see config.py")
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--quick", type=int, default=0,
                        help="use only this many training images (and a matching share of validation) for a fast test")
    args = parser.parse_args()

    device = get_device()
    print("Device:", device, f"({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
          "-- WARNING: no GPU found, training will be extremely slow")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    dataset_path = config.resolve_dataset_path()
    if not (dataset_path / "train").is_dir():
        raise SystemExit(f"MURA dataset not found. Expected train/ and valid/ inside {dataset_path}\n"
                         f"See README.md, step 2.")
    train_df, valid_df = load_dataframes(dataset_path)
    if args.quick:
        train_df = train_df.sample(n=min(args.quick, len(train_df)), random_state=config.SEED)
        valid_df = valid_df.sample(n=min(max(args.quick // 10, 64), len(valid_df)), random_state=config.SEED)
        print(f"QUICK MODE: {len(train_df)} train / {len(valid_df)} valid images")
    print(f"Dataset: {dataset_path}  |  train {len(train_df)} images, valid {len(valid_df)} images")

    names = config.MODEL_NAMES if args.model == "all" else [args.model]
    for name in names:
        train_model(name, train_df, valid_df, args, device)

    print("\nAll done. Next: python evaluate.py")


if __name__ == "__main__":      # required on Windows for DataLoader workers
    main()

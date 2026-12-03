"""
Evaluate the three trained models and the ensembles on the MURA validation set.

Creates:
    outputs/metrics.json              (read by the web app's Results page)
    outputs/metrics_overall.csv
    outputs/metrics_by_body_part.csv
    outputs/confusion_matrices/*.png
    outputs/plots/roc_curves.png

Usage:
    python evaluate.py
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from torch.utils.data import DataLoader

import config
from mura.data import MURADataset, load_dataframes, val_transform
from mura.engine import compute_metrics, get_device, predict
from mura.models import load_trained_model


def ensembles(probs: dict):
    """Soft, hard and weighted soft voting over whichever models are available."""
    names = list(probs)
    stack = np.stack([probs[n] for n in names], axis=1)
    out = {}
    if len(names) >= 2:
        out["Soft Voting"] = {"prob": stack.mean(axis=1)}
        votes = (stack >= config.THRESHOLD).astype(int)
        out["Hard Voting"] = {"pred": (votes.sum(axis=1) * 2 > len(names)).astype(int)}
        w = np.array([config.ENSEMBLE_WEIGHTS[n] for n in names])
        out["Weighted Soft Voting"] = {"prob": stack @ (w / w.sum())}
    return out


def save_cm(cm, title, fname):
    disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Abnormal"])
    disp.plot(cmap="Blues", values_format="d", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    out = config.OUTPUTS_DIR / "confusion_matrices" / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--quick", type=int, default=0, help="evaluate on a random subset (testing only)")
    args = parser.parse_args()

    device = get_device()
    dataset_path = config.resolve_dataset_path()
    _, valid_df = load_dataframes(dataset_path)
    if args.quick:
        valid_df = valid_df.sample(n=min(args.quick, len(valid_df)), random_state=config.SEED)
    valid_df = valid_df.reset_index(drop=True)
    print(f"Validation images: {len(valid_df)}  |  device: {device}")

    loader = DataLoader(MURADataset(valid_df, val_transform), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    probs, labels = {}, None
    for name in config.MODEL_NAMES:
        if config.find_weights(name) is None:
            print(f"  skipping {name}: not trained yet")
            continue
        model = load_trained_model(name, device)
        _, p, y = predict(model, loader, device, desc=f"predict {name}")
        probs[name], labels = p, y
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not probs:
        raise SystemExit("No trained models found in models/. Run train.py first.")

    # ---- overall metrics -------------------------------------------------
    rows, results = [], {}
    roc_data = {}
    for name, p in probs.items():
        m, cm = compute_metrics(labels, p)
        label = config.MODEL_LABELS[name]
        results[label] = {"metrics": m, "confusion_matrix": cm.tolist(), "type": "model"}
        save_cm(cm, label, f"{name}.png")
        roc_data[label] = p

    for ens_name, e in ensembles(probs).items():
        m, cm = compute_metrics(labels, e.get("prob"), e.get("pred"))
        results[ens_name] = {"metrics": m, "confusion_matrix": cm.tolist(), "type": "ensemble"}
        save_cm(cm, ens_name, ens_name.lower().replace(" ", "_") + ".png")
        if "prob" in e:
            roc_data[ens_name] = e["prob"]

    for label, r in results.items():
        rows.append({"Model": label, **{k: round(v, 4) for k, v in r["metrics"].items()}})
    overall_df = pd.DataFrame(rows)
    print("\nOverall results (validation set)\n")
    print(overall_df.to_string(index=False))

    # ---- per body part (weighted ensemble, or the single model) ----------
    ens = ensembles(probs)
    main_prob = ens["Weighted Soft Voting"]["prob"] if ens else next(iter(probs.values()))
    main_name = "Weighted Soft Voting" if ens else config.MODEL_LABELS[next(iter(probs))]
    body_rows = []
    for part in sorted(valid_df["body_part"].unique()):
        idx = (valid_df["body_part"] == part).to_numpy()
        m, _ = compute_metrics(labels[idx], main_prob[idx])
        body_rows.append({"Body Part": part, "Images": int(idx.sum()), **{k: round(v, 4) for k, v in m.items()}})
    body_df = pd.DataFrame(body_rows)
    print(f"\nPer body part ({main_name})\n")
    print(body_df.to_string(index=False))

    # ---- ROC curves -------------------------------------------------------
    plt.figure(figsize=(7, 6))
    for label, p in roc_data.items():
        fpr, tpr, _ = roc_curve(labels, p)
        auc = results[label]["metrics"]["ROC AUC"]
        plt.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC curves - MURA validation set"); plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout()
    (config.OUTPUTS_DIR / "plots").mkdir(parents=True, exist_ok=True)
    plt.savefig(config.OUTPUTS_DIR / "plots" / "roc_curves.png", dpi=120)
    plt.close()

    # ---- save -------------------------------------------------------------
    overall_df.to_csv(config.OUTPUTS_DIR / "metrics_overall.csv", index=False)
    body_df.to_csv(config.OUTPUTS_DIR / "metrics_by_body_part.csv", index=False)
    def clean(o):   # NaN is not valid JSON for the browser
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o

    with open(config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(clean({
            "n_images": int(len(valid_df)),
            "results": results,
            "by_body_part": body_rows,
            "body_part_model": main_name,
            "original_results": config.ORIGINAL_RESULTS,
        }), f, indent=2)
    print(f"\nSaved metrics, confusion matrices and ROC curves to {config.OUTPUTS_DIR}")


if __name__ == "__main__":
    main()

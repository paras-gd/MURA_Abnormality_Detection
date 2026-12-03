"""
Copy the results of the original study notebook (Mura Study Final.ipynb) into
outputs/notebook/ so the website's Results tab shows exactly those numbers.

Usage:
    python import_notebook_results.py "path\\to\\Mura Study Final.ipynb"
"""
import base64
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NB = sys.argv[1] if len(sys.argv) > 1 else "Mura Study Final.ipynb"
OUT = Path(__file__).parent / "outputs" / "notebook"
METRICS = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
IMAGES = {"ELBOW": 465, "FINGER": 461, "FOREARM": 301, "HAND": 460, "HUMERUS": 288, "SHOULDER": 563, "WRIST": 659}

cells = json.load(open(NB, encoding="utf8"))["cells"]


def text(i):
    return "".join("".join(o.get("text", [])) or "".join(o.get("data", {}).get("text/plain", []))
                   for o in cells[i].get("outputs", []))


def png(i):
    for o in cells[i].get("outputs", []):
        if "image/png" in o.get("data", {}):
            return base64.b64decode(o["data"]["image/png"])


def source(i):
    return "".join(cells[i]["source"])


def dict_metrics(i):
    return {k: float(v) for k, v in re.findall(r"'([^']+)': ([0-9.]+)", text(i))}


def row_metrics(i):
    line = [l for l in text(i).splitlines() if l.strip().startswith("0 ")][0].split()[1:]
    return dict(zip(METRICS, map(float, line)))


def body_table(i):
    rows = []
    for l in text(i).splitlines()[1:]:
        p = l.split()[1:]
        if len(p) < 6:
            continue
        bp, vals = (p[0], p[1:6]) if p[0].isalpha() else (p[-1], p[:5])
        rows.append({"Body Part": bp, "Images": IMAGES[bp], **dict(zip(METRICS, map(float, vals)))})
    return rows


def history(i):
    h = {"train_loss": [], "valid_loss": [], "train_acc": [], "valid_acc": [], "valid_auc": []}
    pat = (r"Train Loss: ([\d.]+) \| Train Acc: ([\d.]+) \| Valid Loss: ([\d.]+) \| "
           r"Valid Acc: ([\d.]+) \| Valid AUC: ([\d.]+)")
    for m in re.finditer(pat, text(i)):
        for k, v in zip(h, m.groups()):
            h[k].append(float(v))
    return h


code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
eval_cells = [i for i in code if "'ROC AUC'" in text(i)]
train_cells = [i for i in code if "Epoch [1/" in text(i)]
body_cells = [i for i in code if "HUMERUS" in text(i) and "Accuracy" in text(i)]
cm_cells = [i for i in code if png(i) and "ConfusionMatrixDisplay" in source(i)]
ens_cells = [i for i in code if text(i).strip().startswith("Accuracy") and "Body Part" not in text(i)]
assert (len(eval_cells), len(train_cells), len(body_cells), len(cm_cells), len(ens_cells)) == (3, 3, 6, 6, 3), \
    (eval_cells, train_cells, body_cells, cm_cells, ens_cells)

models = ["ResNet50", "VGG16", "Xception"]
ensembles = ["Soft Voting", "Hard Voting", "Weighted Soft Voting"]
keys = ["resnet50", "vgg16", "xception", "soft_voting", "hard_voting", "weighted_soft_voting"]

(OUT / "plots").mkdir(parents=True, exist_ok=True)
(OUT / "confusion_matrices").mkdir(parents=True, exist_ok=True)

results = {}
for n, i in zip(models, eval_cells):
    results[n] = {"metrics": dict_metrics(i), "type": "model"}
for n, i in zip(ensembles, ens_cells):
    results[n] = {"metrics": row_metrics(i), "type": "ensemble"}
by_part = {n: body_table(i) for n, i in zip(models + ensembles, body_cells)}

for k, i in zip(keys, cm_cells):
    (OUT / "confusion_matrices" / f"{k}.png").write_bytes(png(i))

for n, k, i in zip(models, keys, train_cells):
    h = history(i)
    e = range(1, len(h["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(e, h["train_loss"], label="train"); ax[0].plot(e, h["valid_loss"], label="valid"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(e, h["train_acc"], label="train"); ax[1].plot(e, h["valid_acc"], label="valid"); ax[1].set_title("Accuracy"); ax[1].legend()
    ax[2].plot(e, h["valid_auc"], color="tab:green"); ax[2].set_title("Validation ROC AUC")
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=.3)
    fig.suptitle(f"{n} training curves")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / f"{k}_training_curves.png", dpi=110)
    plt.close(fig)

json.dump({
    "n_images": 3197,
    "source": Path(NB).name,
    "results": results,
    "by_body_part": by_part["Weighted Soft Voting"],
    "body_part_model": "Weighted Soft Voting",
    "by_body_part_all": by_part,
}, open(OUT / "metrics.json", "w"), indent=1)

for n, r in results.items():
    print(f"{n:22s}", {k: round(v, 4) for k, v in r["metrics"].items()})
print("Saved to", OUT)

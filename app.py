"""
Demo website: upload a musculoskeletal X-ray and get a Normal / Abnormal
prediction from the ResNet50 + VGG16 + Xception ensemble, showing the Gaussian and Gaussian + CLAHE preprocessing steps.

Run:
    python app.py
then open http://127.0.0.1:5000
"""
import base64
import io
import json
import random
import threading
import time

import cv2
import numpy as np
import torch
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import Image

import config
from mura.data import apply_gaussian, load_dataframes, preprocess_gray, val_transform
from mura.engine import get_device
from mura.models import load_trained_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024   # 20 MB uploads

DEVICE = get_device()
MODELS = {}
_lock = threading.Lock()
_valid_df = None


def load_models():
    for name in config.MODEL_NAMES:
        if config.find_weights(name) is not None:
            MODELS[name] = load_trained_model(name, DEVICE)
            print(f"Loaded {config.MODEL_LABELS[name]} from {config.find_weights(name).name}")
        else:
            print(f"Not found: {name} (train it with: python train.py --model {name})")


def get_valid_df():
    global _valid_df
    if _valid_df is None:
        path = config.resolve_dataset_path()
        if (path / "valid").is_dir():
            _, _valid_df = load_dataframes(path)
    return _valid_df

# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def to_b64(img: np.ndarray, max_side: int = 520) -> str:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def analyse(gray: np.ndarray) -> dict:
    if not MODELS:
        raise RuntimeError("No trained models found. Train them first (python train.py) "
                           "or copy the .pth files into the models folder.")
    t0 = time.time()
    rgb = preprocess_gray(gray)                       # Gaussian blur + CLAHE
    x = val_transform(image=rgb)["image"].unsqueeze(0).to(DEVICE)

    per_model = []
    with _lock, torch.no_grad():
        for name, model in MODELS.items():
            logit = model(x).item()
            prob = float(1 / (1 + np.exp(-logit)))
            per_model.append({
                "key": name,
                "name": config.MODEL_LABELS[name],
                "probability": prob,
                "prediction": "Abnormal" if prob >= config.THRESHOLD else "Normal",
                "weight": config.ENSEMBLE_WEIGHTS[name],
            })

    weights = np.array([m["weight"] for m in per_model])
    probs = np.array([m["probability"] for m in per_model])
    ens_prob = float((weights / weights.sum()) @ probs)
    votes = int((probs >= config.THRESHOLD).sum())

    return {
        "prediction": "Abnormal" if ens_prob >= config.THRESHOLD else "Normal",
        "probability": ens_prob,
        "confidence": ens_prob if ens_prob >= config.THRESHOLD else 1 - ens_prob,
        "votes": f"{votes} of {len(per_model)} models say Abnormal",
        "models": per_model,
        "original": to_b64(gray),
        "gaussian": to_b64(apply_gaussian(gray)),
        "preprocessed": to_b64(rgb),
        "seconds": round(time.time() - t0, 2),
        "device": str(DEVICE),
    }

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    df = get_valid_df()
    return jsonify({
        "device": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "models": [config.MODEL_LABELS[n] for n in MODELS],
        "missing": [config.MODEL_LABELS[n] for n in config.MODEL_NAMES if n not in MODELS],
        "samples_available": df is not None and len(df) > 0,
        "weights": {config.MODEL_LABELS[n]: w for n, w in config.ENSEMBLE_WEIGHTS.items()},
    })


@app.route("/api/predict", methods=["POST"])
def predict_upload():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "Please choose an image file."}), 400
    try:
        gray = np.array(Image.open(io.BytesIO(file.read())).convert("L"))
    except Exception:
        return jsonify({"error": "That file could not be read as an image."}), 400
    try:
        return jsonify(analyse(gray))
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503


@app.route("/api/sample")
def predict_sample():
    """Pick a random image from the MURA validation set (shows the true label too)."""
    df = get_valid_df()
    if df is None or len(df) == 0:
        return jsonify({"error": "MURA validation images not found on this computer."}), 404
    want = request.args.get("label", "any")
    pool = df
    if want in ("0", "1"):
        pool = df[df["label"] == int(want)]
    part = request.args.get("body_part", "")
    if part:
        pool = pool[pool["body_part"] == part]
    if len(pool) == 0:
        return jsonify({"error": "No images match that filter."}), 404
    row = pool.iloc[random.randrange(len(pool))]
    gray = np.array(Image.open(row["image_path"]).convert("L"))
    try:
        out = analyse(gray)
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    out["ground_truth"] = "Abnormal" if row["label"] == 1 else "Normal"
    out["body_part"] = row["body_part"].title()
    out["source"] = f'{row["patient_id"]} / {row["study_id"]}'
    return jsonify(out)


@app.route("/api/body_parts")
def body_parts():
    df = get_valid_df()
    return jsonify(sorted(df["body_part"].unique().tolist()) if df is not None else [])


@app.route("/api/results")
def results():
    # Show the original study notebook's results if they were imported
    # (python import_notebook_results.py), otherwise this computer's evaluation.
    nb_dir = config.OUTPUTS_DIR / "notebook"
    base, prefix = (nb_dir, "notebook/") if (nb_dir / "metrics.json").is_file() else (config.OUTPUTS_DIR, "")
    path = base / "metrics.json"
    data = json.loads(path.read_text()) if path.is_file() else None
    plots = []
    for sub in ("plots", "confusion_matrices"):
        d = base / sub
        if d.is_dir():
            plots += [f"{prefix}{sub}/{p.name}" for p in sorted(d.glob("*.png"))]
    return jsonify({"metrics": data, "plots": plots, "original": config.ORIGINAL_RESULTS})


@app.route("/outputs/<path:filename>")
def outputs(filename):
    if not filename.endswith(".png"):
        abort(404)
    return send_from_directory(config.OUTPUTS_DIR, filename)


if __name__ == "__main__":
    load_models()
    print(f"\nRunning on {DEVICE}. Open http://127.0.0.1:5000 in your browser.\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)

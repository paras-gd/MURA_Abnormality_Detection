# Musculoskeletal Abnormality Detection using Pretrained CNN Models and Ensemble Learning

**Project documents:** [Report (PDF)](docs/ML_project_Report.pdf) · [Presentation (PPTX)](docs/MURA_Abnormality_Detection_Presentation.pptx) · [Notebook source (.py)](docs/Source_code_py_file.py) · [Notebook (Kaggle/Colab)](MURA_Study_Colab_Kaggle.ipynb)

Detects whether an upper-extremity X-ray (elbow, finger, forearm, hand, humerus, shoulder, wrist)
is **normal** or **abnormal**, using three ImageNet-pretrained CNNs (**ResNet50, VGG16, Xception**)
fine-tuned on the **MURA v1.1** dataset and combined with **weighted soft voting**.
A Flask website lets you upload an X-ray and see each model's prediction, the ensemble
result and the preprocessing steps (original → Gaussian blur → Gaussian + CLAHE).

Tuned for: Windows + NVIDIA RTX 4060 Laptop GPU (8 GB).

## Project layout

```
MURA_Abnormality_Detection/
├── config.py            settings (dataset path, batch sizes, ensemble weights)
├── mura/                data loading + preprocessing, models, training loop
├── train.py             trains ResNet50 / VGG16 / Xception
├── evaluate.py          metrics, ensembles, confusion matrices, ROC curves
├── app.py               demo website (Flask)
├── MURA_Study_Colab_Kaggle.ipynb  study notebook, ready to run on Kaggle / Colab
├── import_notebook_results.py     copies the notebook's results into the website
├── docs/                project report (PDF), presentation (PPTX), notebook source (.py)
├── templates/, static/  website files
├── check_setup.py       checks GPU, dataset and models
├── setup.bat            one-time install
├── quick_test.bat       ~10 min test run
├── train_all.bat        full training + evaluation
├── run_app.bat          start the website
├── data/                put MURA here
├── models/              trained weights (resnet50.pth, vgg16.pth, xception.pth)
└── outputs/             metrics, plots, confusion matrices
```

## Step 1. Install (once, ~15 min)

1. Install **Python 3.11 or 3.12** from python.org (tick *Add python.exe to PATH*).
2. Make sure the NVIDIA driver is up to date (GeForce Experience / NVIDIA App).
3. Double-click **`setup.bat`**. At the end it should print `GPU : NVIDIA GeForce RTX 4060 Laptop GPU ... [OK]`.

## Step 2. Get the MURA dataset (~3.3 GB)

Download MURA v1.1 from Stanford AIMI (free registration) or a Kaggle mirror, then unzip it so that
these folders exist:

```
MURA_Abnormality_Detection\data\MURA-v1.1\train\XR_ELBOW\...
MURA_Abnormality_Detection\data\MURA-v1.1\valid\XR_ELBOW\...
```

Run `.venv\Scripts\python check_setup.py`. It should report **36808** training and **3197** validation images.
(If you unzip elsewhere, change `DATASET_PATH` in `config.py`.)

## Step 3. Quick test (~10 min)

Double-click **`quick_test.bat`**. It trains each model for 1 epoch on 2,000 images, just to prove the
whole pipeline works end to end. You can already open the website afterwards (predictions will be weak).

## Step 4. Full training (about 4–7 hours on an RTX 4060 Laptop)

Double-click **`train_all.bat`**. Keep the laptop **plugged in** and set Windows to **never sleep** while it runs.
After the first epoch of each model it prints how long that model will take.

| Model    | Batch | Rough time (20 epochs, early stopping may finish sooner) |
|----------|-------|----------------------------------------------------------|
| ResNet50 | 32    | 1 – 1.5 h |
| VGG16    | 16    | 2 – 3.5 h |
| Xception | 32    | 1 – 2 h   |

Train one model at a time if you prefer: `python train.py --model resnet50` (then `vgg16`, `xception`), then `python evaluate.py`.

**If you see "CUDA out of memory"**: use a smaller batch, e.g. `python train.py --model vgg16 --batch-size 8`.
**If training freezes at the start**: set `NUM_WORKERS = 0` in `config.py`.

## Step 5. Run the website

Double-click **`run_app.bat`** → opens http://127.0.0.1:5000

- **Predict**: drag in an X-ray, or click *Random sample* to test an image from the validation set (shows the radiologist's label and whether the ensemble got it right).
- **Predict** also shows the original X-ray, the Gaussian-blurred image and the Gaussian + CLAHE image the models receive.
- **Results**: accuracy, precision, recall, F1 and ROC AUC for each model and each ensemble, per-body-part results, confusion matrices and training curves, taken from the study notebook.
- **How it works**: the pipeline, for explaining it during the demo.

## Method

| Step | Details |
|------|---------|
| Preprocessing | Grayscale → Gaussian blur 5×5 → CLAHE (clip 2.0, tiles 8×8) → 264×264, ImageNet normalisation |
| Augmentation | flip, ±5° rotation, small shift/scale, brightness/contrast, blur, noise |
| Models | ResNet50, VGG16 (torchvision), Xception (timm), all fully fine-tuned, single-logit head + dropout |
| Training | BCEWithLogits, AdamW lr 1e-4 wd 1e-4, ReduceLROnPlateau on val AUC, early stopping (patience 5), mixed precision |
| Ensemble | soft voting, hard voting, **weighted soft voting** (0.43 / 0.37 / 0.20) |

### Original study results (MURA validation set, 3,197 images)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| ResNet50 | 0.8273 | 0.8434 | 0.7850 | 0.8131 | 0.8894 |
| VGG16 | 0.8273 | 0.8498 | 0.7765 | 0.8115 | 0.8876 |
| Xception | 0.8123 | 0.8849 | 0.6987 | 0.7809 | 0.8789 |
| Soft voting | 0.8370 | 0.8842 | 0.7588 | 0.8167 | 0.9000 |
| Hard voting | 0.8352 | 0.8814 | 0.7575 | 0.8148 | 0.8320 |
| **Weighted soft voting** | **0.8386** | 0.8778 | 0.7699 | **0.8203** | **0.9000** |

A retrained run will land close to these but not exactly on them (smaller batch sizes, random seeds, GPU differences).

## Trained models

`models/` contains the weights trained for this project, so the website works without retraining.
The MURA images are **not** included (the Stanford licence does not allow redistribution): download them as in Step 2.

*Academic project, not for clinical use.*

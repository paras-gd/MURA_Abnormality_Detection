"""Quick health check: Python, PyTorch, GPU, dataset and trained models."""
import platform
import sys

import config

print(f"Python      : {sys.version.split()[0]} ({platform.system()})")
try:
    import torch
    print(f"PyTorch     : {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU         : {p.name}, {p.total_memory / 1024**3:.1f} GB  [OK]")
    else:
        print("GPU         : NOT FOUND - PyTorch cannot see your NVIDIA GPU.")
        print("              Re-run setup.bat, and update the NVIDIA driver if it still fails.")
except ImportError:
    print("PyTorch     : not installed - run setup.bat")
    sys.exit(1)

for mod in ("timm", "albumentations", "cv2", "flask", "sklearn"):
    try:
        __import__(mod)
    except ImportError:
        print(f"Missing package: {mod} - run setup.bat")

path = config.resolve_dataset_path()
if (path / "train").is_dir() and (path / "valid").is_dir():
    from mura.data import load_dataframes
    tr, va = load_dataframes(path)
    print(f"Dataset     : {path}")
    print(f"              train {len(tr)} images, valid {len(va)} images "
          f"(expected 36808 / 3197)")
else:
    print(f"Dataset     : NOT FOUND. Unzip MURA so that this folder exists:\n"
          f"              {config.PROJECT_DIR / 'data' / 'MURA-v1.1' / 'train'}")

for name in config.MODEL_NAMES:
    w = config.find_weights(name)
    print(f"{config.MODEL_LABELS[name]:<12}: {'trained -> ' + w.name if w else 'not trained yet'}")

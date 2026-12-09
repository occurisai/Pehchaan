"""Project-wide constants and paths for Pehchaan (face module).

Everything that must stay identical between training, evaluation and the API
lives here, so the pieces can never drift apart.
"""
from __future__ import annotations

import os
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(os.environ.get("PEHCHAAN_ROOT", Path(__file__).resolve().parents[2]))   # repo root (src/pehchaan/..)
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
SPLITS_PATH = DATA_DIR / "splits.csv"
CACHE_PATH = DATA_DIR / "processed_cache.npz"   # all crops as one uint8 array (fast loading)

# PEHCHAAN_STAGE=preview: a quick CPU-trained model kept apart from the real (GPU) run,
# so the API / screenshots work before the full experiment grid has been run.
STAGE = os.environ.get("PEHCHAAN_STAGE", "final")
MODELS_DIR = ROOT / "models" if STAGE == "final" else ROOT / "models" / STAGE
RUNS_DIR = MODELS_DIR / "runs"
DETECTOR_DIR = ROOT / "models" / "detectors"

OUTPUTS_DIR = ROOT / "reports" if STAGE == "final" else ROOT / "reports" / STAGE
FIG_DIR = OUTPUTS_DIR / "figures"
RESULTS_DIR = OUTPUTS_DIR / "results"
HISTORY_DIR = RESULTS_DIR / "histories"
SCREENSHOT_DIR = OUTPUTS_DIR / "screenshots"
EXPERIMENT_LOG = RESULTS_DIR / "experiments.csv"

# ----------------------------------------------------------------------------
# Preprocessing (shared by training AND the API)
# ----------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 128              # every face crop becomes 128x128 RGB
JPEG_QUALITY = 95           # every crop is re-encoded the same way (kills the PNG/JPEG shortcut)
FACE_MARGIN = 0.15          # extra margin on each side of the detected face box (crop never leaves the image)
DETECT_PAD = 0.25           # reflect-pad before detection so tight crops (FFHQ/StyleGAN) are found
MIN_FACE_FRAC = 0.20        # ignore detections smaller than 20% of the image's short side
SECOND_FACE_RATIO = 0.30    # a 2nd face >= 30% of the largest face's area => "multiple faces"
YUNET_SCORE = 0.70

YUNET_FILE = "yunet_n_640_640.onnx"   # bundled in models/detectors (libfacedetection.train, BSD-3)
YUNET_URL = "https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/master/onnx/yunet_n_640_640.onnx"
HAAR_FILE = "haarcascade_frontalface_default.xml"

# ----------------------------------------------------------------------------
# Labels and dataset composition
# ----------------------------------------------------------------------------
LABEL_REAL, LABEL_AI = 0, 1
CLASS_NAMES = ["real", "ai_generated"]

# Final balanced subset (after face detection / dedup), per source.
TARGET_PER_SOURCE = {
    "fairface": 2500,      # real, Flickr photos, race-labelled
    "ffhq": 2500,          # real, FFHQ (from the real half of 140k, or FFHQ thumbnails)
    "stylegan": 2500,      # AI, StyleGAN (fake half of 140k)
    "diff": 2500,          # AI, diffusion (DiFF), spread evenly over methods
}
FAIRFACE_MIN_INDIAN = 600
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

FAIRFACE_RACES = ["East Asian", "Indian", "Black", "White", "Middle Eastern",
                  "Latino_Hispanic", "Southeast Asian"]

# DiFF: 13 methods in 4 categories (Cheng et al., 2024, arXiv 2401.15859)
DIFF_METHODS = {
    "T2I": ["Midjourney", "SDXL", "FreeDoM_T", "HPS"],
    "I2I": ["SDXL_Refiner", "LoRA", "DreamBooth", "FreeDoM_I"],
    "FS": ["DiffFace", "DCFace"],
    "FE": ["Imagic", "CoDiff", "CycleDiff"],
}

LICENCES = {
    "fairface": "CC BY 4.0 (dataset); photos under their own Flickr licences",
    "ffhq": "CC BY-NC-SA 4.0 (non-commercial); images under Flickr licences",
    "stylegan": "140k Real and Fake Faces (Kaggle); treat as non-commercial research",
    "diff": "DiFF: no image licence stated; research use only",
    "deepfake_eval": "CC BY-SA 4.0; evaluation only, training prohibited",
}

# ----------------------------------------------------------------------------
# Model / deployment
# ----------------------------------------------------------------------------
MODEL_VERSION = "pehchaan-face-cnn-0.1"
FINAL_CNN_PATH = MODELS_DIR / f"{MODEL_VERSION}.pt"
FINAL_MLP_PATH = MODELS_DIR / "pehchaan-face-fftmlp-0.1.pt"
RF_PATH = MODELS_DIR / "pehchaan-face-rf-0.1.joblib"
FFT_SCALER_PATH = MODELS_DIR / "fft_scaler.joblib"
CALIBRATION_PATH = MODELS_DIR / "calibration.json"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"
PREPROCESS_INFO_PATH = MODELS_DIR / "preprocess.json"

TIMEZONE = "Asia/Karachi"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

STATEMENTS = {
    "signs_consistent_with_ai_generation":
        "Signs consistent with AI generation were detected. This is a screening result, not proof.",
    "inconclusive":
        "The result is inconclusive. Human review is recommended.",
    "no_signs_detected":
        "No signs of AI generation were detected by this model. This does not prove the image is authentic.",
}


# ----------------------------------------------------------------------------
# Optional overrides from configs/default.yaml (keeps experiments editable
# without touching code). Only keys that exist above can be overridden.
# ----------------------------------------------------------------------------
CONFIG_FILE = ROOT / "configs" / os.environ.get("PEHCHAAN_CONFIG", "default.yaml")
CNN_GRID = {"optimizers": ["sgd", "adam", "rmsprop"], "learning_rates": [1e-2, 1e-3, 1e-4],
            "batch_size": 64, "alt_batch_size": 32, "dropout": 0.5, "weight_decay": 1e-4,
            "max_epochs": 30, "patience": 5}
MLP_GRID = {"optimizers": ["sgd", "adam", "rmsprop"], "learning_rates": [1e-2, 1e-3],
            "batch_size": 64, "dropout": 0.3, "max_epochs": 100, "patience": 10}


def _apply_yaml(path: Path) -> None:
    if not path.exists():
        return
    try:
        import yaml
    except ImportError:
        return
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    g = globals()
    for key, val in cfg.items():
        name = key.upper()
        if name in g and isinstance(g[name], dict) and isinstance(val, dict):
            g[name].update(val)
        elif name in g:
            g[name] = val


_apply_yaml(CONFIG_FILE)
if STAGE != "final":
    MODEL_VERSION = f"{MODEL_VERSION}-{STAGE}"
FINAL_CNN_PATH = MODELS_DIR / f"{MODEL_VERSION}.pt"   # re-derive in case model_version was overridden
SPLIT_FRACTIONS = tuple(SPLIT_FRACTIONS)


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR, RUNS_DIR, DETECTOR_DIR,
              FIG_DIR, RESULTS_DIR, HISTORY_DIR, SCREENSHOT_DIR):
        d.mkdir(parents=True, exist_ok=True)

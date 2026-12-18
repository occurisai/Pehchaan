"""Pehchaan inference without PyTorch (for Vercel).

Preprocessing is copied from src/pehchaan/preprocess.py (same detector, margin,
resize and JPEG re-encode as training). The CNN forward pass is the trained
PehchaanCNN re-implemented in NumPy with the exported weights (eval mode:
BatchNorm uses running statistics, dropout is off).
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_VERSION = "pehchaan-face-cnn-0.1"
IMG_SIZE, JPEG_QUALITY, FACE_MARGIN, DETECT_PAD = 128, 95, 0.15, 0.25
MIN_FACE_FRAC, SECOND_FACE_RATIO, YUNET_SCORE = 0.20, 0.30, 0.70
MAX_PIXELS, ALLOWED_FORMATS = 40_000_000, {"JPEG", "PNG", "WEBP"}
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
STATEMENTS = {
    "signs_consistent_with_ai_generation":
        "Signs consistent with AI generation were detected. This is a screening result, not proof.",
    "inconclusive": "The result is inconclusive. Human review is recommended.",
    "no_signs_detected": "No signs of AI generation were detected by this model. This does not prove the image is authentic.",
}


class InputError(ValueError):
    """Bad image or no face: shown to the user as a 422."""


# ----------------------------------------------------------------------------- preprocessing
def decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
        if fmt not in ALLOWED_FORMATS:
            raise InputError(f"Unsupported image format '{fmt or 'unknown'}'. Please upload a JPEG, PNG or WebP image.")
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    except InputError:
        raise
    except Exception as e:  # noqa: BLE001
        raise InputError("The file could not be read as an image.") from e


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def area(self):
        return self.w * self.h


_DET = None


def _detector():
    global _DET
    if _DET is None:
        _DET = cv2.FaceDetectorYN.create(str(MODEL_DIR / "yunet_n_640_640.onnx"), "", (320, 320), YUNET_SCORE, 0.3, 5000)
    return _DET


def detect(rgb: np.ndarray) -> list[Face]:
    h, w = rgb.shape[:2]
    pad = int(round(DETECT_PAD * max(h, w)))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    ph, pw = padded.shape[:2]
    scale = 640.0 / max(ph, pw)
    if scale < 1.0 or max(ph, pw) < 320:
        padded = cv2.resize(padded, (int(round(pw * scale)), int(round(ph * scale))),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    else:
        scale = 1.0
    bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)
    min_side = MIN_FACE_FRAC * min(h, w) * scale
    det = _detector()
    det.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, dets = det.detect(bgr)
    faces = [Face(*map(float, d[:4]), float(d[-1])) for d in (dets if dets is not None else [])]
    out = []
    for f in faces:
        if min(f.w, f.h) < min_side:
            continue
        fx, fy, fw, fh = f.x / scale - pad, f.y / scale - pad, f.w / scale, f.h / scale
        ix = max(0.0, min(fx + fw, w) - max(fx, 0.0))
        iy = max(0.0, min(fy + fh, h) - max(fy, 0.0))
        if ix * iy < 0.6 * fw * fh:
            continue
        out.append(Face(fx, fy, fw, fh, f.score))
    out.sort(key=lambda f: f.area, reverse=True)
    kept = []
    for f in out:
        cx, cy = f.x + f.w / 2, f.y + f.h / 2
        if any(k.x <= cx <= k.x + k.w and k.y <= cy <= k.y + k.h for k in kept):
            continue
        kept.append(f)
    return kept


def count_significant_faces(faces):
    if not faces:
        return 0
    return 1 + sum(1 for f in faces[1:] if f.area >= SECOND_FACE_RATIO * faces[0].area)


def crop_square(rgb, face):
    h, w = rgb.shape[:2]
    side = min(max(face.w, face.h) * (1 + 2 * FACE_MARGIN), h, w)
    s = int(round(side))
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - s)))
    y0 = int(round(min(max(cy - side / 2, 0), h - s)))
    return rgb[y0:y0 + s, x0:x0 + s]


def jpeg_roundtrip(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8).copy()


def preprocess(data: bytes):
    rgb = decode_image(data)
    faces = detect(rgb)
    n = count_significant_faces(faces)
    if n == 0:
        raise InputError("No face detected. Please upload an image with a clearly visible face.")
    crop = cv2.resize(crop_square(rgb, faces[0]), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return jpeg_roundtrip(crop), n


# ----------------------------------------------------------------------------- the CNN in NumPy
_W = None


def _weights():
    global _W
    if _W is None:
        _W = dict(np.load(MODEL_DIR / "cnn_weights.npz"))
    return _W


def conv3x3(x, w):
    """x: (C,H,W), w: (O,C,3,3), stride 1, padding 1 -> (O,H,W)."""
    c, h, wd = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))   # (C,H,W,3,3)
    cols = cols.transpose(1, 2, 0, 3, 4).reshape(h * wd, c * 9)
    return (cols @ w.reshape(w.shape[0], -1).T).T.reshape(w.shape[0], h, wd)


def forward(crop: np.ndarray) -> float:
    """crop: uint8 (128,128,3) -> logit."""
    W = _weights()
    x = crop.astype(np.float32).transpose(2, 0, 1) / 255.0
    for i in range(3):
        p = f"features.{i}."
        x = conv3x3(x, W[p + "0.weight"])                                    # conv (no bias: BatchNorm follows)
        g, b, m, v = W[p + "1.weight"], W[p + "1.bias"], W[p + "1.running_mean"], W[p + "1.running_var"]
        x = (x - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-5) * g[:, None, None] + b[:, None, None]
        x = np.maximum(x, 0)
        c, h, w = x.shape
        x = x.reshape(c, h // 2, 2, w // 2, 2).max(axis=(2, 4))              # MaxPool 2x2
    x = x.mean(axis=(1, 2))                                                  # global average pooling
    x = np.maximum(W["head.1.weight"] @ x + W["head.1.bias"], 0)            # Dense 128 + ReLU (dropout off)
    return float((W["head.4.weight"] @ x + W["head.4.bias"])[0])


def _json(name):
    return json.loads((MODEL_DIR / name).read_text())


def band(score, t_low, t_high):
    if score >= t_high:
        return "signs_consistent_with_ai_generation"
    if score <= t_low:
        return "no_signs_detected"
    return "inconclusive"


def predict(data: bytes) -> dict:
    cal, thr = _json("calibration.json"), _json("thresholds.json")
    crop, n = preprocess(data)
    logit = forward(crop)
    score = float(1.0 / (1.0 + np.exp(-np.clip(logit / cal["temperature"], -50, 50))))
    label = band(score, thr["t_low"], thr["t_high"])
    return {"score": round(score, 4), "label": label, "statement": STATEMENTS[label], "faces_found": n,
            "sha256": hashlib.sha256(data).hexdigest(), "model_version": MODEL_VERSION,
            "timestamp": datetime.now(timezone(timedelta(hours=5))).isoformat(timespec="seconds")}


def info() -> dict:
    cal, thr = _json("calibration.json"), _json("thresholds.json")
    return {"model_version": MODEL_VERSION, "temperature": cal["temperature"], "t_low": thr["t_low"],
            "t_high": thr["t_high"], "detector": "yunet", "input_size": IMG_SIZE, "runtime": "numpy (Vercel)",
            "intended_use": "Screening aid for human reviewers of suspected AI-generated face images.",
            "not_for": ["sole evidence of manipulation", "face recognition / identification", "commercial use"]}

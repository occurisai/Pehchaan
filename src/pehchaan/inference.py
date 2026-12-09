"""Predictor: the deployed model. Bytes in -> fixed-format evidence JSON out.

Uses EXACTLY the same preprocessing as training (pehchaan.preprocess), the
temperature learned on validation, and the two validation thresholds.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

from . import config as C
from .evaluate import band, sigmoid
from .models import load_model
from .preprocess import FaceDetector, preprocess_for_inference, to_tensor
from .utils import load_json, sha256_bytes


class Predictor:
    def __init__(self, model_path: Path = C.FINAL_CNN_PATH, calibration_path: Path = C.CALIBRATION_PATH,
                 thresholds_path: Path = C.THRESHOLDS_PATH, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = load_model(model_path, map_location=self.device).to(self.device).eval()
        cal = load_json(calibration_path) if Path(calibration_path).exists() else {}
        thr = load_json(thresholds_path) if Path(thresholds_path).exists() else {}
        self.temperature = float(cal.get("temperature", 1.0))
        self.t_low = float(thr.get("t_low", 0.5))
        self.t_high = float(thr.get("t_high", 0.5))
        pre = load_json(C.PREPROCESS_INFO_PATH) if C.PREPROCESS_INFO_PATH.exists() else {}
        # same detector as the training data, never a different one
        self.detector = FaceDetector(pre.get("detector", "auto"), download=True)
        self.model_version = C.MODEL_VERSION
        try:
            self.tz = ZoneInfo(C.TIMEZONE)
        except Exception:  # noqa: BLE001 - Windows without tzdata
            from datetime import timedelta, timezone
            self.tz = timezone(timedelta(hours=5))

    @torch.no_grad()
    def score_crop(self, crop: np.ndarray) -> float:
        x = to_tensor(crop).to(self.device)
        logit = self.model(x).float().cpu().numpy()[0]
        return float(sigmoid(np.array(logit / self.temperature)))

    def predict_bytes(self, data: bytes) -> dict:
        """Raises preprocess.ImageDecodeError / NoFaceError on bad input."""
        digest = sha256_bytes(data)
        crop, info = preprocess_for_inference(data, self.detector)
        score = self.score_crop(crop)
        label = band(score, self.t_low, self.t_high)
        return {
            "score": round(score, 4),
            "label": label,
            "statement": C.STATEMENTS[label],
            "faces_found": int(info["faces_found"]),
            "sha256": digest,
            "model_version": self.model_version,
            "timestamp": datetime.now(self.tz).isoformat(timespec="seconds"),
        }

    def predict_file(self, path: Path | str) -> dict:
        return self.predict_bytes(Path(path).read_bytes())

    def info(self) -> dict:
        return {"model_version": self.model_version, "temperature": self.temperature,
                "t_low": self.t_low, "t_high": self.t_high, "detector": self.detector.method,
                "input_size": C.IMG_SIZE, "device": str(self.device)}

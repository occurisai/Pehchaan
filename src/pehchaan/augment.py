"""Real-world augmentation (TRAINING ONLY, applied to both classes equally).

Imitates what happens to images on WhatsApp / Instagram / screenshots, so the
network cannot rely on pristine-image cues and becomes robust to sharing.
Also contains the deterministic degradations used by the robustness tests.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from . import config as C


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def down_up(img: np.ndarray, factor: float) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w * factor)), max(8, int(h * factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class RealWorldAugment:
    """Callable: uint8 HxWx3 -> uint8 HxWx3 (same size)."""

    def __init__(self, p: float = 0.4, seed: int | None = None):
        self.p = p
        self.rng = np.random.default_rng(seed)

    def _on(self, p: float | None = None) -> bool:
        return self.rng.random() < (self.p if p is None else p)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        r = self.rng
        h, w = img.shape[:2]
        out = img
        if self._on(0.5):                                  # horizontal flip
            out = out[:, ::-1]
        if self._on():                                     # small random resized crop
            s = r.uniform(0.85, 1.0)
            ch, cw = int(h * s), int(w * s * r.uniform(0.95, 1.05))
            cw = min(cw, w)
            y0, x0 = r.integers(0, h - ch + 1), r.integers(0, w - cw + 1)
            out = cv2.resize(np.ascontiguousarray(out[y0:y0 + ch, x0:x0 + cw]), (w, h),
                             interpolation=cv2.INTER_AREA)
        if self._on():                                     # brightness / contrast / saturation
            f = out.astype(np.float32)
            f = (f - f.mean()) * r.uniform(0.8, 1.2) + f.mean() + r.uniform(-20, 20)
            grey = f.mean(axis=2, keepdims=True)
            f = grey + (f - grey) * r.uniform(0.8, 1.2)
            out = np.clip(f, 0, 255).astype(np.uint8)
        if self._on():                                     # screenshot-style border
            band = int(r.integers(4, 17))
            colour = int(r.choice([0, 255, 128]))
            canvas = np.full((h + 2 * band, w + 2 * band, 3), colour, np.uint8)
            canvas[band:band + h, band:band + w] = out
            sides = set(r.choice(4, size=int(r.integers(1, 3)), replace=False).tolist())
            # keep the band only on the chosen sides (0 top, 1 bottom, 2 left, 3 right)
            top = 0 if 0 in sides else band
            bottom = h + 2 * band if 1 in sides else h + band
            left = 0 if 2 in sides else band
            right = w + 2 * band if 3 in sides else w + band
            out = cv2.resize(canvas[top:bottom, left:right], (w, h), interpolation=cv2.INTER_AREA)
        if self._on():                                     # down-then-up scaling
            out = down_up(np.ascontiguousarray(out), r.uniform(0.4, 0.9))
        if self._on():                                     # blur
            out = cv2.GaussianBlur(np.ascontiguousarray(out), (0, 0), r.uniform(0.1, 1.5))
        if self._on():                                     # noise
            noise = r.normal(0, r.uniform(0, 8), out.shape)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self._on():                                     # JPEG recompression (last, like sharing)
            out = jpeg(np.ascontiguousarray(out), int(r.integers(30, 96)))
        return np.ascontiguousarray(out)


# ----------------------------------------------------------------------------
# Deterministic degradations for the Pehchaan tests
# ----------------------------------------------------------------------------
WHATSAPP_LEVELS = {
    "mild": (0.75, 70),
    "moderate": (0.50, 50),
    "severe": (0.35, 30),
}


def whatsapp(img: np.ndarray, level: str) -> np.ndarray:
    """Downscale -> low-quality JPEG -> upscale back to 128 (simulated sharing)."""
    factor, q = WHATSAPP_LEVELS[level]
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_AREA)
    small = jpeg(small, q)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def fairface_style(img: np.ndarray) -> np.ndarray:
    """Re-save an image the way FairFace photos look (smaller, JPEG q75, softer).
    Used by the shortcut check."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * 0.6), int(h * 0.6)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.6)
    small = jpeg(small, 75)
    return jpeg(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), C.JPEG_QUALITY)


def apply_batch(images: np.ndarray, fn, *args) -> np.ndarray:
    return np.stack([fn(np.ascontiguousarray(im), *args) for im in images]).astype(np.uint8)

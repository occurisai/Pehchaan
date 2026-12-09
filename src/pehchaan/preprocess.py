"""Shared preprocessing: the ONE pipeline used by dataset building, training,
evaluation and the API.

    bytes -> safe decode (EXIF orientation applied, metadata dropped)
          -> face detection (YuNet, Haar fallback) on a reflect-padded copy
          -> square crop with a fixed margin
          -> resize to 128x128 (INTER_AREA)
          -> JPEG re-encode at quality 95
          -> float tensor in [0, 1]

Each step removes a "shortcut" the network could otherwise learn
(file format, framing, resolution) instead of real generation artefacts.
"""
from __future__ import annotations

import io
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config as C

log = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = C.MAX_PIXELS


class ImageDecodeError(ValueError):
    """The bytes are not a readable image (or not an allowed format)."""


class NoFaceError(ValueError):
    """No face was detected in the image."""


# ----------------------------------------------------------------------------
# Decoding
# ----------------------------------------------------------------------------
def decode_image(data: bytes, allowed_formats: set[str] | None = None) -> tuple[np.ndarray, str]:
    """Decode bytes into an RGB uint8 array. Returns (array, PIL format name).

    Decoding to pixels drops all metadata (EXIF, GPS, XMP). EXIF orientation is
    applied first so phone photos are upright.
    """
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()                       # cheap integrity check
        if allowed_formats is not None and fmt not in allowed_formats:
            raise ImageDecodeError(f"Unsupported image format '{fmt or 'unknown'}'. "
                                   f"Allowed: {', '.join(sorted(allowed_formats))}.")
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    except ImageDecodeError:
        raise
    except Image.DecompressionBombError as e:
        raise ImageDecodeError("Image is too large.") from e
    except Exception as e:  # noqa: BLE001 - any PIL failure means "not an image"
        raise ImageDecodeError("File could not be decoded as an image.") from e
    return arr, fmt


def load_image_file(path: Path | str) -> tuple[np.ndarray, str]:
    return decode_image(Path(path).read_bytes())


# ----------------------------------------------------------------------------
# Face detection
# ----------------------------------------------------------------------------
@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def area(self) -> float:
        return self.w * self.h


def _try_download_yunet(dest: Path) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading YuNet face detector ...")
        urllib.request.urlretrieve(C.YUNET_URL, dest)
        ok = dest.stat().st_size > 100_000          # a git-LFS pointer would be tiny
        if not ok:
            dest.unlink(missing_ok=True)
        return ok
    except Exception as e:  # noqa: BLE001
        log.warning("YuNet download failed (%s); will use Haar cascade.", e)
        return False


@dataclass
class FaceDetector:
    """Wraps one face detector so every image goes through the same one.

    method: "yunet" (preferred), "haar" (bundled fallback), "auto" (yunet if
    available, else haar) or "center" (no detection: centre square crop;
    only for smoke tests).
    """
    method: str = "auto"
    download: bool = True
    _impl: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self.method in ("auto", "yunet"):
            yunet_path = C.DETECTOR_DIR / C.YUNET_FILE
            if not yunet_path.exists() and self.download:
                _try_download_yunet(yunet_path)
            if yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
                try:
                    self._impl = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320),
                                                           C.YUNET_SCORE, 0.3, 5000)
                    self.method = "yunet"
                except cv2.error as e:
                    log.warning("YuNet failed to load (%s)", e)
            if self._impl is None:
                if self.method == "yunet":
                    raise RuntimeError("YuNet requested but not available.")
                self.method = "haar"
        if self.method == "haar":
            haar = C.DETECTOR_DIR / C.HAAR_FILE
            if not haar.exists():
                haar = Path(getattr(cv2, "data", None).haarcascades) / C.HAAR_FILE  # type: ignore
            self._impl = cv2.CascadeClassifier(str(haar))
            if self._impl.empty():
                raise RuntimeError(f"Could not load Haar cascade from {haar}")
        elif self.method not in ("yunet", "center"):
            raise ValueError(f"unknown detector method {self.method}")

    def detect(self, rgb: np.ndarray) -> list[Face]:
        """Return faces (largest first) in the coordinates of ``rgb``."""
        h, w = rgb.shape[:2]
        if self.method == "center":
            s = min(h, w) / (1 + 2 * C.FACE_MARGIN)
            return [Face((w - s) / 2, (h - s) / 2, s, s, 1.0)]
        pad = int(round(C.DETECT_PAD * max(h, w)))
        padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        # Detectors work best around a few hundred pixels: rescale the padded image.
        ph, pw = padded.shape[:2]
        scale = 640.0 / max(ph, pw)
        if scale < 1.0 or max(ph, pw) < 320:
            padded = cv2.resize(padded, (int(round(pw * scale)), int(round(ph * scale))),
                                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        else:
            scale = 1.0
        bgr = cv2.cvtColor(padded, cv2.COLOR_RGB2BGR)
        min_side = C.MIN_FACE_FRAC * min(h, w) * scale
        faces: list[Face] = []
        if self.method == "yunet":
            self._impl.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, dets = self._impl.detect(bgr)
            if dets is not None:
                for d in dets:
                    faces.append(Face(*map(float, d[:4]), float(d[-1])))
        else:  # haar
            gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            rects = self._impl.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                                minSize=(int(min_side), int(min_side)))
            for (x, y, fw, fh) in (rects if len(rects) else []):
                faces.append(Face(float(x), float(y), float(fw), float(fh), 1.0))
        out = []
        for f in faces:
            if min(f.w, f.h) < min_side:
                continue
            # back to original coordinates
            fx, fy = f.x / scale - pad, f.y / scale - pad
            fw, fh = f.w / scale, f.h / scale
            # Mostly inside the reflect-padded border => a mirror "ghost", not a real face.
            ix = max(0.0, min(fx + fw, w) - max(fx, 0.0))
            iy = max(0.0, min(fy + fh, h) - max(fy, 0.0))
            if ix * iy < 0.6 * fw * fh:
                continue
            out.append(Face(fx, fy, fw, fh, f.score))
        out.sort(key=lambda f: f.area, reverse=True)
        # suppress duplicate / nested detections of the same face
        kept: list[Face] = []
        for f in out:
            cx, cy = f.x + f.w / 2, f.y + f.h / 2
            if any(k.x <= cx <= k.x + k.w and k.y <= cy <= k.y + k.h for k in kept):
                continue
            kept.append(f)
        return kept


def count_significant_faces(faces: list[Face]) -> int:
    if not faces:
        return 0
    big = faces[0].area
    return 1 + sum(1 for f in faces[1:] if f.area >= C.SECOND_FACE_RATIO * big)


# ----------------------------------------------------------------------------
# Crop / resize / re-encode
# ----------------------------------------------------------------------------
def crop_square(rgb: np.ndarray, face: Face, margin: float = C.FACE_MARGIN) -> np.ndarray:
    """Square crop centred on the face, side = max(w,h) * (1 + 2*margin).

    The square is shifted (and, if needed, shrunk) to stay INSIDE the image.
    We never pad with synthetic pixels: reflection borders would be a
    source-specific artefact (tightly cropped datasets would get more of it)
    that a CNN could learn as a shortcut.
    """
    h, w = rgb.shape[:2]
    side = min(max(face.w, face.h) * (1 + 2 * margin), h, w)
    s = int(round(side))
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - s)))
    y0 = int(round(min(max(cy - side / 2, 0), h - s)))
    return rgb[y0:y0 + s, x0:x0 + s]


def resize(rgb: np.ndarray, size: int = C.IMG_SIZE) -> np.ndarray:
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def jpeg_roundtrip(rgb: np.ndarray, quality: int = C.JPEG_QUALITY) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8).copy()


def encode_jpeg(rgb: np.ndarray, quality: int = C.JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


# ----------------------------------------------------------------------------
# The pipeline
# ----------------------------------------------------------------------------
def process_face_image(rgb: np.ndarray, detector: FaceDetector,
                       policy: str = "largest") -> tuple[np.ndarray | None, dict]:
    """Run the shared pipeline on a decoded RGB image.

    policy="single": training rule; reject unless exactly one significant face.
    policy="largest": API rule; use the largest face.
    Returns (128x128x3 uint8 crop or None, info dict).
    """
    faces = detector.detect(rgb)
    n = count_significant_faces(faces)
    info = {"faces_found": n, "detector": detector.method,
            "orig_h": int(rgb.shape[0]), "orig_w": int(rgb.shape[1])}
    if n == 0:
        info["reason"] = "no_face"
        return None, info
    if policy == "single" and n > 1:
        info["reason"] = "multiple_faces"
        return None, info
    crop = jpeg_roundtrip(resize(crop_square(rgb, faces[0])))
    info["face_box"] = [round(faces[0].x, 1), round(faces[0].y, 1),
                        round(faces[0].w, 1), round(faces[0].h, 1)]
    return crop, info


def preprocess_for_training(path: Path | str, detector: FaceDetector) -> tuple[np.ndarray | None, dict]:
    data = Path(path).read_bytes()
    try:
        rgb, fmt = decode_image(data)
    except ImageDecodeError:
        return None, {"reason": "unreadable", "faces_found": 0}
    crop, info = process_face_image(rgb, detector, policy="single")
    info["orig_format"] = fmt
    return crop, info


def preprocess_for_inference(data: bytes, detector: FaceDetector) -> tuple[np.ndarray, dict]:
    """API path. Raises ImageDecodeError / NoFaceError with clear messages."""
    rgb, fmt = decode_image(data, allowed_formats=C.ALLOWED_FORMATS)
    crop, info = process_face_image(rgb, detector, policy="largest")
    if crop is None:
        raise NoFaceError("No face detected. Please upload an image with a clearly visible face.")
    info["orig_format"] = fmt
    return crop, info


def to_tensor(crops: np.ndarray):
    """uint8 (N,H,W,3) or (H,W,3) -> float tensor (N,3,H,W) in [0, 1]."""
    import torch
    arr = crops if crops.ndim == 4 else crops[None]
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float().div_(255.0)

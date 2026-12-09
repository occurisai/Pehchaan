"""Frequency-domain features for the MLP and the Random Forest baseline.

AI generators (GAN up-sampling layers, diffusion decoders) often leave regular
patterns in the frequency spectrum that the eye cannot see. We summarise the
spectrum as an azimuthal (radial) average of the log-magnitude FFT:
one number per ring of radius r = 0..63 -> 64 features.
"""
from __future__ import annotations

import numpy as np

from . import config as C

N_BINS = C.IMG_SIZE // 2   # 64


def _radius_index(size: int = C.IMG_SIZE) -> np.ndarray:
    yy, xx = np.indices((size, size))
    c = size // 2
    return np.sqrt((yy - c) ** 2 + (xx - c) ** 2).astype(np.int32)


_R = _radius_index()
_MASK = _R < N_BINS
_R_FLAT = _R[_MASK]
_COUNTS = np.bincount(_R_FLAT, minlength=N_BINS)


def to_gray(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def radial_spectrum(img: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 (128x128) -> 64 log-magnitude ring averages."""
    gray = to_gray(img)
    spec = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log(np.abs(spec) + 1e-8)
    sums = np.bincount(_R_FLAT, weights=mag[_MASK], minlength=N_BINS)
    return (sums / np.maximum(_COUNTS, 1)).astype(np.float32)


def fft_features(images: np.ndarray, center: bool = True) -> np.ndarray:
    """(N,128,128,3) uint8 -> (N,64) float32. With center=True each vector has its
    own mean removed, so global brightness/contrast doesn't dominate."""
    feats = np.stack([radial_spectrum(im) for im in images])
    if center:
        feats = feats - feats.mean(axis=1, keepdims=True)
    return feats.astype(np.float32)

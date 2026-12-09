"""Shared-pipeline tests: shapes, determinism, and train/API parity."""
import io

import numpy as np
from PIL import Image

from pehchaan import config as C
from pehchaan.preprocess import (FaceDetector, ImageDecodeError, crop_square, decode_image, Face,
                                 preprocess_for_inference, process_face_image, to_tensor)


def _img(w=200, h=160, fmt="PNG"):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return arr, buf.getvalue()


def test_decode_rejects_non_images():
    try:
        decode_image(b"not an image at all", C.ALLOWED_FORMATS)
        assert False
    except ImageDecodeError:
        pass


def test_decode_rejects_disallowed_format():
    _, data = _img(fmt="BMP")
    try:
        decode_image(data, C.ALLOWED_FORMATS)
        assert False
    except ImageDecodeError as e:
        assert "Unsupported" in str(e)


def test_crop_stays_inside_image():
    arr, _ = _img(100, 80)
    c = crop_square(arr, Face(70, 50, 40, 40))       # face near the corner
    assert c.shape[0] == c.shape[1] <= 80


def test_pipeline_output_and_parity():
    det = FaceDetector("center")
    arr, data = _img()
    crop_train, _ = process_face_image(arr, det, policy="single")
    crop_api, info = preprocess_for_inference(data, det)
    assert crop_train.shape == (C.IMG_SIZE, C.IMG_SIZE, 3) and crop_train.dtype == np.uint8
    assert np.array_equal(crop_train, crop_api)       # training and API see identical pixels
    t = to_tensor(crop_api)
    assert tuple(t.shape) == (1, 3, C.IMG_SIZE, C.IMG_SIZE) and 0 <= float(t.min()) and float(t.max()) <= 1

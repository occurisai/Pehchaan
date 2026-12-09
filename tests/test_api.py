"""API tests. They need a trained model in models/ (skipped otherwise)."""
import io

import numpy as np
import pytest
from PIL import Image

from pehchaan import config as C

pytestmark = pytest.mark.skipif(not C.FINAL_CNN_PATH.exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def _face_bytes():
    """A real face from the processed data if available, else skip."""
    files = sorted(C.PROCESSED_DIR.rglob("*.jpg"))
    if not files:
        pytest.skip("no processed images")
    return files[0].read_bytes()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_face(client):
    r = client.post("/predict", files={"file": ("face.jpg", _face_bytes(), "image/jpeg")})
    if r.status_code == 422:
        pytest.skip("detector found no face in the sample crop")
    assert r.status_code == 200, r.text
    j = r.json()
    assert set(j) == {"score", "label", "statement", "faces_found", "sha256", "model_version", "timestamp"}
    assert j["statement"] == C.STATEMENTS[j["label"]] and j["model_version"] == C.MODEL_VERSION


def test_not_an_image(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code in (400, 415)


def test_no_face(client):
    buf = io.BytesIO()
    Image.fromarray(np.full((200, 200, 3), 127, np.uint8)).save(buf, format="PNG")
    r = client.post("/predict", files={"file": ("grey.png", buf.getvalue(), "image/png")})
    assert r.status_code == 422


def test_too_large(client):
    r = client.post("/predict", files={"file": ("big.jpg", b"0" * (C.MAX_UPLOAD_BYTES + 10), "image/jpeg")})
    assert r.status_code == 413

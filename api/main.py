"""Pehchaan face module: FastAPI deployment.

Run:   uvicorn api.main:app --host 127.0.0.1 --port 8000
Docs:  http://127.0.0.1:8000/docs   (Swagger UI, take the screenshots here)

Privacy: uploads are processed in memory only. They are never written to disk
or logged; only the SHA-256 hash, the score and a timestamp leave this service.
"""
from __future__ import annotations

import csv
import logging
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.openapi.docs import get_swagger_ui_html  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from pehchaan import config as C  # noqa: E402
from pehchaan.preprocess import ImageDecodeError, NoFaceError  # noqa: E402

log = logging.getLogger("pehchaan.api")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from pehchaan.inference import Predictor
    STATE["predictor"] = Predictor()        # load the model once at startup
    log.info("Loaded %s", STATE["predictor"].info())
    yield
    STATE.clear()


app = FastAPI(
    title="Pehchaan: AI-generated face screening API",
    version=C.MODEL_VERSION,
    description=("Upload a face image and receive a calibrated screening score that the face is AI-generated, "
                 "a three-band label in fixed wording, the file's SHA-256 and the model version. "
                 "**This is a screening aid for human reviewers, not proof.** Images are processed in memory and "
                 "never stored. Research prototype (CSC-449 CCP, Bahria University Karachi); "
                 "trained on non-commercial research datasets."),
    lifespan=lifespan,
    docs_url=None,  # served below from api/static so Swagger UI also works offline
)

_STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC), name="static")


@app.get("/docs", include_in_schema=False)
def swagger_ui():
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title + " - Swagger UI",
                               swagger_js_url="/static/swagger/swagger-ui-bundle.js",
                               swagger_css_url="/static/swagger/swagger-ui.css",
                               swagger_favicon_url="data:,")


class PredictionResponse(BaseModel):
    score: float = Field(..., description="Calibrated probability that the face is AI-generated (0-1)", examples=[0.87])
    label: Literal["signs_consistent_with_ai_generation", "inconclusive", "no_signs_detected"]
    statement: str
    faces_found: int
    sha256: str = Field(..., description="SHA-256 of the uploaded file bytes")
    model_version: str
    timestamp: str


class FeedbackRequest(BaseModel):
    sha256: str = Field(..., min_length=64, max_length=64)
    score: float = Field(..., ge=0, le=1)
    reviewer_verdict: Literal["correct", "incorrect"]
    note: str | None = Field(None, max_length=500)


@app.get("/health", tags=["service"])
def health():
    return {"status": "ok", "model_version": C.MODEL_VERSION}


@app.get("/model-info", tags=["service"])
def model_info():
    p = STATE["predictor"]
    return {
        **p.info(),
        "bands": {"signs_consistent_with_ai_generation": f"score >= {p.t_high:.3f}",
                  "inconclusive": f"{p.t_low:.3f} < score < {p.t_high:.3f}",
                  "no_signs_detected": f"score <= {p.t_low:.3f}"},
        "intended_use": "Screening aid for human reviewers of suspected AI-generated face images.",
        "not_for": ["sole evidence of manipulation", "face recognition / identification", "commercial use"],
        "training_data": {k: v for k, v in C.LICENCES.items() if k != "deepfake_eval"},
        "model_card": "docs/MODEL_CARD.md",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["screening"],
          responses={400: {"description": "File is not a readable image"},
                     413: {"description": "File too large (max 10 MB)"},
                     415: {"description": "Unsupported format (JPEG, PNG or WebP only)"},
                     422: {"description": "No face detected"}})
async def predict(file: UploadFile = File(..., description="A JPEG, PNG or WebP image containing a face")):
    data = await file.read(C.MAX_UPLOAD_BYTES + 1)
    if len(data) > C.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large. The maximum size is 10 MB.")
    if not data:
        raise HTTPException(400, "Empty file.")
    try:
        result = STATE["predictor"].predict_bytes(data)
    except ImageDecodeError as e:
        msg = str(e)
        raise HTTPException(415 if msg.startswith("Unsupported") else 400, msg) from None
    except NoFaceError as e:
        raise HTTPException(422, str(e)) from None
    log.info("predict sha256=%s score=%.4f label=%s", result["sha256"][:16], result["score"], result["label"])
    return result


@app.post("/feedback", tags=["screening"])
def feedback(req: FeedbackRequest):
    """Reviewer marks a result right or wrong. Only the hash, score and verdict are
    stored (no image): retraining would need explicit consent to keep images."""
    path = C.OUTPUTS_DIR / "feedback_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "sha256", "score", "reviewer_verdict", "note", "model_version"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), req.sha256, req.score,
                    req.reviewer_verdict, req.note or "", C.MODEL_VERSION])
    return {"status": "recorded", "stored": ["sha256", "score", "reviewer_verdict", "note"], "image_stored": False}

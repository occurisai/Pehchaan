"""Pehchaan MCP server: lets an AI assistant (e.g. Claude Desktop) call Pehchaan.

Tools
  check_image(image_path)                    -> the same JSON as POST /predict
  submit_review(sha256, score, verdict, note) -> records a reviewer verdict (no image stored)

It calls the running FastAPI service (PEHCHAAN_API_URL, default http://127.0.0.1:8000).
If the API is not running it falls back to loading the model locally.

Claude Desktop config (Settings > Developer > Edit config), adjust the paths:
{
  "mcpServers": {
    "pehchaan": {
      "command": "D:\\\\pehchaan\\\\.venv\\\\Scripts\\\\python.exe",
      "args": ["D:\\\\pehchaan\\\\api\\\\mcp_server.py"]
    }
  }
}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402

API = os.environ.get("PEHCHAAN_API_URL", "http://127.0.0.1:8000").rstrip("/")
mcp = FastMCP("pehchaan")
_local = {}


def _local_predictor():
    if "p" not in _local:
        from pehchaan.inference import Predictor
        _local["p"] = Predictor()
    return _local["p"]


@mcp.tool()
def check_image(image_path: str) -> dict:
    """Screen a local face image for signs of AI generation.

    Returns a calibrated score (0-1), a three-band label
    (signs_consistent_with_ai_generation / inconclusive / no_signs_detected),
    a fixed-wording statement, the file's SHA-256 and the model version.
    The result is a screening aid, never proof: always present the statement verbatim.
    """
    p = Path(image_path).expanduser()
    if not p.is_file():
        return {"error": f"File not found: {p}"}
    data = p.read_bytes()
    try:
        r = httpx.post(f"{API}/predict", files={"file": (p.name, data)}, timeout=60)
        if r.status_code == 200:
            return r.json() | {"served_by": "api"}
        return {"error": r.json().get("detail", r.text), "status_code": r.status_code}
    except httpx.HTTPError:
        from pehchaan.preprocess import ImageDecodeError, NoFaceError
        try:
            return _local_predictor().predict_bytes(data) | {"served_by": "local"}
        except (ImageDecodeError, NoFaceError) as e:
            return {"error": str(e)}


@mcp.tool()
def submit_review(sha256: str, score: float, verdict: str, note: str = "") -> dict:
    """Record a human reviewer's verdict on a previous result ("correct" or "incorrect").
    Only the hash, score and verdict are stored, never the image."""
    if verdict not in ("correct", "incorrect"):
        return {"error": "verdict must be 'correct' or 'incorrect'"}
    try:
        r = httpx.post(f"{API}/feedback", json={"sha256": sha256, "score": score,
                                                 "reviewer_verdict": verdict, "note": note or None}, timeout=30)
        return r.json()
    except httpx.HTTPError as e:
        return {"error": f"API not reachable: {e}"}


if __name__ == "__main__":
    mcp.run()

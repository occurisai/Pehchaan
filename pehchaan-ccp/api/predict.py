"""Vercel serverless function: POST an image (raw bytes or multipart form) -> prediction JSON.
GET returns model info (like /model-info of the FastAPI service)."""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
import _pehchaan as P  # noqa: E402

MAX_BYTES = 4 * 1024 * 1024   # Vercel request-body limit is 4.5 MB


def _extract_file(body: bytes, ctype: str) -> bytes:
    """Accept raw image bytes, or the first file part of a multipart/form-data body."""
    if not ctype.startswith("multipart/form-data"):
        return body
    boundary = ctype.split("boundary=")[-1].strip().strip('"').encode()
    for part in body.split(b"--" + boundary):
        head, _, data = part.partition(b"\r\n\r\n")
        if b"filename=" in head:
            return data.rstrip(b"\r\n-")
    raise P.InputError("No file found in the form data.")


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        self._send(200, {"status": "ok", **P.info()})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n == 0:
            return self._send(400, {"detail": "Send an image in the request body."})
        if n > MAX_BYTES:
            return self._send(413, {"detail": "Image is larger than 4 MB. Please upload a smaller image."})
        body = self.rfile.read(n)
        try:
            data = _extract_file(body, self.headers.get("Content-Type", ""))
            self._send(200, P.predict(data))
        except P.InputError as e:
            self._send(422, {"detail": str(e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"detail": f"Prediction failed: {type(e).__name__}"})

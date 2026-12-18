"""Local stand-in for Vercel: serves index.html and routes /api/predict to the function."""
import sys, os
from http.server import ThreadingHTTPServer
sys.path.insert(0, "api")
from predict import handler as H
class Local(H):
    def do_GET(self):
        if self.path.startswith("/api/predict"): return super().do_GET()
        body = open("index.html", "rb").read()
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), Local).serve_forever()

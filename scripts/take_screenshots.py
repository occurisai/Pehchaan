"""Take the Swagger UI screenshots for the report automatically.

Starts the API (uvicorn), opens http://127.0.0.1:8000/docs in headless Chrome/Chromium
via Playwright, runs /health, /model-info and /predict (one real + one AI face from the
test split), and saves PNGs in reports/[<stage>/]screenshots/.

    pip install playwright && python -m playwright install chromium   (once)
    python scripts/take_screenshots.py            # final model
    set PEHCHAAN_STAGE=preview & python scripts/take_screenshots.py   # CPU preview model
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request

import _bootstrap  # noqa: F401
import pandas as pd
from pehchaan import config as C

PORT = int(os.environ.get("PEHCHAAN_PORT", "8000"))
URL = f"http://127.0.0.1:{PORT}"


def wait_up(timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("API did not start")


def sample_images():
    """One real and one AI-generated raw test-split image that the model labels clearly
    (a demo of each output band; the honest error rates are in the report's tables)."""
    from pehchaan.inference import Predictor
    pred = Predictor()
    df = pd.read_csv(C.DATA_DIR / "manifest.csv")
    df = df[df["split"] == "test"]
    out = {}
    for name, src, want in (("real_fairface", "fairface", "no_signs_detected"),
                            ("fake_diff", "diff", "signs_consistent_with_ai_generation")):
        sub = df[df["source"] == src]
        cands = [C.ROOT / r for r in sub["raw_path"] if (C.ROOT / r).exists()][:60]
        cands = cands or [C.DATA_DIR / "processed" / f for f in sub["file"].head(60)]  # data/raw not copied
        out[name] = cands[0]
        for p in cands:
            try:
                if pred.predict_file(p)["label"] == want:
                    out[name] = p
                    break
            except Exception:
                continue
    return out


def browser_path():
    for cand in (os.environ.get("CHROME_PATH"), shutil.which("google-chrome"), shutil.which("chromium"),
                 r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                 r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if cand and os.path.exists(cand):
            return cand
    return None


def main():
    from playwright.sync_api import sync_playwright

    out = C.SCREENSHOT_DIR
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(PORT)],
                           cwd=C.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_up()
        imgs = sample_images()
        with sync_playwright() as pw:
            exe = browser_path()
            kw = {"executable_path": exe} if exe else {}
            proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
            if proxy:  # Swagger UI loads its JS/CSS from a CDN
                kw["proxy"] = {"server": proxy, "bypass": "127.0.0.1,localhost"}
            br = pw.chromium.launch(**kw)
            pg = br.new_page(viewport={"width": 1280, "height": 900}, ignore_https_errors=bool(proxy))
            pg.goto(URL + "/docs")
            pg.wait_for_selector(".opblock")
            pg.locator("section.models").evaluate("e => e.style.display = 'none'")  # hide the schema list
            pg.screenshot(path=str(out / "01_swagger_overview.png"), full_page=True)

            def shot(blk, name):
                """Endpoint block from its header down to the end of the live response body."""
                b = blk.bounding_box()
                r = blk.locator(".live-responses-table .response-col_description pre").first.bounding_box()
                pg.screenshot(path=str(out / name), full_page=True,
                              clip={"x": b["x"], "y": b["y"], "width": b["width"], "height": r["y"] + r["height"] - b["y"] + 8})

            def op(path_text):
                blk = pg.locator(".opblock", has=pg.locator(f".opblock-summary-path[data-path='{path_text}']")).first
                if not blk.locator(".opblock-body").count():
                    blk.locator(".opblock-summary").click()
                blk.locator("button.try-out__btn").click()
                return blk

            for i, ep in enumerate(("/health", "/model-info"), start=2):
                blk = op(ep)
                blk.locator("button.execute").click()
                blk.locator(".responses-wrapper .live-responses-table").wait_for()
                time.sleep(0.5)
                shot(blk, f"0{i}_get_{ep.strip('/').replace('-', '_')}.png")
                blk.locator(".opblock-summary").click()

            blk = op("/predict")
            for j, (name, path) in enumerate(imgs.items(), start=4):
                blk.locator("input[type=file]").set_input_files(str(path))
                blk.locator("button.execute").click()
                blk.locator(".live-responses-table .response-col_description pre").first.wait_for()
                time.sleep(1.0)
                shot(blk, f"0{j}_post_predict_{name}.png")
                cl = blk.locator("button.btn-clear")
                if cl.count():
                    cl.click()
            br.close()
    finally:
        srv.terminate()
    for p in sorted(out.glob("*.png")):
        print("saved", p)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never block the pipeline on screenshots
        print(f"Screenshots skipped ({type(e).__name__}: {e}).\n"
              "Take them by hand: start_api.bat -> http://127.0.0.1:8000/docs -> save PNGs in reports/screenshots/")

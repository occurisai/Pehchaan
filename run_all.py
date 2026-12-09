"""Run the whole Pehchaan pipeline, step by step. Each step is skipped if its
output already exists, so you can stop and re-run at any time.

    python run_all.py              # everything
    python run_all.py --quick      # very short training (smoke test, ~10 min)
    python run_all.py --from 3     # start at step 3

Steps
  1  unpack downloaded zips into data/raw            (scripts/setup_data.py)
  2  face crops + manifest + 70/15/15 split           (scripts/prepare_data.py)
  3  FFT MLP grid + Random Forest + CNN grid          (scripts/run_experiments.py)   <- GPU, ~1-3 h
  4  dataset / training figures                       (scripts/make_figures.py)
  5  calibration, thresholds, TEST evaluation, tests  (scripts/final_evaluation.py)
  6  held-out generator retraining                    (scripts/heldout_generator.py)  <- GPU, ~30-60 min
  7  results summary + executed notebook + report.docx
  8  unit + API tests
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(step, title, args, done_marker=None):
    if done_marker is not None and done_marker.exists():
        print(f"[{step}] {title}: already done ({done_marker.relative_to(ROOT)}) - skipping")
        return
    print(f"\n[{step}] {title}\n    $ {' '.join(map(str, args))}", flush=True)
    t0 = time.time()
    r = subprocess.run(args, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"Step {step} failed (exit {r.returncode}). Fix the error above and re-run: python run_all.py --from {step}")
    print(f"[{step}] done in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--from", dest="start", type=int, default=1)
    a = ap.parse_args()
    import torch
    print("PyTorch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "- WARNING: no GPU, training will be slow")
    q = ["--quick"] if a.quick else []
    res = ROOT / "reports" / "results"
    steps = [
        (1, "Unpack datasets", [PY, "scripts/setup_data.py"], None),
        (2, "Preprocess (face crops, manifest, split)", [PY, "scripts/prepare_data.py"], ROOT / "data" / "manifest.csv"),
        (3, "Experiments (MLP, Random Forest, CNN grid)", [PY, "scripts/run_experiments.py", *q],
         ROOT / "models" / "pehchaan-face-cnn-0.1.pt"),
        (4, "Figures", [PY, "scripts/make_figures.py"], None),
        (5, "Final evaluation + Pehchaan tests", [PY, "scripts/final_evaluation.py"], res / "final_results.json"),
        (6, "Held-out generator test", [PY, "scripts/heldout_generator.py", *(["--epochs", "3"] if a.quick else [])],
         res / "tests_heldout_generator.csv"),
        (7, "Swagger UI screenshots (API + headless browser)", [PY, "scripts/take_screenshots.py"], None),
        (8, "Results summary, notebook, report", [PY, "scripts/finalize.py"], None),
        (9, "Tests", [PY, "-m", "pytest", "-q", "tests"], None),
    ]
    for s in steps:
        if s[0] >= a.start:
            run(*s)
    print("\nAll done. Check reports/screenshots/ (taken automatically) and reports/report/Pehchaan_CCP_Report_DRAFT.docx.")


if __name__ == "__main__":
    main()

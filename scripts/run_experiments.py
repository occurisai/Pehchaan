"""Step 3: CNN experiment grid + FFT-feature MLP grid + Random Forest baseline.

    python scripts/run_experiments.py            # full grid (resumable: finished runs are skipped)
    python scripts/run_experiments.py --quick    # short epochs, for a smoke test
"""
import argparse

import _bootstrap  # noqa: F401
import torch
from pehchaan.pipeline import load_data, run_cnn_experiments, run_feature_models

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--epochs", type=int, default=None, help="override max epochs (default: configs/default.yaml)")
ap.add_argument("--skip-cnn", action="store_true")
ap.add_argument("--skip-features", action="store_true")
args = ap.parse_args()

if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(CPU only - this will be slow)")
    data = load_data()
    if not args.skip_features:
        run_feature_models(data, quick=args.quick)
    if not args.skip_cnn:
        run_cnn_experiments(data, epochs=args.epochs, quick=args.quick)

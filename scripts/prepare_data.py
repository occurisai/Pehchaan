"""Step 2: raw images -> face crops (128x128, JPEG q95) + manifest + 70/15/15 split.

    python scripts/prepare_data.py                  # YuNet face detector (auto-downloads), Haar fallback
    python scripts/prepare_data.py --detector haar
    python scripts/prepare_data.py --per-source 500 # small run for testing
"""
import argparse

import _bootstrap  # noqa: F401
from pehchaan import config as C
from pehchaan.data import build_dataset
from pehchaan.preprocess import FaceDetector

ap = argparse.ArgumentParser()
ap.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar", "center"])
ap.add_argument("--per-source", type=int, default=None, help="override the 2,500 images per source target")
ap.add_argument("--oversample", type=float, default=1.5, help="candidates per target image (face detection drops some)")
args = ap.parse_args()

targets = dict(C.TARGET_PER_SOURCE)
if args.per_source:
    targets = {k: args.per_source for k in targets}
df = build_dataset(FaceDetector(args.detector), targets=targets, oversample=args.oversample)
print(df.groupby(["split", "source"]).size().unstack(0))

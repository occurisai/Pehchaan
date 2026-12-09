"""Step 5: held-out generator test. Retrains the final CNN config without one
generator family (StyleGAN, each DiFF category) and tests on the unseen fakes.

    python scripts/heldout_generator.py --epochs 15
"""
import argparse

import _bootstrap  # noqa: F401
from pehchaan.pipeline import heldout_generator, load_data

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=15)
args = ap.parse_args()

if __name__ == "__main__":
    print(heldout_generator(load_data(), epochs=args.epochs))

"""Step 4: calibration + thresholds (validation), then the ONE-TIME test evaluation
and all Pehchaan tests (WhatsApp, shortcut, subgroup, wild if available).

    python scripts/final_evaluation.py
"""
import _bootstrap  # noqa: F401
from pehchaan.pipeline import final_evaluation, load_data

if __name__ == "__main__":
    final_evaluation(load_data())

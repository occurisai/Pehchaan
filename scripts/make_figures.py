"""Dataset / training figures (sample grid, augmentation, FFT spectrum, curves,
optimiser comparison, experiment table). Safe to re-run any time.

    python scripts/make_figures.py
"""
import _bootstrap  # noqa: F401
from pehchaan.reporting import make_all_figures

if __name__ == "__main__":
    make_all_figures()

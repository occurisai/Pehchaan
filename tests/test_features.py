import numpy as np

from pehchaan.features import fft_features, N_BINS
from pehchaan.models import FFTMLP, PehchaanCNN, count_params
from pehchaan.data import group_split
import pandas as pd


def test_fft_shape_and_finite():
    imgs = np.random.default_rng(0).integers(0, 255, (4, 128, 128, 3), dtype=np.uint8)
    f = fft_features(imgs)
    assert f.shape == (4, N_BINS) and np.isfinite(f).all()


def test_models_forward():
    import torch
    assert PehchaanCNN()(torch.zeros(2, 3, 128, 128)).shape == (2,)
    assert FFTMLP()(torch.zeros(2, 64)).shape == (2,)
    assert 50_000 < count_params(PehchaanCNN()) < 200_000


def test_group_split_no_leak():
    df = pd.DataFrame({"source": ["a"] * 100 + ["b"] * 100,
                       "group_id": [f"g{i // 5}" for i in range(200)]})
    s = group_split(df)
    df["split"] = s
    assert (df.groupby("group_id")["split"].nunique() == 1).all()
    assert set(s) == {"train", "val", "test"}

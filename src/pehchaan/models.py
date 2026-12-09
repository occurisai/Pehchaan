"""Our own networks: a CNN on pixels and an MLP on FFT features.

Both output ONE logit; sigmoid(logit) = P(image is AI-generated).
Training uses BCEWithLogitsLoss, i.e. binary cross-entropy applied to the
sigmoid output, computed in a numerically stable way.
"""
from __future__ import annotations

import torch
from torch import nn

from . import config as C


class ConvBlock(nn.Sequential):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool 2x2."""

    def __init__(self, c_in: int, c_out: int, use_bn: bool = True):
        layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=not use_bn)]
        if use_bn:
            layers.append(nn.BatchNorm2d(c_out))
        layers += [nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        super().__init__(*layers)


class PehchaanCNN(nn.Module):
    """Input 3x128x128 -> [32, 64, 128] conv blocks -> GAP -> Dense 128 -> 1.

    | Layer        | Output      |
    | Input        | 3x128x128   |
    | ConvBlock 32 | 32x64x64    |
    | ConvBlock 64 | 64x32x32    |
    | ConvBlock128 | 128x16x16   |
    | GAP          | 128         |
    | Dense 128 ReLU + Dropout | 128 |
    | Dense 1 (logit) | 1        |
    """

    def __init__(self, dropout: float = 0.5, use_bn: bool = True, widths=(32, 64, 128), hidden: int = 128):
        super().__init__()
        chans = (3,) + tuple(widths)
        self.features = nn.Sequential(*[ConvBlock(chans[i], chans[i + 1], use_bn) for i in range(len(widths))])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(widths[-1], hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.config = {"dropout": dropout, "use_bn": use_bn, "widths": list(widths), "hidden": hidden}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).squeeze(1)

    def feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Last conv block output (for Grad-CAM)."""
        return self.features(x)


class FFTMLP(nn.Module):
    """64 FFT features -> 64 ReLU -> 32 ReLU -> Dropout -> 1 logit."""

    def __init__(self, n_in: int = C.IMG_SIZE // 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 32), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )
        self.config = {"n_in": n_in, "dropout": dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe(model: nn.Module, input_shape) -> list[tuple[str, str, int]]:
    """(layer name, output shape, params) rows for the architecture table."""
    rows, hooks = [], []

    def hook(mod, _inp, out):
        if len(list(mod.children())) == 0:
            rows.append((mod.__class__.__name__, str(tuple(out.shape[1:])),
                         sum(p.numel() for p in mod.parameters())))

    for m in model.modules():
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    for h in hooks:
        h.remove()
    return rows


def save_model(model: nn.Module, path, extra: dict | None = None) -> None:
    torch.save({"state_dict": model.state_dict(), "class": model.__class__.__name__,
                "config": getattr(model, "config", {}), **(extra or {})}, path)


def load_model(path, map_location="cpu") -> nn.Module:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cls = {"PehchaanCNN": PehchaanCNN, "FFTMLP": FFTMLP}[ckpt["class"]]
    model = cls(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

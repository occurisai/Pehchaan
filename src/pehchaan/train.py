"""Generic training loop with early stopping, plus the experiment log."""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .evaluate import binary_metrics
from .utils import save_json, set_seed


def make_optimizer(name: str, params, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name}")


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out = model(x)
        logits.append(out.float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, *, optimizer: str = "adam",
        lr: float = 1e-3, weight_decay: float = 0.0, epochs: int = 30, patience: int = 5,
        device=None, lr_on_plateau: bool = False, verbose: bool = True) -> dict:
    """Train with BCEWithLogitsLoss; early-stop on validation loss and restore the
    best weights. Returns the per-epoch history."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = make_optimizer(optimizer, model.parameters(), lr, weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2) if lr_on_plateau else None
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    hist = {k: [] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1",
                            "val_auc", "lr", "time_s")}
    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                loss = loss_fn(out.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            correct += ((out.detach() > 0).float() == y).sum().item()
            n += len(y)
        vlog, vy = predict_logits(model, val_loader, device)
        vloss = float(loss_fn(torch.from_numpy(vlog), torch.from_numpy(vy)).item())
        m = binary_metrics(vy, 1 / (1 + np.exp(-vlog)))
        if not np.isfinite(tot / n):
            if verbose:
                print(f"  epoch {ep}: loss diverged (NaN/inf) - stopping")
            break
        hist["epoch"].append(ep); hist["train_loss"].append(tot / n); hist["train_acc"].append(correct / n)
        hist["val_loss"].append(vloss); hist["val_acc"].append(m["accuracy"]); hist["val_f1"].append(m["f1"])
        hist["val_auc"].append(m["auc"]); hist["lr"].append(opt.param_groups[0]["lr"])
        hist["time_s"].append(time.time() - t0)
        if verbose:
            print(f"  epoch {ep:2d}  train loss {tot / n:.4f} acc {correct / n:.3f} | "
                  f"val loss {vloss:.4f} acc {m['accuracy']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}  "
                  f"({hist['time_s'][-1]:.0f}s)")
        if sched:
            sched.step(vloss)
        if vloss < best - 1e-4:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stopping at epoch {ep} (best epoch {ep - bad})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_loss"]) + 1) if hist["val_loss"] else 0
    return hist


def tensor_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = C.SEED) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y.astype(np.float32)))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g)


# ----------------------------------------------------------------------------
# Experiment log
# ----------------------------------------------------------------------------
LOG_FIELDS = ["run_id", "model", "optimizer", "lr", "batch_size", "dropout", "weight_decay", "epochs_run",
              "best_epoch", "val_loss", "val_acc", "val_precision", "val_recall", "val_f1", "val_auc",
              "train_acc_at_best", "train_time_s", "note"]


def logged_runs(path: Path = C.EXPERIMENT_LOG) -> set[str]:
    if not Path(path).exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["run_id"] for r in csv.DictReader(f)}


def log_run(row: dict, history: dict, path: Path = C.EXPERIMENT_LOG) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    save_json(history, C.HISTORY_DIR / f"{row['run_id']}.json")


__all__ = ["fit", "make_optimizer", "predict_logits", "tensor_loader", "log_run", "logged_runs",
           "set_seed", "LOG_FIELDS"]

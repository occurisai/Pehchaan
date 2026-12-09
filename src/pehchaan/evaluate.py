"""Metrics, calibration (temperature scaling), three-band thresholds."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Accuracy/Precision/Recall/F1 (positive = AI-generated) + FPR, FNR, AUC, counts."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else float("nan"),
        "fnr": float(fn / (fn + tp)) if (fn + tp) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }
    out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return out


def roc(y_true, prob):
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), np.asarray(prob))
    return fpr, tpr, thr


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def reliability(y_true, prob, n_bins: int = 10) -> dict:
    """Reliability-diagram data and Expected Calibration Error."""
    y = np.asarray(y_true).astype(float)
    p = np.asarray(prob, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    conf, acc, count = [], [], []
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        count.append(int(m.sum()))
        if m.any():
            conf.append(float(p[m].mean())); acc.append(float(y[m].mean()))
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
        else:
            conf.append(float("nan")); acc.append(float("nan"))
    return {"bin_edges": edges.tolist(), "mean_confidence": conf, "fraction_positive": acc,
            "count": count, "ece": float(ece)}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single scalar T minimising validation NLL of sigmoid(logit / T)."""
    import torch
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(z / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.exp().item())
    # Guard against degenerate fits on small / near-separable validation sets.
    return float(min(max(t, 0.25), 10.0)) if np.isfinite(t) else 1.0


def nll(y, prob) -> float:
    p = np.clip(np.asarray(prob, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ----------------------------------------------------------------------------
# Three-band thresholds
# ----------------------------------------------------------------------------
def choose_thresholds(y_val, p_val, max_fpr: float = 0.05, max_fnr: float = 0.05) -> dict:
    """t_high: smallest threshold with val FPR <= max_fpr  (above => signs of AI)
    t_low : largest threshold with val FNR <= max_fnr   (below => no signs)
    If t_low > t_high the model is confident enough for one cut: use the F1-best."""
    y = np.asarray(y_val).astype(int)
    p = np.asarray(p_val, float)
    cands = np.unique(np.concatenate([[0.0, 1.0], p]))
    neg, pos = p[y == 0], p[y == 1]
    fpr = np.array([(neg >= t).mean() for t in cands])
    fnr = np.array([(pos < t).mean() for t in cands])
    ok_high = cands[fpr <= max_fpr]
    ok_low = cands[fnr <= max_fnr]
    t_high = float(ok_high.min()) if len(ok_high) else 1.0
    t_low = float(ok_low.max()) if len(ok_low) else 0.0
    note = "FPR<=%.0f%% / FNR<=%.0f%% on validation" % (100 * max_fpr, 100 * max_fnr)
    if t_low > t_high:
        f1s = [binary_metrics(y, p, t)["f1"] for t in cands]
        t = float(cands[int(np.argmax(f1s))])
        t_low = t_high = t
        note += "; bands collapsed to the F1-best single threshold"
    return {"t_low": t_low, "t_high": t_high, "criteria": note, "chosen_on": "validation"}


def band(score: float, t_low: float, t_high: float) -> str:
    if score >= t_high:
        return "signs_consistent_with_ai_generation"
    if score <= t_low:
        return "no_signs_detected"
    return "inconclusive"


def band_report(y, prob, t_low: float, t_high: float) -> dict:
    y = np.asarray(y).astype(int)
    labels = np.array([band(s, t_low, t_high) for s in prob])
    out = {}
    for b in ("signs_consistent_with_ai_generation", "inconclusive", "no_signs_detected"):
        m = labels == b
        out[b] = {"share": float(m.mean()), "n": int(m.sum()),
                  "share_ai_in_band": float(y[m].mean()) if m.any() else float("nan")}
    conf = labels != "inconclusive"
    if conf.any():
        pred = (labels[conf] == "signs_consistent_with_ai_generation").astype(int)
        out["accuracy_in_confident_bands"] = float((pred == y[conf]).mean())
    return out


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

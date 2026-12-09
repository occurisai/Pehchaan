"""All figures for the notebook and report (matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from . import config as C

REAL_C, AI_C = "#2a6f97", "#c8553d"
PALETTE = ["#2a6f97", "#c8553d", "#6a994e", "#8d6cab", "#e09f3e", "#457b9d", "#9c6644"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})


def _save(fig, name: str | None):
    if name:
        C.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    return fig


def image_grid(images, titles=None, ncols=8, title=None, name=None, title_colors=None, size=1.6):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * (size + 0.6)))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i])
            if titles is not None:
                ax.set_title(titles[i], fontsize=7, color=(title_colors[i] if title_colors else "black"))
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def sample_grid(manifest: pd.DataFrame, images: np.ndarray, per_source: int = 8, name="sample_grid.png", seed=C.SEED):
    """Rows = sources (real first), columns = random samples."""
    rng = np.random.default_rng(seed)
    order = [s for s in ("fairface", "ffhq", "stylegan", "diff") if s in set(manifest.source)]
    imgs, titles = [], []
    for s in order:
        idx = np.flatnonzero(manifest.source.values == s)
        pick = rng.choice(idx, size=min(per_source, len(idx)), replace=False)
        for j, i in enumerate(pick):
            imgs.append(images[i])
            lab = "REAL" if manifest.label.values[i] == 0 else "AI"
            m = manifest.method.values[i]
            titles.append(f"{s} · {lab}" + (f"\n{m}" if s == "diff" else ""))
    return image_grid(imgs, titles, ncols=per_source, title="Representative images per source (after preprocessing)",
                      name=name)


def augmentation_grid(image: np.ndarray, augment, n: int = 7, name="augmentation_examples.png"):
    imgs = [image] + [augment(image) for _ in range(n)]
    return image_grid(imgs, ["original"] + [f"augmented {i + 1}" for i in range(n)], ncols=n + 1,
                      title="Real-world augmentation (training only, both classes)", name=name)


def history_curves(hist: dict, title: str, name: str | None = None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = hist["epoch"]
    a.plot(ep, hist["train_loss"], label="train", color=REAL_C)
    a.plot(ep, hist["val_loss"], label="validation", color=AI_C)
    a.set_xlabel("epoch"); a.set_ylabel("BCE loss"); a.set_title("Loss"); a.legend()
    b.plot(ep, hist["train_acc"], label="train", color=REAL_C)
    b.plot(ep, hist["val_acc"], label="validation", color=AI_C)
    b.set_xlabel("epoch"); b.set_ylabel("accuracy"); b.set_title("Accuracy"); b.legend()
    best = hist.get("best_epoch")
    if best:
        for ax in (a, b):
            ax.axvline(best, ls="--", color="grey", lw=0.8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def optimizer_comparison(histories: dict[str, dict], name="optimizer_comparison.png"):
    """histories: run label -> history. Validation loss curves, one panel per optimizer."""
    opts = ["sgd", "adam", "rmsprop"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, opt in zip(axes, opts):
        for i, (lab, h) in enumerate(sorted((k, v) for k, v in histories.items() if k.startswith(opt))):
            ax.plot(h["epoch"], h["val_loss"], label=lab.split("_", 1)[1], color=PALETTE[i])
        ax.set_title(opt.upper() if opt != "rmsprop" else "RMSProp")
        ax.set_xlabel("epoch")
        ax.legend(title="learning rate", fontsize=8)
    axes[0].set_ylabel("validation loss")
    finite = [v for h in histories.values() for v in h["val_loss"] if np.isfinite(v)]
    if finite:   # a diverging run (e.g. lr 1e-2) would squash the other curves
        axes[0].set_ylim(0, min(max(finite), 2 * np.median(finite)) * 1.05)
    fig.suptitle("CNN: optimiser x learning-rate comparison (batch 64)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def confusion_matrices(results: dict[str, dict], name="confusion_matrices.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(3.8 * len(results), 3.4))
    for ax, (model, m) in zip(np.atleast_1d(axes), results.items()):
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}\n({v / cm[i].sum():.1%})", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=9)
        ax.set_xticks([0, 1], ["pred real", "pred AI"]); ax.set_yticks([0, 1], ["real", "AI"])
        ax.set_title(f"{model}\nacc {m['accuracy']:.3f}  F1 {m['f1']:.3f}")
    fig.tight_layout()
    return _save(fig, name)


def roc_curves(curves: dict[str, tuple], name="roc_curves.png"):
    """curves: label -> (fpr, tpr, auc)."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for i, (lab, (fpr, tpr, auc)) in enumerate(curves.items()):
        ax.plot(fpr, tpr, label=f"{lab} (AUC {auc:.3f})", color=PALETTE[i % len(PALETTE)])
    ax.plot([0, 1], [0, 1], ls=":", color="grey")
    ax.set_xlabel("False-positive rate (real flagged as AI)")
    ax.set_ylabel("True-positive rate (AI detected)")
    ax.set_title("ROC curves (test)"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def reliability_diagram(before: dict, after: dict, name="reliability_diagram.png"):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], ls=":", color="grey", label="perfect calibration")
    for rel, lab, c in ((before, "before", AI_C), (after, "after temperature scaling", REAL_C)):
        x, y = np.array(rel["mean_confidence"]), np.array(rel["fraction_positive"])
        m = ~np.isnan(x)
        ax.plot(x[m], y[m], marker="o", color=c, label=f"{lab} (ECE {rel['ece']:.3f})")
    ax.set_xlabel("predicted P(AI)"); ax.set_ylabel("observed fraction AI")
    ax.set_title("Reliability diagram (test)"); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def prediction_examples(images, y, prob, threshold, correct: bool, n=12, name=None, seed=C.SEED):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(prob) >= threshold).astype(int)
    idx = np.flatnonzero((pred == y) if correct else (pred != y))
    rng = np.random.default_rng(seed)
    if not correct and len(idx):   # show both error types if possible
        fp, fn = idx[y[idx] == 0], idx[y[idx] == 1]
        k = n // 2
        idx = np.concatenate([rng.permutation(fp)[:k], rng.permutation(fn)[:n - min(k, len(fp))]])
    else:
        idx = rng.permutation(idx)[:n]
    names = ["real", "AI"]
    titles = [f"actual {names[y[i]]} / pred {names[pred[i]]}\nP(AI)={prob[i]:.2f}" for i in idx]
    colors = ["#2b7a0b" if pred[i] == y[i] else "#b00020" for i in idx]
    t = "Correctly classified test images" if correct else "Misclassified test images (false positives and false negatives)"
    return image_grid([images[i] for i in idx], titles, ncols=6, title=t, name=name, title_colors=colors, size=1.9)


def grouped_bars(df: pd.DataFrame, x: str, cols: list[str], title: str, ylabel: str, name=None, ylim=(0, 1)):
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(df)), 3.8))
    w = 0.8 / len(cols)
    xs = np.arange(len(df))
    for i, c in enumerate(cols):
        bars = ax.bar(xs + i * w - 0.4 + w / 2, df[c].values, w, label=c, color=PALETTE[i % len(PALETTE)])
        for b_, v in zip(bars, df[c].values):
            if np.isfinite(v):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xs, df[x].values, rotation=20, ha="right")
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def subgroup_fpr(df: pd.DataFrame, name="subgroup_fpr.png"):
    """df columns: group, fpr, lo, hi, n."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    xs = np.arange(len(df))
    colors = [AI_C if g == "Indian" else REAL_C for g in df["group"]]
    ax.bar(xs, df["fpr"], color=colors)
    ax.errorbar(xs, df["fpr"], yerr=[df["fpr"] - df["lo"], df["hi"] - df["fpr"]], fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(xs, [f"{g}\n(n={n})" for g, n in zip(df["group"], df["n"])], fontsize=8)
    ax.set_ylabel("false-positive rate"); ax.set_title("Real FairFace faces wrongly flagged as AI, by race group (95% CI)")
    fig.tight_layout()
    return _save(fig, name)


def fft_spectrum(feats: np.ndarray, manifest: pd.DataFrame, name="fft_spectrum_by_source.png"):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, s in enumerate([s for s in ("fairface", "ffhq", "stylegan", "diff") if s in set(manifest.source)]):
        m = manifest.source.values == s
        lab = "real" if manifest.label.values[m][0] == 0 else "AI"
        ax.plot(feats[m].mean(0), label=f"{s} ({lab})", color=PALETTE[i], ls="-" if lab == "real" else "--")
    ax.set_xlabel("spatial frequency (ring radius, low → high)")
    ax.set_ylabel("mean log-magnitude (centred)")
    ax.set_title("Average radial frequency spectrum per source"); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def score_histograms(prob, manifest: pd.DataFrame, name="score_histograms.png"):
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bins = np.linspace(0, 1, 26)
    for i, s in enumerate([s for s in ("fairface", "ffhq", "stylegan", "diff") if s in set(manifest.source)]):
        m = manifest.source.values == s
        ax.hist(np.asarray(prob)[m], bins=bins, alpha=0.55, label=s, color=PALETTE[i])
    ax.set_xlabel("calibrated P(AI)"); ax.set_ylabel("test images"); ax.set_title("Score distribution per source (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)

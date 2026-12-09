"""High-level steps shared by the scripts and the notebook.

    load_data()            -> manifest + images + split indices
    run_cnn_experiments()  -> optimiser x LR, batch size, regularisation grid
    run_feature_models()   -> FFT features + MLP grid + Random Forest baseline
    final_evaluation()     -> test metrics, calibration, thresholds, figures,
                              WhatsApp / shortcut / subgroup / wild tests
    heldout_generator()    -> leave-one-generator-out retraining
"""
from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import config as C
from . import plots
from .augment import RealWorldAugment, WHATSAPP_LEVELS, apply_batch, fairface_style, whatsapp
from .data import FaceDataset, load_images, load_manifest
from .evaluate import (band_report, binary_metrics, choose_thresholds, fit_temperature, nll, reliability,
                       roc, sigmoid, wilson_ci)
from .features import fft_features
from .models import FFTMLP, PehchaanCNN, count_params, load_model, save_model
from .train import fit, log_run, logged_runs, predict_logits, tensor_loader
from .utils import get_device, load_json, save_json, set_seed

log = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
@dataclass
class Data:
    manifest: pd.DataFrame
    images: np.ndarray

    def idx(self, split: str, mask: np.ndarray | None = None) -> np.ndarray:
        m = self.manifest["split"].values == split
        if mask is not None:
            m &= mask
        return np.flatnonzero(m)

    @property
    def y(self) -> np.ndarray:
        return self.manifest["label"].values.astype(np.float32)


def load_data() -> Data:
    man = load_manifest()
    return Data(man, load_images(man))


def image_loader(data: Data, idx: np.ndarray, batch_size: int, train: bool, seed: int = C.SEED,
                 images: np.ndarray | None = None) -> DataLoader:
    imgs = data.images if images is None else images
    ds = FaceDataset(imgs[idx], data.y[idx], RealWorldAugment(seed=seed) if train else None)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, generator=g, num_workers=0,
                      pin_memory=torch.cuda.is_available())


def cnn_probs(model, images: np.ndarray, temperature: float = 1.0, batch_size: int = 256) -> np.ndarray:
    device = get_device()
    model.to(device).eval()
    ds = FaceDataset(images, np.zeros(len(images)), None)
    logits, _ = predict_logits(model, DataLoader(ds, batch_size=batch_size), device)
    return sigmoid(logits / temperature)


# ----------------------------------------------------------------------------
# CNN experiments
# ----------------------------------------------------------------------------
def _run_id(opt, lr, bs, do, wd, prefix="cnn"):
    return f"{prefix}_{opt}_lr{lr:g}_bs{bs}_do{do:g}_wd{wd:g}"


def train_cnn_run(data: Data, opt: str, lr: float, bs: int, dropout: float, wd: float, epochs: int,
                  patience: int, note: str = "", train_mask=None, prefix="cnn", log_it=True,
                  lr_on_plateau=False):
    set_seed(C.SEED)
    torch.backends.cudnn.benchmark = True
    rid = _run_id(opt, lr, bs, dropout, wd, prefix)
    tr, va = data.idx("train", train_mask), data.idx("val", train_mask)
    model = PehchaanCNN(dropout=dropout)
    print(f"\n=== {rid} ({note}) | train {len(tr)}  val {len(va)} ===")
    t0 = time.time()
    hist = fit(model, image_loader(data, tr, bs, True), image_loader(data, va, 256, False),
               optimizer=opt, lr=lr, weight_decay=wd, epochs=epochs, patience=patience,
               lr_on_plateau=lr_on_plateau)
    dt = time.time() - t0
    if not hist["val_loss"]:
        return rid, model, hist, None
    b = hist["best_epoch"] - 1
    device = get_device()
    vl, vy = predict_logits(model, image_loader(data, va, 256, False), device)
    m = binary_metrics(vy, sigmoid(vl))
    row = {"run_id": rid, "model": prefix.upper(), "optimizer": opt, "lr": lr, "batch_size": bs,
           "dropout": dropout, "weight_decay": wd, "epochs_run": len(hist["epoch"]),
           "best_epoch": hist["best_epoch"], "val_loss": hist["val_loss"][b], "val_acc": m["accuracy"],
           "val_precision": m["precision"], "val_recall": m["recall"], "val_f1": m["f1"], "val_auc": m["auc"],
           "train_acc_at_best": hist["train_acc"][b], "train_time_s": round(dt, 1), "note": note}
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    save_model(model, C.RUNS_DIR / f"{rid}.pt", {"history": hist, "row": row})
    if log_it:
        log_run(row, hist)
    return rid, model, hist, row


def _best(df: pd.DataFrame) -> pd.Series:
    df = df.dropna(subset=["val_f1"])
    return df.sort_values(["val_f1", "val_loss"], ascending=[False, True]).iloc[0]


def run_cnn_experiments(data: Data, epochs: int | None = None, patience: int | None = None,
                        quick: bool = False) -> pd.DataFrame:
    """Stage 1: {SGD, Adam, RMSProp} x {1e-2, 1e-3, 1e-4} at batch 64, dropout 0.5.
    Stage 2: best config at batch 32.  Stage 3: dropout / L2 variants.
    Already-logged runs are skipped, so the script can be resumed."""
    G = C.CNN_GRID
    epochs, patience = epochs or G["max_epochs"], patience or G["patience"]
    if quick:
        epochs, patience = min(epochs, 8), min(patience, 3)
    bs, do, wd = G["batch_size"], G["dropout"], G["weight_decay"]
    done = logged_runs()
    grid = [(o, lr) for o in G["optimizers"] for lr in G["learning_rates"]]
    for o, lr in grid:
        if _run_id(o, lr, bs, do, 0) not in done:
            train_cnn_run(data, o, lr, bs, do, 0.0, epochs, patience, "stage1 optimiser x lr")
    log_df = pd.read_csv(C.EXPERIMENT_LOG)
    cnn = log_df[log_df.model == "CNN"]
    b = _best(cnn[cnn.note.str.startswith("stage1")])
    o, lr = b.optimizer, float(b.lr)
    stage2 = [(o, lr, G["alt_batch_size"], do, 0.0, "stage2 batch size")]
    stage3 = [(o, lr, bs, 0.0, 0.0, "stage3 no dropout, no L2"),
              (o, lr, bs, do, wd, "stage3 dropout + L2"),
              (o, lr, bs, 0.0, wd, "stage3 L2 only")]
    done = logged_runs()
    for (oo, ll, bs, do, wd, note) in stage2 + stage3:
        if _run_id(oo, ll, bs, do, wd) not in done:
            train_cnn_run(data, oo, ll, bs, do, wd, epochs, patience, note)
    log_df = pd.read_csv(C.EXPERIMENT_LOG)
    best = _best(log_df[log_df.model == "CNN"])
    shutil.copy(C.RUNS_DIR / f"{best.run_id}.pt", C.FINAL_CNN_PATH)
    save_json({"selected_run": best.run_id, "selected_by": "highest val F1 (tie: lowest val loss)",
               "row": best.to_dict()}, C.RESULTS_DIR / "final_cnn_selection.json")
    print(f"\nSelected final CNN: {best.run_id} (val F1 {best.val_f1:.4f}) -> {C.FINAL_CNN_PATH.name}")
    return log_df


# ----------------------------------------------------------------------------
# FFT features: MLP + Random Forest
# ----------------------------------------------------------------------------
def compute_features(data: Data) -> np.ndarray:
    path = C.DATA_DIR / "fft_features.npy"
    if path.exists():
        f = np.load(path)
        if len(f) == len(data.images):
            return f
    f = fft_features(data.images)
    np.save(path, f)
    return f


def run_feature_models(data: Data, epochs: int | None = None, patience: int | None = None,
                       quick: bool = False) -> pd.DataFrame:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    M = C.MLP_GRID
    epochs, patience = epochs or M["max_epochs"], patience or M["patience"]
    if quick:
        epochs, patience = min(epochs, 20), min(patience, 5)
    feats = compute_features(data)
    tr, va = data.idx("train"), data.idx("val")
    scaler = StandardScaler().fit(feats[tr])            # fitted on TRAIN only
    joblib.dump(scaler, C.FFT_SCALER_PATH)
    X = scaler.transform(feats).astype(np.float32)
    y = data.y
    done = logged_runs()
    configs = [(o, lr, M["dropout"]) for o in M["optimizers"] for lr in M["learning_rates"]]
    for o, lr, do in configs:
        rid = _run_id(o, lr, 64, do, 0, "mlp")
        if rid in done:
            continue
        set_seed(C.SEED)
        model = FFTMLP(dropout=do)
        print(f"\n=== {rid} ===")
        t0 = time.time()
        hist = fit(model, tensor_loader(X[tr], y[tr], 64, True), tensor_loader(X[va], y[va], 512, False),
                   optimizer=o, lr=lr, epochs=epochs, patience=patience, verbose=False)
        b = hist["best_epoch"] - 1
        m = binary_metrics(y[va], cnn_free_probs(model, X[va]))
        row = {"run_id": rid, "model": "MLP", "optimizer": o, "lr": lr, "batch_size": 64, "dropout": do,
               "weight_decay": 0, "epochs_run": len(hist["epoch"]), "best_epoch": hist["best_epoch"],
               "val_loss": hist["val_loss"][b], "val_acc": m["accuracy"], "val_precision": m["precision"],
               "val_recall": m["recall"], "val_f1": m["f1"], "val_auc": m["auc"],
               "train_acc_at_best": hist["train_acc"][b], "train_time_s": round(time.time() - t0, 1),
               "note": "mlp optimiser x lr"}
        save_model(model, C.RUNS_DIR / f"{rid}.pt", {"history": hist, "row": row})
        log_run(row, hist)
        print(f"  val acc {m['accuracy']:.3f}  F1 {m['f1']:.3f}")
    log_df = pd.read_csv(C.EXPERIMENT_LOG)
    b = _best(log_df[log_df.model == "MLP"])
    # dropout ablation for the best MLP
    rid0 = _run_id(b.optimizer, float(b.lr), 64, 0.0, 0, "mlp")
    if rid0 not in logged_runs():
        set_seed(C.SEED)
        model = FFTMLP(dropout=0.0)
        hist = fit(model, tensor_loader(X[tr], y[tr], 64, True), tensor_loader(X[va], y[va], 512, False),
                   optimizer=b.optimizer, lr=float(b.lr), epochs=epochs, patience=patience, verbose=False)
        bb = hist["best_epoch"] - 1
        m = binary_metrics(y[va], cnn_free_probs(model, X[va]))
        row = {"run_id": rid0, "model": "MLP", "optimizer": b.optimizer, "lr": float(b.lr), "batch_size": 64,
               "dropout": 0.0, "weight_decay": 0, "epochs_run": len(hist["epoch"]), "best_epoch": hist["best_epoch"],
               "val_loss": hist["val_loss"][bb], "val_acc": m["accuracy"], "val_precision": m["precision"],
               "val_recall": m["recall"], "val_f1": m["f1"], "val_auc": m["auc"],
               "train_acc_at_best": hist["train_acc"][bb], "train_time_s": 0, "note": "mlp no dropout"}
        save_model(model, C.RUNS_DIR / f"{rid0}.pt", {"history": hist, "row": row})
        log_run(row, hist)
    log_df = pd.read_csv(C.EXPERIMENT_LOG)
    best = _best(log_df[log_df.model == "MLP"])
    shutil.copy(C.RUNS_DIR / f"{best.run_id}.pt", C.FINAL_MLP_PATH)
    print(f"Selected final MLP: {best.run_id} (val F1 {best.val_f1:.4f})")

    # ---- Random Forest baseline (small grid on validation) -------------------
    rf_rows, best_rf, best_f1 = [], None, -1
    for n_est in (200, 500):
        for depth in (None, 20):
            for leaf in (1, 5):
                rf = RandomForestClassifier(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf,
                                            random_state=C.SEED, n_jobs=-1).fit(X[tr], y[tr])
                m = binary_metrics(y[va], rf.predict_proba(X[va])[:, 1])
                rf_rows.append({"n_estimators": n_est, "max_depth": depth, "min_samples_leaf": leaf,
                                "val_acc": m["accuracy"], "val_f1": m["f1"], "val_auc": m["auc"]})
                if m["f1"] > best_f1:
                    best_f1, best_rf = m["f1"], rf
    pd.DataFrame(rf_rows).to_csv(C.RESULTS_DIR / "rf_grid.csv", index=False)
    joblib.dump(best_rf, C.RF_PATH)
    print(f"Random Forest best val F1 {best_f1:.4f}")
    return log_df


@torch.no_grad()
def cnn_free_probs(model, X: np.ndarray) -> np.ndarray:
    """Probabilities from a model that takes plain feature vectors (the MLP)."""
    model.eval().cpu()
    return sigmoid(model(torch.from_numpy(X).float()).numpy())


# ----------------------------------------------------------------------------
# Final evaluation + Pehchaan tests
# ----------------------------------------------------------------------------
class FinalModels:
    def __init__(self):
        self.cnn = load_model(C.FINAL_CNN_PATH)
        self.mlp = load_model(C.FINAL_MLP_PATH) if C.FINAL_MLP_PATH.exists() else None
        self.rf = joblib.load(C.RF_PATH) if C.RF_PATH.exists() else None
        self.scaler = joblib.load(C.FFT_SCALER_PATH) if C.FFT_SCALER_PATH.exists() else None
        self.T = load_json(C.CALIBRATION_PATH)["temperature"] if C.CALIBRATION_PATH.exists() else 1.0

    def probs(self, images: np.ndarray) -> dict[str, np.ndarray]:
        out = {"CNN": cnn_probs(self.cnn, images, self.T)}
        if self.scaler is not None:
            X = self.scaler.transform(fft_features(images)).astype(np.float32)
            if self.mlp is not None:
                out["MLP (FFT)"] = cnn_free_probs(self.mlp, X)
            if self.rf is not None:
                out["Random Forest (FFT)"] = self.rf.predict_proba(X)[:, 1]
        return out


def calibrate_and_threshold(data: Data) -> dict:
    model = load_model(C.FINAL_CNN_PATH)
    va = data.idx("val")
    logits, y = predict_logits(model.to(get_device()), image_loader(data, va, 256, False), get_device())
    T = fit_temperature(logits, y)
    p_before, p_after = sigmoid(logits), sigmoid(logits / T)
    save_json({"temperature": T, "fitted_on": "validation",
               "val_nll_before": nll(y, p_before), "val_nll_after": nll(y, p_after),
               "val_ece_before": reliability(y, p_before)["ece"], "val_ece_after": reliability(y, p_after)["ece"]},
              C.CALIBRATION_PATH)
    thr = choose_thresholds(y, p_after)
    thr["temperature"] = T
    save_json(thr, C.THRESHOLDS_PATH)
    print(f"Temperature T = {T:.3f}; thresholds t_low = {thr['t_low']:.3f}, t_high = {thr['t_high']:.3f}")
    return thr


def final_evaluation(data: Data, wild: bool = True) -> dict:
    """Touches the TEST split once. Writes reports/results/*.json and all figures."""
    thr = calibrate_and_threshold(data)
    fm = FinalModels()
    te = data.idx("test")
    man_te = data.manifest.iloc[te].reset_index(drop=True)
    y_te = data.y[te]
    imgs_te = data.images[te]
    results: dict = {"thresholds": thr}

    # --- clean test: all three models ----------------------------------------
    probs = fm.probs(imgs_te)
    clean = {k: binary_metrics(y_te, p) for k, p in probs.items()}
    results["clean"] = clean
    pd.DataFrame(clean).T.to_csv(C.RESULTS_DIR / "metrics_test.csv")
    p_cnn = probs["CNN"]
    results["cnn_at_operating_thresholds"] = {
        "at_t_high": binary_metrics(y_te, p_cnn, thr["t_high"]),
        "bands": band_report(y_te, p_cnn, thr["t_low"], thr["t_high"])}
    # calibration on test
    raw_logits = np.log(np.clip(p_cnn, 1e-7, 1 - 1e-7) / np.clip(1 - p_cnn, 1e-7, 1)) * fm.T
    rel_before, rel_after = reliability(y_te, sigmoid(raw_logits)), reliability(y_te, p_cnn)
    results["calibration_test"] = {"ece_before": rel_before["ece"], "ece_after": rel_after["ece"]}
    save_json({"before": rel_before, "after": rel_after}, C.RESULTS_DIR / "reliability_test.json")

    # --- figures ---------------------------------------------------------------
    plots.confusion_matrices(clean)
    plots.roc_curves({k: (*roc(y_te, p)[:2], clean[k]["auc"]) for k, p in probs.items()})
    plots.reliability_diagram(rel_before, rel_after)
    plots.prediction_examples(imgs_te, y_te, p_cnn, 0.5, True, name="predictions_correct.png")
    plots.prediction_examples(imgs_te, y_te, p_cnn, 0.5, False, name="predictions_incorrect.png")
    plots.score_histograms(p_cnn, man_te)

    # --- per-source / per-method (part of the shortcut check) ----------------
    rows = []
    for (src, meth), g in man_te.groupby(["source", "method"]):
        i = g.index.values
        lab = int(g.label.iloc[0])
        pred = (p_cnn[i] >= 0.5).astype(int)
        rows.append({"source": src, "method": meth, "label": "real" if lab == 0 else "AI", "n": len(i),
                     "flagged_as_ai_rate": float(pred.mean()),
                     "error_rate": float((pred != lab).mean())})
    per_source = pd.DataFrame(rows)
    per_source.to_csv(C.RESULTS_DIR / "per_source_test.csv", index=False)
    results["per_source"] = rows

    # --- WhatsApp test -----------------------------------------------------------
    wa = {"clean": {k: clean[k] for k in clean}}
    for level in WHATSAPP_LEVELS:
        deg = apply_batch(imgs_te, whatsapp, level)
        wa[level] = {k: binary_metrics(y_te, p) for k, p in fm.probs(deg).items()}
    results["whatsapp"] = wa
    save_json(wa, C.RESULTS_DIR / "tests_whatsapp.json")
    wdf = pd.DataFrame([{"condition": lvl, **{k: v["accuracy"] for k, v in d.items()}} for lvl, d in wa.items()])
    plots.grouped_bars(wdf, "condition", [c for c in wdf.columns if c != "condition"],
                       "WhatsApp test: accuracy under simulated sharing", "accuracy", name="robustness_whatsapp.png")

    # --- Shortcut check --------------------------------------------------------
    sc = {}
    m_ffhq = (man_te.source == "ffhq").values
    m_fake = (man_te.label == 1).values
    if m_ffhq.any():
        p0 = p_cnn[m_ffhq]
        p1 = fm.probs(apply_batch(imgs_te[m_ffhq], fairface_style))["CNN"]
        sc["ffhq_real_fpr_original"] = float((p0 >= 0.5).mean())
        sc["ffhq_real_fpr_fairface_style"] = float((p1 >= 0.5).mean())
    if m_fake.any():
        p0 = p_cnn[m_fake]
        p1 = fm.probs(apply_batch(imgs_te[m_fake], fairface_style))["CNN"]
        sc["fake_recall_original"] = float((p0 >= 0.5).mean())
        sc["fake_recall_fairface_style"] = float((p1 >= 0.5).mean())
    sc.update(metadata_shortcut(data))
    results["shortcut"] = sc
    save_json(sc, C.RESULTS_DIR / "tests_shortcut.json")

    # --- Subgroup test ---------------------------------------------------------
    results["subgroup"] = subgroup_test(man_te, p_cnn)

    # --- Wild test ---------------------------------------------------------------
    if wild:
        results["wild"] = wild_test()
    save_json(results, C.RESULTS_DIR / "final_results.json")
    print_summary(results)
    return results


def metadata_shortcut(data: Data) -> dict:
    """How well could a model guess the label from file format / size alone?
    (This is what our re-encoding and cropping is designed to neutralise.)"""
    from sklearn.linear_model import LogisticRegression
    man = data.manifest
    X = pd.get_dummies(man[["orig_format"]].astype(str)).assign(
        w=man.orig_w.astype(float) / 1000, h=man.orig_h.astype(float) / 1000).values.astype(float)
    tr, te = data.idx("train"), data.idx("test")
    lr = LogisticRegression(max_iter=1000).fit(X[tr], data.y[tr])
    acc = float((lr.predict(X[te]) == data.y[te]).mean())
    return {"metadata_only_logreg_test_accuracy": acc,
            "note": "Accuracy of a classifier that sees ONLY the original file format and resolution. "
                    "High = the raw data carries a strong shortcut, which our pipeline removes."}


def subgroup_test(man_te: pd.DataFrame, p_cnn: np.ndarray) -> dict:
    ff = man_te[(man_te.source == "fairface") & man_te.race.notna()]
    if ff.empty:
        print("Subgroup test skipped: no FairFace race labels.")
        return {"skipped": "no FairFace race labels"}
    rows = []
    for col in ("race", "gender"):
        for g, sub in ff.groupby(col):
            i = sub.index.values
            k = int((p_cnn[i] >= 0.5).sum())
            lo, hi = wilson_ci(k, len(i))
            rows.append({"attribute": col, "group": g, "n": len(i), "false_positives": k,
                         "fpr": k / len(i), "lo": lo, "hi": hi})
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "tests_subgroup.csv", index=False)
    plots.subgroup_fpr(df[df.attribute == "race"].reset_index(drop=True))
    return {"rows": rows}


def wild_test() -> dict:
    from .sources import load_deepfake_eval
    from .inference import Predictor
    from .preprocess import NoFaceError, ImageDecodeError
    df = load_deepfake_eval()
    if df.empty:
        return {"skipped": "Deepfake-Eval-2024 not available"}
    pr = Predictor()
    scores, labels, skipped = [], [], 0
    for rec in df.itertuples(index=False):
        try:
            scores.append(pr.predict_file(rec.path)["score"]); labels.append(rec.label)
        except (NoFaceError, ImageDecodeError):
            skipped += 1
    res = {"n_total": len(df), "n_skipped_no_face": skipped}
    if scores:
        res["metrics"] = binary_metrics(np.array(labels), np.array(scores))
    save_json(res, C.RESULTS_DIR / "tests_wild.json")
    return res


# ----------------------------------------------------------------------------
# Held-out generator test
# ----------------------------------------------------------------------------
def heldout_generator(data: Data, holdouts: dict[str, np.ndarray] | None = None, epochs: int = 15,
                      patience: int = 4) -> pd.DataFrame:
    """Retrain the final CNN config WITHOUT one generator family (removed from
    train and val), then measure how many of that family's TEST fakes it catches."""
    sel = load_json(C.RESULTS_DIR / "final_cnn_selection.json")["row"]
    man = data.manifest
    if holdouts is None:
        holdouts = {}
        if (man.source == "stylegan").any():
            holdouts["StyleGAN (GAN)"] = (man.source == "stylegan").values
        for cat in sorted(man.loc[man.source == "diff", "category"].unique()):
            holdouts[f"DiFF {cat}"] = ((man.source == "diff") & (man.category == cat)).values
    final_model = load_model(C.FINAL_CNN_PATH)
    te = data.idx("test")
    p_full = cnn_probs(final_model, data.images[te])
    rows = []
    for name, held in holdouts.items():
        rid, model, hist, _ = train_cnn_run(
            data, sel["optimizer"], float(sel["lr"]), int(sel["batch_size"]), float(sel["dropout"]),
            float(sel["weight_decay"]), epochs, patience, note=f"held-out {name}", train_mask=~held,
            prefix="heldout_" + name.replace(" ", "_").replace("(", "").replace(")", ""), log_it=False)
        p = cnn_probs(model, data.images[te])
        h_te, real_te = held[te], (data.y[te] == 0)
        seen_fake = (data.y[te] == 1) & ~h_te
        rows.append({"held_out": name, "n_heldout_test": int(h_te.sum()),
                     "recall_heldout_when_unseen": float((p[h_te] >= 0.5).mean()),
                     "recall_heldout_when_seen (full model)": float((p_full[h_te] >= 0.5).mean()),
                     "recall_other_fakes": float((p[seen_fake] >= 0.5).mean()) if seen_fake.any() else np.nan,
                     "fpr_real": float((p[real_te] >= 0.5).mean())})
        print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "tests_heldout_generator.csv", index=False)
    plots.grouped_bars(df, "held_out", ["recall_heldout_when_seen (full model)", "recall_heldout_when_unseen"],
                       "Held-out generator: detection rate when the generator was seen vs unseen in training",
                       "share of fakes detected", name="heldout_generator.png")
    return df


def print_summary(results: dict) -> None:
    print("\n================ SUMMARY (test) ================")
    for k, m in results["clean"].items():
        print(f"{k:22s} acc {m['accuracy']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}  FPR {m['fpr']:.3f}  FNR {m['fnr']:.3f}  AUC {m['auc']:.3f}")
    for lvl in WHATSAPP_LEVELS:
        m = results["whatsapp"][lvl]["CNN"]
        print(f"WhatsApp {lvl:9s} CNN acc {m['accuracy']:.3f}  FPR {m['fpr']:.3f}  FNR {m['fnr']:.3f}")
    print("Shortcut:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in results["shortcut"].items()
                        if k != "note"})


def architecture_summary() -> dict:
    cnn, mlp = PehchaanCNN(), FFTMLP()
    return {"cnn_params": count_params(cnn), "mlp_params": count_params(mlp)}

"""Figures that don't need the test set, plus a Markdown summary of all results
(reports/results/RESULTS_SUMMARY.md) that the report is written from."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import plots
from .augment import RealWorldAugment
from .utils import load_json


def make_all_figures() -> None:
    from .pipeline import compute_features, load_data
    data = load_data()
    man = data.manifest
    plots.sample_grid(man, data.images)
    tr = data.idx("train")
    plots.augmentation_grid(data.images[tr[0]], RealWorldAugment(p=0.6, seed=1))
    feats = compute_features(data)
    plots.fft_spectrum(feats, man)
    if C.EXPERIMENT_LOG.exists():
        log = pd.read_csv(C.EXPERIMENT_LOG)
        log.sort_values(["model", "val_f1"], ascending=[True, False]).to_csv(
            C.RESULTS_DIR / "experiments_sorted.csv", index=False)
        hists = {}
        for r in log[(log.model == "CNN") & log.note.str.startswith("stage1")].itertuples():
            hists[f"{r.optimizer}_{r.lr:g}"] = load_json(C.HISTORY_DIR / f"{r.run_id}.json")
        if hists:
            plots.optimizer_comparison(hists)
        sel = C.RESULTS_DIR / "final_cnn_selection.json"
        if sel.exists():
            rid = load_json(sel)["selected_run"]
            plots.history_curves(load_json(C.HISTORY_DIR / f"{rid}.json"), f"Final CNN ({rid})", "cnn_curves.png")
        mlp = log[log.model == "MLP"]
        if len(mlp):
            b = mlp.sort_values(["val_f1", "val_loss"], ascending=[False, True]).iloc[0]
            plots.history_curves(load_json(C.HISTORY_DIR / f"{b.run_id}.json"), f"Final MLP ({b.run_id})",
                                 "mlp_curves.png")
        # regularisation comparison: train vs val accuracy gap
        cnn = log[log.model == "CNN"].copy()
        cnn["overfit_gap"] = cnn["train_acc_at_best"] - cnn["val_acc"]
        cnn.to_csv(C.RESULTS_DIR / "cnn_runs_with_gap.csv", index=False)


def _fmt(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def results_summary() -> str:
    """Write RESULTS_SUMMARY.md from the result files (never invents numbers)."""
    R = C.RESULTS_DIR
    out = ["# Pehchaan results summary (generated from reports/results)\n"]
    if (R / "split_summary.csv").exists():
        out += ["## Data split (images)\n", pd.read_csv(R / "split_summary.csv").to_markdown(index=False), ""]
    if (R / "preprocess_drops.csv").exists():
        out += ["## Images dropped during preprocessing\n", pd.read_csv(R / "preprocess_drops.csv").to_markdown(index=False), ""]
    if C.EXPERIMENT_LOG.exists():
        log = pd.read_csv(C.EXPERIMENT_LOG)
        cols = ["run_id", "optimizer", "lr", "batch_size", "dropout", "weight_decay", "epochs_run", "best_epoch",
                "val_loss", "val_acc", "val_f1", "val_auc", "train_acc_at_best"]
        for m in ("CNN", "MLP"):
            sub = log[log.model == m].sort_values("val_f1", ascending=False)
            if len(sub):
                out += [f"## {m} experiments (validation)\n", sub[cols].round(4).to_markdown(index=False), ""]
    if (R / "final_cnn_selection.json").exists():
        out += [f"Selected CNN: `{load_json(R / 'final_cnn_selection.json')['selected_run']}`\n"]
    if (R / "final_results.json").exists():
        res = load_json(R / "final_results.json")
        rows = [{"model": k, **{m: _fmt(v[m]) for m in ("accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc")}}
                for k, v in res["clean"].items()]
        out += ["## Test metrics (threshold 0.5)\n", pd.DataFrame(rows).to_markdown(index=False), ""]
        t = res["thresholds"]
        out += [f"Temperature T = {_fmt(t.get('temperature'))}; t_low = {_fmt(t['t_low'])}, t_high = {_fmt(t['t_high'])} "
                f"({t['criteria']}).", ""]
        out += ["Calibration (test ECE): before " + _fmt(res["calibration_test"]["ece_before"]) +
                ", after " + _fmt(res["calibration_test"]["ece_after"]), ""]
        out += ["### Bands (CNN, test)\n", "```", json.dumps(res["cnn_at_operating_thresholds"]["bands"], indent=1), "```", ""]
        wa = [{"condition": lvl, **{k: _fmt(v["accuracy"]) + f" (FPR {_fmt(v['fpr'], 2)}, FNR {_fmt(v['fnr'], 2)})"
                                    for k, v in d.items()}} for lvl, d in res["whatsapp"].items()]
        out += ["## WhatsApp test (accuracy)\n", pd.DataFrame(wa).to_markdown(index=False), ""]
        out += ["## Per source (CNN, test)\n", pd.DataFrame(res["per_source"]).round(3).to_markdown(index=False), ""]
        out += ["## Shortcut check\n", "```", json.dumps(res["shortcut"], indent=1), "```", ""]
        sg = res.get("subgroup", {})
        if "rows" in sg:
            out += ["## Subgroup FPR (real FairFace, CNN)\n", pd.DataFrame(sg["rows"]).round(3).to_markdown(index=False), ""]
        else:
            out += [f"Subgroup test: {sg.get('skipped', 'not run')}", ""]
        w = res.get("wild", {})
        out += ["## Wild test\n", "```", json.dumps(w, indent=1), "```", ""]
    if (R / "tests_heldout_generator.csv").exists():
        out += ["## Held-out generator\n", pd.read_csv(R / "tests_heldout_generator.csv").round(3).to_markdown(index=False), ""]
    text = "\n".join(out)
    (R / "RESULTS_SUMMARY.md").write_text(text, encoding="utf-8")
    return text

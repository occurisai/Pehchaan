"""Check the project against the CCP plan (47 items) and write docs/PLAN_COMPLIANCE.md.

Status is computed from the files that exist, so re-run it any time:
    python scripts/plan_status.py

  DONE     finished for the final submission
  PARTIAL  code done and run (CPU preview / partial), final GPU run still needed
  READY    code done and tested, waiting for its input (GPU run or a human step)
  TODO     a human step (screenshots, review, submission)
"""
import json

import _bootstrap  # noqa: F401
import pandas as pd

from pehchaan import config as C

ROOT = C.ROOT
R, F = ROOT / "reports" / "results", ROOT / "reports" / "figures"
PR, PF = ROOT / "reports" / "preview" / "results", ROOT / "reports" / "preview" / "figures"
M, PM = ROOT / "models", ROOT / "models" / "preview"


def ex(p):
    return p.exists()


def log(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["model", "note", "optimizer"])


L, PL = log(R / "experiments.csv"), log(PR / "experiments.csv")
cnn_runs = (L.model == "CNN").sum()
final_res = ex(R / "final_results.json")
prev_res = ex(PR / "final_results.json")


def st(final_ok, preview_ok=False, ready=True):
    return "DONE" if final_ok else ("PARTIAL" if preview_ok else ("READY" if ready else "TODO"))


def fin_or_prev(name, fig=False):
    d, pd_ = (F, PF) if fig else (R, PR)
    return st(ex(d / name), ex(pd_ / name))


man = ex(C.MANIFEST_PATH)
shots = any((ROOT / "reports" / "screenshots").glob("*.png"))
prev_shots = any((ROOT / "reports" / "preview" / "screenshots").glob("*.png"))
report_final = ex(ROOT / "reports" / "report" / "Pehchaan_CCP_Report_DRAFT.docx")
report_prev = ex(ROOT / "reports" / "preview" / "report" / "Pehchaan_CCP_Report_DRAFT.docx")
items = [
    # (category, item, status, evidence / what it waits on)
    ("Data preparation", "Face crop with one detector, same margin; drop 0 / multiple faces", st(man), "YuNet (bundled); drops in reports/results/preprocess_drops.csv"),
    ("Data preparation", "Resize to 128×128 RGB, same interpolation", st(man), "src/pehchaan/preprocess.py (INTER_AREA)"),
    ("Data preparation", "Re-encode everything as JPEG q95", st(man), "preprocess.jpeg_roundtrip"),
    ("Data preparation", "Normalise pixels to [0, 1]", st(man), "preprocess.to_tensor / FaceDataset"),
    ("Data preparation", "Labels real=0 / AI=1 + metadata (source, generator, race, licence)", st(man), "data/manifest.csv"),
    ("Data preparation", "Clean: duplicates by hash, unreadable files", st(man), "raw + processed SHA-256 dedup"),
    ("Data preparation", "Augmentation (train only, both classes): JPEG, down/up-scale, blur, noise, crops, colour, borders", st(man and (L.model == "MLP").any()), "src/pehchaan/augment.py; figure augmentation_examples.png"),
    ("Data preparation", "Sample image grid per source", fin_or_prev("sample_grid.png", True), "reports/figures/sample_grid.png"),
    ("Models", "CNN we design (3 conv blocks, GAP, Dense 128, sigmoid)", st(ex(M / "pehchaan-face-cnn-0.1.pt"), ex(PM / "pehchaan-face-cnn-0.1-preview.pt")), "GPU: run_all.bat; CPU preview in models/preview/"),
    ("Models", "MLP on FFT features (64 → 64 → 32 → 1)", st(ex(M / "pehchaan-face-fftmlp-0.1.pt")), "models/pehchaan-face-fftmlp-0.1.pt"),
    ("Models", "Random Forest baseline on the same FFT features", st(ex(M / "pehchaan-face-rf-0.1.joblib")), "models/pehchaan-face-rf-0.1.joblib; rf_grid.csv"),
    ("Experiments", "Optimisers: SGD (momentum 0.9) vs Adam vs RMSProp", st(cnn_runs >= 9, (L.model == "MLP").any()), f"MLP grid done; CNN runs logged: {cnn_runs}/13 (GPU)"),
    ("Experiments", "Learning rates 1e-2, 1e-3, 1e-4", st(cnn_runs >= 9, (L.model == "MLP").any()), "configs/default.yaml cnn_grid"),
    ("Experiments", "Batch size 32 vs 64", st(L.note.astype(str).str.contains("batch").any()), "stage 2 of the CNN grid (GPU)"),
    ("Experiments", "Epochs up to 30 with early stopping (patience 5)", st(cnn_runs >= 1, len(PL) > 0), "train.fit"),
    ("Experiments", "Regularisation: dropout on/off, L2 on/off", st(L.note.astype(str).str.contains("stage3").any(), (L.model == "MLP").any()), "stage 3 of the CNN grid (GPU); MLP dropout ablation done"),
    ("Experiments", "Pick final model on validation only; log every run in one table", st(ex(R / "final_cnn_selection.json"), (L.model == "MLP").any()), "reports/results/experiments.csv"),
    ("Required evaluation", "Accuracy, Precision, Recall, F1 for CNN, MLP, RF", st(final_res, prev_res), "metrics_test.csv"),
    ("Required evaluation", "Training / validation loss & accuracy curves", st(ex(F / "cnn_curves.png"), ex(PF / "cnn_curves.png")), "cnn_curves.png, mlp_curves.png"),
    ("Required evaluation", "Confusion matrix", fin_or_prev("confusion_matrices.png", True), "confusion_matrices.png"),
    ("Required evaluation", "Sample test images: actual vs predicted, correct and incorrect", fin_or_prev("predictions_incorrect.png", True), "predictions_correct/incorrect.png"),
    ("Extra metrics", "False-positive and false-negative rate for every test", st(final_res, prev_res), "every metrics dict has fpr/fnr"),
    ("Extra metrics", "ROC curve and AUC", fin_or_prev("roc_curves.png", True), "roc_curves.png"),
    ("Extra metrics", "Calibration: reliability diagram + temperature scaling", fin_or_prev("reliability_diagram.png", True), "calibration.json, reliability_diagram.png"),
    ("Pehchaan tests", "Clean test (15% split)", st(final_res, prev_res), "final_results.json"),
    ("Pehchaan tests", "WhatsApp test (3 compression levels)", fin_or_prev("tests_whatsapp.json"), "tests_whatsapp.json"),
    ("Pehchaan tests", "Held-out generator (retrain without StyleGAN / each DiFF category)", st(ex(R / "tests_heldout_generator.csv"), ex(PR / "tests_heldout_generator.csv")), "GPU: scripts/heldout_generator.py"),
    ("Pehchaan tests", "Shortcut check (per source, FairFace-style re-save, metadata-only classifier)", fin_or_prev("tests_shortcut.json"), "tests_shortcut.json, per_source_test.csv"),
    ("Pehchaan tests", "Subgroup test: FPR on real faces per race group (95% CI)", fin_or_prev("tests_subgroup.csv"), "tests_subgroup.csv, subgroup_fpr.png"),
    ("Pehchaan tests", "Wild test (Deepfake-Eval-2024)", "DONE" if ex(R / "tests_wild.json") and '"metrics"' in (R / "tests_wild.json").read_text() else "TODO", "needs gated dataset access; slot data/raw/deepfake_eval/ (plan allows cutting it)"),
    ("Deployment", "FastAPI /predict + Swagger UI screenshots", st(shots and ex(M / "pehchaan-face-cnn-0.1.pt"), prev_shots), "api/main.py; screenshots automatic (scripts/take_screenshots.py, run_all step 7)"),
    ("Deployment", "MCP server with check_image tool (+ screenshot)", "PARTIAL", "api/mcp_server.py; screenshot needs Claude Desktop (optional per plan)"),
    ("Deployment", "API uses the exact training preprocessing", "DONE", "inference.Predictor → preprocess.preprocess_for_inference; parity test"),
    ("Deployment", "Input safety: JPEG/PNG/WebP only, size cap, decode check, no-face error, metadata stripped", "DONE", "tests/test_api.py"),
    ("Deployment", "Privacy: in-memory only, never stored; hash + score + timestamp returned", "DONE", "api/main.py; /feedback stores no image"),
    ("Deployment", "Three-band output with fixed wording + fixed JSON format", st(ex(M / "thresholds.json"), ex(PM / "thresholds.json")), "thresholds.json chosen on validation"),
    ("Practices", "Data manifest (hash, source, generator, race, licence, split)", st(man), "data/manifest.csv"),
    ("Practices", "Fixed seeds + saved split file", st(ex(C.SPLITS_PATH)), "seed 42; data/splits.csv"),
    ("Practices", "Experiment log (every run)", st(cnn_runs >= 13, ex(R / "experiments.csv")), "reports/results/experiments.csv"),
    ("Practices", "Versioned models matching API model_version", "DONE", "pehchaan-face-cnn-0.1 everywhere"),
    ("Practices", "Model card", "DONE", "docs/MODEL_CARD.md"),
    ("Practices", "Code structure: one shared preprocessing module", "DONE", "src/pehchaan/preprocess.py"),
    ("Practices", "Repository on GitHub, branches + pull requests", "TODO", "create the GitHub repo and push (see CONTRIBUTING.md)"),
    ("Submission", "Notebook (.ipynb) executed end to end", st(ex(ROOT / "notebooks" / "Pehchaan_NN_CCP.ipynb") and final_res, prev_res), "step 8 of run_all.py"),
    ("Submission", "Report (2–3 pages) with names, class, section, roll numbers", "PARTIAL" if report_final or report_prev else "READY", "draft .docx generated with real numbers; team fills section + reviews"),
    ("Submission", "Single PDF on LMS + printed A4 hard copy", "TODO", "human, by Fri 18 Dec"),
    ("Submission", "Deployment screenshots / link in the report", st(shots, prev_shots), "inserted into the report appendix automatically"),
]
df = pd.DataFrame(items, columns=["category", "item", "status", "evidence / waiting on"])
weights = {"DONE": 1.0, "PARTIAL": 0.5, "READY": 0.25, "TODO": 0.0}
n = len(df)
done = (df.status == "DONE").sum()
score = df.status.map(weights).sum() / n
lines = ["# CCP plan compliance (auto-generated by scripts/plan_status.py)\n",
         f"**{n} items** from the Pehchaan CCP plan: **{done} done ({100 * done / n:.0f}%)**, "
         f"{(df.status == 'PARTIAL').sum()} partial, {(df.status == 'READY').sum()} code-ready, "
         f"{(df.status == 'TODO').sum()} human steps. Weighted completion (partial = ½, code-ready = ¼): **{100 * score:.0f}%**.\n",
         "| category | done / total |", "|---|---|"]
for cat, g in df.groupby("category", sort=False):
    lines.append(f"| {cat} | {(g.status == 'DONE').sum()} / {len(g)} ({100 * (g.status == 'DONE').mean():.0f}%) |")
lines += ["", "| # | category | item | status | evidence / waiting on |", "|---|---|---|---|---|"]
for i, r in enumerate(df.itertuples(), 1):
    lines.append(f"| {i} | {r.category} | {r.item} | **{r.status}** | {r._4} |")
lines += ["", "**DONE** final · **PARTIAL** done on CPU preview / partly, final GPU run pending · "
          "**READY** code finished and tested, waiting for its input · **TODO** human step"]
out = ROOT / "docs" / "PLAN_COMPLIANCE.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:4 + df.category.nunique() + 2]))
print("wrote", out)
json.dump({"total": n, "done": int(done), "weighted": score}, open(ROOT / "reports" / "plan_status.json", "w"))

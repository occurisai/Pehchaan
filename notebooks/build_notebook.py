"""Generates notebooks/Pehchaan_NN_CCP.ipynb (the main graded code file).

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/Pehchaan_NN_CCP.ipynb

The notebook imports the shared `pehchaan` package (no duplicated logic). With
RUN_FULL = False it loads the results written by the scripts (fast); with
RUN_FULL = True it re-runs every step itself.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Pehchaan: AI-Generated Face Detection with Neural Networks

**Course:** Neural Networks & Fuzzy Logic (CSC-449), Assignment 3, Complex Computing Problem
**Department of Computer Science, Bahria University Karachi Campus**, Class BSCS-8 (Section: ___)
**Instructor:** Ms. Kubra Bashir

| Member | Enrolment |
|---|---|
| Kashaf Fatima | 02-134231-045 |
| Rizwan Saleem | 02-134231-012 |
| Muntaha Jabbar | 02-134231-054 |

**Goal.** Design and train our own CNN (on pixels) and MLP (on frequency features) that tell **real face photos** apart from **AI-generated faces**. We test whether they still work on messy, real-world images, and deploy the model as a REST API (FastAPI) plus an MCP tool that an AI assistant can call. This is the face module of *Pehchaan* ("identity / recognition"), a consent-first likeness scanner.

**Why it matters.** Deepfake faces are used for impersonation, fraud, harassment and fake evidence. In a legal or takedown setting:
* a **false positive** (a real photo called AI-generated) can discredit genuine evidence or a real victim;
* a **false negative** (an AI image passed as real) lets fraud and reputation attacks succeed.

So next to accuracy we always report the **false-positive rate (FPR)** and **false-negative rate (FNR)**, and the deployed model returns a calibrated score with a three-band label instead of a yes/no verdict.
""")

md("## 0. Setup")
code("""
import sys, json, platform
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from IPython.display import Image as ShowImage, display, Markdown
from pehchaan import config as C, plots
from pehchaan.utils import set_seed, load_json

RUN_FULL = False   # True = re-run every step here (hours on a GPU). False = load results produced by run_all.py
set_seed(C.SEED)
pd.set_option("display.precision", 4)
print("Python", platform.python_version(), "| PyTorch", torch.__version__)
print("CUDA available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
""")
code("""
def show(name, width=900):
    p = C.FIG_DIR / name
    if p.exists():
        display(ShowImage(filename=str(p), width=width))
    else:
        print(f"(figure {name} not produced yet)")
""")

md("""
## 1. Dataset understanding

### 1.1 Sources and why we mix them
A single clean dataset (e.g. only StyleGAN faces vs FFHQ) lets a CNN learn **one generator's quirks** and score ~100%, then fail on new diffusion fakes or WhatsApp-forwarded images. So we mix sources and test on images and generators the model has never seen.

| Source | Class | Role | Licence |
|---|---|---|---|
| **FairFace** (padding 0.25) | Real (0) | Flickr face photos balanced over 7 race groups, incl. South Asian ("Indian"); race/gender/age labels | CC BY 4.0 (photos: Flickr licences) |
| **FFHQ** (real half of *140k Real and Fake Faces*, 256×256) | Real (0) | High-quality aligned real faces. The FFHQ thumbnail download can replace it later without code changes | CC BY-NC-SA 4.0, non-commercial |
| **StyleGAN** (fake half of *140k*) | AI (1) | GAN-generated faces (StyleGAN trained on FFHQ) | treat as non-commercial |
| **DiFF** (Diffusion Facial Forgery) | AI (1) | Diffusion fakes from several generators (text-to-image, image-to-image, face swap, face edit), each labelled by method | no image licence stated: research only |
| *Deepfake-Eval-2024* (optional slot) | wild test only | Real-world deepfakes from 2024; evaluation only | CC BY-SA 4.0, gated |

**Classes:** `real = 0`, `ai_generated = 1`. The model outputs P(AI-generated).
**Regression target:** the brief asks for regression only *where applicable*; for this image-classification problem there is no natural continuous target, so we focus on classification (stated in the report).
""")
code("""
from pehchaan.pipeline import load_data
if RUN_FULL:
    from pehchaan.data import build_dataset
    build_dataset()
data = load_data()
man = data.manifest
print(f"{len(man)} images, {man.label.value_counts().to_dict()} (0 = real, 1 = AI)")
display(pd.crosstab([man.source, man.method], man.split, margins=True))
""")
code("""
inv = load_json(C.RESULTS_DIR / "raw_inventory.json")
print("Raw images available before sampling:", inv["by_source"])
display(man.groupby("source").agg(orig_format=("orig_format", lambda s: s.value_counts().to_dict()),
                                   median_width=("orig_w", "median"), median_height=("orig_h", "median")))
""")
md("""
The table above already shows the **shortcut risk**: sources differ in file format and resolution. A CNN could learn "PNG = fake" or "small = real". Section 2 removes these differences, and section 6 tests that they're gone.
""")
code("""
ff = man[man.source == "fairface"]
if ff.race.notna().any():
    display(pd.crosstab(ff.race, ff.split, margins=True))
""")
md("### 1.2 Representative images (after preprocessing)")
code("""
plots.sample_grid(man, data.images); plt.show()
""")
md("""
### 1.3 Frequency view of the data
Generators leave patterns in the frequency spectrum (from up-sampling layers and decoders). The plot shows the average radial spectrum per source; differences at **high frequencies** (right side) are what our MLP uses.
""")
code("""
from pehchaan.pipeline import compute_features
feats = compute_features(data)
plots.fft_spectrum(feats, man); plt.show()
""")

md("""
## 2. Data preprocessing and preparation

Every image, real or fake, train or API, goes through **one shared function** (`src/pehchaan/preprocess.py`). Each step removes one shortcut:

| Step | What | Why (shortcut removed) |
|---|---|---|
| Safe decode | EXIF orientation applied, decoded to RGB pixels (all metadata dropped) | metadata / format differences; privacy |
| Face detection | one detector (OpenCV YuNet; Haar fallback) on a reflect-padded copy so tight crops are found; keep images with **exactly one** face | framing differences between datasets |
| Square crop | face box × 1.3, kept **inside** the image (no synthetic padding) | alignment / framing |
| Resize | 128 × 128, `INTER_AREA` for all | resolution / sharpness |
| Re-encode | JPEG quality 95 for all | "JPEG = real, PNG = fake" |
| Normalise | pixels / 255 → [0, 1] | stable training |
| Labels | real = 0, AI = 1 | binary cross-entropy |
| Clean | unreadable files and duplicates (SHA-256 of raw and processed) removed | leakage between splits |
| Split | **70 / 15 / 15**, stratified by source, **grouped by identity** (DiFF `id_XXXX`) | the same person in train and test |
| Augment (train only, both classes) | random JPEG 30–95, down/up-scaling, blur, noise, small crops, brightness/contrast, screenshot borders, flips | imitates WhatsApp / Instagram / screenshots |
""")
code("""
drops = pd.read_csv(C.RESULTS_DIR / "preprocess_drops.csv", index_col=0) if (C.RESULTS_DIR / "preprocess_drops.csv").exists() else None
print("Images dropped by the pipeline (per source and reason):"); display(drops)
print("Detector used:", load_json(C.PREPROCESS_INFO_PATH)["detector"])
from pehchaan.data import check_no_group_leak
check_no_group_leak(man); print("OK: no identity appears in more than one split.")
""")
code("""
from pehchaan.augment import RealWorldAugment
plots.augmentation_grid(data.images[data.idx("train")[0]], RealWorldAugment(p=0.6, seed=1)); plt.show()
""")

md("""
## 3. Neural network design

### Model 1: our CNN (pixels)
| Layer | Details | Output |
|---|---|---|
| Input | 128 × 128 × 3, values in [0, 1] | 3×128×128 |
| Conv block 1 | 32 filters 3×3 → BatchNorm → ReLU → MaxPool 2×2 | 32×64×64 |
| Conv block 2 | 64 filters 3×3 → BatchNorm → ReLU → MaxPool 2×2 | 64×32×32 |
| Conv block 3 | 128 filters 3×3 → BatchNorm → ReLU → MaxPool 2×2 | 128×16×16 |
| Global average pooling | | 128 |
| Dense | 128 neurons, ReLU, Dropout 0.5 | 128 |
| Output | 1 neuron, sigmoid = P(AI-generated) | 1 |

* **ReLU** in hidden layers: cheap and no vanishing gradient for positive inputs. **Sigmoid** output: a probability for a two-class problem.
* **Loss:** binary cross-entropy (implemented as `BCEWithLogitsLoss`, i.e. sigmoid + BCE in one numerically stable step).
* **BatchNorm** keeps activations well-scaled, so all three optimisers train stably. **Global average pooling** instead of flattening cuts parameters (less overfitting). **Dropout** regularises the dense head.
* **Optimiser:** Adam (lr 1e-3) as the starting point; SGD (momentum 0.9) and RMSProp compared in section 4.

### Model 2: MLP on FFT features (frequencies)
Greyscale → 2-D FFT → log magnitude → average in 64 rings from the centre (azimuthal average) → standardised with **training-set statistics only**.
MLP: **64 → 64 (ReLU) → 32 (ReLU) → Dropout 0.3 → 1 (sigmoid)**.

### Baseline: Random Forest on the same FFT features (traditional ML comparison)
""")
code("""
from pehchaan.models import PehchaanCNN, FFTMLP, count_params, describe
cnn = PehchaanCNN(); mlp = FFTMLP()
display(pd.DataFrame(describe(cnn, (3, 128, 128)), columns=["layer", "output shape", "params"]))
print(f"CNN trainable parameters: {count_params(cnn):,}  |  MLP trainable parameters: {count_params(mlp):,}")
""")

md("""
## 4. Training and experiments

* Early stopping on **validation loss** (patience 5, max 30 epochs); the best weights are restored.
* **Stage 1:** optimiser {SGD, Adam, RMSProp} × learning rate {1e-2, 1e-3, 1e-4} at batch 64.
* **Stage 2:** batch size 32 vs 64 for the best stage-1 setting.
* **Stage 3:** regularisation: without dropout, with L2 weight decay 1e-4, and both.
* The final model is chosen on **validation F1** only. The test set is used once, in section 5.
""")
code("""
from pehchaan.pipeline import run_cnn_experiments, run_feature_models
if RUN_FULL:
    run_feature_models(data)
    run_cnn_experiments(data)
log = pd.read_csv(C.EXPERIMENT_LOG)
cols = ["run_id", "optimizer", "lr", "batch_size", "dropout", "weight_decay", "epochs_run", "best_epoch",
        "val_loss", "val_acc", "val_f1", "val_auc", "train_acc_at_best", "note"]
print("CNN runs (sorted by validation F1):")
display(log[log.model == "CNN"][cols].sort_values("val_f1", ascending=False).reset_index(drop=True))
print("MLP runs:")
display(log[log.model == "MLP"][cols].sort_values("val_f1", ascending=False).reset_index(drop=True))
print("Random Forest grid (validation):")
display(pd.read_csv(C.RESULTS_DIR / "rf_grid.csv").sort_values("val_f1", ascending=False))
""")
code("""
from pehchaan.reporting import make_all_figures
make_all_figures()
show("optimizer_comparison.png")
sel = load_json(C.RESULTS_DIR / "final_cnn_selection.json"); print("Selected CNN:", sel["selected_run"])
show("cnn_curves.png"); show("mlp_curves.png")
""")
md("""
**Reading the curves (over/underfitting).** If the training loss keeps falling while the validation loss rises, the model is **overfitting** and early stopping picks the epoch before that. If both stay high, it is **underfitting** (a learning rate that is too low, or too little capacity). The `train_acc_at_best − val_acc` gap in the table below shows how dropout and L2 change overfitting.
""")
code("""
gap = pd.read_csv(C.RESULTS_DIR / "cnn_runs_with_gap.csv")
display(gap[["run_id", "dropout", "weight_decay", "train_acc_at_best", "val_acc", "overfit_gap", "val_f1"]]
        .sort_values("overfit_gap"))
""")

md("""
## 5. Evaluation on the test set (used once)

1. **Temperature scaling** (fit one scalar T on validation logits) so a score of 0.8 means about 80%.
2. **Two thresholds** chosen on validation: `t_high` (val FPR ≤ 5%) and `t_low` (val FNR ≤ 5%), giving three bands.
3. Accuracy, Precision, Recall, F1, **FPR, FNR**, ROC-AUC for CNN, MLP and Random Forest.
""")
code("""
from pehchaan.pipeline import final_evaluation
if RUN_FULL:
    final_evaluation(data)
res = load_json(C.RESULTS_DIR / "final_results.json")
metrics = pd.DataFrame(res["clean"]).T[["accuracy", "precision", "recall", "f1", "fpr", "fnr", "auc", "tn", "fp", "fn", "tp"]]
display(metrics)
print("Thresholds:", res["thresholds"])
""")
code("""
show("confusion_matrices.png"); show("roc_curves.png", 520); show("reliability_diagram.png", 520)
print("ECE on test before/after temperature scaling:", res["calibration_test"])
""")
code("""
print("Three-band output on the test set (CNN):")
display(pd.DataFrame(res["cnn_at_operating_thresholds"]["bands"]).T)
""")
md("### Sample predictions: correct and incorrect")
code("""
show("predictions_correct.png"); show("predictions_incorrect.png"); show("score_histograms.png", 700)
""")

md("""
## 6. Pehchaan tests: does it work outside the lab?

| Test | What we do | What it tells us |
|---|---|---|
| Clean | normal 15% test split | best case |
| WhatsApp | downscale + low-quality JPEG (mild / moderate / severe) | does it survive sharing? |
| Held-out generator | retrain without one generator family, test on it | did it learn "AI-generated" or one generator? |
| Shortcut check | per-source results; re-save images "FairFace-style"; metadata-only classifier | detecting generation or dataset differences? |
| Subgroup | FPR on real FairFace faces per race group (95% CI) | are South Asian faces wrongly flagged more often? |
| Wild | Deepfake-Eval-2024 (if access is granted) | gap to real-world deepfakes |
""")
code("""
wa = res["whatsapp"]
display(pd.DataFrame({lvl: {m: v["accuracy"] for m, v in d.items()} for lvl, d in wa.items()}).T.rename_axis("accuracy"))
display(pd.DataFrame({lvl: {"CNN FPR": d["CNN"]["fpr"], "CNN FNR": d["CNN"]["fnr"]} for lvl, d in wa.items()}).T)
show("robustness_whatsapp.png", 700)
""")
code("""
from pehchaan.pipeline import heldout_generator
if RUN_FULL:
    heldout_generator(data)
p = C.RESULTS_DIR / "tests_heldout_generator.csv"
if p.exists():
    display(pd.read_csv(p)); show("heldout_generator.png", 700)
""")
code("""
display(pd.DataFrame(res["per_source"]))
print(json.dumps(res["shortcut"], indent=1))
""")
code("""
if "rows" in res["subgroup"]:
    display(pd.DataFrame(res["subgroup"]["rows"]))
    show("subgroup_fpr.png", 700)
else:
    print("Subgroup test:", res["subgroup"])
print("Wild test:", res.get("wild"))
""")

md("""
## 7. Deployment: FastAPI + MCP

* `api/main.py`: **`POST /predict`** (upload an image → JSON), `GET /health`, `GET /model-info`, `POST /feedback`.
  Run it with `uvicorn api.main:app --port 8000` and open **http://127.0.0.1:8000/docs** (Swagger UI).
* The API calls the **same preprocessing** as training (`pehchaan.preprocess`) and the same temperature and thresholds.
* Input safety: JPEG/PNG/WebP only (checked by decoding, not by extension), 10 MB cap, decompression-bomb guard, a clear error when no face is found. **Images are never stored or logged**; only the hash, score and timestamp are returned.
* `api/mcp_server.py` wraps the API as an MCP tool `check_image` so an AI assistant (Claude Desktop) can call Pehchaan.

The same predictor used by the API, run here on two test images:
""")
code("""
from pehchaan.inference import Predictor
pred = Predictor()
te = man[man.split == "test"]
for _, r in pd.concat([te[te.label == 0].head(1), te[te.label == 1].head(1)]).iterrows():
    out = pred.predict_file(ROOT / r.raw_path) if (ROOT / r.raw_path).exists() else None
    print(f"actual: {'AI' if r.label else 'real'} ({r.source})"); print(json.dumps(out, indent=1))
""")
code("""
for s in sorted(C.SCREENSHOT_DIR.glob("*.png")):
    print(s.name); display(ShowImage(filename=str(s), width=850))
""")

md("""
## 8. Findings and conclusions

The written discussion is in the report. Summary of what the numbers above show (see `reports/results/RESULTS_SUMMARY.md`):

* **Clean performance vs robustness:** compare the clean test with the WhatsApp levels and the held-out generators; the gap is the honest measure of generalisation.
* **Shortcut check:** if a metadata-only classifier is near-perfect but our re-encoded pipeline still works on "FairFace-style" re-saved images, the CNN is using generation artefacts rather than file format.
* **Errors in a legal setting:** we report FPR and FNR separately and use calibrated three-band output, so uncertain images go to human review instead of receiving a forced verdict.
* **Fairness:** the FPR per race group (with confidence intervals) shows whether South Asian faces are wrongly flagged more often.
* **Improvements:** more generators (incl. newer diffusion models), pretrained backbones, face-swap / partial-edit data, stronger compression augmentation, learning-rate schedules, and retraining on consented data.
""")
code("""
from pehchaan.reporting import results_summary
print(results_summary()[:3000])
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
out = Path(__file__).with_name("Pehchaan_NN_CCP.ipynb")
nbf.write(nb, out)
print("wrote", out)

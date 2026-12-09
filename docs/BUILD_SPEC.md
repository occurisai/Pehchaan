# Pehchaan: AI-Generated Face Detection — Full Build Spec for Claude Code

> **Who this file is for.** This is a complete build specification for Claude Code (or any developer). Put this file in the project folder, open Claude Code in that folder and say:
> *"Read PEHCHAAN_BUILD_SPEC.md and build the project phase by phase. Stop at each CHECKPOINT and show me the result."*
>
> **Course:** Neural Networks & Fuzzy Logic (CSC-449), Assignment 3, Complex Computing Problem (CCP). Bahria University, Karachi Campus, Department of Computer Science. Class BSCS-8. Instructor: Ms. Kubra Bashir.
> **Deadline:** Friday 18 December 2026, no extensions. The soft copy (a single PDF) goes on LMS and a printed A4 hard copy is handed in. **Marks:** 10.
> **Team:** Kashaf Fatima (02-134231-045), Rizwan Saleem (02-134231-012), Muntaha Jabbar (02-134231-054).
> **Topic:** AI-Generated Face Detection (Pehchaan). **Data:** FairFace + FFHQ (real) and DiFF + StyleGAN fakes (AI-generated).

---

## ★ Status: this spec has been IMPLEMENTED (9 Dec 2026)

The code described below exists in this repository and has been run on the real data. Use this file as the **design reference** (the "why"). For "how to run", see `README.md`; for item-by-item status, see `docs/PLAN_COMPLIANCE.md`.

**Differences between the spec text below and what was actually built (the build wins):**

| Spec says | Built as | Why |
|---|---|---|
| `pehchaan/` package, `outputs/` folder | `src/pehchaan/`, `reports/{figures,results,screenshots,report}` | conventional src-layout repo |
| FFHQ thumbnails download | real half of *140k Real and Fake Faces* (= FFHQ, 256 px JPEG); the thumbnails slot `data/raw/ffhq/` still works | FFHQ download needed access approval |
| Deepfake-Eval-2024 wild test | slot kept (`data/raw/deepfake_eval/real|fake/`), reported as "not run" | gated access not available |
| DiFF subset | DiFF **val** parts: 13 generators (Midjourney, SDXL, HPS, FreeDoM_T, SDXL Refiner, LoRA, DreamBooth, FreeDoM_I, DiffFace, DCFace, Imagic, CoDiff, CycleDiff), ~200 each, grouped by identity `id_XXXX` | what was downloadable |
| crop = box × 1.5 with reflect padding | box × 1.3 (margin 0.15), square kept **inside** the image, no synthetic padding | reflect padding created a source-specific artefact (checked visually) |
| YuNet `2023mar` from OpenCV Zoo | YuNet `yunet_n_640_640.onnx` (libfacedetection.train) **bundled** in `models/detectors/`; Haar fallback | Zoo file is Git-LFS; bundling makes the API identical everywhere |
| `robustness.py` | tests live in `src/pehchaan/pipeline.py` + degradations in `augment.py` | fewer modules |
| manual downloads into `data/raw/` | zips go in `data/downloads/`; `scripts/setup_data.py` unpacks a seeded subset | one folder for downloads |
| Claude Code builds it | already built; the GPU laptop only runs `run_all.bat` | |

A **CPU preview** (one CNN run) lives in `models/preview/` and `reports/preview/` so the API and screenshots work before the GPU grid. The GPU run writes to `models/` and `reports/` and replaces it.

---

## 0. Rules for Claude Code (read first)

1. **Work in phases (section 17) and stop at every `CHECKPOINT`.** Show what was produced (counts, plots, metrics) and wait for a "go" before starting long jobs such as big downloads or the full experiment grid.
2. **Never invent results.** Every number in the report, the model card and the README must come from files the code produced (`outputs/results/*.json|csv`). If a test could not be run (for example, Deepfake-Eval access was not granted), write "not run, because …". Do not make up a number.
3. **One shared preprocessing module** (`pehchaan/preprocess.py`) is used by the dataset builder, the training code, the notebook **and** the API. Never copy-paste preprocessing logic.
4. **Reproducibility:** use seed `42` everywhere (Python, NumPy, PyTorch, sklearn, DataLoader generator). Save the split to a file. Never touch the test split until final evaluation.
5. **Framework:** PyTorch (the brief allows TensorFlow/Keras or PyTorch). Use scikit-learn for the Random Forest and for metrics.
6. **The test set is touched once.** Choose models, temperature and thresholds on **validation** only.
7. **Ask the human** before you: delete data, download more than about 20 GB, change the dataset mix, or change the model architecture away from section 8. Also ask when something in this spec turns out to be impossible (for example, the DiFF folder layout differs). Explain what you found and propose a fix.
8. Keep a running `PROGRESS.md` (what is done, what is next, any problems). It's useful for the three team members.
9. Write clean, commented code with type hints and short docstrings. The notebook is graded, so it must read well.

---

## 0A. HUMAN STEPS: what the team must do (Claude Code cannot)

These steps need a person: an account, a browser, a form, a physical action or a judgement call. Claude Code should remind the team about any that are still open.

**Before building (today)**
- [ ] **GPU laptop:** confirm that it has an NVIDIA GPU and an up-to-date driver (`nvidia-smi` in a terminal shows the GPU and driver version). Install Python 3.11 and Git if missing.
- [ ] **Disk space:** keep about **40 GB free** on the drive with the project folder.
- [ ] **Request Deepfake-Eval-2024 access** at https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024 (needs a Hugging Face account, institutional email, and accepting the terms: evaluation only, no training, no harmful use). Approval can take days. Optional: skip it if there's no time.
- [ ] **Download the datasets by hand** (links and sizes in section 5.2) into `data/raw/...` exactly as in section 5.3:
  - [ ] FairFace padding-0.25 images + 2 label CSVs (Google Drive, ~0.55 GB)
  - [ ] FFHQ 128×128 thumbnails (~1.95 GB)
  - [ ] 140k Real and Fake Faces (needs a free **Kaggle account**, ~3.8 GB)
  - [ ] DiFF: a few generator subsets only (~2–5 GB), at least one method per category
- [ ] If Google Drive says "download quota exceeded", wait a few hours or use "Add shortcut to Drive" and download from your own Drive.

**During the build (when Claude Code stops and asks)**
- [ ] Confirm the dataset inventory and sample images look right (CHECKPOINT A)
- [ ] Approve the long training runs (CHECKPOINT C starts about 1–3 hours of GPU time); keep the laptop plugged in with sleep disabled
- [ ] Look at the results and the findings summary (CHECKPOINT D)

**Deployment evidence**
- [ ] Run the API and take the **Swagger UI screenshots** listed in section 12.4 (Claude Code can start the server, but a person should take and check the screenshots)
- [ ] Optional: create a **Hugging Face account + Space** for a public link (needs your login/token)
- [ ] Optional: install **Claude Desktop** and take the MCP screenshot

**Report and submission**
- [ ] Fill in your **section** (A or B) and check the names and roll numbers on the report
- [ ] **All three members read the report** and rewrite anything in your own words. The brief says copied work gets zero, and you must be able to explain every part in a viva
- [ ] Check the law points (PECA, EU AI Act) against the current official text
- [ ] Export the single PDF, **upload it to LMS** before Fri 18 Dec, and **print the A4 hard copy** and hand it in

## 0B. STOP-AND-ASK POINTS for Claude Code

Claude Code must stop, show what it has, and wait for the human at each of these:

| # | When | What to show / ask |
|---|---|---|
| S1 | After the environment setup | `torch.cuda.is_available()` output and the GPU name. If it's False, stop and help fix the driver/wheel |
| S2 | Before preprocessing (**CHECKPOINT A**) | The inventory per source/method/race, any missing folder, the DiFF folder tree, sample images. Ask the team to download anything missing |
| S3 | If the DiFF layout or the Deepfake-Eval metadata doesn't match section 5.4 | Show the real layout and propose how to parse it |
| S4 | After preprocessing (**CHECKPOINT B**) | Drop counts, the split table, sample + augmentation grids |
| S5 | Before the full experiment grid | The estimated time from the first run; ask before starting the grid (hours of GPU time) |
| S6 | After experiments (**CHECKPOINT C**) | The experiment table and the selected final models |
| S7 | After evaluation (**CHECKPOINT D**) | All test results and a short findings summary |
| S8 | API ready | Ask the human to take the Swagger screenshots and save them to `outputs/screenshots/` |
| S9 | Report draft ready | Ask the team for the section letter and for review before the PDF export |
| Any | Before deleting data, downloading more than about 20 GB, changing the dataset mix or the architecture, or if anything in this spec turns out to be impossible | Explain and ask |

---

## 1. What the assignment requires (from the brief)

### 1.1 Tasks in the brief and how we cover them

| Brief requirement | Our implementation |
|---|---|
| Real-world dataset, image data needs ≥500 images and ≥2 classes | About 10,000 face images, 2 classes (real = 0, AI-generated = 1), 4 sources |
| Describe source, context, inputs and target. Show representative images per class | Dataset section of the notebook and report, with a sample grid per source |
| One regression and one classification target *if applicable* | Image data: **classification only**. Say clearly in the notebook and report that the brief only asks for classification on image data, so we do not invent a regression target. (Optional extra in section 8.4.) |
| Resize, normalise pixels, encode labels, optional augmentation | Face crop → 128×128 → JPEG re-encode q95 → [0,1]. Labels 0/1. Real-world augmentation |
| Split 70% / 15% / 15% | Stratified by source, grouped by identity |
| Explain and justify preprocessing | Each step tied to a "shortcut" it removes (section 5) |
| Design at least one NN: layers, neurons, activations, optimizer, loss | Our own **CNN** (pixels) + **MLP** (FFT features) |
| Experiment with LR, batch size, epochs, SGD / Adam / RMSProp | Experiment grid (section 9) logged to one CSV |
| Metrics: Accuracy, Precision, Recall, F1 | For CNN, MLP and Random Forest, plus FPR, FNR, ROC-AUC and calibration |
| Baseline traditional ML model | Random Forest on the same FFT features |
| Visualisations: loss/acc curves, confusion matrix, image samples with actual vs predicted, correct and incorrect examples | All in the notebook and in `outputs/figures/` |
| Deployment (Hugging Face Spaces / Vercel / FastAPI) | **FastAPI** `/predict` + Swagger UI screenshots. Optional: HF Spaces public link and an MCP tool |
| Findings: patterns, over/underfitting, improvements (dropout, L2, LR), real-world decision support | Discussion section (section 15.2) |

### 1.2 Deliverables
1. **Code:** `notebooks/Pehchaan_NN_CCP.ipynb` (the main graded file, executed with outputs saved) plus the `pehchaan/` package, scripts and the API.
2. **Report:** **2–3 pages** with names, class, section, department and roll numbers. Sections in this order: (1) Dataset & Domain, (2) Model Design & Explanation, (3) Results & Visualisations, (4) Discussion & Conclusions, (5) CCP Characteristics, (6) Deployment.
3. **One single PDF** that combines the report and the deployment screenshots (for LMS), plus a printed A4 hard copy.
4. **Deployment evidence:** Swagger UI screenshots that show a prediction, and a public link if hosted.

### 1.3 Rubric (10 marks): where each mark is earned
| Criterion | Marks | Evidence we produce |
|---|---|---|
| Dataset Understanding (CLO3) | 1 | Multi-source data, licences, problem framing, sample grids, subset table |
| Preprocessing & Preparation (CLO2) | 2 | Face crop, resize, re-encode, normalise, label encoding, augmentation, 70/15/15 split by source and identity, a justification for each step |
| NN Model Design & Training (CLO2) | **4** | Own CNN + MLP, full experiment table (optimisers × LR × batch size × regularisation), curves |
| Evaluation & Visualisation (CLO3) | 2 | All metrics, curves, confusion matrices, ROC, RF comparison, Pehchaan tests, deployment screenshots |
| Discussion & Findings (CLO3) | 1 | Generalisation gap, shortcut check, FP vs FN in a legal setting, subgroup results, limitations, improvements |

### 1.4 CCP attributes the solution must show
Depth of analysis, depth of NN knowledge, range of conflicting requirements, interdependence. Section 15.3 shows how.

---

## 2. Project background (for the report's framing)

**Pehchaan** (Urdu: "identity / recognition") is a consent-first likeness scanner. This assignment builds its **face module**: a detector that scores how likely a face image is AI-generated. Output is **not** a yes/no verdict. It is an evidence-style report with a calibrated score, a three-band label in fixed wording, the file's SHA-256 hash, the model version and a timestamp. Intended users: cybercrime investigators (FIA / NCCIA), digital-rights caseworkers, platform takedown teams and lawyers.

- **False positive** (a real photo flagged as AI): this can discredit genuine evidence or a real victim.
- **False negative** (an AI image passed as real): this enables fraud, harassment and reputation attacks.
- So we always report **FPR and FNR** next to accuracy.

The voice module of Pehchaan belongs to a different course (Information Security, CSC-407). **Nothing from the voice module is reused here**: different data, models, experiments and report.

---

## 3. Environment setup (friend's GPU laptop)

### 3.1 Requirements
- An NVIDIA GPU with ≥4 GB VRAM (a small 128×128 CNN; batch 64 fits easily). Updated NVIDIA driver.
- About **40 GB free disk** (raw downloads ≈ 10–15 GB, plus unzipping and outputs).
- Python **3.11** (most compatible across torch / opencv / mediapipe). Git.

### 3.2 Setup (Windows PowerShell; Linux is the same with `source .venv/bin/activate`)
```powershell
cd "<project folder>"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CUDA build of PyTorch. Get the exact command from https://pytorch.org/get-started/locally/
# (choose Stable / Windows / Pip / Python / the CUDA version matching the driver), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
`torch.cuda.is_available()` **must print True**. If it doesn't, fix this before anything else (wrong wheel, or a driver that's too old).

### 3.3 `requirements.txt` (pin what actually installs; the versions below are minimums)
```
numpy>=1.26
pandas>=2.1
pillow>=10.0
opencv-python>=4.9        # face detection (YuNet / Haar), image ops
scikit-learn>=1.4
matplotlib>=3.8
tqdm
datasets>=2.19            # Hugging Face datasets (FairFace, FFHQ, 140k)
huggingface_hub>=0.23
gdown>=5.1                # Google Drive downloads (DiFF, fallback FFHQ)
fastapi>=0.110
uvicorn[standard]
python-multipart
httpx                     # API tests + MCP client
pytest
jupyter
ipykernel
mcp>=1.2                  # optional: MCP server (built last)
```

### 3.4 Windows gotchas
- DataLoader with `num_workers>0` on Windows **requires** the `if __name__ == "__main__":` guard in scripts. In the notebook, use `num_workers=0`, or preload the data into RAM (recommended, section 6.4) so workers aren't needed.
- Use `pathlib.Path` everywhere. Never hard-code `/` or `\`.
- Long paths: keep the project path short (for example `D:\pehchaan`) if you hit path-length errors.

---

## 4. Repository structure to create

```
pehchaan/                         # project root (this folder)
├── PEHCHAAN_BUILD_SPEC.md        # this file
├── README.md                     # how to set up, run, reproduce, deploy
├── PROGRESS.md                   # running log for the team
├── requirements.txt
├── configs/
│   └── default.yaml              # (optional) or keep config in pehchaan/config.py
├── pehchaan/                     # the shared Python package
│   ├── __init__.py
│   ├── config.py                 # paths, seed, IMG_SIZE=128, JPEG_Q=95, MODEL_VERSION, label names
│   ├── preprocess.py             # face detection, crop, resize, re-encode, normalise (SHARED with API)
│   ├── sources.py                # loaders for each raw dataset folder (missing folder → warning, not crash)
│   ├── data.py                   # manifest, dedup, sampling, group-aware split, Dataset classes
│   ├── augment.py                # real-world augmentation (train only)
│   ├── features.py               # FFT azimuthal-average features
│   ├── models.py                 # PehchaanCNN, FFTMLP
│   ├── train.py                  # generic train loop, early stopping, experiment logger
│   ├── evaluate.py               # metrics, FPR/FNR, ROC, calibration, temperature scaling, thresholds
│   ├── robustness.py             # WhatsApp, shortcut, held-out generator, subgroup, wild tests
│   ├── plots.py                  # all figures
│   └── inference.py              # Predictor: load model + temperature + thresholds → JSON result
├── scripts/
│   ├── fetch_hf.py               # OPTIONAL fallback downloader (HF streaming) into the same layout
│   ├── prepare_data.py           # raw → face crops + manifest + splits
│   ├── run_experiments.py        # CNN grid, MLP grid, RF baseline
│   ├── final_evaluation.py       # test metrics + calibration + thresholds + all Pehchaan tests + figures
│   └── heldout_generator.py      # leave-one-generator-out retraining test
├── api/
│   ├── main.py                   # FastAPI app (/predict, /health, /model-info, /feedback)
│   └── mcp_server.py             # MCP check_image tool (optional, built last)
├── tests/
│   ├── test_preprocess.py
│   ├── test_features.py
│   └── test_api.py
├── notebooks/
│   └── Pehchaan_NN_CCP.ipynb     # MAIN GRADED NOTEBOOK
├── models/                       # saved weights: pehchaan-face-cnn-0.1.pt, mlp, rf.joblib, thresholds.json
│   └── detectors/                # face_detection_yunet_2023mar.onnx (+ haarcascade xml fallback)
├── data/                         # NOT committed to git
│   ├── raw/{fairface,ffhq,140k,diff,deepfake_eval}/...
│   ├── processed/                # 128×128 JPEG q95 face crops
│   ├── manifest.csv
│   └── splits.csv
├── outputs/
│   ├── figures/                  # all PNGs for the report
│   ├── results/                  # experiments.csv, metrics_*.json, tests_*.json, histories/*.json
│   └── screenshots/              # Swagger + MCP screenshots (taken by a human)
├── docs/
│   └── MODEL_CARD.md
└── report/
    ├── report.md / report.docx   # 2–3 page report source
    └── Pehchaan_CCP_Report.pdf   # final single PDF
```
Add a `.gitignore` for `data/`, `.venv/`, `*.pt` over 100 MB, `__pycache__/` and `hf_cache/`.

---

## 5. Datasets (downloaded **by hand** by the team into `data/raw/`)

### 5.1 The mix and why
A single clean set (for example only "140k Real and Fake Faces") has one generator (StyleGAN) and neatly aligned crops. A CNN trained on it learns that one generator's quirks and then fails on new diffusion fakes or WhatsApp-forwarded images. So we **mix sources, make the data messy on purpose, and test on things the model has never seen.**

| Source | Class | Target after filtering | Licence |
|---|---|---|---|
| **FairFace** (padding 0.25) | Real (0) | 2,500 (≥600 "Indian") | CC BY 4.0 (the photos carry their own Flickr licences) |
| **FFHQ thumbnails 128×128** | Real (0) | 2,500 | CC BY-NC-SA 4.0, non-commercial; **not for face recognition** |
| **StyleGAN fakes** (fake half of 140k Real and Fake Faces) | AI (1) | 2,500 | Treat as non-commercial |
| **DiFF** (diffusion fakes, a few generator subsets) | AI (1) | 2,500, spread evenly over the methods downloaded | No image licence stated → research only |
| **Deepfake-Eval-2024** (optional) | Wild test only | every image with a detectable face | CC BY-SA 4.0, **evaluation only, training prohibited** |

DiFF has 13 methods in 4 categories (arXiv 2401.15859): **T2I** Midjourney, SDXL, FreeDoM_T, HPS · **I2I** SDXL Refiner, LoRA, DreamBooth, FreeDoM_I · **FS (face swap)** DiffFace, DCFace · **FE (face edit)** Imagic, CoDiff, CycleDiff. The fakes come from about 1,070 celebrity identities (VoxCeleb2 / CelebA), so the same person appears in many fakes. Keep each identity in one split (section 6.3).

### 5.2 Where each dataset comes from, and its size (HUMAN downloads these)

| # | Dataset | Download from | What to download | Approx. size | Put it in |
|---|---|---|---|---|---|
| 1 | FairFace | https://github.com/joojs/fairface → README "Data" section (Google Drive links) | **Images, padding = 0.25** (train+val zip) + **label CSVs** for train and val | ~0.55 GB zip (~0.6 GB unzipped) + 2 small CSVs | `data/raw/fairface/` |
| 2 | FFHQ thumbnails | https://github.com/NVlabs/ffhq-dataset → `thumbnails128x128` folder (Google Drive), or the Hugging Face mirror https://huggingface.co/datasets/nuwandaa/ffhq128 (Files tab) | **Only** the 128×128 thumbnails (70k PNG). **Not** the 1024px images (89 GB) or the in-the-wild set | ~1.95 GB | `data/raw/ffhq/` |
| 3 | 140k Real and Fake Faces | https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces (free Kaggle login → Download). Alternative: https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces (parquet, `label` 1 = fake) | The whole zip (Kaggle can't download a single folder). After unzipping you can delete every `real` folder | ~3.8 GB zip, ~4 GB unzipped (≈2 GB after deleting the real halves) | `data/raw/140k/` |
| 4 | DiFF | https://github.com/xacheng1996/diff → README Google Drive link for the **synthesised** images (no form needed; only the pristine originals are gated) | **A few generator subsets only, not all 537k images.** Pick at least one method from each category, e.g. Midjourney + SDXL (T2I), LoRA (I2I), DiffFace (FS), Imagic (FE). About 500–1,000 images per method is plenty | aim for ~2–5 GB total; check the sizes shown in Drive before downloading | `data/raw/diff/<METHOD>/...` |
| 5 | Deepfake-Eval-2024 (optional) | https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024 (log in, fill the access form with institutional email; approval can take days) | **Images + their labels/metadata only** (not the video or audio parts) | a few GB at most; check the Files tab | `data/raw/deepfake_eval/` |

**Disk:** downloads ≈ 10–15 GB, plus unzipping, the processed crops (~100 MB) and model files. **Keep about 40 GB free** to be safe. Zips can be deleted after unzipping.

### 5.3 Expected folder layout (the loaders must expect exactly this)
```
data/raw/
├── fairface/
│   ├── fairface_label_train.csv     # columns: file, age, gender, race, service_test
│   ├── fairface_label_val.csv       # "file" is like train/1.jpg or val/1.jpg
│   ├── train/1.jpg …                # unzipped from the padding-0.25 zip
│   └── val/1.jpg …
├── ffhq/
│   └── thumbnails128x128/00000/00000.png …   # any nesting; the loader searches recursively
├── 140k/
│   └── real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/*.jpg  (+ train.csv, valid.csv, test.csv)
├── diff/
│   └── <METHOD or CATEGORY/METHOD>/ … images …   # nesting may differ; see CHECKPOINT A
└── deepfake_eval/                    # optional
    └── images + metadata file(s) as published
```
Exact names inside the zips may differ slightly (for example an extra top-level folder). **The loaders search recursively and match on folder names, never on hard-coded full paths.**

### 5.4 Loaders: `pehchaan/sources.py` (no downloading in code)
One function per source, each returning a `pandas.DataFrame` of raw records:
`path, source, category, method, label, race, gender, age, group_id, licence, split_hint`.

- **Missing folders must not crash anything.** If `data/raw/<source>/` doesn't exist or is empty, log a clear warning (`"FFHQ not found in data/raw/ffhq/, skipping"`) and return an empty frame. `prepare_data.py` then prints a table of what was found and **stops and asks** if a required source is missing (FairFace, FFHQ, 140k and DiFF are required; deepfake_eval is optional).
- **FairFace:** read both label CSVs, join on `file`, build the full path relative to the folder that holds the CSVs (search for it). Race names are strings: `East Asian, Indian, Black, White, Middle Eastern, Latino_Hispanic, Southeast Asian`. Check the CSV header and print the first rows at CHECKPOINT A. Use the **train** CSV images for the main pool, and keep the **val** CSV images as a reserve for the extra subgroup test (section 11.5).
- **FFHQ:** recursive `*.png` under `data/raw/ffhq/`. One group per image.
- **140k:** recursive search for folders named `fake` (case-insensitive); ignore everything under `real`. Record the original split folder (`train/valid/test`) in `split_hint` but **do not use it**; we make our own split. One group per image.
- **DiFF:** recursive search for image files (`.png .jpg .jpeg .webp`). The method is the folder name that matches one of the 13 known method names (case/underscore/space-insensitive), and the category is derived from the method. Unknown folders are logged and **asked about** at CHECKPOINT A. The identity `group_id` is parsed from the file name **if** it encodes a source identity (inspect it at CHECKPOINT A). If it doesn't, fall back as described in section 6.3.
- **Deepfake-Eval:** read whatever metadata/label file is present; if the format is unclear, **stop and ask**. It is used only by the wild test.
- **Optional helper `scripts/fetch_hf.py`:** if the team prefers, it can fetch FairFace (`HuggingFaceM4/FairFace`, config `"0.25"`), FFHQ (`nuwandaa/ffhq128`) and the 140k fakes (`TheKernel01/140k-Real-and-Fake-Faces`, `label == 1`) via `datasets` streaming with `cast_column("image", Image(decode=False))`, writing into the **same layout** above. This is a fallback only; the manual downloads are the default.
- Write `data/raw/inventory.json`: counts per source / method / race, and the file-format and resolution statistics per source (these feed the shortcut discussion).

**CHECKPOINT A:** print the inventory table, the FairFace CSV head, the DiFF folder tree (2 levels) and 16 random raw images per source. Ask the human to confirm before preprocessing.

## 6. Data preparation

### 6.1 The biggest risk: shortcut learning
Real and fake images come from **different datasets**. If anything other than "AI generation" differs between them, the CNN learns that instead and still scores well. Known culprits, and the step that removes each one:

| Shortcut | Why it exists | Removed by |
|---|---|---|
| File format (FairFace = JPEG; FFHQ/many fakes = PNG) | CNN learns "JPEG traces = real" | Re-encode **everything** as JPEG q95 |
| Crop / alignment (FFHQ & StyleGAN tightly aligned, FairFace looser) | CNN learns framing | Same face detector + same square margin for every image |
| Resolution / sharpness (FairFace small Flickr crops) | CNN learns "blurry = real" | Same resize (INTER_AREA) to 128×128 + blur/downscale augmentation on **both** classes |
| Identity (DiFF fakes from celebrities) | Same face in train and test | Group-aware split by identity |
| Colour/brightness statistics per dataset | Dataset fingerprint | Colour/brightness augmentation on both classes |

Explicitly **test** for shortcuts in evaluation (section 11.4).

### 6.2 `pehchaan/preprocess.py`: the shared pipeline (identical for every image, real or fake, train or API)

1. **Decode safely:** open with PIL, `ImageOps.exif_transpose`, convert to RGB. Decoding to pixels drops all metadata (EXIF / GPS); that is our "strip metadata" step. Reject unreadable files.
2. **Face detection:** use **OpenCV YuNet** (`cv2.FaceDetectorYN`, model `face_detection_yunet_2023mar.onnx` from the OpenCV Zoo GitHub repo, saved in `models/detectors/`). Fall back to the Haar cascade (`haarcascade_frontalface_default.xml`) only if YuNet can't load, and log which detector was used. MediaPipe or MTCNN are acceptable alternatives. Pick **one** and use it everywhere.
   - **Tight crops trick:** FFHQ thumbnails and StyleGAN images are tight face crops. Detectors can miss faces that fill the frame. **Pad the image by 25% on each side (reflect padding)** before detection, then map the boxes back.
   - Score threshold 0.7 for YuNet. Ignore detections smaller than 20% of the image's short side.
   - **Training data rule:** keep an image only if it has **exactly one** significant face (a second face whose area is ≥30% of the largest counts as "multiple"). Log the drop counts per source; they go in the report.
   - **API rule:** use the **largest** face, and report `faces_found`.
3. **Crop:** a square box centred on the face, with side = `max(w, h) × 1.5` (25% margin each side). Pad with reflect if the box leaves the image.
4. **Resize** to **128×128** RGB with `cv2.INTER_AREA` (the same interpolation everywhere).
5. **Re-encode** in memory as **JPEG quality 95** (PIL, `subsampling=0` or default, but the same for all) and decode again. Save the processed crop as `data/processed/<sha256>.jpg`.
6. **Normalise** at load time: `float32 / 255.0 → [0, 1]`, CHW tensor. (Optional: per-channel mean/std computed on train only. If used, store it in `models/` and apply it in the API too.)
7. **Labels:** `real = 0`, `ai_generated = 1`. The model's output is P(AI-generated).

Provide `preprocess_for_training(path) -> (np.uint8[128,128,3] | None, info)` and `preprocess_for_inference(bytes) -> (tensor, faces_found)`. **Both call the same core function.**

### 6.3 Manifest, cleaning and split: `pehchaan/data.py` + `scripts/prepare_data.py`
- **Manifest (`data/manifest.csv`):** one row per processed image with the columns
  `file, sha256_processed, sha256_raw, source, category, method, label, race, gender, age, group_id, licence, detector, faces_found, orig_w, orig_h, orig_format, split`.
  **Nothing enters training unless it is in the manifest.**
- **Clean:** drop unreadable files; **de-duplicate** by raw SHA-256 *and* by processed SHA-256. Optionally use a perceptual hash (dHash) to catch near-duplicates across sources (FFHQ real vs 140k real overlap is not an issue because we only take 140k fakes).
- **Balanced subset:** 2,500 per source after filtering. FairFace: ≥600 Indian, the rest balanced across races. DiFF: equal per method (2,500 / 13 ≈ 192; if a method has fewer usable images, redistribute the remainder and log it).
- **`group_id` (identity) for the split:**
  - FairFace: each image is its own group (`fairface_<idx>`). FFHQ: one group per image. StyleGAN: one per image (synthetic identities).
  - DiFF: the source-identity id parsed from the filename/folder **if available** (inspect it at CHECKPOINT A). If no identity info exists, group by `(method, filename prefix)` as a best effort, and **state this limitation** in the report.
- **Split 70 / 15 / 15**, **stratified by source** (every source appears in every split, in the same proportions) and **grouped by `group_id`** (no group spans two splits). Implementation: for each source, shuffle the unique groups with seed 42 and assign groups greedily until the cumulative image count reaches 70% / 85%. Or use `sklearn.model_selection.StratifiedGroupKFold`.
- Save `data/splits.csv` (`file, split`) and also write `split` into the manifest. **All three team members must use this exact file.**
- Print and save a table of counts by split × source × label (`outputs/results/split_summary.csv`).

### 6.4 Loading for training
- Preload all processed crops into RAM as a `uint8` array (10k × 128 × 128 × 3 ≈ 490 MB), then convert to tensors per batch. This is fast and avoids Windows worker issues.
- `FaceDataset(images, labels, transform)` returns `(tensor[3,128,128] float in [0,1], label float)`.

### 6.5 Real-world augmentation: `pehchaan/augment.py` (**train only, both classes equally**)
Each op is applied with probability p (default 0.3–0.5), and the result is always 128×128:
- Random **JPEG recompression**, quality uniform 30–95 (imitates WhatsApp / Instagram)
- **Downscale then upscale** (factor 0.4–0.9)
- **Gaussian blur** (sigma 0.1–1.5)
- **Gaussian noise** (std 0–8 on the 0–255 scale)
- Small **random resized crop** (scale 0.85–1.0, ratio 0.9–1.1)
- **Brightness / contrast / saturation** jitter (±0.2)
- **Horizontal flip** (p = 0.5)
- **Screenshot-style borders:** add a solid band (black/white/grey, 4–16 px) on 1–2 sides, then resize back to 128

Do **not** augment validation or test. Show an "augmentation examples" grid in the notebook (one image → 8 augmented versions).

**CHECKPOINT B:** split table, sample grid (real vs fake, per source, after preprocessing), augmentation grid, and drop counts.

---

## 7. FFT frequency features: `pehchaan/features.py`

AI generators (GAN upsampling, diffusion decoders) often leave regular, invisible patterns in the frequency spectrum.

For each processed 128×128 image (**no augmentation** for feature extraction; extract test-time features from clean or transformed images as each test needs):
1. Convert to greyscale (float32).
2. `F = np.fft.fftshift(np.fft.fft2(gray))`, then `mag = np.log(np.abs(F) + 1e-8)`.
3. **Azimuthal (radial) average:** compute each pixel's distance `r` from the centre (64, 64) and average `mag` over rings of integer radius `r = 0 … 63` → **64 features**. (Precompute the radius index map once; use `np.bincount` for speed.)
4. Optional: normalise each feature vector by subtracting its own mean (removes global brightness), and document it.
5. **Standardise** with `StandardScaler` fitted on the **training set only**; save it (`models/fft_scaler.joblib`).

Plot the **mean spectrum curve per class and per source** (a great figure for the report: fakes often show differences at high frequencies).

---

## 8. Models: `pehchaan/models.py`

### 8.1 Model 1: our CNN (`PehchaanCNN`), the deployed model
| Layer | Details | Output shape |
|---|---|---|
| Input | 128 × 128 × 3, values in [0, 1] | 3×128×128 |
| Conv block 1 | Conv 3×3, 32 filters, padding 1 → BatchNorm → ReLU → MaxPool 2×2 | 32×64×64 |
| Conv block 2 | Conv 3×3, 64 filters → BN → ReLU → MaxPool 2×2 | 64×32×32 |
| Conv block 3 | Conv 3×3, 128 filters → BN → ReLU → MaxPool 2×2 | 128×16×16 |
| Global average pooling | | 128 |
| Dense | 128 neurons, ReLU, Dropout 0.5 | 128 |
| Output | 1 neuron → sigmoid = P(AI-generated) | 1 |

- **Loss:** binary cross-entropy. Implement it as `nn.BCEWithLogitsLoss` on the raw logit (numerically stable; mathematically BCE + sigmoid). Explain this in the notebook.
- **Optimiser starting point:** Adam, lr = 1e-3.
- Make `dropout` and `use_bn` constructor arguments so the regularisation experiments can switch them.
- Print `torchinfo`-style summary and the parameter count (it should be about 100k–130k; compute the exact number and report it).
- **Why this design:** small (it trains fast on a laptop GPU and is hard to overfit on 7k training images), BN stabilises training across optimisers, GAP instead of flatten cuts parameters and overfitting, and dropout regularises the classifier head.

### 8.2 Model 2: MLP on FFT features (`FFTMLP`)
`64 → Dense 64 (ReLU) → Dense 32 (ReLU) → Dropout 0.3 → Dense 1 (sigmoid via BCEWithLogits)`. Same loss and optimiser family.

### 8.3 Baseline: Random Forest (required "traditional ML" comparison)
`RandomForestClassifier` on the **same standardised FFT features**. Tune briefly on **validation**: `n_estimators ∈ {200, 500}`, `max_depth ∈ {None, 20}`, `min_samples_leaf ∈ {1, 5}`, `random_state=42`, `n_jobs=-1`. Save it with `joblib`. Optional extra baseline: Logistic Regression on the FFT features.

### 8.4 (Optional, only if time permits) Regression add-on
The brief says "one regression target if possible and applicable". For image data it is optional. If wanted: a second head that predicts FairFace **age-bin index** as a regression target on real FairFace images only (MSE, MAE, R², predicted-vs-actual plot). **Default: skip it** and write one sentence in the report explaining why classification is the applicable task. Only do this after everything else is finished.

---

## 9. Training & experiments: `pehchaan/train.py` + `scripts/run_experiments.py`

### 9.1 Training loop
- A generic `fit(model, train_loader, val_loader, optimizer, epochs, patience, device) -> history`.
- Per epoch: train loss/acc, val loss/acc/F1/AUC, learning rate, time.
- **Early stopping** on **val loss**, patience 5, **max 30 epochs**; restore the best weights.
- Optional `ReduceLROnPlateau(factor=0.5, patience=2)`. Keep it off for the optimiser/LR comparison runs so the comparison is fair; you may turn it on for the final model.
- Mixed precision (`torch.amp.autocast("cuda")`) on the GPU for speed.
- Set all seeds at the start of every run. Use `torch.backends.cudnn.benchmark=True`. Accept slight non-determinism and say so.
- Save the per-run history to `outputs/results/histories/<run_id>.json` and the best weights to `models/runs/<run_id>.pt`.
- **Experiment log:** append one row per run to `outputs/results/experiments.csv`:
  `run_id, model, optimizer, lr, batch_size, dropout, weight_decay, epochs_run, best_epoch, val_loss, val_acc, val_precision, val_recall, val_f1, val_auc, train_acc_at_best, train_time_s`.
  The script must **skip runs that are already in the log** (resume after a crash).

### 9.2 Optimisers
- **SGD**, momentum 0.9 (nesterov optional)
- **Adam** (betas default)
- **RMSprop** (alpha 0.99)

### 9.3 Grid (CNN). About 14 runs; each takes roughly 3–10 min on a laptop GPU
| Stage | Runs |
|---|---|
| 1. Optimiser × LR | {SGD, Adam, RMSprop} × {1e-2, 1e-3, 1e-4}, batch 64, dropout 0.5, wd 0 → **9 runs** |
| 2. Batch size | best (opt, lr) from stage 1 at batch **32** (vs 64 already done) → **1 run** |
| 3. Regularisation | best config with: dropout 0 & wd 0; dropout 0.5 & **L2 wd = 1e-4**; dropout 0 & wd 1e-4 → **3 runs** |
| 4. Final | best config overall (choose by **val F1**, tie-break by val loss). Optionally retrain with LR-on-plateau → `pehchaan-face-cnn-0.1.pt` |

Epochs are covered by early stopping (max 30). Report `epochs_run` and `best_epoch` for each run, and plot the curves of the most interesting runs (best, worst, and SGD lr=1e-2 vs 1e-4).

### 9.4 Grid (MLP on FFT)
{SGD, Adam, RMSprop} × {1e-2, 1e-3}, batch 64, max 100 epochs, patience 10 → 6 runs, plus dropout on/off for the best. These are cheap (CPU is fine).

### 9.5 Required plots from training
- Loss and accuracy curves (train vs val) for the final CNN and final MLP
- An optimiser comparison figure: val loss curves of the 9 stage-1 runs on one plot (3×3 small multiples, or a grouped bar chart of val F1)
- The experiment results table rendered in the notebook (sorted by val F1)

**CHECKPOINT C:** experiment table + curves + the selected final models.

---

## 10. Evaluation: `pehchaan/evaluate.py` + `scripts/final_evaluation.py`

### 10.1 Metrics (for CNN, MLP and RF on the clean **test** split)
Accuracy, Precision, Recall, F1 (positive class = AI-generated), **FPR** (real flagged as AI), **FNR** (AI passed as real), ROC-AUC, plus the confusion matrix counts (TN, FP, FN, TP). Use a threshold of 0.5 for the headline table, and also report results at the chosen operating thresholds (section 10.3).

Output `outputs/results/metrics_test.json` and a comparison table (`metrics_test.csv`) with one row per model.

### 10.2 Calibration
- **Reliability diagram** (10 bins) + **ECE** (Expected Calibration Error) on validation and test.
- **Temperature scaling:** learn a single scalar `T` on the **validation** logits by minimising NLL (LBFGS on `log T`). Apply `sigmoid(logit / T)`. Report the ECE before and after. Save `T` in `models/calibration.json`.

### 10.3 Three-band thresholds (chosen on validation, after calibration)
- `t_high` = the smallest threshold whose **val FPR ≤ 5%** (above it: "signs consistent with AI generation").
- `t_low` = the largest threshold whose **val FNR ≤ 5%** (below it: "no signs detected").
- Between them: "inconclusive".
- If `t_low > t_high` (a very confident model), set both to the threshold that maximises val F1 and note it.
- Save `models/thresholds.json`: `{"t_low":…, "t_high":…, "temperature":…, "chosen_on":"validation", "criteria":"FPR<=5% / FNR<=5%"}`.
- Report the **share of test images in each band** and the accuracy inside the confident bands.

### 10.4 Figures (save to `outputs/figures/` at 200 dpi, with readable font sizes)
1. `sample_grid.png`: real vs fake samples per source (after preprocessing)
2. `augmentation_examples.png`
3. `fft_spectrum_by_class.png`: mean radial spectrum per class/source
4. `cnn_curves.png`, `mlp_curves.png`: loss and accuracy curves
5. `optimizer_comparison.png`
6. `confusion_matrix_cnn.png` (+ MLP, RF; or one figure with 3 panels)
7. `roc_curves.png`: CNN vs MLP vs RF on one plot (with AUC in the legend)
8. `reliability_diagram.png`: before/after temperature scaling
9. `predictions_correct.png`, `predictions_incorrect.png`: test images with **actual / predicted / score** titles (12 each; include both FP and FN examples)
10. `robustness_bars.png`: clean vs WhatsApp (3 severities) vs wild
11. `heldout_generator.png`: detection rate on each held-out generator
12. `subgroup_fpr.png`: FPR on real FairFace faces by race group, with 95% Wilson intervals
13. `score_histograms.png`: score distribution per source

Optional, for great analysis: a **Grad-CAM** heatmap on a few test images, showing where the CNN looks (face texture vs background/borders), which is evidence for or against shortcuts.

---

## 11. Pehchaan tests (where the analysis marks come from): `pehchaan/robustness.py`

All tests use the **final, calibrated CNN** (and, where cheap, the MLP and RF too). Save each result to `outputs/results/tests_<name>.json`.

### 11.1 Clean test
The normal 15% test split. This is the best case.

### 11.2 "WhatsApp" test (real-world sharing)
Apply **deterministic** degradations to the processed test crops, then re-run the model:
- mild: downscale ×0.75 → JPEG q70 → upscale to 128
- moderate: ×0.5 → q50 → upscale
- severe: ×0.35 → q30 → upscale

Report accuracy, F1, FPR, FNR and AUC per severity. Optionally also try "WhatsApp before cropping" on the raw images: resize the long side to 1600 px, JPEG q≈60, then the full pipeline.

### 11.3 Held-out generator (our strongest finding)
Retrain the **final CNN config** with one generator family **removed from train and val**, then test on the held-out family's test images, plus all real test images (for FPR). Run at least these:
- **Hold out StyleGAN** (train fakes = DiFF only). Does a diffusion-trained model catch GAN faces?
- **Hold out one DiFF category**, for example all **T2I** methods, or a single method such as **Midjourney**.
- If time allows: leave-one-category-out for all 4 DiFF categories (T2I, I2I, FS, FE).

Use a reduced budget (max 15 epochs) to save time; say so. Report the **detection rate (recall)** on held-out fakes vs on seen fakes. A large drop shows the model learned generator-specific artefacts. That is an honest and important result.

### 11.4 Shortcut check
1. **Per-source results:** FPR for each real source (FairFace vs FFHQ) and recall for each fake source/method. A big FPR gap between FairFace and FFHQ hints at a dataset shortcut.
2. **Style-swap test:** take **real FFHQ** test crops and re-save them "FairFace style" (downscale ×0.6, JPEG q75, slight blur σ=0.6, upscale). If the FPR changes a lot, the model is using image quality instead of generation artefacts. Do the reverse on **fake** test crops (degrade them the same way) and check whether recall drops.
3. **Format check:** confirm that the raw format (PNG vs JPEG) no longer predicts the label after re-encoding. Train a tiny logistic regression on `[orig_format, orig_w, orig_h]` alone to show how strong the shortcut *would* have been. Report its accuracy; if it is high, that justifies our re-encoding and cropping.
4. Optional: Grad-CAM examples (section 10.4).

### 11.5 Subgroup (fairness) test
Only real FairFace images carry race labels, so measure **FPR on real FairFace test faces per race group**, with counts and **95% Wilson confidence intervals**. The key question: **are "Indian" (South Asian) faces wrongly flagged more often?** Also break down by gender. (Only FPR is measurable here, and that is the harm that matters: a real person called fake.) With about 15% test × 2,500 FairFace ≈ 375 images, the groups are small (~50). **Say that the CIs are wide.** Optionally evaluate on an *extra* held-out set of FairFace **validation-split** images (never used anywhere else, e.g. 300 per race) to get tighter estimates. Recommended.

### 11.6 Wild test (Deepfake-Eval-2024, only if access is granted)
Load from `data/raw/deepfake_eval/`. Run every image through the **full inference pipeline** (face detection included). Skip images with no detectable face and **report how many were skipped**. Report the metrics, and compare them with the paper's note that open-source detectors reached only about 61–69% accuracy. Explain that many of its fakes are face swaps or partial edits, a harder problem than fully generated faces. Present it as a **stress test, not the headline number**.

### 11.7 Summary table (goes in the report)
| Test | Acc | F1 | FPR | FNR | AUC | n |
|---|---|---|---|---|---|---|
| Clean | | | | | | |
| WhatsApp mild / moderate / severe | | | | | | |
| Held-out StyleGAN | (recall only + FPR) | | | | | |
| Held-out DiFF T2I | | | | | | |
| Wild (Deepfake-Eval-2024) | | | | | | |

**CHECKPOINT D:** all test JSONs + figures, and a 10-line summary of the findings.

---

## 12. Deployment

### 12.1 `pehchaan/inference.py`: `Predictor`
- Loads `models/pehchaan-face-cnn-0.1.pt`, `models/calibration.json` and `models/thresholds.json`.
- `predict_bytes(data: bytes) -> dict` performs: validate → SHA-256 of the **uploaded bytes** → decode → `preprocess_for_inference` (**the exact shared pipeline**) → CNN → `sigmoid(logit / T)` → band → JSON.
- Runs on CPU if there's no GPU (the model is tiny).

### 12.2 Fixed output format (keep it stable for future clients such as CEREBRO)
```json
{
  "score": 0.87,
  "label": "signs_consistent_with_ai_generation",
  "statement": "Signs consistent with AI generation were detected. This is a screening result, not proof.",
  "faces_found": 1,
  "sha256": "<hash of the uploaded file>",
  "model_version": "pehchaan-face-cnn-0.1",
  "timestamp": "2026-12-15T14:02:11+05:00"
}
```
| Band | `label` | `statement` (fixed wording, never "this is fake") |
|---|---|---|
| score ≥ t_high | `signs_consistent_with_ai_generation` | Signs consistent with AI generation were detected. This is a screening result, not proof. |
| t_low < score < t_high | `inconclusive` | The result is inconclusive. Human review is recommended. |
| score ≤ t_low | `no_signs_detected` | No signs of AI generation were detected by this model. This does not prove the image is authentic. |

Use the timestamp in **Asia/Karachi (+05:00)**, ISO-8601. Round the score to 4 decimals.

### 12.3 `api/main.py` (FastAPI)
- `POST /predict`: `UploadFile` field `file` → returns the JSON above.
- `GET /health` → `{"status":"ok","model_version":…}`
- `GET /model-info` → version, thresholds, temperature, training-data summary and licences, intended use, and a link to the model card.
- `POST /feedback` (design for the future feedback loop): body `{sha256, score, reviewer_verdict: "correct"|"incorrect", note?}` → appends to `outputs/feedback_log.csv`. **No image is stored.**
- **Input safety:**
  - Accept only **JPEG / PNG / WebP**. Check the **decoded format via PIL**, not just the extension or content type → otherwise `415`.
  - Cap the upload at **10 MB** → `413`. Cap the pixel count (e.g. 40 MP) against decompression bombs.
  - Files that don't decode → `400` with a clear message.
  - No face found → `422` `{"detail":"No face detected. Please upload an image with a clearly visible face."}`
- **Privacy:** process in memory only; never write uploads to disk; never log image bytes. Log only the hash, score and timestamp.
- Load the model once at startup (lifespan event).
- Run it: `uvicorn api.main:app --host 127.0.0.1 --port 8000` → open **http://127.0.0.1:8000/docs** (Swagger UI).
- `tests/test_api.py` with FastAPI `TestClient`: health, a valid face image, a non-image file (415/400), an image with no face (422), and an oversized file (413).

### 12.4 Screenshots to take (a human takes these; save them to `outputs/screenshots/`)
1. The Swagger UI overview page (`/docs`) showing the endpoints
2. `/predict` with a **real** face uploaded and the response JSON
3. `/predict` with an **AI-generated** face and the response JSON
4. An error case (a non-face image → 422)
5. (Optional) the MCP tool being called from Claude Desktop
6. (Optional) the Hugging Face Space page

### 12.5 Optional public link: Hugging Face Spaces
A small Gradio app (`app.py`) that imports the same `Predictor`: upload an image → show the score, band and statement. Push it to a public Space, and put the link in the report. Do this only after everything required is done.

### 12.6 Optional: MCP server (`api/mcp_server.py`), built **last**
Using the official `mcp` Python SDK (`FastMCP`):
- tool `check_image(image_path: str)`: reads a local image, POSTs it to `PEHCHAAN_API_URL` (default `http://127.0.0.1:8000/predict`) and returns the JSON. If the API isn't running, fall back to the local `Predictor`.
- tool `submit_review(sha256: str, score: float, verdict: str)` → `/feedback`.
- README section with the Claude Desktop config (`claude_desktop_config.json` → `mcpServers.pehchaan = {command: "<venv python>", args: ["api/mcp_server.py"]}`), plus a screenshot of Claude calling `check_image`.
- **Scope rule:** if behind schedule, cut the MCP layer and the wild test **first**. Never cut the experiment table, the baseline comparison, the shortcut check or the plots.

---

## 13. The main notebook: `notebooks/Pehchaan_NN_CCP.ipynb`

The graded code file. It **imports from the `pehchaan` package** (no duplicated logic) and loads results produced by the scripts, **or** re-runs the cheap parts. It must be executed top to bottom with all outputs saved. Add a markdown explanation before each code cell.

0. **Title cell:** project name, course, class BSCS-8, Department of CS, Bahria University Karachi, team names + roll numbers, date.
1. **Setup:** imports, seed, device info (GPU name), versions.
2. **Problem & domain:** deepfake impersonation, fraud, harassment; who uses it; FP vs FN in a legal setting.
3. **Dataset understanding:** sources table with licences; counts per source/method/race/split; **sample grid**; class explanation; image size and format statistics (show the format/resolution differences between sources, motivating section 6.1); FFT spectrum per class.
4. **Preprocessing:** face detection demo (before/after crop on 4 images); resize; re-encode; normalise; label encoding; drop statistics; augmentation grid; split table. **Justify each step.**
5. **Model design:** CNN architecture table + parameter count; MLP architecture; why each choice (layers, neurons, ReLU, sigmoid, BCE, Adam).
6. **Training & experiments:** the full experiment table, optimiser comparison plot, final curves; over/underfitting discussion from the curves.
7. **Evaluation:** test metrics for CNN / MLP / RF; confusion matrices; ROC; calibration + temperature scaling; thresholds and bands; correct and incorrect examples.
8. **Pehchaan tests:** WhatsApp, held-out generator, shortcut check, subgroup, wild (if available); summary table.
9. **Deployment:** show `Predictor` on 2 images (JSON output), the API code excerpt / how to run it, and the screenshot images embedded.
10. **Findings & conclusions:** patterns found, overfitting/underfitting, limitations, improvements, real-world decision support, governance notes.

Keep heavy loops (the full grid, held-out retraining) in scripts; the notebook loads their logs. Also give the notebook a `RUN_FULL = False` flag that re-runs everything when True.

---

## 14. Model card: `docs/MODEL_CARD.md` (1 page)
Model name/version; intended use (**screening aid for human reviewers**, not a verdict, never sole evidence); out-of-scope uses (face recognition, automated takedown without review, commercial use); training data + licences; preprocessing; metrics on clean / WhatsApp / held-out / wild; **subgroup FPR results**; calibration; known failure modes (unseen generators, face swaps / partial edits, heavy compression, non-frontal faces, multiple faces, non-face images); ethical considerations (consent, privacy: no images stored, the retraining-vs-privacy tension); licences (non-commercial research prototype).

---

## 15. Report (2–3 pages) → single PDF

### 15.1 Format
- **Header block on page 1:** "Pehchaan: AI-Generated Face Detection", CSC-449 Neural Networks & Fuzzy Logic, Assignment 3 (CCP), Bahria University Karachi, Department of Computer Science, Class BSCS-8, **Section: ___ (fill in)**, Instructor Ms. Kubra Bashir, the 3 names + roll numbers, submission date.
- A4, 11 pt, narrow margins (2 cm); figures as small multi-panel images so it fits in 2–3 pages. Put the screenshots on an appendix page (allowed in the single PDF; note "Appendix: deployment screenshots").
- Write it in `report/report.md` (or `.docx`), then export it to `report/Pehchaan_CCP_Report.pdf`. Merge in the screenshots appendix if separate (e.g. with `pypdf`).
- **The brief says that copied assignments get zero.** Write it in our own words; cite datasets and papers briefly (FairFace: Kärkkäinen & Joo 2021; FFHQ: Karras et al. 2019; DiFF: Cheng et al. 2024, arXiv 2401.15859; Deepfake-Eval-2024: arXiv 2503.02857).

### 15.2 Sections (the brief's order)
1. **Dataset & Domain:** the problem (deepfake impersonation, fraud, harassment, evidence), sources + licences table, class definition, subset composition, sample images. One sentence on why there's no regression target.
2. **Model Design & Explanation:** CNN table; MLP; RF baseline; activations, optimiser, loss and why; preprocessing summary + shortcut reasoning.
3. **Results & Visualisations:** the metrics table (CNN / MLP / RF, incl. FPR / FNR / AUC); curves; confusion matrix; ROC; experiment table (top rows); correct/incorrect examples; the Pehchaan tests summary table.
4. **Discussion & Conclusions:** over/underfitting from the curves (effect of dropout and L2); optimiser and LR findings; the **generalisation gap** (clean vs WhatsApp vs held-out vs wild); the **shortcut check** result; **FP vs FN in a legal setting** and how the three-band output + calibration handle it; **subgroup FPR** results; governance: **EU AI Act Article 50** (transparency obligations for AI-generated / deepfake content) and **Pakistan's PECA 2016** and its amendments as they apply to deepfakes. ⚠️ **Check the current official text before writing this** (search the web for the latest PECA amendment, e.g. the 2025 amendment, and the EU AI Act Art. 50 timeline). Then cover the consent-vs-retraining tension (we don't store images, but retraining needs images → explicit consent required); limitations; and improvements (more generators, pretrained backbones, face-swap data, LR schedules, stronger augmentation, more data).
5. **CCP Characteristics:**
   | Characteristic | How our project shows it |
   |---|---|
   | Depth of analysis | No obvious solution: lab detectors near 100% fail on unseen generators and compressed images. We design for generalisation and **prove** the model isn't using shortcuts. |
   | Depth of knowledge | CNN design, BatchNorm, dropout/L2, optimiser comparison, calibration (temperature scaling), frequency-domain (FFT) features for the MLP. |
   | Conflicting requirements | Accuracy vs false-positive rate; clean accuracy vs robustness to compression; privacy (no stored images) vs retraining; open data vs commercial licences; model size vs laptop GPU limits. |
   | Interdependence | The data mix decides what the model can learn; preprocessing decides whether it learns shortcuts; evaluation design decides whether we notice; deployment must repeat the exact preprocessing and keep a stable output format. |
6. **Deployment:** FastAPI + Swagger screenshots (real and AI examples + error case), the HF Space link if hosted, and the MCP screenshot if built.

---

## 16. Definition of done (final acceptance checklist)
- [ ] `torch.cuda.is_available()` was True during training; the GPU name is printed in the notebook
- [ ] `data/manifest.csv` + `data/splits.csv` exist; split is 70/15/15 by source, no group overlap (an assertion in the code)
- [ ] The sample grid, augmentation grid and FFT spectrum figures exist
- [ ] `experiments.csv` has ≥13 CNN runs (SGD/Adam/RMSprop × 3 LRs, batch 32 vs 64, dropout/L2 variants) and ≥6 MLP runs
- [ ] Final CNN, MLP and RF are saved; the version name matches the API's `model_version`
- [ ] The test metrics table has Accuracy, Precision, Recall, F1, FPR, FNR and AUC for all 3 models
- [ ] Curves, confusion matrix, ROC, reliability diagram, correct + incorrect examples
- [ ] Temperature + thresholds were chosen on validation and saved
- [ ] WhatsApp, held-out generator, shortcut and subgroup tests are done (wild if access was granted)
- [ ] `pytest` passes (preprocess, features, API)
- [ ] The API runs; Swagger screenshots are saved; the response matches the fixed JSON format exactly
- [ ] The notebook was executed end to end with outputs saved and no errors
- [ ] `MODEL_CARD.md`, `README.md` and `PROGRESS.md` are complete
- [ ] The 2–3 page report has names, class, section, department and roll numbers, all 6 sections, and numbers that match the results files
- [ ] A single PDF is exported; the printed copy is ready
- [ ] Every number in the report can be traced back to `outputs/results/`

---

## 17. Phases & timeline (today is Wed 9 Dec 2026; deadline Fri 18 Dec)

| Phase | Date | Work | Checkpoint |
|---|---|---|---|
| **0. Setup** | Wed 9 Dec | venv, CUDA torch, repo skeleton, config, README. **Request Deepfake-Eval-2024 access now.** Open the DiFF Drive folder and inspect its layout | torch sees the GPU |
| **1. Data download** | Wed 9 – Thu 10 Dec | **Humans** download the datasets (section 5.2); Claude Code writes `sources.py` and the inventory | **A** |
| **2. Preprocess + split** | Thu 10 Dec | `preprocess.py`, `prepare_data.py`, manifest, splits, augmentation, sample grids, unit tests | **B** |
| **3. Baselines** | Fri 11 Dec | FFT features, RF baseline, first CNN run (Adam 1e-3) as a sanity check | |
| **4. Experiments** | Fri 11 – Sat 12 Dec | CNN grid (14 runs), MLP grid; pick the final models | **C** |
| **5. Evaluation + tests** | Sat 12 – Sun 13 Dec | test metrics, calibration, thresholds, WhatsApp, held-out generator, shortcut, subgroup, wild (if access) | **D** |
| **6. Deployment** | Mon 14 Dec | `inference.py`, FastAPI, tests, Swagger screenshots | screenshots |
| **7. Extras** | Tue 15 Dec | (optional) HF Space, MCP tool, Grad-CAM. Model card. **Freeze the code.** | |
| **8. Notebook polish** | Tue 15 Dec | Execute the notebook end to end, clean the outputs | |
| **9. Report** | Wed 16 Dec | Write the 2–3 page report from the results files | |
| **10. Review + PDF** | Thu 17 Dec | All three members review; export a single PDF; print A4 | |
| **Submit** | Fri 18 Dec | LMS upload + hard copy | |

**If behind schedule, cut in this order:** MCP → HF Space → wild test → Grad-CAM → extra held-out runs. **Never cut:** the experiment table, the RF comparison, the shortcut check, the required plots, or the Swagger screenshots.

---

## 18. Known pitfalls (check these proactively)
- **Data leakage:** fit the scaler (FFT) and choose the temperature and thresholds on train/val only. Never compute anything from the test set except the final metrics.
- **Group overlap:** add an `assert` that no `group_id` appears in two splits.
- **Preprocessing drift:** the API must call the same functions as training. Add a unit test that runs both paths on the same image and checks that the tensors are identical.
- **Class imbalance after filtering:** if face detection drops many images from one source, rebalance (sample down) so each class stays at about 50%. Log the final counts.
- **Detector bias:** if detection rates differ a lot between sources or race groups, report it. It is itself a finding.
- **Suspiciously high accuracy (>99%) on the clean test:** look for a shortcut first (section 11.4) before celebrating.
- **Windows DataLoader hangs:** use `num_workers=0` or a `__main__` guard.
- **Google Drive quota errors:** wait a few hours, or add a shortcut to your own Drive and download from there.
- **Licence hygiene:** don't commit the datasets or redistribute the images. Model weights trained on FFHQ/DiFF are **non-commercial research only**; say so in the README and the model card.
- **Wording:** never output or write "this image is fake". Use the fixed band statements.

---

## 19. Future work (one paragraph in the report)
Retrain on licensed/consented data before any commercial use; a pretrained backbone (our CNN becomes the baseline); regular re-testing on fresh generators (e.g. OpenFake); face-swap and partial-edit detection; C2PA content-credential checks; live enrolment; merging with the voice module and integrating with CEREBRO through the same API format; legal review of the output wording; data-protection review; and always a human in the loop.

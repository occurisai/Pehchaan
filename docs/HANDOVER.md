# Pehchaan CCP: handover for the team

CSC-449 Neural Networks & Fuzzy Logic, Assignment 3 (CCP), Bahria University Karachi, instructor Ms. Kubra Bashir. Due **Friday 18 December 2026**. Team: Kashaf Fatima (02-134231-045), Rizwan Saleem (02-134231-012), Muntaha Jabbar (02-134231-054).

## 0. If you are an AI assistant (Claude) reading this

This PDF is the complete hand-over of a university project. You are helping one of the three team members. Read sections 1–5 first. The code lives in the team's GitHub repository (cloned folder) and its README.md has the full repository map. Rules that matter:

* The whole pipeline is `run_all.py` (Windows: `run_all.bat`). It is resumable and skips finished steps. Do not re-implement steps; fix and re-run the failing step with `python run_all.py --from N`.
* All settings live in `configs/default.yaml`; all shared code in `src/pehchaan/`; scripts are thin wrappers.
* Datasets are **not** in git (licences). The processed data (`data/processed/`, `data/manifest.csv`, `data/splits.csv`, `data/fft_features.npy`, about 100 MB) is copied from Usman's folder by USB/Drive.
* `reports/preview/` and `models/preview/` hold results from a small CPU preview CNN. The real results go to `reports/` and `models/` after the GPU run. Never present preview numbers as final.
* Every number in the report comes from `reports/results/` (generated); nothing is typed by hand.
* On Usman's PC everything stays on the D: drive (D:\rizwan); the .bat files keep caches inside the folder.

## 1. Where we are

The original CCP plan has **47 tasks**. Status today:

| status | tasks | meaning |
|---|---|---|
| Done | 18 | finished for good |
| Done on preview | 24 | works and has results with the CPU preview CNN; the GPU run produces the final version automatically |
| GPU only | 2 | code written and tested, needs the GPU laptop (batch-size experiment, held-out generator test) |
| Human / dropped | 3 | 2 human steps + 1 dropped (wild test) |

**Fully done: 18/47 (38%). Done including preview: 42/47 (89%). Weighted progress (preview = ½, GPU-only = ¼): 65%.**

Results so far (CPU preview CNN, 12 epochs), test set, threshold 0.5:

| model | accuracy | precision | recall | F1 | FPR | FNR | AUC |
|---|---|---|---|---|---|---|---|
| CNN | 0.751 | 0.722 | 0.806 | 0.761 | 0.303 | 0.194 | 0.826 |
| MLP (FFT) | 0.684 | 0.620 | 0.936 | 0.746 | 0.561 | 0.064 | 0.763 |
| Random Forest (FFT) | 0.700 | 0.641 | 0.892 | 0.746 | 0.487 | 0.108 | 0.781 |

WhatsApp-style compression: CNN accuracy 75.1% → 70.5% (severe); both FFT models fall to chance (~50%) already at the mild level. Real FFHQ faces are wrongly flagged far more often than FairFace faces (shortcut check), so photo source, not skin tone, drives most errors.

## 2. All tasks from the CCP plan

| # | area | task | status | where / what it waits on |
|---|---|---|---|---|
| 1 | Data preparation | Face crop with one detector, same margin; drop 0 / multiple faces | **Done** | YuNet (bundled); drops in reports/results/preprocess_drops.csv |
| 2 | Data preparation | Resize to 128×128 RGB, same interpolation | **Done** | src/pehchaan/preprocess.py (INTER_AREA) |
| 3 | Data preparation | Re-encode everything as JPEG q95 | **Done** | preprocess.jpeg_roundtrip |
| 4 | Data preparation | Normalise pixels to [0, 1] | **Done** | preprocess.to_tensor / FaceDataset |
| 5 | Data preparation | Labels real=0 / AI=1 + metadata (source, generator, race, licence) | **Done** | data/manifest.csv |
| 6 | Data preparation | Clean: duplicates by hash, unreadable files | **Done** | raw + processed SHA-256 dedup |
| 7 | Data preparation | Augmentation (train only, both classes): JPEG, down/up-scale, blur, noise, crops, colour, borders | **Done** | src/pehchaan/augment.py; figure augmentation_examples.png |
| 8 | Data preparation | Sample image grid per source | **Done** | reports/figures/sample_grid.png |
| 9 | Models | CNN we design (3 conv blocks, GAP, Dense 128, sigmoid) | **Done on preview (final GPU run refreshes it)** | GPU: run_all.bat; CPU preview in models/preview/ |
| 10 | Models | MLP on FFT features (64 → 64 → 32 → 1) | **Done** | models/pehchaan-face-fftmlp-0.1.pt |
| 11 | Models | Random Forest baseline on the same FFT features | **Done** | models/pehchaan-face-rf-0.1.joblib; rf_grid.csv |
| 12 | Experiments | Optimisers: SGD (momentum 0.9) vs Adam vs RMSProp | **Done on preview (final GPU run refreshes it)** | MLP grid done; CNN runs logged: 0/13 (GPU) |
| 13 | Experiments | Learning rates 1e-2, 1e-3, 1e-4 | **Done on preview (final GPU run refreshes it)** | configs/default.yaml cnn_grid |
| 14 | Experiments | Batch size 32 vs 64 | **Code ready, runs on the GPU laptop** | stage 2 of the CNN grid (GPU) |
| 15 | Experiments | Epochs up to 30 with early stopping (patience 5) | **Done on preview (final GPU run refreshes it)** | train.fit |
| 16 | Experiments | Regularisation: dropout on/off, L2 on/off | **Done on preview (final GPU run refreshes it)** | stage 3 of the CNN grid (GPU); MLP dropout ablation done |
| 17 | Experiments | Pick final model on validation only; log every run in one table | **Done on preview (final GPU run refreshes it)** | reports/results/experiments.csv |
| 18 | Required evaluation | Accuracy, Precision, Recall, F1 for CNN, MLP, RF | **Done on preview (final GPU run refreshes it)** | metrics_test.csv |
| 19 | Required evaluation | Training / validation loss & accuracy curves | **Done on preview (final GPU run refreshes it)** | cnn_curves.png, mlp_curves.png |
| 20 | Required evaluation | Confusion matrix | **Done on preview (final GPU run refreshes it)** | confusion_matrices.png |
| 21 | Required evaluation | Sample test images: actual vs predicted, correct and incorrect | **Done on preview (final GPU run refreshes it)** | predictions_correct/incorrect.png |
| 22 | Extra metrics | False-positive and false-negative rate for every test | **Done on preview (final GPU run refreshes it)** | every metrics dict has fpr/fnr |
| 23 | Extra metrics | ROC curve and AUC | **Done on preview (final GPU run refreshes it)** | roc_curves.png |
| 24 | Extra metrics | Calibration: reliability diagram + temperature scaling | **Done on preview (final GPU run refreshes it)** | calibration.json, reliability_diagram.png |
| 25 | Pehchaan tests | Clean test (15% split) | **Done on preview (final GPU run refreshes it)** | final_results.json |
| 26 | Pehchaan tests | WhatsApp test (3 compression levels) | **Done on preview (final GPU run refreshes it)** | tests_whatsapp.json |
| 27 | Pehchaan tests | Held-out generator (retrain without StyleGAN / each DiFF category) | **Code ready, runs on the GPU laptop** | GPU: scripts/heldout_generator.py |
| 28 | Pehchaan tests | Shortcut check (per source, FairFace-style re-save, metadata-only classifier) | **Done on preview (final GPU run refreshes it)** | tests_shortcut.json, per_source_test.csv |
| 29 | Pehchaan tests | Subgroup test: FPR on real faces per race group (95% CI) | **Done on preview (final GPU run refreshes it)** | tests_subgroup.csv, subgroup_fpr.png |
| 30 | Pehchaan tests | Wild test (Deepfake-Eval-2024) | **Dropped (no data access; the plan allows cutting it)** | needs gated dataset access; slot data/raw/deepfake_eval/ (plan allows cutting it) |
| 31 | Deployment | FastAPI /predict + Swagger UI screenshots | **Done on preview (final GPU run refreshes it)** | api/main.py; screenshots automatic (scripts/take_screenshots.py, run_all step 7) |
| 32 | Deployment | MCP server with check_image tool (+ screenshot) | **Done (code); Claude Desktop screenshot optional** | api/mcp_server.py; screenshot needs Claude Desktop (optional per plan) |
| 33 | Deployment | API uses the exact training preprocessing | **Done** | inference.Predictor → preprocess.preprocess_for_inference; parity test |
| 34 | Deployment | Input safety: JPEG/PNG/WebP only, size cap, decode check, no-face error, metadata stripped | **Done** | tests/test_api.py |
| 35 | Deployment | Privacy: in-memory only, never stored; hash + score + timestamp returned | **Done** | api/main.py; /feedback stores no image |
| 36 | Deployment | Three-band output with fixed wording + fixed JSON format | **Done on preview (final GPU run refreshes it)** | thresholds.json chosen on validation |
| 37 | Practices | Data manifest (hash, source, generator, race, licence, split) | **Done** | data/manifest.csv |
| 38 | Practices | Fixed seeds + saved split file | **Done** | seed 42; data/splits.csv |
| 39 | Practices | Experiment log (every run) | **Done on preview (final GPU run refreshes it)** | reports/results/experiments.csv |
| 40 | Practices | Versioned models matching API model_version | **Done** | pehchaan-face-cnn-0.1 everywhere |
| 41 | Practices | Model card | **Done** | docs/MODEL_CARD.md |
| 42 | Practices | Code structure: one shared preprocessing module | **Done** | src/pehchaan/preprocess.py |
| 43 | Practices | Repository on GitHub, branches + pull requests | **Human step** | create the GitHub repo and push (see CONTRIBUTING.md) |
| 44 | Submission | Notebook (.ipynb) executed end to end | **Done on preview (final GPU run refreshes it)** | step 8 of run_all.py |
| 45 | Submission | Report (2–3 pages) with names, class, section, roll numbers | **Draft done; team fills section/date and edits** | draft .docx generated with real numbers; team fills section + reviews |
| 46 | Submission | Single PDF on LMS + printed A4 hard copy | **Human step** | human, by Fri 18 Dec |
| 47 | Submission | Deployment screenshots / link in the report | **Done on preview (refreshed automatically by the GPU run)** | inserted into the report appendix automatically |

## 3. What is left, and who does it

**A. GPU laptop (one person, about 1.5–3 hours of unattended running)**

1. Clone the GitHub repo to a short path (e.g. `D:\pehchaan`) and copy in the processed data from Usman (`data/processed/`, `data/manifest.csv`, `data/splits.csv`, `data/fft_features.npy`). `data/raw` is not needed.
2. Install Python 3.11 (tick "Add to PATH") and a current NVIDIA driver, then double-click `setup_env.bat`. The last line must say `CUDA available: True`.
3. Plug in, disable sleep, double-click `run_all.bat`. It runs the 13-run CNN grid (3 optimisers × 3 learning rates, batch 32 vs 64, dropout/L2), final evaluation and all Pehchaan tests, the held-out generator test, Swagger screenshots, the executed notebook and the report draft. If it stops, run it again; it continues.
4. Commit and push the new `reports/`, `models/*.pt|json` and `notebooks/` (or send the folder back).

**B. Whole team (after the GPU run)**

1. Open `reports/report/Pehchaan_CCP_Report_DRAFT.docx`. Fill every yellow `[PENDING …]` slot (section A/B, submission date; check the law sentences against the official text).
2. Rewrite it in your own words and cut it to 2–3 pages (the draft is about 3.3 pages + a screenshot appendix).
3. Export ONE PDF (report + screenshots), upload it to LMS, print an A4 hard copy. Submit the notebook `notebooks/Pehchaan_NN_CCP.ipynb` too.
4. GitHub practice (plan item 43): each member works on a branch and opens a pull request (e.g. report edits, README roles table); see CONTRIBUTING.md.
5. Optional: register the MCP tool in Claude Desktop (`configs/claude_desktop_config.example.json`) and add a screenshot of it calling `check_image`.
6. Prepare for questions: why a CNN beats FFT models under compression, the three-band output, temperature scaling, the shortcut check and the fairness CI.

## 4. Adding the remaining datasets (optional, when access arrives)

Two datasets from the plan are not in yet. The code already has a slot for each, so no code changes are needed.

| dataset | status | put it in | then run | what changes |
|---|---|---|---|---|
| **FFHQ thumbnails** (official 128×128 PNGs, NVIDIA access form) | Not downloaded. Until then the real half of *140k Real and Fake Faces* is used, which is FFHQ resized to 256 px JPEG, so the plan is already covered. | `data/raw/ffhq/` (any sub-folders, *.png) | `python run_all.py --fresh-data` on the GPU laptop (about 2–3 h). It moves all old outputs to `_previous_runs/` and redoes preprocessing, the split, all training, tests, screenshots, notebook and report. | New `data/manifest.csv`/split; every number in the report is regenerated. The FFHQ rows show method `ffhq_thumbnails` instead of `ffhq_via_140k`. |
| **Deepfake-Eval-2024** (gated, Hugging Face access request) | Not available, so plan task 30 (wild test) is dropped for now, which the plan allows. | `data/raw/deepfake_eval/real/` and `data/raw/deepfake_eval/fake/` (images only; sort them by the dataset's label file; videos/audio are not used) | `python scripts/final_evaluation.py` then `python scripts/finalize.py` (minutes, no retraining) | Adds `reports/results/tests_wild.json`; the report's wild-test paragraph switches from "not run" to the real accuracy/FPR/FNR/AUC, and task 30 turns Done in `python scripts/plan_status.py`. |

Order if both arrive: add FFHQ first and run `--fresh-data` (the wild test runs inside it automatically if the Deepfake-Eval folders are already filled). After either, rebuild this handover with `python scripts/build_handover.py`, commit and push.

## 5. Key commands

```
run_all.bat                      # everything (resumable); run_all.bat --quick for a smoke test
python run_all.py --from 5       # restart from a step
python run_all.py --fresh-data   # datasets changed: archive old outputs, redo from step 2
start_api.bat                    # API at http://127.0.0.1:8000/docs (uses the preview model if no final one)
python -m pytest -q              # tests
python scripts/plan_status.py    # re-check the 47 plan tasks -> docs/PLAN_COMPLIANCE.md
python scripts/build_handover.py # rebuild this handover
```

Pipeline steps in run_all.py: 1 unpack datasets · 2 preprocess (YuNet face crop, 128 px, JPEG q95, identity-grouped 70/15/15 split) · 3 experiments (MLP grid, Random Forest, CNN grid) · 4 figures · 5 final evaluation + Pehchaan tests · 6 held-out generator · 7 Swagger screenshots · 8 summary, notebook, report · 9 tests.

## 6. Repository map

```
.
├── README.md                ← you are here: overview, quickstart, map
├── CONTRIBUTING.md          ← how the team works: branches, where things go, rules
├── pyproject.toml           ← makes `src/pehchaan` installable (pip install -e .)
├── requirements.txt         ← Python dependencies (install CUDA PyTorch first)
├── run_all.py / run_all.bat ← runs the whole pipeline, resumable, step by step
├── setup_env.bat            ← one-time Windows setup (venv + CUDA PyTorch + deps)
├── start_api.bat            ← starts the FastAPI server → http://127.0.0.1:8000/docs
│
├── configs/
│   ├── default.yaml                     ← ALL tunable settings (data sizes, preprocessing, experiment grids)
│   └── claude_desktop_config.example.json ← how to register the MCP tool in Claude Desktop
│
├── src/pehchaan/            ← THE library. Every script, the notebook and the API import from here
│   ├── config.py            ← paths + constants (+ overrides from configs/default.yaml)
│   ├── sources.py           ← loaders for each raw dataset folder (missing folder → warning, not crash)
│   ├── preprocess.py        ← SHARED pipeline: decode → face detect → crop → 128px → JPEG q95 → [0,1]
│   ├── data.py              ← candidate sampling, dedup, manifest, identity-grouped 70/15/15 split, Dataset
│   ├── augment.py           ← real-world augmentation (train only) + WhatsApp / FairFace-style degradations
│   ├── features.py          ← FFT azimuthal-average features (64 per image)
│   ├── models.py            ← PehchaanCNN, FFTMLP, save/load
│   ├── train.py             ← training loop (early stopping, AMP), optimisers, experiment log
│   ├── evaluate.py          ← metrics (incl. FPR/FNR/AUC), calibration, temperature scaling, 3-band thresholds
│   ├── pipeline.py          ← high-level steps: experiments, final evaluation, Pehchaan tests
│   ├── plots.py             ← every figure
│   ├── reporting.py         ← dataset/training figures + RESULTS_SUMMARY.md
│   └── inference.py         ← Predictor used by the API and MCP tool
│
├── scripts/                 ← thin command-line entry points, one per pipeline step (numbered in run_all.py)
│   ├── setup_data.py        1  unzip data/downloads/* into data/raw/ (stdlib only)
│   ├── prepare_data.py      2  face crops + manifest + split
│   ├── run_experiments.py   3  MLP grid + Random Forest + CNN grid      (GPU)
│   ├── make_figures.py      4  dataset / training figures
│   ├── final_evaluation.py  5  calibration, thresholds, TEST metrics, Pehchaan tests
│   ├── heldout_generator.py 6  leave-one-generator-out retraining       (GPU)
│   ├── finalize.py          7  results summary + executed notebook + report draft
│   └── build_report.py         report draft (.docx) from the results
│
├── api/
│   ├── main.py              ← FastAPI: /predict, /health, /model-info, /feedback
│   └── mcp_server.py        ← MCP tools: check_image, submit_review
│
├── notebooks/
│   ├── Pehchaan_NN_CCP.ipynb ← MAIN GRADED NOTEBOOK (generated + executed by step 7)
│   └── build_notebook.py     ← source of the notebook (edit this, not the .ipynb)
│
├── tests/                   ← pytest: preprocessing parity, features, split leakage, API
├── models/
│   ├── detectors/           ← YuNet face detector (bundled) + Haar fallback
│   └── *.pt, *.joblib, *.json ← trained models, temperature, thresholds (git-ignored if large)
├── data/                    ← NOT in git. See data/README.md
│   ├── downloads/           ← the zips exactly as downloaded
│   ├── raw/                 ← unpacked datasets (step 1)
│   ├── processed/           ← 128×128 face crops (step 2)
│   ├── manifest.csv         ← one row per image: hash, source, generator, race, licence, split
│   └── splits.csv           ← the shared train/val/test split (all three of us use this one)
├── reports/
│   ├── figures/             ← every PNG used in the notebook and report
│   ├── results/             ← experiments.csv, metrics, test results, RESULTS_SUMMARY.md
│   ├── screenshots/         ← Swagger UI / MCP screenshots (taken automatically by scripts/take_screenshots.py)
│   └── report/              ← report draft (.docx) → final single PDF
└── docs/
    ├── BUILD_SPEC.md        ← the full specification (what to build and why)
    ├── MODEL_CARD.md        ← intended use, data, metrics, limits, licences
    ├── PLAN_COMPLIANCE.md   ← CCP plan + brief checklist with status
    └── ARCHITECTURE.md      ← how the pieces fit together
```

The current report draft follows as an appendix.

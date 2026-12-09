# Pehchaan: AI-Generated Face Detection

**Neural Networks & Fuzzy Logic (CSC-449), Assignment 3, Complex Computing Problem**
Department of Computer Science, Bahria University Karachi Campus · BSCS-8 · Instructor: Ms. Kubra Bashir · Deadline **Fri 18 Dec 2026**

| Member | Enrolment | Role (from the CCP plan) |
|---|---|---|
| Kashaf Fatima | 02-134231-045 | _decide together_ |
| Rizwan Saleem | 02-134231-012 | _decide together_ |
| Muntaha Jabbar | 02-134231-054 | _decide together_ |

We design and train **our own CNN** (pixels) and **MLP** (FFT frequency features) that tell real face photos apart from AI-generated ones, compare them with a **Random Forest** baseline, stress-test them (WhatsApp compression, unseen generators, shortcut check, fairness), and deploy the model as a **FastAPI** service plus an **MCP tool** that an AI assistant can call. This is the face module of *Pehchaan* ("identity / recognition"), a consent-first likeness scanner.

> Output is a **screening aid, not proof**: a calibrated score, a three-band label in fixed wording, the file's SHA-256 and the model version.

---

## Repository map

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

---

## Quickstart (GPU laptop, Windows)

```bat
:: 1. one-time setup (Python 3.11 + NVIDIA driver needed)
setup_env.bat

:: 2. put the downloaded zips in data\downloads\  (see data\README.md), then run everything
run_all.bat
::    (resumable: if it stops, run it again and it continues where it left off)
::    quick smoke test first if you like:   run_all.bat --quick

:: 3. (automatic) Swagger screenshots land in reports\screenshots; start_api.bat to try the API yourself
start_api.bat      →  open http://127.0.0.1:8000/docs
```

Linux/macOS: `python -m venv .venv && source .venv/bin/activate`, install PyTorch from pytorch.org, `pip install -r requirements.txt`, then `python run_all.py`.

**Already done on the shared folder:** the datasets are unpacked (`data/raw`), and the preprocessing, manifest and split may already exist (`data/manifest.csv`). `run_all.py` skips finished steps automatically.

---

## Pipeline at a glance

```
data/downloads ──1──▶ data/raw ──2──▶ face crops + manifest + split ──3──▶ CNN / MLP / RF experiments
                                                                              │
     reports/figures ◀──4── figures            final model + temperature + thresholds
     reports/results ◀──5── TEST metrics, WhatsApp, shortcut, subgroup, wild tests
                     ◀──6── held-out generator retraining
                     ◀──7── RESULTS_SUMMARY.md, executed notebook, report draft
                                                                              │
                         api/main.py (FastAPI)  ◀── same preprocessing ───────┘
                         api/mcp_server.py (MCP tool for Claude)
```

## Data (summary; see `data/README.md`)

| Source | Class | Used for |
|---|---|---|
| FairFace (padding 0.25) + label CSVs | real | real faces incl. South Asian ("Indian") + race labels for the subgroup test |
| 140k Real and Fake Faces: real half (= FFHQ) | real | high-quality real faces (FFHQ thumbnails can be dropped into `data/raw/ffhq/` later) |
| 140k Real and Fake Faces: fake half | AI (GAN) | StyleGAN faces |
| DiFF (val parts: Midjourney, SDXL Refiner, HPS, FreeDoM, LoRA, DreamBooth, DiffFace, DCFace, Imagic, CoDiff, CycleDiff) | AI (diffusion) | diffusion fakes, spread evenly over generators |
| Deepfake-Eval-2024 (optional slot) | wild test only | add later to `data/raw/deepfake_eval/` if access is granted |

## Results
Everything is generated into `reports/`; nothing is typed by hand. Start with `reports/results/RESULTS_SUMMARY.md`.

## Licences
Research prototype for coursework. FFHQ (CC BY-NC-SA 4.0) and DiFF (research only) are **non-commercial**, so the trained weights must not be used commercially. Datasets are not redistributed in this repository.

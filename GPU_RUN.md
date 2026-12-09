# For the teammate with the GPU laptop: 3 steps

Everything else (datasets, preprocessing, FFT-MLP, Random Forest, docs, API, a CPU preview model) is **already done** in this folder.

## 1. Copy the folder
Copy the whole `NN CCP` folder to the laptop (USB / Drive). You may **skip `data/downloads/` and `data/raw/`** (≈20 GB); the
training only needs `data/processed/`, `data/manifest.csv`, `data/splits.csv` (≈100 MB). Put it on a short path, e.g. `D:\pehchaan`.

## 2. One-time setup (≈10 min, needs internet)
Install **Python 3.11** (python.org, tick "Add to PATH") and make sure the NVIDIA driver is current. Then double-click:

    setup_env.bat

The last line must say `CUDA available: True` and show the GPU name.

## 3. Run everything (≈1.5–3 h, resumable)
Plug the laptop in, disable sleep, double-click:

    run_all.bat

It trains the 13-run CNN experiment grid, evaluates on the test set once, runs the held-out generator test,
writes all figures/results to `reports/`, executes the notebook and regenerates the report draft.
If it stops for any reason, double-click `run_all.bat` again and it continues.

## Then
* Nothing else is required: step 7 starts the API, opens Swagger UI in headless Chrome/Edge and saves the
  screenshots in `reports/screenshots/`, and step 8 puts them in the report. (If that step prints
  "Screenshots skipped", do it by hand: `start_api.bat` → http://127.0.0.1:8000/docs → POST /predict → Try it out.)
* All caches/temp files stay inside the folder (`.cache/`), nothing extra is written to C:.
* Copy the folder back (or at least `models/`, `reports/`, `notebooks/`) so everyone has the results.

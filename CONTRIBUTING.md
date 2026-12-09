# Working on Pehchaan: team guide

## Where things go
| You want to… | Put it in |
|---|---|
| change a setting (dataset sizes, epochs, grid, learning rates) | `configs/default.yaml`, **not** the code |
| change how images are processed | `src/pehchaan/preprocess.py` (the API uses the same code), then re-run step 2 **and** retrain |
| add a model / metric / test / plot | `src/pehchaan/models.py` / `evaluate.py` / `pipeline.py` / `plots.py` |
| add a command-line step | a thin script in `scripts/` that imports from `src/pehchaan` |
| change the notebook | `notebooks/build_notebook.py`, then `python scripts/finalize.py` (don't hand-edit the .ipynb) |
| write the report | `reports/report/`; numbers come **only** from `reports/results/` |
| add screenshots | `reports/screenshots/` (PNG) |

## Rules (from the CCP plan)
1. **One preprocessing module** for training, evaluation and the API. Never copy it.
2. **Seed 42 everywhere**; the split lives in `data/splits.csv` and is shared.
3. **The test set is touched once** (`scripts/final_evaluation.py`). Choose models, temperature and thresholds on validation.
4. **Every training run is logged** in `reports/results/experiments.csv` (the script skips finished runs).
5. **Versioned models:** `models/pehchaan-face-cnn-0.1.pt` matches `model_version` in the API. Bump to 0.2 for a retrain.
6. **Never write "this image is fake".** Use the three fixed statements in `config.py`.
7. **Don't commit data or big weights**; licences are non-commercial.

## Git workflow
```bash
git checkout -b <your-name>/<topic>      # e.g. kashaf/subgroup-plot
# ... work, run: python -m pytest -q
git commit -m "Add subgroup FPR plot"
git push -u origin <your-name>/<topic>   # open a pull request; someone else reviews before merge
```

## Before you push
* `python -m pytest -q` passes
* no files from `data/` or large `models/*.pt` are staged (`git status`)
* if you changed preprocessing: re-ran `prepare_data.py` and told the others (the split changes!)

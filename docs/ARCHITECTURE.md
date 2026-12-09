# Architecture

```
            ┌──────────────── data/downloads (zips) ────────────────┐
            │  scripts/setup_data.py  (stdlib; seeded subset)        │
            ▼                                                        │
      data/raw/{fairface,140k,diff,ffhq?,deepfake_eval?}             │
            │  src/pehchaan/sources.py   (one loader per dataset;    │
            │                              missing folder = warning) │
            ▼                                                        │
      src/pehchaan/data.py  ── uses ──▶ src/pehchaan/preprocess.py ◀─┼── api/main.py (same code!)
        candidate pool → face crop → dedup → balance → group split   │
            ▼                                                        │
      data/manifest.csv · data/splits.csv · data/processed/ · cache  │
            │                                                        │
            ├──▶ features.py (FFT 64-d) ──▶ FFTMLP + RandomForest    │
            └──▶ augment.py (train only) ──▶ PehchaanCNN             │
                       train.py (fit, early stopping, AMP, log)      │
                       pipeline.py (grids, selection by val F1)      │
            ▼                                                        │
      models/: pehchaan-face-cnn-0.1.pt · mlp · rf · scaler          │
              calibration.json (T) · thresholds.json · preprocess.json
            │                                                        │
            ▼                                                        │
      pipeline.final_evaluation (TEST used once)                     │
        metrics · ROC · calibration · bands · WhatsApp · shortcut ·  │
        subgroup · wild?  +  heldout_generator (retraining)          │
            ▼                                                        │
      reports/results/*.json|csv · reports/figures/*.png             │
      reporting.results_summary → RESULTS_SUMMARY.md                 │
      notebooks/build_notebook.py → Pehchaan_NN_CCP.ipynb (executed) │
      scripts/build_report.py → reports/report/*.docx                │
                                                                     │
      inference.Predictor (model + T + thresholds + same detector) ──┘
            ├── api/main.py        FastAPI  /predict /health /model-info /feedback
            └── api/mcp_server.py  MCP      check_image, submit_review
```

## Design decisions
| Decision | Reason |
|---|---|
| One preprocessing module shared by training and API | otherwise the deployed model sees different pixels from the ones it was tested on |
| Re-encode everything as JPEG q95 | removes the PNG-vs-JPEG shortcut between datasets |
| Crop kept inside the image (no padding) | reflect padding appears more for tight datasets → would be a shortcut |
| Identity-grouped split | the same DiFF person must not be in train and test |
| BCEWithLogitsLoss + sigmoid at inference | numerically stable BCE |
| Model chosen on validation F1; temperature + thresholds on validation | test set touched once |
| Three-band output | uncertain images go to a human; no forced verdict |
| Config in `configs/default.yaml` | change experiments without touching code |
| `PEHCHAAN_STAGE=preview` | CPU demo model kept separate from the real GPU run |
| Resumable steps (`run_all.py`, experiment log) | long GPU runs can be interrupted safely |

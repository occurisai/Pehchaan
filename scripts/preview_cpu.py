"""CPU PREVIEW: train ONE CNN (Adam 1e-3, max 12 epochs) and run the full evaluation,
writing everything to models/preview/ and reports/preview/ (never touches the real run).

Purpose: a working model for the API / Swagger screenshots and a first look at the
results before the full GPU experiment grid. The GPU run (run_all.py) replaces it.

    python scripts/preview_cpu.py
"""
import os
import shutil
import sys

os.environ["PEHCHAAN_STAGE"] = "preview"
import _bootstrap  # noqa: F401,E402
from pehchaan import config as C  # noqa: E402
from pehchaan.pipeline import final_evaluation, load_data, train_cnn_run  # noqa: E402
from pehchaan.reporting import make_all_figures, results_summary  # noqa: E402
from pehchaan.utils import save_json  # noqa: E402

if __name__ == "__main__":
    C.ensure_dirs()
    base = C.ROOT / "models"
    for name in ("pehchaan-face-fftmlp-0.1.pt", "pehchaan-face-rf-0.1.joblib", "fft_scaler.joblib", "preprocess.json"):
        if (base / name).exists():
            shutil.copy(base / name, C.MODELS_DIR / name)
    data_res = C.ROOT / "reports" / "results"  # data-stage outputs are shared with the final stage
    for name in ("raw_inventory.json", "preprocess_drops.csv", "split_summary.csv", "rf_grid.csv"):
        if (data_res / name).exists():
            shutil.copy(data_res / name, C.RESULTS_DIR / name)
    data = load_data()
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rid, model, hist, row = train_cnn_run(data, "adam", 1e-3, 64, 0.5, 0.0, epochs, 3, "cpu preview")
    shutil.copy(C.RUNS_DIR / f"{rid}.pt", C.FINAL_CNN_PATH)
    save_json({"selected_run": rid, "selected_by": "single CPU preview run (not the full grid)", "row": row},
              C.RESULTS_DIR / "final_cnn_selection.json")
    make_all_figures()
    final_evaluation(data)
    results_summary()
    print("Preview done:", C.FINAL_CNN_PATH)

"""Write RESULTS_SUMMARY.md, build + execute the notebook, build the report draft (.docx)."""
import subprocess
import sys

import _bootstrap  # noqa: F401
from pehchaan import config as C
from pehchaan.reporting import results_summary

if __name__ == "__main__":
    results_summary()
    print("wrote", C.RESULTS_DIR / "RESULTS_SUMMARY.md")
    nb_dir = C.ROOT / "notebooks"
    subprocess.run([sys.executable, str(nb_dir / "build_notebook.py")], check=True)
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=1800", str(nb_dir / "Pehchaan_NN_CCP.ipynb")])
    if r.returncode != 0:
        print("WARNING: notebook execution failed; open it in Jupyter to see the error.")
    subprocess.run([sys.executable, str(C.ROOT / "scripts" / "build_report.py")])

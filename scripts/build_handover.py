"""Build the partner handover: docs/HANDOVER.md and reports/handover/Pehchaan_Handover.pdf.

The PDF = handover notes (context for a teammate or their Claude, the 47 CCP-plan tasks with status,
what is left and who does it, GPU steps, repo map) + the current report draft as an appendix.

    python scripts/build_handover.py            # reads final results, falls back to the CPU preview
Needs: markdown, pypdf; Chrome/Edge (HTML -> PDF) and LibreOffice (report .docx -> PDF) if available.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "handover"
MD_OUT = ROOT / "docs" / "HANDOVER.md"

STATUS = {  # plan_status code -> handover wording
    "DONE": "Done",
    "PARTIAL": "Done on preview (final GPU run refreshes it)",
    "READY": "Code ready, runs on the GPU laptop",
    "TODO": "Human step",
}
OVERRIDE = {
    30: "Dropped (no data access; the plan allows cutting it)",
    32: "Done (code); Claude Desktop screenshot optional",
    45: "Draft done; team fills section/date and edits",
    47: "Done on preview (refreshed automatically by the GPU run)",
}


def plan_items():
    subprocess.run(["python", str(ROOT / "scripts" / "plan_status.py")], cwd=ROOT, stdout=subprocess.DEVNULL, check=False)
    rows = []
    for line in (ROOT / "docs" / "PLAN_COMPLIANCE.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d+)\s*\|([^|]*)\|([^|]*)\|\s*\*\*(\w+)\*\*\s*\|([^|]*)\|", line)
        if m:
            n = int(m.group(1))
            rows.append((n, m.group(2).strip(), m.group(3).strip(), m.group(4), m.group(5).strip()))
    return rows


def results():
    for d in (ROOT / "reports" / "results", ROOT / "reports" / "preview" / "results"):
        if (d / "final_results.json").exists():
            return json.loads((d / "final_results.json").read_text()), d.parent.name == "preview"
    return None, True


def pct(x):
    return f"{100 * x:.1f}%"


def build_md():
    items = plan_items()
    res, preview = results()
    n = len(items)
    cnt = {k: sum(1 for i in items if i[3] == k) for k in STATUS}
    dropped = sum(1 for i in items if i[0] in OVERRIDE and OVERRIDE[i[0]].startswith("Dropped"))
    weighted = (cnt["DONE"] + 0.5 * cnt["PARTIAL"] + 0.25 * cnt["READY"]) / n
    L = []
    a = L.append
    a("# Pehchaan CCP: handover for the team")
    a("")
    a("CSC-449 Neural Networks & Fuzzy Logic, Assignment 3 (CCP), Bahria University Karachi, instructor Ms. Kubra Bashir. "
      "Due **Friday 18 December 2026**. Team: Kashaf Fatima (02-134231-045), Rizwan Saleem (02-134231-012), "
      "Muntaha Jabbar (02-134231-054).")
    a("")
    a("## 0. If you are an AI assistant (Claude) reading this")
    a("")
    a("This PDF is the complete hand-over of a university project. You are helping one of the three team members. "
      "Read sections 1–5 first. The code lives in the team's GitHub repository (cloned folder) and its README.md "
      "has the full repository map. Rules that matter:")
    a("")
    a("* The whole pipeline is `run_all.py` (Windows: `run_all.bat`). It is resumable and skips finished steps. Do not "
      "re-implement steps; fix and re-run the failing step with `python run_all.py --from N`.")
    a("* All settings live in `configs/default.yaml`; all shared code in `src/pehchaan/`; scripts are thin wrappers.")
    a("* Datasets are **not** in git (licences). The processed data (`data/processed/`, `data/manifest.csv`, "
      "`data/splits.csv`, `data/fft_features.npy`, about 100 MB) is copied from Usman's folder by USB/Drive.")
    a("* `reports/preview/` and `models/preview/` hold results from a small CPU preview CNN. The real results go to "
      "`reports/` and `models/` after the GPU run. Never present preview numbers as final.")
    a("* Every number in the report comes from `reports/results/` (generated); nothing is typed by hand.")
    a("* On Usman's PC everything stays on the D: drive (D:\\rizwan); the .bat files keep caches inside the folder.")
    a("")
    a("## 1. Where we are")
    a("")
    a(f"The original CCP plan has **{n} tasks**. Status today:")
    a("")
    a("| status | tasks | meaning |")
    a("|---|---|---|")
    a(f"| Done | {cnt['DONE']} | finished for good |")
    a(f"| Done on preview | {cnt['PARTIAL']} | works and has results with the CPU preview CNN; the GPU run produces the final version automatically |")
    a(f"| GPU only | {cnt['READY']} | code written and tested, needs the GPU laptop (batch-size experiment, held-out generator test) |")
    a(f"| Human / dropped | {cnt['TODO']} | {cnt['TODO'] - dropped} human steps + {dropped} dropped (wild test) |")
    a("")
    a(f"**Fully done: {cnt['DONE']}/{n} ({100 * cnt['DONE'] / n:.0f}%). Done including preview: "
      f"{cnt['DONE'] + cnt['PARTIAL']}/{n} ({100 * (cnt['DONE'] + cnt['PARTIAL']) / n:.0f}%). "
      f"Weighted progress (preview = ½, GPU-only = ¼): {100 * weighted:.0f}%.**")
    a("")
    if res:
        c = res["clean"]
        a(f"Results so far ({'CPU preview CNN, 12 epochs' if preview else 'final model'}), test set, threshold 0.5:")
        a("")
        a("| model | accuracy | precision | recall | F1 | FPR | FNR | AUC |")
        a("|---|---|---|---|---|---|---|---|")
        for m, d in c.items():
            a(f"| {m} | {d['accuracy']:.3f} | {d['precision']:.3f} | {d['recall']:.3f} | {d['f1']:.3f} | "
              f"{d['fpr']:.3f} | {d['fnr']:.3f} | {d.get('auc', float('nan')):.3f} |")
        a("")
        wa = res["whatsapp"]
        a(f"WhatsApp-style compression: CNN accuracy {pct(wa['clean']['CNN']['accuracy'])} → "
          f"{pct(wa['severe']['CNN']['accuracy'])} (severe); both FFT models fall to chance (~50%) already at the mild "
          "level. Real FFHQ faces are wrongly flagged far more often than FairFace faces (shortcut check), so photo "
          "source, not skin tone, drives most errors.")
        a("")
    a("## 2. All tasks from the CCP plan")
    a("")
    a("| # | area | task | status | where / what it waits on |")
    a("|---|---|---|---|---|")
    for num, cat, item, code, ev in items:
        a(f"| {num} | {cat} | {item} | **{OVERRIDE.get(num, STATUS[code])}** | {ev} |")
    a("")
    a("## 3. What is left, and who does it")
    a("")
    a("**A. GPU laptop (one person, about 1.5–3 hours of unattended running)**")
    a("")
    a("1. Clone the GitHub repo to a short path (e.g. `D:\\pehchaan`) and copy in the processed data from Usman "
      "(`data/processed/`, `data/manifest.csv`, `data/splits.csv`, `data/fft_features.npy`). `data/raw` is not needed.")
    a("2. Install Python 3.11 (tick \"Add to PATH\") and a current NVIDIA driver, then double-click `setup_env.bat`. "
      "The last line must say `CUDA available: True`.")
    a("3. Plug in, disable sleep, double-click `run_all.bat`. It runs the 13-run CNN grid (3 optimisers × 3 learning "
      "rates, batch 32 vs 64, dropout/L2), final evaluation and all Pehchaan tests, the held-out generator test, "
      "Swagger screenshots, the executed notebook and the report draft. If it stops, run it again; it continues.")
    a("4. Commit and push the new `reports/`, `models/*.pt|json` and `notebooks/` (or send the folder back).")
    a("")
    a("**B. Whole team (after the GPU run)**")
    a("")
    a("1. Open `reports/report/Pehchaan_CCP_Report_DRAFT.docx`. Fill every yellow `[PENDING …]` slot "
      "(section A/B, submission date; check the law sentences against the official text).")
    a("2. Rewrite it in your own words and cut it to 2–3 pages (the draft is about 3.3 pages + a screenshot appendix).")
    a("3. Export ONE PDF (report + screenshots), upload it to LMS, print an A4 hard copy. Submit the notebook "
      "`notebooks/Pehchaan_NN_CCP.ipynb` too.")
    a("4. GitHub practice (plan item 43): each member works on a branch and opens a pull request "
      "(e.g. report edits, README roles table); see CONTRIBUTING.md.")
    a("5. Optional: register the MCP tool in Claude Desktop (`configs/claude_desktop_config.example.json`) and add a "
      "screenshot of it calling `check_image`.")
    a("6. Prepare for questions: why a CNN beats FFT models under compression, the three-band output, "
      "temperature scaling, the shortcut check and the fairness CI.")
    a("")
    a("## 4. Adding the remaining datasets (optional, when access arrives)")
    a("")
    a("Two datasets from the plan are not in yet. The code already has a slot for each, so no code changes are needed.")
    a("")
    a("| dataset | status | put it in | then run | what changes |")
    a("|---|---|---|---|---|")
    a("| **FFHQ thumbnails** (official 128×128 PNGs, NVIDIA access form) | Not downloaded. Until then the real half "
      "of *140k Real and Fake Faces* is used, which is FFHQ resized to 256 px JPEG, so the plan is already covered. | "
      "`data/raw/ffhq/` (any sub-folders, *.png) | `python run_all.py --fresh-data` on the GPU laptop (about 2–3 h). "
      "It moves all old outputs to `_previous_runs/` and redoes preprocessing, the split, all training, tests, "
      "screenshots, notebook and report. | New `data/manifest.csv`/split; every number in the report is regenerated. "
      "The FFHQ rows show method `ffhq_thumbnails` instead of `ffhq_via_140k`. |")
    a("| **Deepfake-Eval-2024** (gated, Hugging Face access request) | Not available, so plan task 30 (wild test) is "
      "dropped for now, which the plan allows. | `data/raw/deepfake_eval/real/` and `data/raw/deepfake_eval/fake/` "
      "(images only; sort them by the dataset's label file; videos/audio are not used) | "
      "`python scripts/final_evaluation.py` then `python scripts/finalize.py` (minutes, no retraining) | "
      "Adds `reports/results/tests_wild.json`; the report's wild-test paragraph switches from \"not run\" to the "
      "real accuracy/FPR/FNR/AUC, and task 30 turns Done in `python scripts/plan_status.py`. |")
    a("")
    a("Order if both arrive: add FFHQ first and run `--fresh-data` (the wild test runs inside it automatically if "
      "the Deepfake-Eval folders are already filled). After either, rebuild this handover with "
      "`python scripts/build_handover.py`, commit and push.")
    a("")
    a("## 5. Key commands")
    a("")
    a("```")
    a("run_all.bat                      # everything (resumable); run_all.bat --quick for a smoke test")
    a("python run_all.py --from 5       # restart from a step")
    a("python run_all.py --fresh-data   # datasets changed: archive old outputs, redo from step 2")
    a("start_api.bat                    # API at http://127.0.0.1:8000/docs (uses the preview model if no final one)")
    a("python -m pytest -q              # tests")
    a("python scripts/plan_status.py    # re-check the 47 plan tasks -> docs/PLAN_COMPLIANCE.md")
    a("python scripts/build_handover.py # rebuild this handover")
    a("```")
    a("")
    a("Pipeline steps in run_all.py: 1 unpack datasets · 2 preprocess (YuNet face crop, 128 px, JPEG q95, "
      "identity-grouped 70/15/15 split) · 3 experiments (MLP grid, Random Forest, CNN grid) · 4 figures · "
      "5 final evaluation + Pehchaan tests · 6 held-out generator · 7 Swagger screenshots · 8 summary, notebook, "
      "report · 9 tests.")
    a("")
    a("## 6. Repository map")
    a("")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"## Repository map\s*\n+(```.*?```)", readme, re.S)
    if m:
        a(m.group(1))
    a("")
    a("The current report draft follows as an appendix.")
    MD_OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    return MD_OUT


CSS = """
@page { size: A4; margin: 14mm 13mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10pt; line-height: 1.35; color: #111; }
h1 { font-size: 18pt; margin: 0 0 4px; color: #1f3864; }
h2 { font-size: 13pt; margin: 14px 0 4px; color: #1f3864; border-bottom: 1px solid #c9d3e6; padding-bottom: 2px; }
table { border-collapse: collapse; width: 100%; margin: 4px 0 8px; font-size: 8.6pt; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #b7c2d6; padding: 2px 5px; vertical-align: top; text-align: left; }
th { background: #dde5f2; }
code, pre { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 8pt; }
pre { background: #f3f5f9; border: 1px solid #dfe4ee; padding: 6px; white-space: pre; font-size: 6.6pt; line-height: 1.15; overflow: hidden; }
"""


def browser():
    for c in (os.environ.get("CHROME_PATH"), shutil.which("google-chrome"), shutil.which("chromium"),
              shutil.which("msedge"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"):
        if c and os.path.exists(c):
            return c
    return None


def soffice():
    for c in (shutil.which("soffice"), r"C:\Program Files\LibreOffice\program\soffice.exe"):
        if c and os.path.exists(c):
            return c
    return None


def build_pdf(md_path: Path):
    import markdown
    from pypdf import PdfWriter

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=OUT_DIR))
    html = markdown.markdown(md_path.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    (tmp / "h.html").write_text(f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>",
                                encoding="utf-8")
    b = browser()
    if not b:
        raise SystemExit("No Chrome/Edge found; docs/HANDOVER.md was written, convert it by hand.")
    subprocess.run([b, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={tmp / 'h.pdf'}", (tmp / "h.html").as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    w = PdfWriter()
    w.append(str(tmp / "h.pdf"))
    for rep in (ROOT / "reports" / "report" / "Pehchaan_CCP_Report_DRAFT.docx",
                ROOT / "reports" / "preview" / "report" / "Pehchaan_CCP_Report_DRAFT.docx"):
        if rep.exists() and soffice():
            subprocess.run([soffice(), "--headless", "--convert-to", "pdf", str(rep), "--outdir", str(tmp)],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if (tmp / (rep.stem + ".pdf")).exists():
                w.append(str(tmp / (rep.stem + ".pdf")))
            break
    out = OUT_DIR / "Pehchaan_Handover.pdf"
    with open(out, "wb") as f:
        w.write(f)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


if __name__ == "__main__":
    md = build_md()
    print("wrote", md)
    print("wrote", build_pdf(md))

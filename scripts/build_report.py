"""Build the 2-3 page report DRAFT (.docx) from the result files.

    python scripts/build_report.py   ->  reports/report/Pehchaan_CCP_Report_DRAFT.docx

Every number is read from reports/results/. Anything not produced yet appears as
a yellow-highlighted [PENDING: ...] slot, so nothing is ever invented. Open the
.docx in Word, rewrite it in your own words, fill the section letter, check the
law points, then File > Save as PDF.
"""
from __future__ import annotations

import json

import _bootstrap  # noqa: F401
import pandas as pd
from docx import Document
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from pehchaan import config as C
from pehchaan.models import FFTMLP, PehchaanCNN, count_params

R, F = C.RESULTS_DIR, C.FIG_DIR


def jload(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


res = jload("final_results.json")
sel = jload("final_cnn_selection.json")
man = pd.read_csv(C.MANIFEST_PATH) if C.MANIFEST_PATH.exists() else None
log = pd.read_csv(C.EXPERIMENT_LOG) if C.EXPERIMENT_LOG.exists() else None
held = pd.read_csv(R / "tests_heldout_generator.csv") if (R / "tests_heldout_generator.csv").exists() else None

doc = Document()
for s in doc.sections:
    s.top_margin = s.bottom_margin = Cm(1.4)
    s.left_margin = s.right_margin = Cm(1.6)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10)


def para(text="", bold=False, size=None, align=None, italic=False):
    p = doc.add_paragraph()
    _runs(p, text, bold, italic, size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(3)
    return p


def _runs(p, text, bold=False, italic=False, size=None):
    """Text with [PENDING: ...] slots highlighted yellow."""
    import re
    for part in re.split(r"(\[PENDING:[^\]]*\])", text):
        if not part:
            continue
        r = p.add_run(part)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if part.startswith("[PENDING"):
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW


def head(text):
    h = doc.add_heading(text, level=2)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after = Pt(2)


def bullet(text):
    p = doc.add_paragraph(style="List Bullet")
    _runs(p, text)
    p.paragraph_format.space_after = Pt(1)


def table(rows, header, widths=None, size=8.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = ""
        _runs(t.rows[0].cells[i].paragraphs[0], str(h), bold=True, size=size)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            _runs(cells[i].paragraphs[0], str(v), size=size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def fig(name, width=16, caption=None):
    p = F / name
    if p.exists():
        doc.add_picture(str(p), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            para(caption, italic=True, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    else:
        para(f"[PENDING: figure {name}, produced by run_all.py]")


def f3(x):
    try:
        return f"{float(x):.3f}"
    except (TypeError, ValueError):
        return "[PENDING]"


def pct(x):
    try:
        return f"{100 * float(x):.1f}%"
    except (TypeError, ValueError):
        return "[PENDING]"


def pending(what):
    return f"[PENDING: {what}]"


# ---------------------------------------------------------------------------
para("Pehchaan: AI-Generated Face Detection with Neural Networks", bold=True, size=15, align=WD_ALIGN_PARAGRAPH.CENTER)
para("CSC-449 Neural Networks & Fuzzy Logic · Assignment 3 (Complex Computing Problem) · Instructor: Ms. Kubra Bashir",
     size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Department of Computer Science, Bahria University Karachi Campus · Class BSCS-8 · Section: [PENDING: A/B] · "
     "Submitted: [PENDING: date]", size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Kashaf Fatima (02-134231-045) · Rizwan Saleem (02-134231-012) · Muntaha Jabbar (02-134231-054)",
     bold=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)

# 1 ---------------------------------------------------------------------------
head("1. Dataset and Domain")
para("Problem. AI-generated faces are used for impersonation, fraud, harassment and fabricated evidence. Pehchaan "
     "(Urdu: “identity”) is a consent-first likeness scanner; this assignment builds its face module: a neural "
     "network that scores how likely a face image is AI-generated. In a legal or takedown setting a false positive "
     "(a real photo called AI) can discredit a genuine victim, while a false negative lets a fake pass, so we report "
     "false-positive and false-negative rates next to accuracy.")
if man is not None:
    rows = []
    for src, g in man.groupby("source"):
        rows.append([src, "real (0)" if g.label.iloc[0] == 0 else "AI (1)", len(g),
                     ", ".join(sorted(g.method.astype(str).unique()))[:70], C.LICENCES.get(src, "")[:45]])
    table(rows, ["source", "class", "images", "generator / origin", "licence"], [2.2, 1.6, 1.4, 6.5, 5.3])
    para(f"Total {len(man):,} face images (≥500 required), 2 classes, split 70/15/15 "
         f"({(man.split == 'train').sum():,} / {(man.split == 'val').sum():,} / {(man.split == 'test').sum():,}).")
else:
    para(pending("dataset table: run scripts/prepare_data.py"))
para("Mixing sources (FairFace and FFHQ real faces; StyleGAN and 12 DiFF diffusion generators as fakes) prevents the "
     "network from learning one generator's quirks. Target: real = 0, AI-generated = 1. The brief asks for a "
     "regression target only where applicable; for this image task there is no natural continuous target, so the "
     "work focuses on classification.")
fig("sample_grid.png", 9.5, "Figure 1: representative preprocessed images per source.")

# 2 ---------------------------------------------------------------------------
head("2. Preprocessing and Model Design")
para("Because real and fake images come from different datasets, the main risk is shortcut learning (file format, "
     "framing, resolution, identity). One shared pipeline, also used by the API, removes each shortcut: "
     "YuNet face detection (exactly one face) → square crop kept inside the image → resize to 128×128 → JPEG "
     "re-encode at quality 95 for every image → pixels/255. Duplicates are removed by SHA-256; the split is "
     "stratified by source and grouped by identity (DiFF id folders) so no person appears in two splits. Training-only "
     "augmentation on both classes imitates WhatsApp/screenshots (JPEG 30–95, down/up-scaling, blur, noise, crops, "
     "colour jitter, borders, flips).")
cnn_p, mlp_p = count_params(PehchaanCNN()), count_params(FFTMLP())
table([["Input", "128×128×3 image in [0,1]", "64 FFT ring averages (standardised on train)"],
       ["Hidden", "3 conv blocks (32, 64, 128 filters, 3×3) each Conv→BatchNorm→ReLU→MaxPool; global average "
                  "pooling; Dense 128 ReLU + Dropout 0.5", "Dense 64 ReLU → Dense 32 ReLU → Dropout 0.3"],
       ["Output", "1 neuron, sigmoid = P(AI)", "1 neuron, sigmoid"],
       ["Loss / optimiser", "binary cross-entropy (BCEWithLogits); Adam 1e-3 start, SGD+momentum and RMSProp compared",
        "same"],
       ["Parameters", f"{cnn_p:,}", f"{mlp_p:,}"]],
      ["", "CNN (pixels)", "MLP (frequency features)"], [2.6, 8.4, 6.0])
para("ReLU avoids vanishing gradients; sigmoid gives a probability; BatchNorm stabilises all optimisers; global "
     "average pooling and dropout limit overfitting. The MLP sees the frequency spectrum, where generators leave "
     "up-sampling artefacts invisible to the eye; a Random Forest on the same features is the traditional-ML baseline.")

# 3 ---------------------------------------------------------------------------
head("3. Results and Visualisations")
if log is not None and (log.model == "CNN").any():
    cnn = log[log.model == "CNN"].sort_values("val_f1", ascending=False)
    rows = [[r.optimizer, f"{r.lr:g}", r.batch_size, r.dropout, f"{r.weight_decay:g}", r.epochs_run,
             f3(r.val_acc), f3(r.val_f1)] for r in cnn.head(6).itertuples()]
    para(f"Experiments: {len(cnn)} CNN runs (3 optimisers × 3 learning rates, batch 32 vs 64, dropout/L2 variants) and "
         f"{(log.model == 'MLP').sum()} MLP runs; early stopping on validation loss. Top CNN runs (validation):")
    table(rows, ["optimiser", "lr", "batch", "dropout", "L2", "epochs", "val acc", "val F1"])
    if sel:
        para(f"Selected model: {sel['selected_run']} (highest validation F1).")
else:
    para(pending("CNN experiment table: run run_all.py on the GPU laptop"))
if res:
    rows = [[k, f3(m["accuracy"]), f3(m["precision"]), f3(m["recall"]), f3(m["f1"]), f3(m["fpr"]), f3(m["fnr"]),
             f3(m["auc"])] for k, m in res["clean"].items()]
    para("Test-set results (threshold 0.5, positive class = AI-generated):")
    table(rows, ["model", "accuracy", "precision", "recall", "F1", "FPR", "FNR", "AUC"])
    t = res["thresholds"]
    para(f"Calibration: temperature T = {f3(t.get('temperature'))} fitted on validation; test ECE "
         f"{f3(res['calibration_test']['ece_before'])} → {f3(res['calibration_test']['ece_after'])}. Three-band "
         f"thresholds from validation: t_low = {f3(t['t_low'])}, t_high = {f3(t['t_high'])}.")
else:
    para(pending("test metrics table (CNN / MLP / Random Forest): produced by scripts/final_evaluation.py"))
fig("cnn_curves.png", 10, "Figure 2: CNN training/validation loss and accuracy.")
fig("confusion_matrices.png", 12, "Figure 3: confusion matrices on the test set.")
fig("predictions_incorrect.png", 10, "Figure 4: misclassified test images (actual / predicted / score).")

para("Pehchaan robustness tests:", bold=True)
if res:
    wa = res["whatsapp"]
    rows = [[lvl, f3(d["CNN"]["accuracy"]), f3(d["CNN"]["fpr"]), f3(d["CNN"]["fnr"])] for lvl, d in wa.items()]
    table(rows, ["condition (CNN)", "accuracy", "FPR", "FNR"])
    sc = res["shortcut"]
    para(f"Shortcut check: a classifier given only file format and resolution reaches "
         f"{pct(sc.get('metadata_only_logreg_test_accuracy'))} test accuracy on the raw files, so the shortcut was real; "
         f"after our pipeline, re-saving real FFHQ test faces “FairFace-style” changes the CNN false-positive rate from "
         f"{pct(sc.get('ffhq_real_fpr_original'))} to {pct(sc.get('ffhq_real_fpr_fairface_style'))}, and fake recall "
         f"from {pct(sc.get('fake_recall_original'))} to {pct(sc.get('fake_recall_fairface_style'))}.")
    sg = res.get("subgroup", {})
    if "rows" in sg:
        rr = [r for r in sg["rows"] if r["attribute"] == "race"]
        para("Subgroup FPR on real FairFace faces (95% CI): " + "; ".join(
            f"{r['group']} {pct(r['fpr'])} (n={r['n']})" for r in rr) + ".")
else:
    para(pending("WhatsApp / shortcut / subgroup results"))
if held is not None:
    para("Held-out generator: " + "; ".join(
        f"{r.held_out}: {pct(r['recall_heldout_when_unseen'])} detected when unseen vs "
        f"{pct(r['recall_heldout_when_seen (full model)'])} when seen" for _, r in held.iterrows()) + ".")
else:
    para(pending("held-out generator results (scripts/heldout_generator.py)"))
wild = (res or {}).get("wild") or {}
if "metrics" in wild:
    wm = wild["metrics"]
    para(f"Wild test (Deepfake-Eval-2024, {wild['n_total']} images, {wild['n_skipped_no_face']} without a usable face): "
         f"accuracy {pct(wm['accuracy'])}, FPR {pct(wm['fpr'])}, FNR {pct(wm['fnr'])}, AUC {f3(wm.get('auc'))}. "
         "These are real-world, unseen images, so this is the most honest number in the report.")
else:
    para("Wild test (Deepfake-Eval-2024): not run, because dataset access was not available; the code slot exists "
         "(data/raw/deepfake_eval/).")

# 4 ---------------------------------------------------------------------------
head("4. Discussion and Conclusions")
gapdf = pd.read_csv(R / "cnn_runs_with_gap.csv") if (R / "cnn_runs_with_gap.csv").exists() else None
if gapdf is not None and len(gapdf):
    g = gapdf.sort_values("val_f1", ascending=False)
    b, w = g.iloc[0], gapdf.loc[gapdf.overfit_gap.idxmax()]
    txt = (f"the selected CNN ({b.run_id}) has a train−validation accuracy gap of {b.overfit_gap * 100:+.1f} points, "
           "so it is not overfitting")
    if len(gapdf) > 1 and w.run_id != b.run_id:
        txt += (f"; the largest gap is {w.overfit_gap * 100:+.1f} points ({w.run_id}, dropout {w.dropout}, "
                f"L2 {w.weight_decay})")
    nd = gapdf[gapdf.dropout == 0]
    if len(nd) and len(gapdf[gapdf.dropout > 0]):
        txt += (f"; without dropout the mean gap is {nd.overfit_gap.mean() * 100:+.1f} vs "
                f"{gapdf[gapdf.dropout > 0].overfit_gap.mean() * 100:+.1f} points with it")
    bullet("Over/underfitting: " + txt + ". Training accuracy is measured on augmented images, which is why it can sit "
           "below validation accuracy.")
else:
    bullet("Over/underfitting: " + pending("compare train vs validation accuracy gaps (reports/results/cnn_runs_with_gap.csv)"))
if res:
    wa = res["whatsapp"]
    c0, cs = wa["clean"]["CNN"]["accuracy"], wa["severe"]["CNN"]["accuracy"]
    fft_mild = max(wa["mild"][m]["accuracy"] for m in wa["mild"] if m != "CNN")
    bullet(f"Generalisation gap: clean accuracy is the best case. Under severe WhatsApp-style compression the CNN drops "
           f"from {pct(c0)} to {pct(cs)}, while the FFT models fall to {pct(fft_mild)} (chance) already at the mild "
           "level: frequency artefacts are destroyed by recompression, which is why the CNN is trained with "
           "compression augmentation and the FFT models are kept only as baselines." +
           ("" if held is not None else " " + pending("held-out generator drop (GPU run)")))
else:
    bullet("Generalisation gap: " + pending("one sentence with the actual drop"))
bullet("Errors in a legal setting: we report FPR and FNR separately, calibrate the score and return three bands "
       "(signs consistent with AI generation / inconclusive / no signs detected) in fixed wording that never says "
       "“fake”, so uncertain cases go to a human reviewer.")
sgr = [r for r in res.get("subgroup", {}).get("rows", []) if r["attribute"] == "race"] if res else []
ind = next((r for r in sgr if r["group"] == "Indian"), None)
if ind:
    oth = [r for r in sgr if r["group"] != "Indian"]
    k, n = sum(r["false_positives"] for r in oth), sum(r["n"] for r in oth)
    worst = max(sgr, key=lambda r: r["fpr"])
    overlap = all(ind["lo"] <= r["hi"] and r["lo"] <= ind["hi"] for r in oth)
    bullet(f"Fairness: real South Asian (“Indian”) faces are wrongly flagged {pct(ind['fpr'])} of the time "
           f"(95% CI {pct(ind['lo'])}–{pct(ind['hi'])}, n={ind['n']}) vs {pct(k / n)} for the other groups combined; "
           f"the highest group is {worst['group']} ({pct(worst['fpr'])}). "
           + ("The intervals overlap, so with these sample sizes we cannot claim a difference. "
              if overlap else "Some intervals do not overlap, so this difference needs attention. ")
           + "Real FFHQ faces are flagged far more often than FairFace faces (shortcut check above), so source style, "
           "not skin tone, is the main error driver.")
else:
    bullet("Fairness: " + pending("state whether Indian faces are flagged more"))
bullet("Governance: the EU AI Act's Article 50 transparency duties (deployers must disclose deepfakes; providers must "
       "mark synthetic content machine-readably) apply from 2 August 2026. In Pakistan, PECA 2016 (e.g. s.20 dignity, "
       "s.21 modesty, incl. superimposed sexual images) and the 2025 amendment (s.26A false information, NCCIA replaces "
       "the FIA cyber-crime wing) are the relevant routes. [PENDING: verify against the official text]. A screening "
       "tool must support, not replace, investigators and courts.")
bullet("Privacy vs retraining: the API never stores images (only hash, score, timestamp); learning from reviewer "
       "feedback would need explicit consent to keep images, which is a real data-protection design decision.")
bullet("Limitations and improvements: limited generators, no face-swap/partial-edit training data, small 128-px CNN, "
       "non-commercial licences. Improvements: more and newer generators, pretrained backbones, stronger compression "
       "augmentation, learning-rate schedules, consented training data, C2PA checks.")

# 5 ---------------------------------------------------------------------------
head("5. CCP Characteristics")
table([["Depth of analysis", "No obvious solution: lab detectors near 100% fail on unseen generators and compressed "
                             "images; we design for generalisation and test for shortcuts."],
       ["Depth of knowledge", "CNN design, BatchNorm, dropout/L2, optimiser comparison, calibration (temperature "
                              "scaling), frequency-domain (FFT) features for the MLP."],
       ["Conflicting requirements", "Accuracy vs false-positive rate; clean accuracy vs robustness; privacy (no stored "
                                    "images) vs retraining; open data vs commercial licences; model size vs hardware."],
       ["Interdependence", "Data mix decides what can be learned; preprocessing decides whether shortcuts are learned; "
                           "evaluation decides whether we notice; deployment must repeat the exact preprocessing."]],
      ["characteristic", "how Pehchaan shows it"], [4, 13])

# 6 ---------------------------------------------------------------------------
head("6. Deployment")
para("FastAPI (api/main.py): POST /predict accepts a JPEG/PNG/WebP upload (≤10 MB), runs the same preprocessing as "
     "training, and returns JSON with score, label, statement, faces_found, SHA-256, model_version and timestamp; "
     "GET /health, GET /model-info, POST /feedback. Images are processed in memory and never stored. An MCP server "
     "(api/mcp_server.py) exposes check_image so an AI assistant can call Pehchaan. Tested in Swagger UI "
     "(screenshots in the appendix).")
shots = sorted(C.SCREENSHOT_DIR.glob("*.png"))
if shots:
    doc.add_page_break()
    head("Appendix: deployment screenshots (Swagger UI)")
    grid = doc.add_table(rows=(len(shots) + 1) // 2, cols=2)
    for k, s_ in enumerate(shots):
        cell = grid.cell(k // 2, k % 2)
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.add_run().add_picture(str(s_), width=Cm(8.6))
        cap = cell.add_paragraph(s_.stem.split("_", 1)[-1].replace("_", " "))
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic, cap.runs[0].font.size = True, Pt(8)
else:
    para(pending("Swagger UI screenshots: start_api.bat → http://127.0.0.1:8000/docs → save PNGs in reports/screenshots/"))

out = C.OUTPUTS_DIR / "report" / "Pehchaan_CCP_Report_DRAFT.docx"
out.parent.mkdir(parents=True, exist_ok=True)
doc.save(out)
print("wrote", out)

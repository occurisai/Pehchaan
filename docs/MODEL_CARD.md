# Model card: pehchaan-face-cnn-0.1

| | |
|---|---|
| **Model** | `PehchaanCNN`: 3 conv blocks (32/64/128, BatchNorm, ReLU, MaxPool) → global average pooling → Dense 128 (ReLU, Dropout 0.5) → 1 sigmoid output. 110,113 trainable parameters. Input 128×128 RGB face crop in [0,1]. |
| **Output** | Calibrated P(AI-generated) (temperature scaling fitted on validation) + three-band label in fixed wording + SHA-256 of the file + model version + timestamp (Asia/Karachi). |
| **Version** | `pehchaan-face-cnn-0.1` (GPU grid). A CPU preview `pehchaan-face-cnn-0.1-preview` exists for demos only. |
| **Authors** | Kashaf Fatima, Rizwan Saleem, Muntaha Jabbar (BSCS-8, Bahria University Karachi), CSC-449 CCP, Dec 2026 |

## Intended use
* **Screening aid** for people who handle suspected deepfake images: cybercrime investigators, digital-rights caseworkers, platform trust & safety, lawyers. The output tells a human reviewer where to look; it is **never** a verdict or sole evidence.
* Input: a photo containing **one clearly visible, roughly frontal face**.

## Out of scope / must not be used for
* Proving that an image is fake or authentic, or automated takedown without human review.
* Face recognition / identification (FFHQ terms forbid it), surveillance, profiling.
* Commercial use (training data is non-commercial, see below).
* Face swaps / partial edits in video, non-face images, multiple faces (only the largest face is scored).

## Training data
| Source | Class | Images (final subset) | Licence |
|---|---|---|---|
| FairFace (padding 0.25), race-balanced, ≥600 "Indian" | real | 2,496 | CC BY 4.0; photos under Flickr licences |
| FFHQ (real half of *140k Real and Fake Faces*) | real | 2,500 | CC BY-NC-SA 4.0 (non-commercial) |
| StyleGAN (fake half of *140k*) | AI | 2,498 | treat as non-commercial |
| DiFF val parts: 13 diffusion generators (~200 each) | AI | 2,498 | no licence stated → research only |

Split 70/15/15, stratified by source and grouped by identity (DiFF `id_XXXX`); exact split in `data/splits.csv`; every image listed in `data/manifest.csv` with hash, source, generator and licence.

## Preprocessing (identical in training and the API)
EXIF-orientation fix and metadata stripped by decoding → YuNet face detection (exactly one face for training; largest face in the API) → square crop (face × 1.3) kept inside the image → 128×128 (INTER_AREA) → JPEG q95 re-encode → /255. Training-only augmentation on both classes: JPEG 30–95, down/up-scaling, blur, noise, small crops, colour jitter, screenshot borders, flips.

## Evaluation (numbers: `reports/results/RESULTS_SUMMARY.md`; never copy numbers by hand)
* Clean test set: accuracy, precision, recall, F1, **FPR, FNR**, ROC-AUC for CNN, FFT-MLP and Random Forest.
* Calibration: reliability diagram + ECE before/after temperature scaling.
* Robustness: simulated WhatsApp compression (3 levels); held-out generator (StyleGAN and each DiFF category removed from training).
* Shortcut check: per-source error rates; "FairFace-style" re-saving; metadata-only classifier.
* Fairness: false-positive rate on real FairFace faces per race group and gender with 95% Wilson intervals.
* Wild test (Deepfake-Eval-2024): **not run** (no access).

## Known limitations
* Trained on fully generated faces and some face-swap/edit methods from one dataset (DiFF); **unseen generators** (newer diffusion models) and **real-world deepfakes** are harder (see the held-out generator test).
* Heavy compression, very small faces, profile views, occlusion and filters reduce reliability.
* Subgroup estimates use ~50 images per race group in the test split, so confidence intervals are wide.
* 128-px input discards fine high-frequency detail that larger models could use.

## Ethics, privacy and governance
* The API processes uploads **in memory only**; it returns hash, score and timestamp and stores nothing. The `/feedback` endpoint records hash + score + reviewer verdict, **never the image**. Retraining from feedback would need explicit consent to retain images.
* Fixed wording never says "fake": *Signs consistent with AI generation were detected. This is a screening result, not proof.* / *The result is inconclusive. Human review is recommended.* / *No signs of AI generation were detected by this model. This does not prove the image is authentic.*
* Relevant law to discuss: EU AI Act Art. 50 (deepfake disclosure, applicable since 2 Aug 2026); Pakistan PECA 2016 (ss. 20, 21) and the PECA (Amendment) Act 2025 (s. 26A, NCCIA). Verify against official text before citing.
* Non-commercial research prototype. A commercial version needs licensed or consented training data.

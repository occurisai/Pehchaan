# Pehchaan results summary (generated from reports/results)

## Data split (images)

| source   |   label |   test |   train |   val |
|:---------|--------:|-------:|--------:|------:|
| diff     |       1 |    357 |    1764 |   377 |
| fairface |       0 |    374 |    1748 |   374 |
| ffhq     |       0 |    375 |    1750 |   375 |
| stylegan |       1 |    374 |    1749 |   375 |

## Images dropped during preprocessing

| source   |   duplicate_raw |   multiple_faces |   no_face |   unreadable |
|:---------|----------------:|-----------------:|----------:|-------------:|
| diff     |              91 |                0 |        39 |           61 |
| fairface |               0 |                2 |       270 |            0 |
| ffhq     |               0 |                7 |         0 |            0 |
| stylegan |               0 |                1 |         0 |            0 |

## CNN experiments (validation)

| run_id                          | optimizer   |    lr |   batch_size |   dropout |   weight_decay |   epochs_run |   best_epoch |   val_loss |   val_acc |   val_f1 |   val_auc |   train_acc_at_best |
|:--------------------------------|:------------|------:|-------------:|----------:|---------------:|-------------:|-------------:|-----------:|----------:|---------:|----------:|--------------------:|
| cnn_adam_lr0.001_bs64_do0.5_wd0 | adam        | 0.001 |           64 |       0.5 |              0 |           12 |           10 |     0.5179 |    0.7348 |   0.7491 |    0.8195 |              0.7157 |

Selected CNN: `cnn_adam_lr0.001_bs64_do0.5_wd0`

## Test metrics (threshold 0.5)

| model               |   accuracy |   precision |   recall |    f1 |   fpr |   fnr |   auc |
|:--------------------|-----------:|------------:|---------:|------:|------:|------:|------:|
| CNN                 |      0.751 |       0.722 |    0.806 | 0.761 | 0.303 | 0.194 | 0.826 |
| MLP (FFT)           |      0.684 |       0.62  |    0.936 | 0.746 | 0.561 | 0.064 | 0.763 |
| Random Forest (FFT) |      0.7   |       0.641 |    0.892 | 0.746 | 0.487 | 0.108 | 0.781 |

Temperature T = 0.653; t_low = 0.291, t_high = 0.773 (FPR<=5% / FNR<=5% on validation).

Calibration (test ECE): before 0.069, after 0.022

### Bands (CNN, test)

```
{
 "signs_consistent_with_ai_generation": {
  "share": 0.14662162162162162,
  "n": 217,
  "share_ai_in_band": 0.8709677419354839
 },
 "inconclusive": {
  "share": 0.5824324324324325,
  "n": 862,
  "share_ai_in_band": 0.5881670533642691
 },
 "no_signs_detected": {
  "share": 0.27094594594594595,
  "n": 401,
  "share_ai_in_band": 0.08728179551122195
 },
 "accuracy_in_confident_bands": 0.8980582524271845
}
```

## WhatsApp test (accuracy)

| condition   | CNN                        | MLP (FFT)                  | Random Forest (FFT)        |
|:------------|:---------------------------|:---------------------------|:---------------------------|
| clean       | 0.751 (FPR 0.30, FNR 0.19) | 0.684 (FPR 0.56, FNR 0.06) | 0.700 (FPR 0.49, FNR 0.11) |
| mild        | 0.749 (FPR 0.30, FNR 0.20) | 0.506 (FPR 0.00, FNR 1.00) | 0.506 (FPR 0.00, FNR 1.00) |
| moderate    | 0.740 (FPR 0.28, FNR 0.24) | 0.507 (FPR 0.00, FNR 1.00) | 0.507 (FPR 0.00, FNR 1.00) |
| severe      | 0.705 (FPR 0.23, FNR 0.36) | 0.507 (FPR 0.00, FNR 1.00) | 0.503 (FPR 0.01, FNR 1.00) |

## Per source (CNN, test)

| source   | method        | label   |   n |   flagged_as_ai_rate |   error_rate |
|:---------|:--------------|:--------|----:|---------------------:|-------------:|
| diff     | CoDiff        | AI      |  30 |                0.967 |        0.033 |
| diff     | CycleDiff     | AI      |  23 |                0.783 |        0.217 |
| diff     | DCFace        | AI      |  29 |                0.931 |        0.069 |
| diff     | DiffFace      | AI      |  31 |                0.903 |        0.097 |
| diff     | DreamBooth    | AI      |  34 |                0.912 |        0.088 |
| diff     | FreeDoM_I     | AI      |  34 |                0.941 |        0.059 |
| diff     | FreeDoM_T     | AI      |  27 |                0.815 |        0.185 |
| diff     | HPS           | AI      |  31 |                0.71  |        0.29  |
| diff     | Imagic        | AI      |  24 |                1     |        0     |
| diff     | LoRA          | AI      |  10 |                0.7   |        0.3   |
| diff     | Midjourney    | AI      |  26 |                0.615 |        0.385 |
| diff     | SDXL          | AI      |  30 |                0.8   |        0.2   |
| diff     | SDXL_Refiner  | AI      |  28 |                0.821 |        0.179 |
| fairface | flickr        | real    | 374 |                0.053 |        0.053 |
| ffhq     | ffhq_via_140k | real    | 375 |                0.552 |        0.552 |
| stylegan | StyleGAN      | AI      | 374 |                0.765 |        0.235 |

## Shortcut check

```
{
 "ffhq_real_fpr_original": 0.552,
 "ffhq_real_fpr_fairface_style": 0.464,
 "fake_recall_original": 0.8057455540355677,
 "fake_recall_fairface_style": 0.7086183310533516,
 "metadata_only_logreg_test_accuracy": 0.7277027027027027,
 "note": "Accuracy of a classifier that sees ONLY the original file format and resolution. High = the raw data carries a strong shortcut, which our pipeline removes."
}
```

## Subgroup FPR (real FairFace, CNN)

| attribute   | group           |   n |   false_positives |   fpr |    lo |    hi |
|:------------|:----------------|----:|------------------:|------:|------:|------:|
| race        | Black           |  48 |                 1 | 0.021 | 0.004 | 0.109 |
| race        | East Asian      |  48 |                 3 | 0.062 | 0.021 | 0.168 |
| race        | Indian          |  77 |                 5 | 0.065 | 0.028 | 0.143 |
| race        | Latino_Hispanic |  51 |                 2 | 0.039 | 0.011 | 0.132 |
| race        | Middle Eastern  |  43 |                 7 | 0.163 | 0.081 | 0.3   |
| race        | Southeast Asian |  55 |                 1 | 0.018 | 0.003 | 0.096 |
| race        | White           |  52 |                 1 | 0.019 | 0.003 | 0.101 |
| gender      | Female          | 183 |                11 | 0.06  | 0.034 | 0.104 |
| gender      | Male            | 191 |                 9 | 0.047 | 0.025 | 0.087 |

## Wild test

```
{
 "skipped": "Deepfake-Eval-2024 not available"
}
```

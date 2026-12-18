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

| run_id                              | optimizer   |     lr |   batch_size |   dropout |   weight_decay |   epochs_run |   best_epoch |   val_loss |   val_acc |   val_f1 |   val_auc |   train_acc_at_best |
|:------------------------------------|:------------|-------:|-------------:|----------:|---------------:|-------------:|-------------:|-----------:|----------:|---------:|----------:|--------------------:|
| cnn_sgd_lr0.01_bs64_do0.5_wd0       | sgd         | 0.01   |           64 |       0.5 |         0      |           27 |           22 |     0.487  |    0.7562 |   0.7842 |    0.8432 |              0.7246 |
| cnn_rmsprop_lr0.001_bs64_do0.5_wd0  | rmsprop     | 0.001  |           64 |       0.5 |         0      |           21 |           16 |     0.5051 |    0.7635 |   0.7788 |    0.8349 |              0.7356 |
| cnn_sgd_lr0.01_bs32_do0.5_wd0       | sgd         | 0.01   |           32 |       0.5 |         0      |           22 |           17 |     0.4996 |    0.7355 |   0.7714 |    0.8294 |              0.7167 |
| cnn_rmsprop_lr0.0001_bs64_do0.5_wd0 | rmsprop     | 0.0001 |           64 |       0.5 |         0      |           30 |           30 |     0.5044 |    0.7488 |   0.7689 |    0.8354 |              0.7311 |
| cnn_sgd_lr0.01_bs64_do0.5_wd0.0001  | sgd         | 0.01   |           64 |       0.5 |         0.0001 |           14 |            9 |     0.5245 |    0.7268 |   0.7678 |    0.8134 |              0.7032 |
| cnn_sgd_lr0.01_bs64_do0_wd0.0001    | sgd         | 0.01   |           64 |       0   |         0.0001 |           13 |            8 |     0.5179 |    0.7302 |   0.7576 |    0.8142 |              0.7075 |
| cnn_adam_lr0.001_bs64_do0.5_wd0     | adam        | 0.001  |           64 |       0.5 |         0      |           30 |           28 |     0.4664 |    0.7642 |   0.7569 |    0.8622 |              0.75   |
| cnn_adam_lr0.01_bs64_do0.5_wd0      | adam        | 0.01   |           64 |       0.5 |         0      |           13 |            8 |     0.532  |    0.7249 |   0.7561 |    0.7974 |              0.6849 |
| cnn_sgd_lr0.001_bs64_do0.5_wd0      | sgd         | 0.001  |           64 |       0.5 |         0      |           30 |           30 |     0.5278 |    0.7288 |   0.7541 |    0.8131 |              0.7099 |
| cnn_adam_lr0.0001_bs64_do0.5_wd0    | adam        | 0.0001 |           64 |       0.5 |         0      |           30 |           27 |     0.4976 |    0.7468 |   0.7532 |    0.8326 |              0.7264 |
| cnn_rmsprop_lr0.01_bs64_do0.5_wd0   | rmsprop     | 0.01   |           64 |       0.5 |         0      |           10 |            5 |     0.5785 |    0.6795 |   0.7415 |    0.7421 |              0.6614 |
| cnn_sgd_lr0.01_bs64_do0_wd0         | sgd         | 0.01   |           64 |       0   |         0      |           13 |            8 |     0.5155 |    0.7268 |   0.7368 |    0.8162 |              0.7106 |
| cnn_sgd_lr0.0001_bs64_do0.5_wd0     | sgd         | 0.0001 |           64 |       0.5 |         0      |           30 |           30 |     0.636  |    0.6309 |   0.6801 |    0.686  |              0.6227 |

## MLP experiments (validation)

| run_id                             | optimizer   |    lr |   batch_size |   dropout |   weight_decay |   epochs_run |   best_epoch |   val_loss |   val_acc |   val_f1 |   val_auc |   train_acc_at_best |
|:-----------------------------------|:------------|------:|-------------:|----------:|---------------:|-------------:|-------------:|-----------:|----------:|---------:|----------:|--------------------:|
| mlp_rmsprop_lr0.01_bs64_do0.3_wd0  | rmsprop     | 0.01  |           64 |       0.3 |              0 |           15 |            5 |     0.5524 |    0.6842 |   0.7505 |    0.7657 |              0.6995 |
| mlp_adam_lr0.01_bs64_do0.3_wd0     | adam        | 0.01  |           64 |       0.3 |              0 |           15 |            5 |     0.5614 |    0.6809 |   0.7459 |    0.7437 |              0.6952 |
| mlp_rmsprop_lr0.001_bs64_do0.3_wd0 | rmsprop     | 0.001 |           64 |       0.3 |              0 |           15 |            5 |     0.5479 |    0.6942 |   0.7411 |    0.758  |              0.7069 |
| mlp_sgd_lr0.01_bs64_do0.3_wd0      | sgd         | 0.01  |           64 |       0.3 |              0 |           24 |           14 |     0.546  |    0.6875 |   0.7405 |    0.7648 |              0.7133 |
| mlp_sgd_lr0.001_bs64_do0.3_wd0     | sgd         | 0.001 |           64 |       0.3 |              0 |          100 |          100 |     0.5467 |    0.6882 |   0.7353 |    0.7601 |              0.7164 |
| mlp_adam_lr0.001_bs64_do0.3_wd0    | adam        | 0.001 |           64 |       0.3 |              0 |           16 |            6 |     0.5468 |    0.6829 |   0.7338 |    0.7593 |              0.7087 |
| mlp_rmsprop_lr0.01_bs64_do0_wd0    | rmsprop     | 0.01  |           64 |       0   |              0 |           15 |            5 |     0.5544 |    0.6789 |   0.6854 |    0.7635 |              0.7046 |

Selected CNN: `cnn_sgd_lr0.01_bs64_do0.5_wd0`

## Test metrics (threshold 0.5)

| model               |   accuracy |   precision |   recall |    f1 |   fpr |   fnr |   auc |
|:--------------------|-----------:|------------:|---------:|------:|------:|------:|------:|
| CNN                 |      0.757 |       0.703 |    0.878 | 0.781 | 0.362 | 0.122 | 0.843 |
| MLP (FFT)           |      0.686 |       0.617 |    0.958 | 0.751 | 0.579 | 0.042 | 0.762 |
| Random Forest (FFT) |      0.699 |       0.642 |    0.885 | 0.744 | 0.482 | 0.115 | 0.78  |

Temperature T = 0.752; t_low = 0.411, t_high = 0.829 (FPR<=5% / FNR<=5% on validation).

Calibration (test ECE): before 0.043, after 0.038

### Bands (CNN, test)

```
{
 "signs_consistent_with_ai_generation": {
  "share": 0.17297297297297298,
  "n": 256,
  "share_ai_in_band": 0.87109375
 },
 "inconclusive": {
  "share": 0.5101351351351351,
  "n": 755,
  "share_ai_in_band": 0.6079470198675496
 },
 "no_signs_detected": {
  "share": 0.3168918918918919,
  "n": 469,
  "share_ai_in_band": 0.1044776119402985
 },
 "accuracy_in_confident_bands": 0.886896551724138
}
```

## WhatsApp test (accuracy)

| condition   | CNN                        | MLP (FFT)                  | Random Forest (FFT)        |
|:------------|:---------------------------|:---------------------------|:---------------------------|
| clean       | 0.757 (FPR 0.36, FNR 0.12) | 0.686 (FPR 0.58, FNR 0.04) | 0.699 (FPR 0.48, FNR 0.11) |
| mild        | 0.757 (FPR 0.32, FNR 0.16) | 0.505 (FPR 0.00, FNR 1.00) | 0.507 (FPR 0.00, FNR 1.00) |
| moderate    | 0.756 (FPR 0.28, FNR 0.21) | 0.507 (FPR 0.00, FNR 1.00) | 0.507 (FPR 0.00, FNR 1.00) |
| severe      | 0.718 (FPR 0.19, FNR 0.37) | 0.506 (FPR 0.00, FNR 1.00) | 0.503 (FPR 0.01, FNR 1.00) |

## Per source (CNN, test)

| source   | method        | label   |   n |   flagged_as_ai_rate |   error_rate |
|:---------|:--------------|:--------|----:|---------------------:|-------------:|
| diff     | CoDiff        | AI      |  30 |                0.967 |        0.033 |
| diff     | CycleDiff     | AI      |  23 |                0.826 |        0.174 |
| diff     | DCFace        | AI      |  29 |                0.897 |        0.103 |
| diff     | DiffFace      | AI      |  31 |                0.935 |        0.065 |
| diff     | DreamBooth    | AI      |  34 |                0.971 |        0.029 |
| diff     | FreeDoM_I     | AI      |  34 |                0.912 |        0.088 |
| diff     | FreeDoM_T     | AI      |  27 |                0.889 |        0.111 |
| diff     | HPS           | AI      |  31 |                0.774 |        0.226 |
| diff     | Imagic        | AI      |  24 |                1     |        0     |
| diff     | LoRA          | AI      |  10 |                0.9   |        0.1   |
| diff     | Midjourney    | AI      |  26 |                0.731 |        0.269 |
| diff     | SDXL          | AI      |  30 |                0.9   |        0.1   |
| diff     | SDXL_Refiner  | AI      |  28 |                0.893 |        0.107 |
| fairface | flickr        | real    | 374 |                0.061 |        0.061 |
| ffhq     | ffhq_via_140k | real    | 375 |                0.661 |        0.661 |
| stylegan | StyleGAN      | AI      | 374 |                0.864 |        0.136 |

## Shortcut check

```
{
 "ffhq_real_fpr_original": 0.6613333333333333,
 "ffhq_real_fpr_fairface_style": 0.43733333333333335,
 "fake_recall_original": 0.8782489740082079,
 "fake_recall_fairface_style": 0.7414500683994528,
 "metadata_only_logreg_test_accuracy": 0.7277027027027027,
 "note": "Accuracy of a classifier that sees ONLY the original file format and resolution. High = the raw data carries a strong shortcut, which our pipeline removes."
}
```

## Subgroup FPR (real FairFace, CNN)

| attribute   | group           |   n |   false_positives |   fpr |    lo |    hi |
|:------------|:----------------|----:|------------------:|------:|------:|------:|
| race        | Black           |  48 |                 0 | 0     | 0     | 0.074 |
| race        | East Asian      |  48 |                 3 | 0.062 | 0.021 | 0.168 |
| race        | Indian          |  77 |                 3 | 0.039 | 0.013 | 0.108 |
| race        | Latino_Hispanic |  51 |                 3 | 0.059 | 0.02  | 0.159 |
| race        | Middle Eastern  |  43 |                 5 | 0.116 | 0.051 | 0.245 |
| race        | Southeast Asian |  55 |                 6 | 0.109 | 0.051 | 0.218 |
| race        | White           |  52 |                 3 | 0.058 | 0.02  | 0.156 |
| gender      | Female          | 183 |                11 | 0.06  | 0.034 | 0.104 |
| gender      | Male            | 191 |                12 | 0.063 | 0.036 | 0.107 |

## Wild test

```
{
 "skipped": "Deepfake-Eval-2024 not available"
}
```

## Held-out generator

| held_out       |   n_heldout_test |   recall_heldout_when_unseen |   recall_heldout_when_seen (full model) |   recall_other_fakes |   fpr_real |
|:---------------|-----------------:|-----------------------------:|----------------------------------------:|---------------------:|-----------:|
| StyleGAN (GAN) |              374 |                        0.176 |                                   0.864 |                0.563 |      0.107 |
| DiFF FE        |               77 |                        0.532 |                                   0.935 |                0.728 |      0.294 |
| DiFF FS        |               60 |                        0.867 |                                   0.917 |                0.861 |      0.381 |
| DiFF I2I       |              106 |                        0.877 |                                   0.925 |                0.85  |      0.443 |
| DiFF T2I       |              114 |                        0.474 |                                   0.825 |                0.577 |      0.172 |

# data/ (not in git)

Nothing in this folder is committed (it's in `.gitignore`). Every teammate recreates it the same way.

## 1. Put the downloads in `data/downloads/` exactly as downloaded (don't unzip)

| File(s) | Dataset | Where it comes from |
|---|---|---|
| `fairface-img-margin025-trainval.zip` | FairFace images, padding 0.25 | https://github.com/joojs/fairface → "Images: Padding=0.25" |
| `fairface_label_train.csv`, `fairface_label_val.csv` | FairFace labels (race, gender, age) | same page → "Labels: Train, Validation" |
| `archive.zip` | 140k Real and Fake Faces (real half = FFHQ, fake half = StyleGAN) | https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces |
| `val-…-00N.zip`, `Midjourney-005.zip`, `SDXL_Refine-001.zip`, … | DiFF diffusion fakes (any subset of generators) | Google Drive link in https://github.com/xacheng1996/diff |
| _(optional)_ FFHQ thumbnails | real | https://github.com/NVlabs/ffhq-dataset (`thumbnails128x128`) → unzip into `data/raw/ffhq/` |
| _(optional)_ Deepfake-Eval-2024 images | wild test only | https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024 (gated) → `data/raw/deepfake_eval/{real,fake}/` |

## 2. Unpack: `python scripts/setup_data.py`
Standard library only. It recognises each zip by its contents and extracts a **seeded random subset**
(enough for the 10k-image experiment, far less disk than the full sets):

```
data/raw/
├── fairface/    train/*.jpg, val/*.jpg (9,000 train + 2,000 val sampled), fairface_label_{train,val}.csv
├── 140k/        real_vs_fake/real-vs-fake/{train,valid,test}/{real,fake}/*.jpg  (2,500 per folder)
├── diff/        <split>/<CATEGORY>/<METHOD>/id_XXXX/<file>   (600 per generator; id_XXXX = source identity)
├── ffhq/        (optional) FFHQ thumbnails; if present they replace the 140k real half
└── deepfake_eval/ (optional) evaluation only, never training
```
Processed zips are remembered in `data/raw/.extracted.json`. Delete an entry to re-extract.

## 3. Preprocess: `python scripts/prepare_data.py`
Writes
* `processed/<source>/<hash>.jpg`: 128×128 face crops, JPEG q95
* `manifest.csv`: one row per image: hashes, source, category, generator, label, race/gender/age (FairFace), identity group, licence, detector, original format/size, **split**
* `splits.csv`: the shared 70/15/15 split (stratified by source, grouped by identity)
* `processed_cache.npz`: all crops in one array (fast loading)
* `fft_features.npy`: cached FFT features

**Everyone must use the same `manifest.csv` / `splits.csv`.** Share the generated files rather than re-running with different settings.

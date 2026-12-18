# Deploying Pehchaan on Vercel (from GitHub)

This folder (`pehchaan-ccp/`) is a self-contained Vercel project:

| Path | What it is |
|---|---|
| `index.html` | Web page: upload a face image, see the score and verdict |
| `api/predict.py` | Serverless function. `POST /api/predict` (image bytes or form upload) returns the prediction JSON; `GET /api/predict` returns model info |
| `api/_pehchaan.py` | Same preprocessing as training (YuNet face crop, 128 px, JPEG q95) + the trained CNN re-implemented in NumPy |
| `model/` | Trained CNN weights (`cnn_weights.npz`, exported from `models/pehchaan-face-cnn-0.1.pt`), YuNet detector, calibration and thresholds |
| `requirements.txt` | numpy, opencv-python-headless, pillow (no PyTorch needed) |

Checked against the local FastAPI service: identical scores (real FairFace test image 0.2455, DiFF image 0.9724) and identical SHA-256 hashes.

## Deploy (about 3 minutes)

1. Make sure the branch with this folder is merged into `main` (or pick that branch in step 4).
2. Go to <https://vercel.com/new> and sign in with GitHub.
3. **Import** the repository `occurisai/Pehchaan` (grant Vercel access to it if asked).
4. In **Configure Project**:
   - **Root Directory:** click *Edit* and choose `pehchaan-ccp`  ← important
   - **Framework Preset:** `Other`
   - Leave build and output settings empty.
5. Click **Deploy**. When it finishes, open the `https://….vercel.app` link.

## Test it

- Open the link, upload a face photo, click **Check this image**.
- Or from a terminal: `curl -X POST -F "file=@face.jpg" https://<your-link>/api/predict`
- `https://<your-link>/api/predict` in a browser shows the model info.

Limits: request body up to 4.5 MB (the page shrinks larger photos automatically). Output is a screening aid, not proof.

## Run locally (optional)

`python test_local.py 8765` then open http://127.0.0.1:8765 (needs `pip install -r requirements.txt`).

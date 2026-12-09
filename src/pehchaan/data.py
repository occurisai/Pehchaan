"""Dataset building (raw -> face crops -> manifest -> split) and PyTorch datasets."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from . import config as C
from .preprocess import FaceDetector, preprocess_for_training, encode_jpeg
from .sources import load_all, inventory
from .utils import sha256_file, sha256_bytes, save_json

log = logging.getLogger(__name__)

MANIFEST_COLUMNS = ["file", "sha256_processed", "sha256_raw", "source", "category", "method",
                    "label", "race", "gender", "age", "group_id", "licence", "detector",
                    "faces_found", "orig_w", "orig_h", "orig_format", "raw_path", "split"]


# ----------------------------------------------------------------------------
# Sampling plans
# ----------------------------------------------------------------------------
def _fairface_quota(n: int) -> dict[str, int]:
    indian = max(C.FAIRFACE_MIN_INDIAN, n // 7)
    rest = (n - indian) // 6
    q = {r: rest for r in C.FAIRFACE_RACES}
    q["Indian"] = indian
    return q


def _even_quota(keys: list[str], n: int) -> dict[str, int]:
    base, extra = divmod(n, max(1, len(keys)))
    return {k: base + (1 if i < extra else 0) for i, k in enumerate(sorted(keys))}


def _take_by(df: pd.DataFrame, col: str, quota: dict[str, int], rng: np.random.Generator) -> pd.DataFrame:
    """Take quota[k] rows for each value k of df[col]; leftover quota is
    redistributed to the other values so the total is met when possible."""
    parts, short = [], 0
    pools = {k: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))) for k, g in df.groupby(col)}
    taken = {}
    for k, want in quota.items():
        g = pools.get(k, df.iloc[:0])
        got = g.iloc[:want]
        taken[k] = len(got)
        short += want - len(got)
        parts.append(got)
    if short > 0:  # redistribute
        rest = pd.concat([pools[k].iloc[taken.get(k, 0):] for k in pools], ignore_index=False)
        parts.append(rest.sample(n=min(short, len(rest)), random_state=int(rng.integers(1 << 31))))
    return pd.concat(parts) if parts else df.iloc[:0]


def candidate_pool(raw: pd.DataFrame, targets: dict[str, int], oversample: float,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Pick more candidates than needed (face detection drops some)."""
    pools = []
    for src, n in targets.items():
        sub = raw[raw.source == src]
        if sub.empty:
            continue
        want = int(np.ceil(n * oversample))
        if src == "fairface" and sub["race"].notna().any():
            q = {k: int(np.ceil(v * oversample)) for k, v in _fairface_quota(n).items()}
            pools.append(_take_by(sub, "race", q, rng))
        elif src == "diff":
            pools.append(_take_by(sub, "method", _even_quota(sub["method"].unique().tolist(), want), rng))
        else:
            pools.append(sub.sample(n=min(want, len(sub)), random_state=int(rng.integers(1 << 31))))
    return pd.concat(pools, ignore_index=True) if pools else raw.iloc[:0]


# ----------------------------------------------------------------------------
# Split
# ----------------------------------------------------------------------------
def group_split(df: pd.DataFrame, fractions=C.SPLIT_FRACTIONS, seed: int = C.SEED,
                strata: str = "source") -> pd.Series:
    """70/15/15 split, stratified by `strata`, with every group_id kept in a
    single split (no identity leakage). Greedy assignment over shuffled groups."""
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    cut1, cut2 = fractions[0], fractions[0] + fractions[1]
    for _, sub in df.groupby(strata):
        sizes = sub.groupby("group_id").size()
        order = sizes.index.to_numpy()[rng.permutation(len(sizes))]
        total, cum = len(sub), 0
        assign = {}
        for g in order:
            frac = cum / total
            assign[g] = "train" if frac < cut1 else ("val" if frac < cut2 else "test")
            cum += sizes[g]
        split.loc[sub.index] = sub["group_id"].map(assign)
    return split


def check_no_group_leak(df: pd.DataFrame) -> None:
    per_group = df.groupby("group_id")["split"].nunique()
    leaked = per_group[per_group > 1]
    assert leaked.empty, f"{len(leaked)} groups appear in more than one split: {leaked.index[:5].tolist()}"


def _rel(p: str) -> str:
    try:
        return Path(p).resolve().relative_to(C.ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------
def build_dataset(detector: FaceDetector | None = None, targets: dict[str, int] | None = None,
                  oversample: float = 1.5, seed: int = C.SEED, raw_dir: Path = C.RAW_DIR,
                  out_dir: Path = C.PROCESSED_DIR, balance_classes: bool = True) -> pd.DataFrame:
    """raw folders -> face crops (data/processed) + manifest.csv + splits.csv + cache."""
    C.ensure_dirs()
    targets = dict(targets or C.TARGET_PER_SOURCE)
    detector = detector or FaceDetector("auto")
    rng = np.random.default_rng(seed)

    raw = load_all(raw_dir)
    if raw.empty:
        raise FileNotFoundError(f"No datasets found under {raw_dir}. Run scripts/setup_data.py first.")
    inv = inventory(raw)
    save_json(inv, C.RESULTS_DIR / "raw_inventory.json")
    log.info("Raw inventory: %s", inv.get("by_source"))
    missing = [s for s in targets if s not in inv.get("by_source", {})]
    if missing:
        log.warning("Sources missing: %s. Continuing without them.", missing)
        for s in missing:
            targets.pop(s)

    pool = candidate_pool(raw, targets, oversample, rng)
    rows, crops, drops = [], [], []
    seen_raw, seen_proc = set(), set()
    for rec in tqdm(pool.itertuples(index=False), total=len(pool), desc="face crop", mininterval=5):
        raw_sha = sha256_file(rec.path)
        if raw_sha in seen_raw:
            drops.append((rec.source, "duplicate_raw")); continue
        seen_raw.add(raw_sha)
        crop, info = preprocess_for_training(rec.path, detector)
        if crop is None:
            drops.append((rec.source, info.get("reason", "unknown"))); continue
        jpg = encode_jpeg(crop)      # crop is already JPEG-roundtripped; store at the same quality
        psha = sha256_bytes(crop.tobytes())
        if psha in seen_proc:
            drops.append((rec.source, "duplicate_processed")); continue
        seen_proc.add(psha)
        rows.append({**rec._asdict(), "sha256_raw": raw_sha, "sha256_processed": psha,
                     "detector": info["detector"], "faces_found": info["faces_found"],
                     "orig_w": info["orig_w"], "orig_h": info["orig_h"],
                     "orig_format": info.get("orig_format", ""), "jpg_bytes": jpg})
        crops.append(crop)
    kept = pd.DataFrame(rows)
    drop_df = pd.DataFrame(drops, columns=["source", "reason"])
    drop_summary = (drop_df.groupby(["source", "reason"]).size().unstack(fill_value=0)
                    if len(drop_df) else pd.DataFrame())
    drop_summary.to_csv(C.RESULTS_DIR / "preprocess_drops.csv")
    log.info("Dropped during preprocessing:\n%s", drop_summary)

    # ---- final balanced selection per source --------------------------------
    kept["cache_idx"] = np.arange(len(kept))
    final = []
    for src, n in targets.items():
        sub = kept[kept.source == src]
        if src == "fairface" and sub["race"].notna().any():
            sel = _take_by(sub, "race", _fairface_quota(min(n, len(sub))), rng)
        elif src == "diff":
            sel = _take_by(sub, "method", _even_quota(sub["method"].unique().tolist(), min(n, len(sub))), rng)
        else:
            sel = sub.sample(n=min(n, len(sub)), random_state=int(rng.integers(1 << 31)))
        if len(sel) < n:
            log.warning("%s: only %d usable images (target %d).", src, len(sel), n)
        final.append(sel)
    df = pd.concat(final, ignore_index=True)

    if balance_classes:   # keep the classes at ~50/50
        n_real, n_ai = (df.label == C.LABEL_REAL).sum(), (df.label == C.LABEL_AI).sum()
        m = min(n_real, n_ai)
        parts = []
        for lab, n_lab in ((C.LABEL_REAL, n_real), (C.LABEL_AI, n_ai)):
            sub = df[df.label == lab]
            if n_lab > m:   # downsample proportionally per source
                sub = pd.concat([g.sample(n=int(round(len(g) * m / n_lab)), random_state=seed)
                                 for _, g in sub.groupby("source")])
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True)

    df["split"] = group_split(df, seed=seed)
    check_no_group_leak(df)

    # ---- write files ----------------------------------------------------------
    files = []
    for rec in df.itertuples(index=False):
        rel = Path(rec.source) / f"{rec.sha256_processed[:20]}.jpg"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_bytes(rec.jpg_bytes)
        files.append(rel.as_posix())
    df["file"] = files
    df["raw_path"] = df["path"].map(lambda p: _rel(p))
    images = np.stack([crops[i] for i in df["cache_idx"]]).astype(np.uint8)
    df = df[MANIFEST_COLUMNS]
    df.to_csv(C.MANIFEST_PATH, index=False)
    df[["file", "split"]].to_csv(C.SPLITS_PATH, index=False)
    np.savez_compressed(C.CACHE_PATH, images=images, files=np.array(files))
    summary = df.groupby(["split", "source", "label"]).size().unstack("split", fill_value=0)
    summary.to_csv(C.RESULTS_DIR / "split_summary.csv")
    save_json({"detector": detector.method, "img_size": C.IMG_SIZE, "jpeg_quality": C.JPEG_QUALITY,
               "face_margin": C.FACE_MARGIN, "detect_pad": C.DETECT_PAD},
              C.PREPROCESS_INFO_PATH)
    log.info("Manifest: %d images. Split summary:\n%s", len(df), summary)
    return df


# ----------------------------------------------------------------------------
# Loading for training
# ----------------------------------------------------------------------------
def load_manifest() -> pd.DataFrame:
    return pd.read_csv(C.MANIFEST_PATH)


def load_images(manifest: pd.DataFrame) -> np.ndarray:
    """All crops as uint8 (N,128,128,3), in manifest order (uses the cache)."""
    if C.CACHE_PATH.exists():
        z = np.load(C.CACHE_PATH, allow_pickle=False)
        index = {f: i for i, f in enumerate(z["files"])}
        if all(f in index for f in manifest["file"]):
            imgs = z["images"]
            return imgs[[index[f] for f in manifest["file"]]]
    imgs = np.stack([np.asarray(Image.open(C.PROCESSED_DIR / f).convert("RGB"))
                     for f in tqdm(manifest["file"], desc="loading crops", mininterval=5)])
    if len(manifest) == len(pd.read_csv(C.MANIFEST_PATH)):   # full manifest -> write the cache once
        np.savez(C.CACHE_PATH, images=imgs, files=manifest["file"].to_numpy().astype(str))
    return imgs


class FaceDataset:
    """PyTorch-style dataset over in-memory uint8 crops."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images, self.labels, self.transform = images, labels.astype(np.float32), transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i):
        import torch
        img = self.images[i]
        if self.transform is not None:
            img = self.transform(img)
        x = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float().div_(255.0)
        return x, torch.tensor(self.labels[i])

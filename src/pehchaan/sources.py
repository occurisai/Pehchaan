"""Loaders for the raw datasets in data/raw/.

Each loader returns a DataFrame with the columns in RAW_COLUMNS. A missing or
empty folder never crashes: it logs a warning and returns an empty frame.

Expected layout (scripts/setup_data.py creates it from the downloaded zips):

    data/raw/fairface/      train/*.jpg, val/*.jpg, fairface_label_{train,val}.csv
    data/raw/ffhq/          (optional) FFHQ thumbnails, any nesting, *.png
    data/raw/140k/          .../{train,valid,test}/{real,fake}/*.jpg
    data/raw/diff/          .../<split>/<CATEGORY>/<METHOD>/id_XXXX/*.jpg
    data/raw/deepfake_eval/ (optional, evaluation only)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
RAW_COLUMNS = ["path", "source", "category", "method", "label", "race", "gender", "age",
               "group_id", "licence", "split_hint"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=RAW_COLUMNS)


def _images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_METHOD_LOOKUP = {_norm(m): (cat, m) for cat, ms in C.DIFF_METHODS.items() for m in ms}
_METHOD_LOOKUP.update({"sdxlrefiner": ("I2I", "SDXL_Refiner"), "sdxlrefine": ("I2I", "SDXL_Refiner"), "freedomt": ("T2I", "FreeDoM_T"),
                       "freedomi": ("I2I", "FreeDoM_I")})


# ----------------------------------------------------------------------------
def load_fairface(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    root = raw / "fairface"
    if not root.exists() or not any(root.rglob("*.jpg")):
        log.warning("FairFace not found in %s - skipping.", root)
        return _empty()
    csvs = {p.name.lower(): p for p in root.rglob("*.csv")}
    labels = []
    for name in ("fairface_label_train.csv", "fairface_label_val.csv"):
        if name in csvs:
            labels.append(pd.read_csv(csvs[name]))
    imgs = _images(root)
    # path relative to the folder that holds train/ and val/, e.g. "train/12.jpg"
    rel = {f"{p.parent.name}/{p.name}": p for p in imgs if p.parent.name in ("train", "val")}
    if labels:
        lab = pd.concat(labels, ignore_index=True)
        lab = lab[lab["file"].isin(rel)]
        df = pd.DataFrame({
            "path": lab["file"].map(lambda f: str(rel[f])),
            "race": lab["race"].values, "gender": lab["gender"].values, "age": lab["age"].values,
            "split_hint": lab["file"].str.split("/").str[0].values,
        })
    else:
        log.warning("FairFace label CSVs not found: race labels missing, the subgroup test "
                    "will be skipped. Download fairface_label_train.csv / _val.csv into %s", root)
        df = pd.DataFrame({"path": [str(p) for p in rel.values()],
                           "race": None, "gender": None, "age": None,
                           "split_hint": [p.parent.name for p in rel.values()]})
    df["source"], df["category"], df["method"] = "fairface", "real", "flickr"
    df["label"] = C.LABEL_REAL
    df["group_id"] = "fairface_" + df["path"].map(lambda p: f"{Path(p).parent.name}_{Path(p).stem}")
    df["licence"] = C.LICENCES["fairface"]
    return df[RAW_COLUMNS]


def _load_140k(raw: Path, which: str) -> pd.DataFrame:
    root = raw / "140k"
    if not root.exists():
        log.warning("140k Real and Fake Faces not found in %s - skipping.", root)
        return _empty()
    rows = []
    for d in root.rglob("*"):
        if d.is_dir() and d.name.lower() == which:
            split = d.parent.name.lower()
            for p in _images(d):
                rows.append((str(p), split, p.stem))
    if not rows:
        log.warning("No '%s' folders found under %s.", which, root)
        return _empty()
    df = pd.DataFrame(rows, columns=["path", "split_hint", "stem"])
    if which == "fake":
        df["source"], df["category"], df["method"], df["label"] = "stylegan", "GAN", "StyleGAN", C.LABEL_AI
        df["licence"] = C.LICENCES["stylegan"]
    else:
        df["source"], df["category"], df["method"], df["label"] = "ffhq", "real", "ffhq_via_140k", C.LABEL_REAL
        df["licence"] = C.LICENCES["ffhq"]
    df["group_id"] = df["source"] + "_" + df["split_hint"] + "_" + df["stem"]
    df["race"] = df["gender"] = df["age"] = None
    return df[RAW_COLUMNS]


def load_stylegan(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    return _load_140k(raw, "fake")


def load_ffhq(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    """Real FFHQ faces. Prefer the FFHQ thumbnails if present; otherwise use the
    real half of 140k (which is FFHQ resized to 256x256 JPEG)."""
    root = raw / "ffhq"
    imgs = _images(root) if root.exists() else []
    if imgs:
        df = pd.DataFrame({"path": [str(p) for p in imgs]})
        df["source"], df["category"], df["method"], df["label"] = "ffhq", "real", "ffhq_thumbnails", C.LABEL_REAL
        df["group_id"] = "ffhq_" + df["path"].map(lambda p: Path(p).stem)
        df["licence"] = C.LICENCES["ffhq"]
        df["race"] = df["gender"] = df["age"] = None
        df["split_hint"] = ""
        return df[RAW_COLUMNS]
    log.info("No FFHQ thumbnails in %s - using the real half of 140k (FFHQ) instead.", root)
    return _load_140k(raw, "real")


def load_diff(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    root = raw / "diff"
    imgs = _images(root) if root.exists() else []
    if not imgs:
        log.warning("DiFF not found in %s - skipping.", root)
        return _empty()
    rows, unknown = [], set()
    for p in imgs:
        parts = p.relative_to(root).parts[:-1]
        cat = method = None
        for part in parts:
            if _norm(part) in _METHOD_LOOKUP:
                cat, method = _METHOD_LOOKUP[_norm(part)]
        if method is None:
            unknown.add("/".join(parts[:3]))
            continue
        split = next((x.lower() for x in parts if x.lower() in ("train", "val", "test")), "")
        ident = next((x for x in parts if re.fullmatch(r"id_?\d+", x, flags=re.I)), None)
        # The identity is the source person. The same person appears across methods,
        # so the group must NOT include the method name.
        group = f"diff_{ident}" if ident else f"diff_{method}_{p.stem}"
        rows.append((str(p), cat, method, split, group))
    if unknown:
        log.warning("DiFF: could not recognise the method for folders: %s", sorted(unknown)[:10])
    df = pd.DataFrame(rows, columns=["path", "category", "method", "split_hint", "group_id"])
    df["source"], df["label"], df["licence"] = "diff", C.LABEL_AI, C.LICENCES["diff"]
    df["race"] = df["gender"] = df["age"] = None
    return df[RAW_COLUMNS]


def load_deepfake_eval(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    """Optional wild test set. Expects images under real/ and fake/ folders,
    or a CSV with columns (file|path|filename, label). Evaluation only."""
    root = raw / "deepfake_eval"
    imgs = _images(root) if root.exists() else []
    if not imgs:
        log.info("Deepfake-Eval-2024 not present - the wild test will be skipped.")
        return _empty()
    rows = []
    for p in imgs:
        names = [x.lower() for x in p.relative_to(root).parts[:-1]]
        lab = C.LABEL_AI if "fake" in names else (C.LABEL_REAL if "real" in names else None)
        rows.append((str(p), lab))
    df = pd.DataFrame(rows, columns=["path", "label"])
    if df["label"].isna().any():
        log.warning("Deepfake-Eval: %d images have no real/fake folder label and are ignored.",
                    int(df["label"].isna().sum()))
        df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["source"], df["category"], df["method"] = "deepfake_eval", "wild", "wild"
    df["group_id"] = "wild_" + df.index.astype(str)
    df["licence"] = C.LICENCES["deepfake_eval"]
    df["race"] = df["gender"] = df["age"] = None
    df["split_hint"] = "wild"
    return df[RAW_COLUMNS]


LOADERS = {"fairface": load_fairface, "ffhq": load_ffhq, "stylegan": load_stylegan, "diff": load_diff}


def load_all(raw: Path = C.RAW_DIR) -> pd.DataFrame:
    frames = [fn(raw) for fn in LOADERS.values()]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else _empty()


def inventory(df: pd.DataFrame) -> dict:
    inv = {"total": int(len(df))}
    if len(df):
        inv["by_source"] = df.groupby("source").size().to_dict()
        inv["by_source_method"] = {f"{s}/{m}": int(n) for (s, m), n in
                                   df.groupby(["source", "method"]).size().items()}
        ff = df[df.source == "fairface"]
        if len(ff) and ff["race"].notna().any():
            inv["fairface_by_race"] = ff.groupby("race").size().to_dict()
        inv["unique_groups_by_source"] = df.groupby("source")["group_id"].nunique().to_dict()
    return inv

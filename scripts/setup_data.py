"""Unpack the downloaded dataset zips into the data/raw/ layout.

Standard library only, so it runs before anything is installed.

    python scripts/setup_data.py                 # scan data/downloads/ (and the project root) for zips
    python scripts/setup_data.py --src D:/Downloads --dry-run

It recognises each zip by its contents:
  * FairFace image zip (train/*.jpg, val/*.jpg)       -> data/raw/fairface/
  * fairface_label_train.csv / fairface_label_val.csv  -> data/raw/fairface/
  * 140k Real and Fake Faces (…/real, …/fake folders)  -> data/raw/140k/   (capped per folder)
  * DiFF Google-Drive parts (split/CATEGORY/METHOD.zip) -> data/raw/diff/<split>/<CAT>/<METHOD>/ (capped per method)
  * FFHQ thumbnails (*.png, optional)                  -> data/raw/ffhq/
Already-processed zips are remembered in data/raw/.extracted.json and skipped.
Nothing is deleted.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMG = (".jpg", ".jpeg", ".png", ".webp")
DIFF_METHODS = {"midjourney", "sdxl", "freedom_t", "hps", "sdxl_refiner", "lora", "dreambooth",
                "freedom_i", "diffface", "dcface", "imagic", "codiff", "cyclediff", "sdxl_refine"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


DIFF_NORM = {norm(m) for m in DIFF_METHODS}
CATEGORY_OF = {**{norm(m): "T2I" for m in ("midjourney", "sdxl", "freedom_t", "hps")},
               **{norm(m): "I2I" for m in ("sdxl_refiner", "sdxl_refine", "lora", "dreambooth", "freedom_i")},
               **{norm(m): "FS" for m in ("diffface", "dcface")},
               **{norm(m): "FE" for m in ("imagic", "codiff", "cyclediff")}}


def kind_of(names: list[str]) -> str:
    low = [n.lower() for n in names]
    imgs = [n for n in low if n.endswith(IMG)]
    if any(n.endswith(".zip") and norm(Path(n).stem) in DIFF_NORM for n in low):
        return "diff"
    if any(norm(p) in DIFF_NORM for n in imgs[:2000] for p in n.split("/")[:-1]):
        return "diff"
    parents = {Path(n).parent.name for n in imgs}
    if "fake" in parents and "real" in parents:
        return "140k"
    if imgs and all(re.fullmatch(r"(train|val)/\d+\.jpg", n) for n in imgs[:200]):
        return "fairface"
    if imgs and sum(n.endswith(".png") for n in imgs[:200]) > 150:
        return "ffhq"
    return "unknown"


def extract_members(zf: zipfile.ZipFile, members: list[str], dest: Path, strip: int = 0,
                    dry: bool = False) -> int:
    n = 0
    for m in members:
        parts = Path(m).parts[strip:]
        if not parts:
            continue
        out = dest.joinpath(*parts)
        if out.exists():
            n += 1
            continue
        if dry:
            n += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
        n += 1
    return n


def handle_fairface(zf, names, cap_train, cap_val, rng, dry):
    """A seeded random subset is plenty (we use ~3,750 candidates); the full set is 97k files."""
    tr = sorted(n for n in names if n.lower().startswith("train/") and n.lower().endswith(".jpg"))
    va = sorted(n for n in names if n.lower().startswith("val/") and n.lower().endswith(".jpg"))
    rng.shuffle(tr)
    rng.shuffle(va)
    return extract_members(zf, tr[:cap_train] + va[:cap_val], RAW / "fairface", dry=dry)


def handle_140k(zf, names, cap, rng, dry):
    groups: dict[str, list[str]] = {}
    for n in names:
        if n.lower().endswith(IMG):
            parent = "/".join(n.split("/")[:-1])
            groups.setdefault(parent, []).append(n)
    total = 0
    for parent, files in sorted(groups.items()):
        if Path(parent).name.lower() not in ("real", "fake"):
            continue
        files.sort()
        rng.shuffle(files)
        total += extract_members(zf, files[:cap], RAW / "140k", dry=dry)
    return total


def _method_path(parts: list[str]) -> tuple[str, str, str] | None:
    split = next((p.lower() for p in parts if p.lower() in ("train", "val", "test")), "unknown")
    cat = next((p.upper() for p in parts if p.upper() in ("T2I", "I2I", "FS", "FE")), "")
    if not cat:   # top-level method zips (e.g. Midjourney-005.zip) carry no category folder
        m = next((norm(Path(p).stem) for p in parts if norm(Path(p).stem) in DIFF_NORM), "")
        cat = CATEGORY_OF.get(m, "")
    meth = next((p for p in reversed(parts) if norm(Path(p).stem) in DIFF_NORM), None)
    return (split, cat, Path(meth).stem) if meth else None


def _extract_diff_images(zf, imgs: list[str], base: Path, cap: int, rng, dry) -> int:
    """Take up to `cap` images, spread over identity folders (id_XXXX)."""
    by_id: dict[str, list[str]] = {}
    for n in imgs:
        ident = next((p for p in n.split("/") if re.fullmatch(r"id_?\d+", p, flags=re.I)), "noid")
        by_id.setdefault(ident, []).append(n)
    ids = sorted(by_id)
    rng.shuffle(ids)
    chosen: list[str] = []
    # round-robin over identities so we get many people, not 1000 images of 10 people
    per_id = {i: sorted(v) for i, v in by_id.items()}
    while len(chosen) < cap and any(per_id.values()):
        for i in ids:
            if per_id[i]:
                chosen.append(per_id[i].pop(rng.randrange(len(per_id[i]))))
                if len(chosen) >= cap:
                    break
    n = 0
    for m in chosen:
        parts = [p for p in m.split("/") if p]
        # keep the first identity folder, flatten everything below it into one unique file name
        # (DiFF nests e.g. CoDiff/id_1999/1.jpg/id_2381_0.png/<file>.png)
        k = next((i for i, p in enumerate(parts) if re.fullmatch(r"id_?\d+", p, flags=re.I)), None)
        if k is None:
            tail = ["noid", "__".join(parts[1:])]
        else:
            tail = [parts[k], "__".join(parts[k + 1:])]
        out = base.joinpath(*tail)
        if not dry and not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
        n += 1
    return n


def handle_diff(zf, names, cap, rng, dry, log):
    total = 0
    inner = [n for n in names if n.lower().endswith(".zip")]
    for z in inner:
        mp = _method_path(z.split("/"))
        if not mp:
            log(f"   ? unrecognised DiFF inner zip {z}")
            continue
        split, cat, meth = mp
        base = RAW / "diff" / split / cat / meth
        # Copy the inner zip to a scratch file INSIDE the project (never the system temp
        # folder / C: drive), read it, then delete it.
        scratch = ROOT / "data" / "downloads" / "_unpack_tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        tmp = scratch / "inner.zip"
        with zf.open(z) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
        try:
            with zipfile.ZipFile(tmp) as iz:
                imgs = [n for n in iz.namelist() if n.lower().endswith(IMG)]
                k = _extract_diff_images(iz, imgs, base, cap, rng, dry)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
        log(f"   DiFF {split}/{cat}/{meth}: {k} of {len(imgs)} images")
        total += k
    # images stored directly (not as inner zips)
    direct: dict[tuple, list[str]] = {}
    for n in names:
        if n.lower().endswith(IMG):
            mp = _method_path(n.split("/")[:-1])
            if mp:
                direct.setdefault(mp, []).append(n)
    for (split, cat, meth), imgs in direct.items():
        k = _extract_diff_images(zf, imgs, RAW / "diff" / split / cat / meth, cap, rng, dry)
        log(f"   DiFF {split}/{cat}/{meth}: {k} of {len(imgs)} images")
        total += k
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="*", default=[str(ROOT / "data" / "downloads"), str(ROOT)],
                    help="folders to scan for zips (non-recursive). Put downloads in data/downloads/")
    ap.add_argument("--cap-fairface", type=int, default=15000, help="max FairFace train images (0 = all)")
    ap.add_argument("--cap-fairface-val", type=int, default=3000, help="max FairFace val images (reserve for the subgroup test)")
    ap.add_argument("--cap-140k", type=int, default=2500, help="max images per 140k real/fake folder (x3 splits)")
    ap.add_argument("--cap-diff", type=int, default=600, help="max images per DiFF method per split")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    state_path = RAW / ".extracted.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    rng = random.Random(42)
    report = []

    def log(msg):
        print(msg, flush=True)
        report.append(msg)

    srcs = list(map(Path, args.src)) + [RAW / d for d in ("fairface", "ffhq", "140k", "diff", "deepfake_eval")]
    for src in srcs:
        if not src.exists():
            continue
        for f in sorted(src.glob("*.csv")):
            if f.name.lower().startswith("fairface_label"):
                dest = RAW / "fairface" / f.name
                if not dest.exists() and not args.dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
                log(f"FairFace labels: {f.name} -> data/raw/fairface/")
        for f in sorted(src.glob("*.zip")):
            key = f"{f.name}:{f.stat().st_size}"
            if key in state:
                log(f"skip (already extracted): {f.name}")
                continue
            try:
                zf = zipfile.ZipFile(f)
            except zipfile.BadZipFile:
                log(f"!! {f.name} is not a complete zip (still downloading?) - skipped")
                continue
            with zf:
                names = zf.namelist()
                # FairFace label CSVs might be inside a zip too
                for n in names:
                    if Path(n).name.lower().startswith("fairface_label") and n.lower().endswith(".csv"):
                        extract_members(zf, [n], RAW / "fairface", strip=len(Path(n).parts) - 1, dry=args.dry_run)
                k = kind_of(names)
                log(f"{f.name}: detected as {k} ({len(names)} entries)")
                if k == "fairface":
                    n = handle_fairface(zf, names, args.cap_fairface or 10**9, args.cap_fairface_val or 10**9, rng, args.dry_run)
                elif k == "140k":
                    n = handle_140k(zf, names, args.cap_140k, rng, args.dry_run)
                elif k == "diff":
                    n = handle_diff(zf, names, args.cap_diff, rng, args.dry_run, log)
                elif k == "ffhq":
                    n = extract_members(zf, [x for x in names if x.lower().endswith(IMG)], RAW / "ffhq", dry=args.dry_run)
                else:
                    log(f"   ? could not recognise {f.name}; top-level entries: {sorted({x.split('/')[0] for x in names})[:10]}")
                    continue
                log(f"   -> {n} files")
            if not args.dry_run:
                state[key] = k
                state_path.write_text(json.dumps(state, indent=2))
    # inventory
    print("\nInventory of data/raw:")
    for d in ("fairface", "ffhq", "140k", "diff", "deepfake_eval"):
        p = RAW / d
        n = sum(1 for x in p.rglob("*") if x.suffix.lower() in IMG) if p.exists() else 0
        csvs = [x.name for x in p.glob("*.csv")] if p.exists() else []
        print(f"  {d:14s} {n:7d} images  {csvs if csvs else ''}")
    if not (RAW / "fairface" / "fairface_label_train.csv").exists():
        print("\nNOTE: FairFace label CSVs are missing (fairface_label_train.csv / fairface_label_val.csv). "
              "Without them the race-subgroup test is skipped. Download them from https://github.com/joojs/fairface "
              "and put them in the project folder, then re-run this script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

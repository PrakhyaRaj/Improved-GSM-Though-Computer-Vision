"""Step 1: build data/metadata.csv from the raw folders.

- combines raw/gsm and raw/new_data, preserving collection provenance and original image paths
- parses <serial>-<gsm> folder names (swatch id = whole folder name; serials repeat across folders)
- removes exact duplicate files (MD5) and near-identical frames (perceptual dHash) per swatch
- swatch pairs whose photos look alike (possible same fabric / misfiled photo) are handled with
  data/swatch_review.csv, your by-eye verdict per pair:
      same_fabric      -> keep all photos; the two swatches always share a test fold
      different_fabric -> keep all photos; no constraint (the match was a coarse-hash false alarm)
      wrong_label      -> drop the matching photos on both sides (old behaviour)
  A flagged pair with no verdict is treated cautiously: matching photos dropped AND the swatches
  kept in the same fold.
- assigns cross-validation folds BEFORE any training, two ways:
      fold_folder : swatch-wise (one folder = one physical sample)
      fold_gsm    : folders sharing a GSM value kept together (possible same fabric)
  Folds are stratified by GSM band so heavy fabrics are spread across folds.

Run:  python src/prepare_data.py
"""
import hashlib
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

warnings.filterwarnings("ignore", message="The least populated class")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def dhash(path, size=8):
    """64-bit difference hash: robust to tiny shifts/noise, sensitive to real content change."""
    im = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def gsm_band(g):
    return 0 if g <= 110 else (1 if g <= 200 else 2)


def main():
    rows = []
    folders = []
    for raw_dir, collection in [(C.RAW_DIR, "junior"), (C.NEW_RAW_DIR, "new_data")]:
        if raw_dir.exists():
            folders.extend((folder, collection) for folder in sorted(raw_dir.iterdir()) if folder.is_dir())
    seen_swatches = set()
    for folder, collection in folders:
        if not folder.is_dir():
            continue
        try:
            serial, gsm = folder.name.split("-")
            gsm = int(gsm)
        except ValueError:
            print(f"skip folder with unexpected name: {folder.name}")
            continue
        if folder.name in seen_swatches:
            raise ValueError(f"Swatch ID appears in both collections: {folder.name}")
        seen_swatches.add(folder.name)
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                rows.append(dict(image=f.relative_to(C.ROOT).as_posix(), gsm=gsm,
                                 swatch_id=folder.name, serial=serial, collection=collection))
    df = pd.DataFrame(rows)
    df["fabric_type"] = ""  # unknown for existing data; fill only for newly collected swatches
    if C.META_CSV.exists():
        previous = pd.read_csv(C.META_CSV)
        types = previous.set_index("image")["fabric_type"].fillna("")
        df["fabric_type"] = df.image.map(types).fillna("")
    df["md5"] = [md5(C.ROOT / p) for p in df.image]
    df["dhash"] = [dhash(C.ROOT / p) for p in df.image]

    # ---- deduplication (within each swatch) ----
    keep, reason = [], []
    for sid, g in df.groupby("swatch_id", sort=False):
        kept_hashes, kept_md5 = [], set()
        for _, r in g.iterrows():
            if r.md5 in kept_md5:
                keep.append(False); reason.append("exact_duplicate"); continue
            d = min((hamming(r.dhash, h) for h in kept_hashes), default=99)
            if d <= C.DHASH_MAX_DIST:
                keep.append(False); reason.append(f"near_duplicate(d={d})"); continue
            kept_hashes.append(r.dhash); kept_md5.add(r.md5)
            keep.append(True); reason.append("")
    df["keep"], df["drop_reason"] = keep, reason

    # ---- cross-swatch matches: photos in two different swatches that look (almost) identical ----
    hashes = df.dhash.tolist()
    sids = df.swatch_id.tolist()
    pair_frames = {}                                   # (swatch_a, swatch_b) -> set of row indices
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if sids[i] != sids[j] and hamming(hashes[i], hashes[j]) <= C.DHASH_MAX_DIST:
                key = tuple(sorted((sids[i], sids[j])))
                pair_frames.setdefault(key, set()).update([i, j])
    review = {}
    if C.REVIEW_CSV.exists():
        rv = pd.read_csv(C.REVIEW_CSV).fillna("")
        for _, r in rv.iterrows():
            v = str(r.verdict).strip().lower()
            if v not in {"same_fabric", "different_fabric", "wrong_label"}:
                raise SystemExit(f"{C.REVIEW_CSV.name}: unknown verdict '{r.verdict}' for {r.swatch_a},{r.swatch_b}")
            review[tuple(sorted((str(r.swatch_a), str(r.swatch_b))))] = v
    same_fabric_pairs, unreviewed = [], []
    print(f"\nswatch pairs with near-identical photos: {len(pair_frames)}")
    for key, idx in sorted(pair_frames.items()):
        verdict = review.get(key, "UNREVIEWED")
        print(f"  {key[0]:>8} <-> {key[1]:<8} {len(idx)} photos  -> {verdict}")
        for i in sorted(idx):
            print(f"        {df.loc[i, 'image']}")
        if verdict in ("wrong_label", "UNREVIEWED"):
            for i in idx:
                df.loc[i, "keep"] = False
                df.loc[i, "drop_reason"] = "cross_swatch_conflict"
        if verdict in ("same_fabric", "UNREVIEWED"):
            same_fabric_pairs.append(key)
        if verdict == "UNREVIEWED":
            unreviewed.append(key)
    if unreviewed:
        print(f"\n!! {len(unreviewed)} pair(s) not reviewed: their matching photos are dropped and the two swatches are"
              f" kept in the same fold. Look at the photos listed above and add a verdict to {C.REVIEW_CSV.name}"
              " (same_fabric / different_fabric / wrong_label), then re-run this script.")

    # ---- folds, assigned once, before training ----
    sw = df[df.keep].groupby("swatch_id").agg(gsm=("gsm", "first")).reset_index()
    sw["band"] = sw.gsm.map(gsm_band)

    def merged(labels):
        """Union the group labels of swatches judged (or suspected) to be the same fabric."""
        parent = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        lab = dict(zip(sw.swatch_id, labels))
        for a, b in same_fabric_pairs:
            if a in lab and b in lab:
                parent[find(lab[a])] = find(lab[b])
        return pd.Series([find(lab[s]) for s in sw.swatch_id], index=sw.index)

    sw["group_folder"] = merged(sw.swatch_id.tolist())
    sw["group_gsm"] = merged(sw.gsm.astype(str).tolist())
    for mode, groups in [("folder", sw.group_folder), ("gsm", sw.group_gsm)]:
        sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
        fold = np.zeros(len(sw), dtype=int)
        for k, (_, te) in enumerate(sgkf.split(sw, sw.band, groups)):
            fold[te] = k
        sw[f"fold_{mode}"] = fold
    df = df.merge(sw[["swatch_id", "fold_folder", "fold_gsm", "group_gsm"]], on="swatch_id", how="left")
    df["group_gsm"] = df.group_gsm.fillna(df.gsm.astype(str))
    df.drop(columns=["dhash"]).to_csv(C.META_CSV, index=False)

    k = df[df.keep]
    print(f"frames: {len(df)} total, {len(k)} kept, {len(df) - len(k)} dropped")
    print(df[~df.keep].drop_reason.str.replace(r"\(.*", "", regex=True).value_counts().to_string())
    for coll, g in k.groupby("collection"):
        print(f"  {coll}: {g.swatch_id.nunique()} swatches, {len(g)} photos kept")
    print(f"swatches: {k.swatch_id.nunique()} | distinct GSM values: {k.gsm.nunique()} | "
          f"GSM range {k.gsm.min()}-{k.gsm.max()}")
    print(f"swatches with GSM 88-102: {(sw.gsm.between(88, 102)).sum()} of {len(sw)}")
    for mode in ["folder", "gsm"]:
        print(f"fold_{mode} swatches per fold:", sw[f"fold_{mode}"].value_counts().sort_index().tolist())
    print(f"saved {C.META_CSV}")


if __name__ == "__main__":
    main()
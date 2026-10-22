"""Step 2: baselines the CNN must beat, using the SAME folds.

  1. predict-the-mean  : always outputs the training-fold mean GSM
  2. texture + RF      : LBP + GLCM + FFT-spectrum features -> Random Forest

Options --fabricnet (add FabricNET to training) and --target log mirror train_cv.py.

Run:  python src/baselines.py            (uses config.GROUP_BY)
      python src/baselines.py --group folder
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta, report, to_swatch_level


def texture_features(path, scale=None):
    scale = C.SCALE if scale is None else float(scale)
    im = Image.open(C.ROOT / path).convert("L")
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    g = np.asarray(im)
    feats = []
    # LBP histograms at two radii (micro-texture of yarn/fibres)
    for P, R in [(8, 1), (16, 2)]:
        lbp = local_binary_pattern(g, P, R, method="uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2), density=True)
        feats += list(h)
    # GLCM statistics (coarseness / regularity of the weave)
    q = (g // 8).astype(np.uint8)  # 32 grey levels
    glcm = graycomatrix(q, distances=[1, 3, 5, 9], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]:
        v = graycoprops(glcm, prop)           # (distances, angles)
        feats += list(v.mean(axis=1))         # rotation-averaged, per distance
    # FFT radial energy profile (yarn spacing -> dominant spatial frequency)
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    cy, cx = np.array(f.shape) // 2
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - cy, xx - cx).astype(int)
    radial = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    radial = radial[1:min(cy, cx)]
    bins = np.array_split(radial, 16)
    prof = np.array([b.mean() for b in bins])
    feats += list(prof / prof.sum())
    # global intensity stats (light transmission ~ openness of fabric)
    feats += [g.mean() / 255, g.std() / 255]
    return np.array(feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default=C.GROUP_BY, choices=["folder", "gsm"])
    ap.add_argument("--fabricnet", action="store_true", help="add FabricNET fabrics to every training fold")
    ap.add_argument("--target", default="gsm", choices=["gsm", "log"])
    ap.add_argument("--split", default="grouped", choices=["grouped", "random"],
                    help="random = image-wise split, ONLY for the leakage study")
    args = ap.parse_args()
    if args.split == "random" and args.fabricnet:
        raise SystemExit("the leakage study runs on CoE data only (no --fabricnet)")
    grp = "random" if args.split == "random" else args.group

    df = load_meta(extra_fabricnet=args.fabricnet)
    df["fold"] = df[f"fold_{args.group}"]
    if args.split == "random":   # LEAKAGE STUDY: folds by image, photos of one swatch end up on both sides
        from sklearn.model_selection import KFold
        df["fold"] = -1
        for k, (_, te) in enumerate(KFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df)):
            df.loc[te, "fold"] = k
    suffix = ("_log" if args.target == "log" else "") + ("_fn" if args.fabricnet else "")
    cache = C.OUT_DIR / f"texture_features{'_fn' if args.fabricnet else ''}.npy"
    C.OUT_DIR.mkdir(exist_ok=True)
    if cache.exists() and len(np.load(cache)) == len(df):
        X = np.load(cache)
    else:
        print(f"extracting texture features from {len(df)} images ...")
        X = np.stack([texture_features(p, s) for p, s in zip(df.image, df.scale)])
        np.save(cache, X)
    y = np.log(df.gsm.values) if args.target == "log" else df.gsm.values.astype(float)

    df["pred_mean"], df["pred_rf"] = np.nan, np.nan
    # with FabricNET (1 image per fabric) each swatch/fabric weighs the same, however many frames it has;
    # junior-only runs stay unweighted so the original baseline numbers reproduce exactly
    w = (1.0 / df.groupby("swatch_id").image.transform("size").values) if args.fabricnet else None
    for k in sorted(f for f in df.fold.unique() if f >= 0):
        tr, te = df.fold != k, df.fold == k
        # mean of TRAINING swatches (not frames), so swatches with more frames don't dominate
        df.loc[te, "pred_mean"] = df[tr].groupby("swatch_id").gsm.first().mean()
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=C.SEED, n_jobs=-1)
        rf.fit(X[tr], y[tr], sample_weight=None if w is None else w[tr])
        p = rf.predict(X[te])
        df.loc[te, "pred_rf"] = np.exp(p) if args.target == "log" else p
    df = df[df.source == "junior"]

    res = {}
    for name, col in [("Predict-the-mean baseline", "pred_mean"), ("Texture features + Random Forest", "pred_rf")]:
        sw = to_swatch_level(df, col)
        if col == "pred_mean" and suffix:
            continue  # the mean baseline does not change with these options
        res[name] = report(f"{name}{suffix} [split={grp}]", sw)
        sw.to_csv(C.OUT_DIR / f"oof_{col}{suffix}_{grp}.csv", index=False)
    pd.DataFrame(res).T.to_csv(C.OUT_DIR / f"baselines{suffix}_{grp}.csv")
    print(f"\nsaved outputs/baselines{suffix}_{grp}.csv and per-swatch predictions")


if __name__ == "__main__":
    main()

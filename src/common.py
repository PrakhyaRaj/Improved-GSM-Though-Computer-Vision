"""Shared helpers: loading metadata, swatch-level aggregation, metrics."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


FN_META = C.ROOT / "data" / "fabricnet_meta.csv"


def load_meta(extra_fabricnet=False):
    """Local collected frames (with their CV folds). With extra_fabricnet=True, FabricNET rows are appended
    with fold = -1: they are ALWAYS in training and NEVER in a test fold, so the test set (and the
    reported score) uses the local swatches from metadata.csv. The collection column distinguishes
    juniors' images from new_data; source='junior' remains the local-source model category.
    Each local collection gets its own resize factor (config.COLLECTION_SCALE) so 1 mm is the same
    number of pixels everywhere."""
    if not C.META_CSV.exists():
        raise SystemExit("data/metadata.csv missing - run: python src/prepare_data.py")
    df = pd.read_csv(C.META_CSV)
    df = df[df.keep].copy()
    if "collection" not in df:
        df["collection"] = "junior"
    df["source"] = "junior"
    df["scale"] = df.collection.map(getattr(C, "COLLECTION_SCALE", {})).fillna(C.SCALE).astype(float)
    if extra_fabricnet:
        if not FN_META.exists():
            raise SystemExit("data/fabricnet_meta.csv missing - run: python src/prepare_fabricnet.py")
        fn = pd.read_csv(FN_META)
        fn["collection"] = "fabricnet"
        df = pd.concat([df, fn], ignore_index=True)
    df["fabric_type"] = df.fabric_type.fillna("").astype(str)
    return df.reset_index(drop=True)


def to_swatch_level(frame_df, pred_col="pred"):
    """Average every frame's prediction into ONE prediction per physical swatch."""
    return (frame_df.groupby("swatch_id")
            .agg(gsm=("gsm", "first"), pred=(pred_col, "mean"), fold=("fold", "first"),
                 n_frames=(pred_col, "size"))
            .reset_index())


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    ss_res, ss_tot = (e ** 2).sum(), ((y - y.mean()) ** 2).sum()
    return dict(
        MAE=np.abs(e).mean(),
        RMSE=np.sqrt((e ** 2).mean()),
        MRE_pct=100 * (np.abs(e) / y).mean(),
        R2=1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        within_10gsm_pct=100 * (np.abs(e) <= 10).mean(),
        n=len(y),
    )


def collection_of(swatch_ids):
    """Which local collection each swatch came from (junior / new_data), from metadata.csv."""
    try:
        m = pd.read_csv(C.META_CSV, usecols=lambda c: c in {"swatch_id", "collection"})
    except Exception:
        return pd.Series("junior", index=range(len(swatch_ids)))
    if "collection" not in m:
        return pd.Series("junior", index=range(len(swatch_ids)))
    lut = m.drop_duplicates("swatch_id").set_index("swatch_id").collection
    return pd.Series(list(swatch_ids)).map(lut).fillna("junior")


def report(name, sw):
    """Print overall + per-GSM-band metrics for a swatch-level prediction table."""
    m = metrics(sw.gsm, sw.pred)
    print(f"\n=== {name} (swatch level, n={m['n']}) ===")
    print("  MAE {MAE:.1f} | RMSE {RMSE:.1f} | MRE {MRE_pct:.1f}% | R2 {R2:.3f} | "
          "within ±10 GSM {within_10gsm_pct:.0f}%".format(**m))
    bands = pd.cut(sw.gsm, [0, 110, 200, 1000], labels=["light <=110", "medium 111-200", "heavy >200"])
    for b, g in sw.groupby(bands, observed=True):
        mb = metrics(g.gsm, g.pred)
        print(f"  {b:<15} n={mb['n']:>2}  MAE {mb['MAE']:.1f}  MRE {mb['MRE_pct']:.1f}%")
    cov = sw[sw.gsm <= COVERED_MAX]
    mc = metrics(cov.gsm, cov.pred)
    print(f"  <= {COVERED_MAX} GSM (range covered by training data) n={mc['n']}  MAE {mc['MAE']:.1f}  "
          f"MRE {mc['MRE_pct']:.1f}%  R2 {mc['R2']:.2f}  within ±10 {mc['within_10gsm_pct']:.0f}%")
    coll = collection_of(sw.swatch_id).values if "swatch_id" in sw else None
    if coll is not None and len(set(coll)) > 1:
        for c in sorted(set(coll)):
            g = sw[coll == c]
            mg = metrics(g.gsm, g.pred)
            print(f"  only {c + ' swatches':<20} n={mg['n']:>2}  MAE {mg['MAE']:.1f}  MRE {mg['MRE_pct']:.1f}%  "
                  f"R2 {mg['R2']:.2f}  within ±10 {mg['within_10gsm_pct']:.0f}%")
    return m


# Upper end of the GSM range that has enough training examples (FabricNET tops out at 250).
# Fixed BEFORE seeing results; used only for an extra, clearly-labelled sub-score.
COVERED_MAX = 250

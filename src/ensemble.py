"""CNN + Random Forest ensemble: a FIXED 50/50 average of out-of-fold predictions per swatch.
The weight is decided in advance (not tuned on these scores, which would leak).

Run:  python src/ensemble.py --cnn resnet18_gsm --rf pred_rf_gsm
      python src/ensemble.py --cnn resnet18_log_huber_fn_src_gsm --rf pred_rf_log_fn_gsm
(names = the part of outputs/oof_cnn_<...>.csv and outputs/oof_<...>.csv after the prefix)
Without arguments: pairs every CNN run with the RF run of the same grouping and options.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import report


def pair(cnn_tag):
    """resnet18_log_huber_fn_src_gsm -> pred_rf_log_fn_gsm (RF has no loss/source-emb options)."""
    parts = cnn_tag.split("_")
    group = parts[-1]
    rf = "pred_rf" + ("_log" if "log" in parts else "") + ("_fn" if "fn" in parts else "") + f"_{group}"
    return rf


def run(cnn_tag, rf_tag):
    cf, rf_f = C.OUT_DIR / f"oof_cnn_{cnn_tag}.csv", C.OUT_DIR / f"oof_{rf_tag}.csv"
    if not cf.exists() or not rf_f.exists():
        print(f"skip {cnn_tag}: missing {rf_f.name if cf.exists() else cf.name}")
        return
    cnn, rf = pd.read_csv(cf), pd.read_csv(rf_f)
    m = cnn.merge(rf[["swatch_id", "pred"]], on="swatch_id", suffixes=("_cnn", "_rf"))
    m["pred"] = (m.pred_cnn + m.pred_rf) / 2
    report(f"Ensemble CNN[{cnn_tag}] + RF[{rf_tag}]", m)
    m[["swatch_id", "gsm", "pred", "fold", "n_frames"]].to_csv(C.OUT_DIR / f"oof_ensemble_{cnn_tag}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn"); ap.add_argument("--rf")
    a = ap.parse_args()
    if a.cnn:
        run(a.cnn, a.rf or pair(a.cnn))
        return
    for f in sorted(C.OUT_DIR.glob("oof_cnn_*.csv")):
        tag = f.stem.replace("oof_cnn_", "")
        run(tag, pair(tag))


if __name__ == "__main__":
    main()

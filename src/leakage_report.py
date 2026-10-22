"""Leakage study summary: the same models scored with a random image-wise split vs the grouped split.

The random split lets near-identical photos of one swatch sit in both training and test, so it reports
an error that looks better than the truth. The gap = how much leakage inflates accuracy on this data.

Run (after the --split random runs):  python src/leakage_report.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import metrics

PAIRS = [("Texture + Random Forest", "pred_rf_gsm", "pred_rf_random"),
         ("ResNet-18 CNN", "cnn_resnet18_gsm", "cnn_resnet18_random")]


def main():
    rows = []
    for name, honest, leaky in PAIRS:
        fh, fl = C.OUT_DIR / f"oof_{honest}.csv", C.OUT_DIR / f"oof_{leaky}.csv"
        if not (fh.exists() and fl.exists()):
            print(f"skip {name}: need {fh.name} and {fl.name}")
            continue
        h, lk = pd.read_csv(fh), pd.read_csv(fl)
        mh, ml = metrics(h.gsm, h.pred), metrics(lk.gsm, lk.pred)
        rows.append({"model": name, "MAE_grouped": mh["MAE"], "MAE_random": ml["MAE"],
                     "MAE_inflation": mh["MAE"] - ml["MAE"],
                     "within10_grouped_pct": mh["within_10gsm_pct"], "within10_random_pct": ml["within_10gsm_pct"],
                     "R2_grouped": mh["R2"], "R2_random": ml["R2"]})
    if not rows:
        raise SystemExit("no pairs found - run baselines.py / train_cv.py with --split random first")
    res = pd.DataFrame(rows).round(2)
    print(res.to_string(index=False))
    res.to_csv(C.OUT_DIR / "leakage_study.csv", index=False)
    for r in rows:
        print(f"\n{r['model']}: a random split reports MAE {r['MAE_random']:.1f} GSM, the honest grouped split "
              f"{r['MAE_grouped']:.1f} -> leakage hides {r['MAE_inflation']:.1f} GSM of error.")
    print("\nsaved outputs/leakage_study.csv")


if __name__ == "__main__":
    main()

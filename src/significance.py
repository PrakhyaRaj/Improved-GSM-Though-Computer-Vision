"""Is model A really better than model B on the SAME held-out swatches? (paired test)

Both models predicted the same 37 swatches in cross-validation, so their errors are compared swatch by
swatch: paired Wilcoxon signed-rank test (no normality assumption) + paired bootstrap 95% CI of the
MAE difference.

Run:  python src/significance.py                                   # CNN vs RF and vs mean, gsm split
      python src/significance.py --a cnn_resnet18_log_huber_gsm --b pred_rf_log_gsm
(names = outputs/oof_<name>.csv without the "oof_")
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def load(name):
    f = C.OUT_DIR / f"oof_{name}.csv"
    if not f.exists():
        raise SystemExit(f"missing {f.name}")
    return pd.read_csv(f)[["swatch_id", "gsm", "pred"]]


def compare(a, b, n_boot=10000, seed=C.SEED):
    m = load(a).merge(load(b)[["swatch_id", "pred"]], on="swatch_id", suffixes=("_a", "_b"))
    ea, eb = (m.pred_a - m.gsm).abs().values, (m.pred_b - m.gsm).abs().values
    d = ea - eb                                   # negative = A better on that swatch
    stat, p = wilcoxon(ea, eb, zero_method="wilcox", alternative="two-sided")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    row = dict(A=a, B=b, n=len(d), MAE_A=ea.mean(), MAE_B=eb.mean(), MAE_diff=d.mean(),
               CI95_low=lo, CI95_high=hi, A_better_on=int((d < 0).sum()), B_better_on=int((d > 0).sum()),
               wilcoxon_W=stat, p_value=p)
    print(f"\n{a}  vs  {b}  (n={len(d)} swatches)")
    print(f"  MAE {ea.mean():.1f} vs {eb.mean():.1f}  ->  difference {d.mean():+.1f} GSM "
          f"(95% bootstrap CI {lo:+.1f} to {hi:+.1f})")
    print(f"  A better on {row['A_better_on']} swatches, B better on {row['B_better_on']}")
    verdict = "significant at 0.05" if p < 0.05 else "NOT significant at 0.05"
    print(f"  Wilcoxon signed-rank: W={stat:.1f}, p={p:.4f}  ->  {verdict}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="cnn_resnet18_gsm")
    ap.add_argument("--b", nargs="+", default=["pred_rf_gsm", "pred_mean_gsm"])
    args = ap.parse_args()
    rows = [compare(args.a, b) for b in args.b]
    out = C.OUT_DIR / "significance.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~(old.A.isin(new.A) & old.B.isin(new.B))]
    pd.concat([old, new], ignore_index=True).round(4).to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()

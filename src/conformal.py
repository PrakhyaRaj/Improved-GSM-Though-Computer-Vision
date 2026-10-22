"""Confidence ranges for every GSM estimate: split-conformal prediction on cross-validation residuals.

Residuals are taken on a log scale, r = |log(true / predicted)|, so the range is a percentage
(e.g. "98 GSM, 86-112") and widens for heavier fabrics. With n held-out swatches the conformal
quantile is the k-th smallest residual, k = ceil((n + 1)(1 - alpha)).

Coverage is checked honestly with leave-one-out: for each swatch, the range is built from the OTHER
swatches and we record whether it contains that swatch's true GSM.

Caveat (state it in the report): the residuals come from 5 fold models, while the deployed model is
trained on all swatches; with 37 swatches the coverage figure is approximate.

Run:  python src/conformal.py                         # CNN, gsm split, 90% ranges
      python src/conformal.py --oof cnn_resnet18_log_huber_gsm --alpha 0.2
Writes outputs/conformal_<name>.json (used by predict.py and app.py) and a plot.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def cq(r, alpha):
    """Conformal quantile of residuals r at miscoverage alpha (inf if too few points)."""
    n = len(r)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(np.sort(r)[k - 1]) if k <= n else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default="cnn_resnet18_gsm")
    ap.add_argument("--alpha", type=float, default=0.1, help="0.1 -> 90%% ranges")
    args = ap.parse_args()
    f = C.OUT_DIR / f"oof_{args.oof}.csv"
    if not f.exists():
        raise SystemExit(f"missing {f.name}")
    sw = pd.read_csv(f)
    y, p = sw.gsm.values.astype(float), sw.pred.clip(lower=1).values.astype(float)
    r = np.abs(np.log(y / p))
    n = len(r)

    # leave-one-out coverage: range for swatch i built from the other n-1 swatches
    hit, width = np.zeros(n, bool), np.zeros(n)
    for i in range(n):
        q = cq(np.delete(r, i), args.alpha)
        hit[i] = r[i] <= q
        width[i] = p[i] * (math.exp(q) - math.exp(-q))
    q_all = cq(r, args.alpha)
    sw["lo"], sw["hi"] = p * math.exp(-q_all), p * math.exp(q_all)
    sw["covered_loo"], sw["width_loo"] = hit, width

    level = int(round(100 * (1 - args.alpha)))
    print(f"\n{level}% conformal ranges from {args.oof} (n={n} held-out swatches)")
    print(f"  multiplicative half-width: x{math.exp(q_all):.3f} (about +/-{100 * (math.exp(q_all) - 1):.0f}%)")
    print(f"  example: a prediction of 100 GSM -> {100 * math.exp(-q_all):.0f} to {100 * math.exp(q_all):.0f} GSM")
    print(f"  leave-one-out coverage: {100 * hit.mean():.0f}% (target {level}%)")
    bands = pd.cut(sw.gsm, [0, 110, 200, 1000], labels=["light <=110", "medium 111-200", "heavy >200"])
    for b, g in sw.groupby(bands, observed=True):
        print(f"  {b:<15} n={len(g):>2}  coverage {100 * g.covered_loo.mean():.0f}%  "
              f"mean width {g.width_loo.mean():.0f} GSM")

    C.OUT_DIR.mkdir(exist_ok=True)
    (C.OUT_DIR / f"conformal_{args.oof}.json").write_text(json.dumps(
        {"source": args.oof, "alpha": args.alpha, "level_pct": level, "q_log": q_all, "n": n,
         "loo_coverage": float(hit.mean()), "method": "split conformal, |log(true/pred)| residuals"}, indent=2))
    sw.to_csv(C.OUT_DIR / f"conformal_{args.oof}.csv", index=False)

    s = sw.sort_values("gsm")
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(s))
    ax.errorbar(x, s.pred, yerr=[s.pred - s.lo, s.hi - s.pred], fmt="o", ms=4, capsize=2,
                color="#6a4fab", label=f"prediction with {level}% range")
    ax.scatter(x, s.gsm, marker="x", color="black", zorder=3, label="true GSM")
    ax.set(xlabel="held-out swatches, sorted by true GSM", ylabel="GSM (g/m²)",
           title=f"{level}% conformal ranges - LOO coverage {100 * hit.mean():.0f}%")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.OUT_DIR / f"conformal_{args.oof}.png", dpi=150)
    print(f"\nsaved outputs/conformal_{args.oof}.json / .csv / .png")


if __name__ == "__main__":
    main()

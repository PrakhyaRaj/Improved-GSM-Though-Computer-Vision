"""Step 4: one comparison table + plots for the report/slides, from every outputs/oof_*.csv.

Run:  python src/evaluate.py
Produces: outputs/results_table.csv and outputs/pred_vs_true_<method>.png
Columns: overall metrics on the 37 held-out junior swatches, plus MAE/MRE for <=110 GSM (light)
and <=250 GSM (the range covered by training data; fixed in advance, see common.COVERED_MAX).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import COVERED_MAX, metrics


def label(stem):
    s = stem.replace("oof_", "")
    for prefix, name in [("junior_", "Earlier approach (re-tested)"), ("pred_mean_", "Predict-the-mean"), ("pred_rf_", "Texture + RF"),
                         ("cnn_", "CNN"), ("ensemble_", "Ensemble CNN+RF")]:
        if s.startswith(prefix):
            return f"{name} [{s[len(prefix):]}]"
    return s


def main():
    files = [f for f in sorted(C.OUT_DIR.glob("oof_*.csv")) if not f.stem.startswith("oof_frames")]
    if not files:
        raise SystemExit("no outputs/oof_*.csv yet - run baselines.py / train_cv.py first")
    rows, tables = [], {}
    for f in files:
        sw = pd.read_csv(f)
        tables[f.stem] = sw
        lt, cv = sw[sw.gsm <= 110], sw[sw.gsm <= COVERED_MAX]
        m, ml, mc = metrics(sw.gsm, sw.pred), metrics(lt.gsm, lt.pred), metrics(cv.gsm, cv.pred)
        rows.append({"method": label(f.stem), **m,
                     "MAE_light": ml["MAE"], "MRE_light_pct": ml["MRE_pct"],
                     f"MAE_le{COVERED_MAX}": mc["MAE"], f"MRE_le{COVERED_MAX}_pct": mc["MRE_pct"],
                     f"R2_le{COVERED_MAX}": mc["R2"]})
    res = pd.DataFrame(rows).sort_values("MAE").round(2)
    res.to_csv(C.OUT_DIR / "results_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(res.drop(columns=["n"]).to_string(index=False))

    for stem, sw in tables.items():
        fig, ax = plt.subplots(figsize=(5, 5))
        lo, hi = min(sw.gsm.min(), sw.pred.min()) - 10, max(sw.gsm.max(), sw.pred.max()) + 10
        ax.plot([lo, hi], [lo, hi], color="grey", lw=1, ls="--", label="perfect")
        ax.fill_between([lo, hi], [lo - 10, hi - 10], [lo + 10, hi + 10], color="grey", alpha=0.12, label="±10 GSM")
        ax.scatter(sw.gsm, sw.pred, s=28)
        m = metrics(sw.gsm, sw.pred)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="True GSM (weighed)", ylabel="Predicted GSM",
               title=f"{label(stem)}\nMAE {m['MAE']:.1f} | R² {m['R2']:.2f} (held-out swatches)")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / f"pred_vs_true_{stem.replace('oof_', '')}.png", dpi=150)
        plt.close(fig)
    print(f"\nsaved results_table.csv and {len(tables)} scatter plots in outputs/")


if __name__ == "__main__":
    main()

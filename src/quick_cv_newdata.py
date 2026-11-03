"""Fast, honest score for the model updated with the new fabrics (when a full 5-fold CNN run won't fit).

Every fabric gets a prediction from a model that never saw it:
  - the 37 original (junior) fabrics: the held-out predictions of the ORIGINAL cross-validation
    (--old-oof, from the 37-fabric project), unchanged;
  - the 27 new fabrics: 5 rounds; in each, the original final model (--init, which never saw any new
    fabric) is fine-tuned on everything EXCEPT one group of new fabrics, then predicts that group.
    Same recipe and epochs as the deployed model (train_final.py --init ... --epochs 8).
The two parts are written as one file, outputs/oof_cnn_<tag>_gsm.csv, so evaluate.py, conformal.py,
significance.py and the website work as before. The report also prints each part separately.

Run (same flags as the deployed model):
  python src/quick_cv_newdata.py --target log --loss huber --fabricnet --source-emb --multitask --epochs 8 ^
      --init ..\\gsm-improved\\models\\gsmnet_resnet18_log_huber_fn_src_mt.pt ^
      --old-oof ..\\gsm-improved\\outputs\\oof_cnn_resnet18_log_huber_fn_src_mt_gsm.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta, report, to_swatch_level
from train_cv import add_args, device, finish_args, predict_frames, run_tag, set_seed, train_model


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--init", required=True, help="original final model (.pt) - never saw the new fabrics")
    ap.add_argument("--old-oof", required=True, help="original held-out predictions for the 37 junior fabrics")
    args = finish_args(ap.parse_args())
    set_seed(C.SEED)
    dev = device()
    df = load_meta(extra_fabricnet=args.fabricnet)
    new = df[df.collection == "new_data"]
    if new.empty:
        raise SystemExit("no new_data rows in metadata.csv")
    old = pd.read_csv(args.old_oof)
    jr_ids = set(df[df.collection == "junior"].swatch_id)
    missing = jr_ids - set(old.swatch_id)
    if missing:
        raise SystemExit(f"--old-oof lacks {len(missing)} junior fabrics, e.g. {sorted(missing)[:3]}")
    old = old[old.swatch_id.isin(jr_ids)]

    df["pred_cnn"] = np.nan
    t0 = time.time()
    folds = sorted(new.fold_gsm.dropna().astype(int).unique())
    for k in folds:
        te = new[new.fold_gsm == k]
        tr = df.drop(te.index)
        assert not set(tr.swatch_id) & set(te.swatch_id)
        print(f"\n--- round {k}: hold out {te.swatch_id.nunique()} new fabrics "
              f"({', '.join(sorted(te.swatch_id.unique()))}) ---", flush=True)
        model, info = train_model(tr, args, dev, log_prefix=f"[round {k}] ")
        df.loc[te.index, "pred_cnn"] = predict_frames(model, te, info, dev)
        print(f"  done ({(time.time() - t0) / 60:.1f} min so far)", flush=True)

    nd = df.loc[new.index].assign(fold=df.loc[new.index, "fold_gsm"])
    sw_new = to_swatch_level(nd, "pred_cnn")
    sw_old = old[["swatch_id", "gsm", "pred"] + [c for c in ["fold", "n_frames"] if c in old]].copy()
    sw = pd.concat([sw_old, sw_new], ignore_index=True)
    tag = f"{run_tag(args)}_gsm"
    m = report(f"CNN {run_tag(args)}: original fabrics (original CV) + new fabrics (held-out rounds)", sw)
    C.OUT_DIR.mkdir(exist_ok=True)
    sw.to_csv(C.OUT_DIR / f"oof_cnn_{tag}.csv", index=False)
    a = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (C.OUT_DIR / f"metrics_cnn_{tag}.json").write_text(json.dumps(
        {**{k: float(v) for k, v in m.items()}, "args": a,
         "protocol": "junior fabrics: original 5-fold CV; new fabrics: warm-start held-out rounds"}, indent=2))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> outputs/oof_cnn_{tag}.csv", flush=True)


if __name__ == "__main__":
    main()

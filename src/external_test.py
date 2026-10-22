"""External test: a model trained ONLY on the juniors' data predicts FabricNET's fabrics
(different lab, different microscope). Nothing from FabricNET is used for training or tuning.

Run:  python src/external_test.py                                   # uses models/gsmnet_resnet18.pt
      python src/external_test.py --model models/gsmnet_resnet18_log_huber.pt
Needs: data/fabricnet_meta.csv (python src/prepare_fabricnet.py)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import FN_META, report
from predict import load_model, predict_image
from train_cv import device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.ROOT / "models" / f"gsmnet_{C.BACKBONE}.pt"))
    args = ap.parse_args()
    if not FN_META.exists():
        raise SystemExit("run python src/prepare_fabricnet.py first")
    dev = device()
    model, ck = load_model(args.model, dev)
    if ck["trained_on_fabricnet"]:
        raise SystemExit("this model was trained WITH FabricNET - an external test on it would be leakage. "
                         "Use a model trained with train_final.py WITHOUT --fabricnet.")
    fn = pd.read_csv(FN_META)
    fn["pred"] = [predict_image(model, ck, Image.open(C.ROOT / p), dev, scale=s, source="fabricnet")
                  for p, s in zip(fn.image, fn.scale)]
    # several photos per FabricNET fabric -> one averaged prediction per fabric (as for the juniors' swatches)
    sw = fn.groupby("swatch_id").agg(gsm=("gsm", "first"), pred=("pred", "mean"),
                                     n_frames=("pred", "size")).reset_index().assign(fold=-1)
    stem = Path(args.model).stem.replace("gsmnet_", "")
    report(f"EXTERNAL test on FabricNET ({len(sw)} fabrics, {len(fn)} images), model {stem}", sw)
    C.OUT_DIR.mkdir(exist_ok=True)
    sw.to_csv(C.OUT_DIR / f"external_fabricnet_{stem}.csv", index=False)
    print(f"saved outputs/external_fabricnet_{stem}.csv")
    print("Note: FabricNET's own paper reports results on its own data split; this cross-device number "
          "is not comparable to it.")


if __name__ == "__main__":
    main()

"""Step 5: after cross-validation is reported, train ONE model on all data for deployment.
(The CV numbers are the accuracy you report; this model is just the one you ship.)
Use the SAME flags as the CV run you are reporting.

Run:  python src/train_final.py                                   # original setup
      python src/train_final.py --target log --loss huber --fabricnet --source-emb
      ... --init <old model .pt> --epochs 8   # continue training an earlier model on new data (faster)
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta
from train_cv import add_args, device, finish_args, run_tag, set_seed, train_model


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--init", default=None, help="earlier model (.pt, same flags) to continue training from")
    args = finish_args(ap.parse_args())

    set_seed(C.SEED)
    dev = device()
    df = load_meta(extra_fabricnet=args.fabricnet)
    model, info = train_model(df, args, dev, log_prefix="[final] ")
    out = C.ROOT / "models"
    out.mkdir(exist_ok=True)
    tag = run_tag(args)
    path = out / f"gsmnet_{tag}.pt"
    torch.save({"state_dict": model.state_dict(), **info, "backbone": args.backbone,
                "freeze_upto": args.freeze_upto, "scale": C.SCALE, "crop": C.CROP,
                "trained_on_fabricnet": bool(args.fabricnet)}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

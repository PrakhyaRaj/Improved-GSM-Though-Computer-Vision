"""Step 6: estimate GSM for a new fabric.

Pass ONE image, or a FOLDER holding several frames of the same swatch (recommended:
predictions of all frames are averaged, exactly as in evaluation).

Run:  python src/predict.py path/to/frame.jpg
      python src/predict.py path/to/swatch_folder/ --model models/gsmnet_resnet18_log_huber.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import from_target, tta_crops
from model import GSMNet
from train_cv import device

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def load_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    ck.setdefault("target", "gsm")              # checkpoints from the first version
    ck.setdefault("label_col", "fabric_type")
    ck.setdefault("trained_on_fabricnet", False)
    fab = ck["fabric_to_idx"]
    m = GSMNet(ck["backbone"], pretrained=False, freeze_upto=ck["freeze_upto"],
               n_fabrics=(len(fab) + 1) if fab else 0, n_aux=ck.get("n_aux", 0) or 0)
    m.load_state_dict(ck["state_dict"])
    return m.to(dev).eval(), ck


def load_interval(model_path):
    """Conformal range for this model, if src/conformal.py was run on its CV results (gsm split)."""
    import json
    stem = Path(model_path).stem.replace("gsmnet_", "")
    f = C.OUT_DIR / f"conformal_cnn_{stem}_gsm.json"
    return json.loads(f.read_text()) if f.exists() else None


def interval(gsm, conf):
    import math
    return gsm * math.exp(-conf["q_log"]), gsm * math.exp(conf["q_log"])


@torch.no_grad()
def predict_image(model, ck, img, dev, scale=None, source="junior"):
    """scale: resize factor for this image's microscope (default: the juniors' microscope)."""
    s = ck["scale"] if scale is None else scale
    img = img.convert("RGB")
    img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
    x = tta_crops(img).to(dev)
    f = None
    if ck["fabric_to_idx"]:
        idx = ck["fabric_to_idx"].get(source, 0) if ck["label_col"] == "source" else 0
        f = torch.full((len(x),), idx, dtype=torch.long, device=dev)
    z = model(x, f).mean().item()
    return float(from_target(z * ck["y_std"] + ck["y_mean"], ck["target"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", default=str(C.ROOT / "models" / f"gsmnet_{C.BACKBONE}.pt"))
    args = ap.parse_args()
    dev = device()
    model, ck = load_model(args.model, dev)
    p = Path(args.path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    preds = [predict_image(model, ck, Image.open(f), dev) for f in files]
    for f, g in zip(files, preds):
        print(f"{f.name}: {g:.1f} GSM")
    est = float(np.mean(preds))
    if len(preds) > 1:
        print(f"\nSwatch estimate (mean of {len(preds)} frames): {est:.1f} GSM "
              f"(frame spread ±{np.std(preds):.1f})")
    conf = load_interval(args.model)
    if conf:
        lo, hi = interval(est, conf)
        print(f"{conf['level_pct']}% conformal range: {lo:.0f} - {hi:.0f} GSM")
    else:
        print("(no confidence range: run python src/conformal.py for this model's CV results)")


if __name__ == "__main__":
    main()

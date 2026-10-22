"""Grad-CAM: which parts of a microscope image drive the GSM prediction?

Feeds the WHOLE frame (the network is fully convolutional up to global pooling), takes the gradient
of the predicted GSM with respect to the last convolutional block (ResNet-18 layer4 /
EfficientNet last stage), and weights its feature maps by those gradients.

Default (signed) map: RED = regions pushing the predicted GSM UP, BLUE = regions pushing it DOWN, on one
shared scale. (Plain Grad-CAM keeps only the red part, which leaves light fabrics - pushed down
everywhere - looking blank; --mode positive reproduces that.)

Evidence on yarn crossings / gaps -> the model reads weave structure. Evidence concentrated on a lighting
gradient, a smudge or the frame edge -> a possible shortcut (check with src/shortcut_check.py).

Note: uses the deployed model (trained on all swatches), so these are explanations, not accuracy tests.

Run:  python src/gradcam.py                                     # lightest, a medium and the heaviest swatch
      python src/gradcam.py --swatches 10-88 2-135 7-297 --frames 2
      python src/gradcam.py --model models/gsmnet_resnet18_log_huber.pt
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta
from dataset import from_target, to_tensor
from predict import load_model
from train_cv import device


def target_layer(model, backbone):
    return model.backbone.layer4 if backbone == "resnet18" else model.backbone.features[-1]


def cam_for(model, ck, img, dev):
    s = ck["scale"]
    img = img.convert("RGB").resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
    x = to_tensor(img).unsqueeze(0).to(dev)
    acts, grads = {}, {}
    layer = target_layer(model, ck["backbone"])
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    f = None
    if ck["fabric_to_idx"]:
        idx = ck["fabric_to_idx"].get("junior", 0) if ck["label_col"] == "source" else 0
        f = torch.tensor([idx], device=dev)
    model.zero_grad()
    out = model(x, f)
    out.sum().backward()
    h1.remove(); h2.remove()
    a, g = acts["a"][0], grads["g"][0]                        # (K, h, w)
    w = g.mean(dim=(1, 2))                                     # one weight per feature map
    cam = (w[:, None, None] * a).sum(0)                       # signed: + raises GSM, - lowers it
    cam = F.interpolate(cam[None, None], size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0]
    gsm = float(from_target(out.item() * ck["y_std"] + ck["y_mean"], ck["target"]))
    return np.asarray(img), cam.detach().cpu().numpy(), gsm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.ROOT / "models" / f"gsmnet_{C.BACKBONE}.pt"))
    ap.add_argument("--swatches", nargs="*", help="folder names, e.g. 10-88 2-135 7-297")
    ap.add_argument("--frames", type=int, default=1, help="frames per swatch")
    ap.add_argument("--mode", default="signed", choices=["signed", "positive"])
    args = ap.parse_args()

    dev = device()
    model, ck = load_model(args.model, dev)
    for p in model.parameters():               # gradients must flow to the target layer
        p.requires_grad_(True)
    df = load_meta()
    df = df[df.source == "junior"]
    if args.swatches:
        chosen = args.swatches
    else:                                      # lightest, closest to 160 GSM, heaviest
        sw = df.groupby("swatch_id").gsm.first()
        chosen = [sw.idxmin(), (sw - 160).abs().idxmin(), sw.idxmax()]
    rows = []
    for sid in chosen:
        g = df[df.swatch_id == sid]
        if g.empty:
            raise SystemExit(f"unknown swatch {sid}")
        for path in g.image.iloc[:args.frames]:
            rows.append((sid, int(g.gsm.iloc[0]), path))

    fig, axes = plt.subplots(len(rows), 2, figsize=(9, 3.4 * len(rows)), squeeze=False)
    for r, (sid, true, path) in enumerate(rows):
        img, cam, pred = cam_for(model, ck, Image.open(C.ROOT / path), dev)
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"{sid}  (true {true} GSM)", fontsize=10)
        axes[r, 1].imshow(img)
        if args.mode == "signed":
            m = float(np.abs(cam).max()) + 1e-8
            im = axes[r, 1].imshow(cam / m, cmap="bwr", vmin=-1, vmax=1, alpha=0.5)
            up = 100 * cam.clip(min=0).sum() / (np.abs(cam).sum() + 1e-8)
            axes[r, 1].set_title(f"model says {pred:.0f} GSM  |  {up:.0f}% of evidence pushes up", fontsize=10)
        else:
            pos = np.clip(cam, 0, None)
            axes[r, 1].imshow(pos / (pos.max() + 1e-8), cmap="jet", alpha=0.45)
            axes[r, 1].set_title(f"Grad-CAM  (model says {pred:.0f} GSM)", fontsize=10)
        for a in axes[r]:
            a.axis("off")
    note = "red = pushes GSM up, blue = pushes GSM down" if args.mode == "signed" else "regions pushing GSM up"
    fig.suptitle(f"Grad-CAM ({note}), {Path(args.model).stem}\n(deployed model, trained on all swatches)",
                 fontsize=11)
    fig.tight_layout()
    out = C.OUT_DIR / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gradcam_{args.mode}_{Path(args.model).stem.replace('gsmnet_', '')}.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

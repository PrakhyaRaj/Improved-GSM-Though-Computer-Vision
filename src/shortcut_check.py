"""Edge-shortcut check: does the model read the weave, or the darker frame edges (vignetting)?

Two tests on every CoE frame, using a saved model (no retraining):

1. OCCLUSION. Predict GSM on the whole frame, then again with
     (a) the outer BORDER band greyed out (the frame edges), and
     (b) a CENTRE block of the SAME AREA greyed out.
   If greying out the edges moves predictions much more than greying out an equal area of the centre,
   the model leans on the edges. Similar shifts = no special reliance on edges.

2. VIGNETTING vs GSM. Measure how much darker the border is than the centre in each swatch, and
   check whether that darkening correlates with true GSM (Spearman). If it does, edge brightness alone
   could leak GSM information - a shortcut the model could exploit.

Note: this tests what the model RELIES ON, so using the deployed model (trained on all swatches) is
valid here; it is not an accuracy test.

Run:  python src/shortcut_check.py --model models/gsmnet_resnet18_log_huber_fn_src_mt.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta
from dataset import from_target, to_tensor
from predict import load_model
from train_cv import device

BORDER = 0.12   # border band width as a fraction of each side -> about 40% of the frame area


def masks(h, w):
    by, bx = int(round(BORDER * h)), int(round(BORDER * w))
    border = np.ones((h, w), bool)
    border[by:h - by, bx:w - bx] = False
    # centre block with the same area as the border band, same aspect ratio as the frame
    frac = border.mean()
    ch, cw = int(round(h * frac ** 0.5)), int(round(w * frac ** 0.5))
    centre = np.zeros((h, w), bool)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    centre[y0:y0 + ch, x0:x0 + cw] = True
    return border, centre


@torch.no_grad()
def predict_array(model, ck, arr, dev):
    x = to_tensor(Image.fromarray(arr)).unsqueeze(0).to(dev)
    f = None
    if ck["fabric_to_idx"]:
        idx = ck["fabric_to_idx"].get("junior", 0) if ck["label_col"] == "source" else 0
        f = torch.tensor([idx], device=dev)
    z = model(x, f).item()
    return float(from_target(z * ck["y_std"] + ck["y_mean"], ck["target"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.ROOT / "models" / f"gsmnet_{C.BACKBONE}.pt"))
    args = ap.parse_args()
    dev = device()
    model, ck = load_model(args.model, dev)
    df = load_meta()
    df = df[df.source == "junior"].reset_index(drop=True)

    rows = []
    for _, r in df.iterrows():
        img = Image.open(C.ROOT / r.image).convert("RGB")
        s = ck["scale"]
        img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
        arr = np.asarray(img).copy()
        h, w = arr.shape[:2]
        border, centre = masks(h, w)
        grey = arr.reshape(-1, 3).mean(0).astype(np.uint8)          # this frame's mean colour
        a_border, a_centre = arr.copy(), arr.copy()
        a_border[border] = grey
        a_centre[centre] = grey
        lum = arr.mean(axis=2)
        rows.append(dict(swatch_id=r.swatch_id, gsm=r.gsm,
                         full=predict_array(model, ck, arr, dev),
                         no_border=predict_array(model, ck, a_border, dev),
                         no_centre=predict_array(model, ck, a_centre, dev),
                         vignette=lum[border].mean() / max(lum[~border].mean(), 1e-6)))
    fr = pd.DataFrame(rows)
    fr["shift_border"] = (fr.no_border - fr.full).abs()
    fr["shift_centre"] = (fr.no_centre - fr.full).abs()
    sw = fr.groupby("swatch_id").agg(gsm=("gsm", "first"), shift_border=("shift_border", "mean"),
                                     shift_centre=("shift_centre", "mean"), vignette=("vignette", "mean"))

    print(f"\nOcclusion test, {Path(args.model).stem} - {len(sw)} swatches, {len(fr)} frames")
    print(f"  grey-out area: {100 * masks(336, 448)[0].mean():.0f}% of the frame for both border and centre")
    print(f"  mean |shift| when the BORDER is greyed out: {sw.shift_border.mean():.1f} GSM "
          f"(median {sw.shift_border.median():.1f})")
    print(f"  mean |shift| when the CENTRE is greyed out: {sw.shift_centre.mean():.1f} GSM "
          f"(median {sw.shift_centre.median():.1f})")
    stat, p = wilcoxon(sw.shift_border, sw.shift_centre)
    ratio = sw.shift_border.mean() / max(sw.shift_centre.mean(), 1e-6)
    print(f"  border / centre shift ratio: {ratio:.2f}   (paired Wilcoxon p = {p:.3f})")
    if ratio > 1.5 and p < 0.05:
        verdict = "the model relies MORE on the frame edges than on the centre -> possible vignetting shortcut"
    elif ratio < 1 / 1.5 and p < 0.05:
        verdict = "the model relies more on the CENTRE than the edges -> no sign of an edge shortcut"
    else:
        verdict = "no significant difference between edges and centre -> no sign of special edge reliance"
    print(f"  verdict: {verdict}")

    rho, pv = spearmanr(sw.vignette, sw.gsm)
    print(f"\nVignetting (border / centre brightness): mean {sw.vignette.mean():.3f}, "
          f"range {sw.vignette.min():.3f}-{sw.vignette.max():.3f}")
    print(f"  Spearman correlation with true GSM: rho = {rho:+.2f} (p = {pv:.3f}) -> "
          + ("edge brightness carries GSM information: a shortcut is POSSIBLE" if pv < 0.05
             else "edge brightness does not track GSM"))

    C.OUT_DIR.mkdir(exist_ok=True)
    out = C.OUT_DIR / f"shortcut_check_{Path(args.model).stem.replace('gsmnet_', '')}.csv"
    sw.round(3).to_csv(out)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()

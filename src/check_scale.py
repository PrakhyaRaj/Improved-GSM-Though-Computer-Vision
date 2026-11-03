"""Do the new photos (data/raw/new_data) show the fabric at the same size as the juniors' photos?

The model reads thread spacing in PIXELS, so 1 mm must be the same number of pixels in every photo.
The juniors' capture height is unknown, so we compare the two collections on fabrics of similar
weight: the dominant weave repeat (pixels, from the 2-D FFT) should be similar if the scale matches.
Also compares brightness and edge darkening (vignetting).

Run:  python src/check_scale.py                  (after prepare_data.py)
      python src/check_scale.py --ruler-px-per-mm 150
         -> if you photographed a mm ruler at the new setup and measured its pixels per mm
            (in Paint: pixel distance between two marks 10 mm apart / 10)
Prints a suggested value for COLLECTION_SCALE["new_data"] in src/config.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from scale_utils import yarn_period_px

# weight windows where both collections have fabrics
WINDOWS = [(95, 115, "light 95-115"), (130, 190, "medium 130-190"), (200, 260, "heavy 200-260")]


def light_stats(path):
    g = np.asarray(Image.open(path).convert("L"), float)
    h, w = g.shape
    b = int(0.12 * min(h, w))
    centre = g[h // 4:3 * h // 4, w // 4:3 * w // 4].mean()
    border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()]).mean()
    return g.mean(), border / max(centre, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruler-px-per-mm", type=float, default=None,
                    help="measured pixels per mm of the NEW setup (640x480 photos of a ruler)")
    args = ap.parse_args()
    m = pd.read_csv(C.META_CSV)
    m = m[m.keep]
    if "collection" not in m or (m.collection == "new_data").sum() == 0:
        raise SystemExit("no new_data rows in metadata.csv - run python src/prepare_data.py first")
    print(f"measuring {len(m)} photos (about a minute)...")
    m["period_px"] = [yarn_period_px(C.ROOT / p) for p in m.image]
    ls = [light_stats(C.ROOT / p) for p in m.image]
    m["brightness"] = [a for a, _ in ls]
    m["edge_ratio"] = [b for _, b in ls]
    sizes = {Image.open(C.ROOT / p).size for p in m.image}
    print(f"photo sizes found: {sorted(sizes)}  (all should be (640, 480))")

    sw = m.groupby(["collection", "swatch_id"]).agg(gsm=("gsm", "first"), period=("period_px", "median"),
                                                   bright=("brightness", "mean"), edge=("edge_ratio", "mean")).reset_index()
    print("\nweave repeat (pixels, median per fabric) in weight windows both collections cover:")
    print(f"  {'window':<16}{'juniors':>16}{'new':>16}{'ratio juniors/new':>20}")
    ratios, weights = [], []
    for lo, hi, name in WINDOWS:
        j = sw[(sw.collection == "junior") & sw.gsm.between(lo, hi)]
        n = sw[(sw.collection == "new_data") & sw.gsm.between(lo, hi)]
        if len(j) < 2 or len(n) < 2:
            print(f"  {name:<16}{'(n=' + str(len(j)) + ')':>16}{'(n=' + str(len(n)) + ')':>16}{'too few to compare':>20}")
            continue
        r = j.period.median() / n.period.median()
        ratios.append(r); weights.append(min(len(j), len(n)))
        print(f"  {name:<16}{j.period.median():>9.1f} (n={len(j):>2}){n.period.median():>9.1f} (n={len(n):>2}){r:>20.2f}")

    for coll, g in sw.groupby("collection"):
        print(f"\n{coll}: mean brightness {g.bright.mean():.0f}/255, edge/centre brightness {g.edge.mean():.2f}"
              f" (1.00 = no edge darkening)")

    print("\n--- suggestion ---")
    if args.ruler_px_per_mm:
        js = C.ROOT / "data" / "fabricnet_scale.json"
        info = json.loads(js.read_text()) if js.exists() else {}
        fn_pxmm, fn_scale = info.get("fabricnet_px_per_mm"), info.get("fabricnet_scale")
        if fn_pxmm and fn_scale:
            junior_pxmm = fn_pxmm * fn_scale / C.SCALE        # same mm after resizing
            s = C.SCALE * junior_pxmm / args.ruler_px_per_mm
            print(f"juniors' photos (from the FabricNET calibration): ~{junior_pxmm:.0f} px/mm; new setup "
                  f"(ruler): {args.ruler_px_per_mm:.0f} px/mm")
            print(f'=> set COLLECTION_SCALE = {{"junior": {C.SCALE}, "new_data": {s:.3f}}} in src/config.py')
            return
        print("fabricnet_scale.json lacks the px/mm calibration; falling back to the weave comparison.")
    if not ratios:
        print("not enough overlapping fabrics to compare; photograph a mm ruler and use --ruler-px-per-mm")
        return
    r = float(np.average(ratios, weights=weights))
    spread = max(ratios) - min(ratios) if len(ratios) > 1 else 0.0
    print(f"weighted ratio juniors/new = {r:.2f}" + (f" (windows disagree by {spread:.2f})" if len(ratios) > 1 else ""))
    if abs(r - 1) < 0.10:
        print("=> within 10%: the two setups show the fabric at about the same size. Keep new_data at "
              f"{C.SCALE} (no change).")
    else:
        s = C.SCALE * r
        print(f"=> the new photos look {'more' if r < 1 else 'less'} magnified by about {abs(1 - r) * 100:.0f}%.")
        print(f'   set COLLECTION_SCALE = {{"junior": {C.SCALE}, "new_data": {s:.3f}}} in src/config.py')
    if len(ratios) > 1 and spread > 0.2:
        print("   caution: the windows disagree a lot (different fabric types); a ruler photo would settle it.")
    print("note: this compares DIFFERENT fabrics of similar weight, so it is an approximation.")


if __name__ == "__main__":
    main()

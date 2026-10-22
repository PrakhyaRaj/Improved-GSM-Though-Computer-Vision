"""Prepare FabricNET (Seçkin et al., 2023; CC BY-NC-SA 4.0) for use with this project.

Put the downloaded files in data/fabricnet/ :
    data/fabricnet/W001.jpg ... W130.jpg
    data/fabricnet/FabricNet_parameters.xlsx

Run:  python src/prepare_fabricnet.py
      python src/prepare_fabricnet.py --junior-px-per-mm 150     (if you measured a ruler)
      python src/prepare_fabricnet.py --gsm-col "Specific mass"  (if auto-detect picks wrong)

What it does
 1. Reads the label sheet, finds the image-id, GSM, weft and warp columns (prints them - CHECK).
 2. Measures the weave period of every image (FFT) and, from FabricNET's known thread counts,
    FabricNET's pixels-per-mm.
 3. Puts both microscopes on the same physical scale:
      - with --junior-px-per-mm (ruler photo): exact
      - otherwise: assumes light fabrics (<=110 GSM) in both datasets have similar thread density,
        and matches their median weave period. An approximation - it is printed so you can judge it.
 4. Writes data/fabricnet_meta.csv (one row per image; images with identical labels = one fabric = one group;
    warp/weft thread counts kept for multi-task learning).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from scale_utils import yarn_period_px

FN_DIR = C.ROOT / "data" / "fabricnet"
FN_META = C.ROOT / "data" / "fabricnet_meta.csv"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def find_col(cols, patterns, override=None):
    if override:
        if override not in cols:
            raise SystemExit(f"column '{override}' not found. Columns: {list(cols)}")
        return override
    for p in patterns:
        for c in cols:
            if re.search(p, str(c), re.I):
                return c
    return None


def norm_id(v):
    """'W001', 'w1', 1, 1.0 -> 'W001'"""
    s = str(v).strip()
    m = re.search(r"(\d+)", s)
    return f"W{int(m.group(1)):03d}" if m else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=None)
    ap.add_argument("--id-col"); ap.add_argument("--gsm-col")
    ap.add_argument("--weft-col"); ap.add_argument("--warp-col")
    ap.add_argument("--junior-px-per-mm", type=float, default=None,
                    help="measured from a ruler photo at the juniors' zoom (full-resolution pixels)")
    args = ap.parse_args()

    xlsx = Path(args.xlsx) if args.xlsx else next(FN_DIR.glob("*.xls*"), None)
    if xlsx is None or not xlsx.exists():
        raise SystemExit(f"no .xlsx found in {FN_DIR}")
    imgs = {p.stem.upper(): p for p in FN_DIR.iterdir() if p.suffix.lower() in IMG_EXT}
    if not imgs:
        raise SystemExit(f"no images in {FN_DIR}")

    lab = pd.read_excel(xlsx)
    print(f"label sheet: {xlsx.name}  shape={lab.shape}\ncolumns: {list(lab.columns)}")
    print(lab.head(5).to_string(), "\n")

    id_col = find_col(lab.columns, [r"^id$", r"image", r"file", r"name", r"sample", r"code", r"no"], args.id_col)
    if id_col is None:  # fall back: first column whose values look like W001 / numbers
        id_col = lab.columns[0]
    gsm_col = find_col(lab.columns, [r"gsm", r"specific\s*mass", r"g\s*/\s*m", r"mass", r"weight"], args.gsm_col)
    weft_col = find_col(lab.columns, [r"weft", r"pick"], args.weft_col)
    warp_col = find_col(lab.columns, [r"warp", r"end"], args.warp_col)
    print(f"using -> id: {id_col!r} | GSM: {gsm_col!r} | weft: {weft_col!r} | warp: {warp_col!r}")
    if gsm_col is None:
        raise SystemExit("could not find the GSM column - pass --gsm-col '<name>'")

    lab["_id"] = lab[id_col].map(norm_id)
    lab["gsm"] = pd.to_numeric(lab[gsm_col], errors="coerce")
    lab = lab[lab._id.isin(imgs) & lab.gsm.notna()].copy()
    print(f"matched {len(lab)} labelled images (of {len(imgs)} image files)")
    if len(lab) == 0:
        raise SystemExit("no label rows matched image names - pass --id-col")
    if not (60 <= lab.gsm.median() <= 400):
        print(f"WARNING: median 'GSM' is {lab.gsm.median():.1f} - is this really g/m^2? check --gsm-col")

    # ---- group images into physical fabrics ----
    # FabricNET has several photos per fabric (e.g. images 1-5 share every label). Images with an identical
    # (GSM, warp, weft, texture) label are treated as ONE fabric: one sampling weight in training, one
    # prediction (frame average) in the external test. Conservative: two genuinely different fabrics with
    # identical specs would be merged, never split.
    tex_col = find_col(lab.columns, [r"texture", r"weave"], None)
    key_cols = [c for c in [gsm_col, warp_col, weft_col, tex_col] if c is not None]
    lab["fabric"] = lab.groupby(key_cols, sort=False).ngroup().map(lambda k: f"FN_F{k + 1:03d}")
    n_fab = lab.fabric.nunique()
    print(f"{len(lab)} images -> {n_fab} distinct fabrics (grouped by {key_cols}); "
          f"images per fabric: min {lab.fabric.value_counts().min()}, max {lab.fabric.value_counts().max()}")
    is_plain = lab[tex_col].astype(str).str.lower().str.contains("plain") if tex_col else pd.Series(True, index=lab.index)

    # ---- scale matching ----
    lab["period_px"] = [yarn_period_px(imgs[i]) for i in lab._id]
    fab = lab.groupby("fabric").agg(gsm=("gsm", "first"), period_px=("period_px", "median"))
    fab["plain"] = is_plain.groupby(lab.fabric).first()
    fn_pxmm = None
    if weft_col is not None and warp_col is not None:
        dens = (pd.to_numeric(lab[weft_col], errors="coerce") + pd.to_numeric(lab[warp_col], errors="coerce")) / 2
        fab["threads_per_mm"] = (dens / 10.0).groupby(lab.fabric).first()      # threads/cm -> threads/mm
        # plain weave repeats every thread, so its spectral peak = thread spacing; twill/satin may not
        ref = fab[fab.plain] if fab.plain.sum() >= 5 else fab
        est = ref.period_px * ref.threads_per_mm
        fn_pxmm = float(est.median())
        r = np.corrcoef(ref.period_px, 1 / ref.threads_per_mm)[0, 1] if len(ref) > 2 else float("nan")
        print(f"FabricNET px/mm from thread counts ({'plain-weave' if ref is not fab else 'all'} fabrics, "
              f"n={len(ref)}): {fn_pxmm:.1f}  (IQR {est.quantile(.25):.0f}-{est.quantile(.75):.0f}; "
              f"period vs 1/density corr = {r:.2f}, want > 0.5)")

    jm = pd.read_csv(C.META_CSV)
    jm = jm[jm.keep]
    j_light = jm[jm.gsm <= 110].sample(min(60, (jm.gsm <= 110).sum()), random_state=0)
    j_period = float(np.median([yarn_period_px(C.ROOT / p) for p in j_light.image]))
    light = fab[(fab.gsm <= 110) & fab.plain]
    if len(light) < 3:
        light = fab[fab.gsm <= 110]
    if len(light) >= 3:
        f_period = float(light.period_px.median())
        print(f"FabricNET fabrics used for matching: {len(light)} light ones (plain weave preferred)")
    else:
        f_period = float(fab.period_px.median())
        print(f"FabricNET: under 3 light fabrics, matching on all {len(fab)} fabrics instead (weaker)")

    if args.junior_px_per_mm and fn_pxmm:
        ratio = args.junior_px_per_mm / fn_pxmm            # junior px per FabricNET px (same mm)
        how = "ruler measurement + FabricNET thread counts"
    else:
        ratio = j_period / f_period                       # same light fabrics -> same physical period
        how = "matched median weave period of light fabrics (<=110 GSM) - approximation"
        if fn_pxmm:
            print(f"implied juniors' px/mm ~ {fn_pxmm * ratio:.1f}")
    fn_scale = C.SCALE * ratio
    print(f"\nlight-fabric weave period: juniors {j_period:.1f} px, FabricNET {f_period:.1f} px")
    print(f"scale method: {how}\n=> FabricNET images resized by {fn_scale:.3f} (juniors use {C.SCALE})")

    from PIL import Image
    sz = Image.open(next(iter(imgs.values()))).size
    short = min(sz) * fn_scale
    if short < C.CROP + 16:
        raise SystemExit(f"scaled FabricNET short side = {short:.0f}px < crop {C.CROP}+16: the two microscopes differ "
                         "too much for automatic matching. Measure a ruler and pass --junior-px-per-mm.")

    out = pd.DataFrame({
        "image": [imgs[i].relative_to(C.ROOT).as_posix() for i in lab._id],
        "gsm": lab.gsm.values, "swatch_id": lab.fabric.values, "serial": lab._id.values,
        "fabric_type": "", "keep": True, "drop_reason": "",
        "fold_folder": -1, "fold_gsm": -1, "group_gsm": lab.fabric.values,
        "source": "fabricnet", "scale": fn_scale,
        "warp": pd.to_numeric(lab[warp_col], errors="coerce").values if warp_col else np.nan,
        "weft": pd.to_numeric(lab[weft_col], errors="coerce").values if weft_col else np.nan,
        "weave": lab[tex_col].astype(str).str.lower().values if tex_col else "",
    })
    out.to_csv(FN_META, index=False)
    (C.ROOT / "data" / "fabricnet_scale.json").write_text(json.dumps(
        {"fabricnet_scale": fn_scale, "junior_scale": C.SCALE, "method": how,
         "junior_period_px": j_period, "fabricnet_period_px": f_period, "fabricnet_px_per_mm": fn_pxmm}, indent=2))
    g = fab.gsm
    print(f"\nsaved {FN_META}: {len(out)} images of {len(fab)} fabrics, GSM {g.min():.0f}-{g.max():.0f} | fabrics "
          f"<=110: {(g <= 110).sum()}  111-200: {((g > 110) & (g <= 200)).sum()}  >200: {(g > 200).sum()}")


if __name__ == "__main__":
    main()

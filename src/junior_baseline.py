"""Re-test the EARLIER approach fairly, with the recipe from its own code, on our held-out folds.

Earlier recipe (from its train.py / model.py / dataset.py / predict.py):
  - fabric "categories" defined only by GSM range (gsm_ranges.json); one model per category, trained on
    the images whose GSM falls in that range
  - ResNet-18 (ImageNet weights), ALL layers trained, head 512 -> 128 -> 1 with a SIGMOID output
  - target = (GSM - range_min) / (range_max - range_min), clipped to 0-1; output stretched back and clamped
  - images stretched to 224x224, no augmentation, no ImageNet normalisation
  - Adam lr 1e-4, MSE loss, batch 16, 3 epochs
  - at use time the user picks the category

Two ways of choosing the category at test time (both are produced in one run):
  oracle - told the CORRECT category (narrowest range containing the true GSM). Because categories ARE
           GSM bands, this hands the model most of the answer. Run with --untrained to see that even a
           network that was never trained scores well this way (the band, not the model, does the work).
  blind  - the user does not know the GSM (the realistic case), so the category is picked at random;
           repeated over 20 draws and averaged.
Predictions of all photos of a swatch are averaged (generous: the original used one photo).

Split modes:
  grouped (default) - our honest 5-fold split: tested only on swatches it never saw
  random            - photos split at random (photos of one swatch on both sides): leaky
  train             - trained on everything and tested on the same photos, like the original demo

Run:  python src/junior_baseline.py                 (~20-40 min on CPU)
      python src/junior_baseline.py --untrained     (~2 min: control, no training at all)
      python src/junior_baseline.py --split train   (~5-10 min: tested on its own training photos)
Writes outputs/oof_junior_oracle_<split>[_untrained].csv and outputs/junior_blind_<split>[_untrained].csv
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta, report, to_swatch_level
from train_cv import device

# exactly the earlier config/gsm_ranges.json
RANGES = {"lightweight_cotton": (80, 140), "mediumweight_cotton": (150, 200),
          "heavyweight_cotton": (200, 300), "linen": (150, 250), "heavyweight_denim": (350, 480)}
TF = T.Compose([T.Resize((224, 224)), T.ToTensor()])        # stretch, no normalisation (as in the original)


class EarlierNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        base.fc = nn.Sequential(nn.Linear(base.fc.in_features, 128), nn.ReLU(), nn.Linear(128, 1), nn.Sigmoid())
        self.model = base

    def forward(self, x):
        return self.model(x).squeeze(1)


class DS(Dataset):
    def __init__(self, df, lo, hi):
        self.p, self.g, self.lo, self.hi = df.image.tolist(), df.gsm.tolist(), lo, hi

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        x = TF(Image.open(C.ROOT / self.p[i]).convert("RGB"))
        y = min(1.0, max(0.0, (self.g[i] - self.lo) / (self.hi - self.lo)))
        return x, torch.tensor(y, dtype=torch.float32)


def train_category(df, lo, hi, args, dev):
    model = EarlierNet(pretrained=not args.no_pretrained).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    dl = DataLoader(DS(df, lo, hi), batch_size=16, shuffle=True)
    model.train()
    for _ in range(args.epochs):
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


def oracle_category(g, available):
    inside = [c for c in available if RANGES[c][0] <= g <= RANGES[c][1]]
    if inside:
        return min(inside, key=lambda c: RANGES[c][1] - RANGES[c][0])
    return min(available, key=lambda c: min(abs(g - RANGES[c][0]), abs(g - RANGES[c][1])))


@torch.no_grad()
def predict(model, path, lo, hi, dev):
    d = model(TF(Image.open(C.ROOT / path).convert("RGB")).unsqueeze(0).to(dev)).item()
    d = min(1.0, max(0.0, d))
    return lo + d * (hi - lo)


def run_fold(tr, te, args, dev, tag=""):
    models_ = {}
    for cat, (lo, hi) in RANGES.items():
        sub = tr[(tr.gsm >= lo) & (tr.gsm <= hi)]
        if len(sub) == 0:
            continue                                   # e.g. heavyweight_denim: no data at all
        t0 = time.time()
        models_[cat] = train_category(sub, lo, hi, args, dev)
        print(f"{tag}trained {cat:<20} on {len(sub):>3} images / {sub.swatch_id.nunique():>2} swatches "
              f"({time.time() - t0:.0f}s)", flush=True)
    cats = list(models_)
    allp = np.array([[predict(models_[c], r.image, *RANGES[c], dev) for c in cats] for _, r in te.iterrows()])
    oracle = np.array([allp[i, cats.index(oracle_category(g, cats))] for i, g in enumerate(te.gsm)])
    return oracle, allp, cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="grouped", choices=["grouped", "random", "train"])
    ap.add_argument("--epochs", type=int, default=3, help="the earlier main script used 3")
    ap.add_argument("--untrained", action="store_true", help="control: skip training (0 epochs)")
    ap.add_argument("--draws", type=int, default=20, help="random category draws for the blind setting")
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()
    random.seed(C.SEED); np.random.seed(C.SEED); torch.manual_seed(C.SEED)
    dev = device()
    df = load_meta()
    df = df[df.source == "junior"].reset_index(drop=True)
    if args.untrained:
        args.epochs = 0
    df["pred"] = np.nan
    blind_rows = []
    rng = np.random.default_rng(C.SEED)

    def store(idx, oracle, allp, cats):
        df.loc[idx, "pred"] = oracle
        sub = df.loc[idx]
        for d in range(args.draws):              # same random pick for every photo of a swatch
            pick = {s: rng.integers(len(cats)) for s in sub.swatch_id.unique()}
            for j, (i, r) in enumerate(sub.iterrows()):
                blind_rows.append((d, r.swatch_id, r.gsm, allp[j, pick[r.swatch_id]]))

    t0 = time.time()
    if args.split == "train":
        df["fold"] = -1
        store(df.index, *run_fold(df, df, args, dev, "[all] "))
        name = "train"
    else:
        if args.split == "random":
            from sklearn.model_selection import KFold
            df["fold"] = -1
            for k, (_, te) in enumerate(KFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df)):
                df.loc[te, "fold"] = k
            name = "random"
        else:
            df["fold"] = df["fold_gsm"]
            name = "gsm"
        for k in sorted(df.fold.unique()):
            tr, te = df[df.fold != k], df[df.fold == k]
            print(f"\n--- fold {k}: test {te.swatch_id.nunique()} swatches ---", flush=True)
            store(te.index, *run_fold(tr, te, args, dev, f"[fold {k}] "))
    suffix = name + ("_untrained" if args.untrained else "")
    label = {"gsm": "held-out swatches", "random": "a random photo split (leaky)",
             "train": "its own training photos"}[name] + (" - UNTRAINED control" if args.untrained else "")
    C.OUT_DIR.mkdir(exist_ok=True)

    sw = to_swatch_level(df, "pred")
    report(f"EARLIER APPROACH, told the correct weight band, on {label}", sw)
    sw.to_csv(C.OUT_DIR / f"oof_junior_oracle_{suffix}.csv", index=False)

    b = pd.DataFrame(blind_rows, columns=["draw", "swatch_id", "gsm", "pred"])
    b = b.groupby(["draw", "swatch_id"]).agg(gsm=("gsm", "first"), pred=("pred", "mean")).reset_index()
    b.to_csv(C.OUT_DIR / f"junior_blind_{suffix}.csv", index=False)
    from common import metrics
    per = pd.DataFrame([metrics(g.gsm, g.pred) for _, g in b.groupby("draw")])
    print(f"\n=== EARLIER APPROACH, weight band NOT known (random pick, {args.draws} draws), on {label} ===")
    print(f"  MAE {per.MAE.mean():.1f} (range over draws {per.MAE.min():.1f}-{per.MAE.max():.1f}) | "
          f"MRE {per.MRE_pct.mean():.1f}% | within ±10 GSM {per.within_10gsm_pct.mean():.0f}%")
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> outputs/oof_junior_oracle_{suffix}.csv, "
          f"outputs/junior_blind_{suffix}.csv")


if __name__ == "__main__":
    main()

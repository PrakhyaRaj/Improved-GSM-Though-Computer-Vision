"""Test the teammate's "Domain-Augmented ResNet-18" recipe under OUR testing protocol, so the two
approaches can be compared on exactly the same unseen fabrics.

Recipe (from her model card, gsm_resnet18_best_production.pth):
  - ResNet-18 (ImageNet), all layers trained, head 512 -> 256 -> ReLU -> Dropout 0.3 -> 1, raw GSM target
  - train: RandomResizedCrop(224, scale 0.6-1.0), ColorJitter(0.2, 0.2), H/V flips, RandomRotation(15)
  - test : Resize((224, 224)) (the 640x480 photo is stretched), ImageNet normalisation
  - SmoothL1Loss(beta=5), AdamW lr 5e-4 wd 1e-4, cosine T_max=35 to 1e-6, batch 32, 35 epochs
  - local photos + FabricNET

Protocol (ours): 5-fold grouped cross-validation on data/metadata.csv (fold_gsm), FabricNET always in
training and never scored, predictions averaged per fabric. Every local fabric is tested exactly once.

Her checkpoint was the epoch with the lowest MAPE on the same validation set she reports, which flatters
the score. This script reports BOTH: the last epoch (honest) and the best epoch picked on the test fold
(her method), so the size of that bias is visible.

Run:  python src/teammate_recipe_cv.py            (GPU: minutes; CPU: a few hours)
Writes outputs/oof_teammate_gsm.csv (last epoch) so evaluate.py / significance.py can use it.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta, metrics, report, to_swatch_level
from train_cv import device

NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TF_TRAIN = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.ColorJitter(0.2, 0.2),
                      T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15), T.ToTensor(), NORM])
TF_TEST = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone.fc = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.backbone(x).squeeze(1)


class DS(Dataset):
    def __init__(self, df, tf):
        self.p, self.g, self.tf = df.image.tolist(), df.gsm.astype(float).tolist(), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(Image.open(C.ROOT / self.p[i]).convert("RGB")), torch.tensor(self.g[i], dtype=torch.float32)


@torch.no_grad()
def predict(model, df, dev, bs=64):
    model.eval()
    out = []
    for x, _ in DataLoader(DS(df, TF_TEST), batch_size=bs, num_workers=C.NUM_WORKERS):
        out.append(model(x.to(dev)).cpu().numpy())
    return np.clip(np.concatenate(out), 50.0, None)       # her inference floors at 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--no-pretrained", action="store_true", help="offline smoke test only")
    args = ap.parse_args()
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    dev = device()
    df = load_meta(extra_fabricnet=True)
    df["fold"] = df["fold_gsm"].fillna(-1).astype(int)
    local = df[df.fold >= 0]
    print(f"device {dev} | {local.swatch_id.nunique()} local fabrics in {local.fold.nunique()} folds, "
          f"{(df.fold < 0).sum()} FabricNET photos always in training")
    last = pd.Series(np.nan, index=df.index)
    best_per_epoch = []                                   # [fold][epoch] -> swatch-level MAPE on the test fold
    epoch_preds = {}
    t0 = time.time()
    for k in sorted(local.fold.unique()):
        tr, te = df[df.fold != k], df[df.fold == k]
        model = Net(pretrained=not args.no_pretrained).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        loss_fn = nn.SmoothL1Loss(beta=5.0)
        dl = DataLoader(DS(tr, TF_TRAIN), batch_size=32, shuffle=True, num_workers=C.NUM_WORKERS, drop_last=True)
        for ep in range(args.epochs):
            model.train()
            for x, y in dl:
                x, y = x.to(dev), y.to(dev)
                loss = loss_fn(model(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
            p = predict(model, te, dev)
            epoch_preds[(k, ep)] = p
            sw = to_swatch_level(te.assign(pred=p))
            mape = metrics(sw.gsm, sw.pred)["MRE_pct"]
            print(f"[fold {k}] epoch {ep + 1:>2}/{args.epochs}  test-fold MAPE {mape:5.1f}%  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        last.loc[te.index] = epoch_preds[(k, args.epochs - 1)]

    loc = df.fold >= 0
    sw_last = to_swatch_level(df[loc].assign(pred=last[loc]))
    report("TEAMMATE RECIPE, last epoch (honest)", sw_last)
    # her selection rule: per fold, keep the epoch with the best MAPE ON THAT SAME TEST FOLD
    best = pd.Series(np.nan, index=df.index)
    for k in sorted(local.fold.unique()):
        te = df[df.fold == k]
        scores = [metrics(*(lambda s: (s.gsm, s.pred))(to_swatch_level(te.assign(pred=epoch_preds[(k, e)]))))["MRE_pct"]
                  for e in range(args.epochs)]
        best.loc[te.index] = epoch_preds[(k, int(np.argmin(scores)))]
    sw_best = to_swatch_level(df[loc].assign(pred=best[loc]))
    report("TEAMMATE RECIPE, best epoch picked on the test fold (optimistic, her method)", sw_best)
    C.OUT_DIR.mkdir(exist_ok=True)
    sw_last.to_csv(C.OUT_DIR / "oof_teammate_gsm.csv", index=False)
    print(f"\nsaved outputs/oof_teammate_gsm.csv  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

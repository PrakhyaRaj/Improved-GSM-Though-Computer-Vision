"""Step 3: train + evaluate the unified CNN with grouped 5-fold cross-validation.

Every fold: train on 4/5 of the juniors' swatches (+ all FabricNET fabrics if --fabricnet), predict the
held-out 1/5 of the juniors' swatches (never seen in training). Frame predictions are averaged into one
prediction per swatch; MAE/RMSE/MRE/R2 are computed on the 37 swatch-level out-of-fold predictions.
The test set is ALWAYS the juniors' 37 swatches, so every configuration is directly comparable.

Hyper-parameters are fixed BEFORE looking at results. No early stopping on the test fold.

Run (examples):
  python src/train_cv.py --group gsm                                   # original setup
  python src/train_cv.py --group gsm --target log --loss huber          # improvement 1
  python src/train_cv.py --group gsm --target log --loss huber --fabricnet --source-emb   # improvement 2
  python src/train_cv.py --group gsm --target log --loss huber --fabricnet --source-emb --multitask  # + thread density
  python src/train_cv.py --split random                                 # leakage study (image-wise split)
  python src/train_cv.py --epochs 2 --repeats 1 --no-pretrained         # offline smoke test
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from common import load_meta, report, to_swatch_level
from dataset import AUX_COLS, FrameDataset, from_target, to_target
from model import GSMNet


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def add_args(ap):
    ap.add_argument("--backbone", default=C.BACKBONE, choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--freeze-upto", default=None, help="resnet18: layer1..layer4 | effnet: 0..8")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--repeats", type=int, default=4, help="samples per epoch = frames x repeats")
    ap.add_argument("--target", default="gsm", choices=["gsm", "log"], help="regress GSM or log(GSM)")
    ap.add_argument("--loss", default=C.LOSS, choices=["mse", "huber"])
    ap.add_argument("--fabricnet", action="store_true", help="add FabricNET fabrics to every training fold")
    ap.add_argument("--source-emb", action="store_true",
                    help="give the model a learned 'which microscope' embedding (use with --fabricnet)")
    ap.add_argument("--multitask", action="store_true",
                    help="also predict thread density (warp, weft); needs --fabricnet (only FabricNET has counts)")
    ap.add_argument("--aux-weight", type=float, default=0.5, help="weight of the thread-density loss")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests only)")


def finish_args(args):
    if args.freeze_upto is None:
        args.freeze_upto = C.FREEZE_UPTO if args.backbone == "resnet18" else "3"
    if args.source_emb and not args.fabricnet:
        raise SystemExit("--source-emb only makes sense together with --fabricnet")
    if args.multitask and not args.fabricnet:
        raise SystemExit("--multitask needs --fabricnet (thread counts exist only in FabricNET)")
    return args


def run_tag(args):
    t = args.backbone
    if args.target == "log": t += "_log"
    if args.loss == "huber": t += "_huber"
    if args.fabricnet: t += "_fn"
    if args.source_emb: t += "_src"
    if args.multitask: t += "_mt"
    return t


def label_vocab(df, col):
    labels = sorted({f for f in df[col].fillna("").astype(str) if f})
    return {f: i + 1 for i, f in enumerate(labels)}   # 0 = unknown


def train_model(train_df, args, dev, log_prefix=""):
    """Train one model. Returns (model, info) where info holds everything needed to predict."""
    label_col = "source" if args.source_emb else "fabric_type"
    sw = train_df.groupby("swatch_id").gsm.first()
    yt = to_target(sw.values, args.target)
    y_mean, y_std = float(yt.mean()), float(yt.std())      # target stats from TRAIN swatches only
    fab = label_vocab(train_df, label_col)
    aux_stats, n_aux = None, 0
    if args.multitask:
        known = train_df[AUX_COLS].astype(float).dropna()
        aux_stats = {"mean": known.mean().values.astype(np.float32), "std": known.std().values.astype(np.float32)}
        n_aux = len(AUX_COLS)
    init = getattr(args, "init", None)
    ck0 = torch.load(init, map_location="cpu", weights_only=False) if init else None
    if ck0 is not None:
        # continue from an earlier model: keep ITS target scaling so its head still means the same thing
        y_mean, y_std = float(ck0["y_mean"]), float(ck0["y_std"])
        if ck0.get("aux_stats") is not None:
            aux_stats = ck0["aux_stats"]
        if set(ck0.get("fabric_to_idx") or {}) != set(fab):
            raise SystemExit(f"--init model was trained with different sources {ck0.get('fabric_to_idx')} vs {fab}; "
                             "use the same flags as that model")
        fab = ck0["fabric_to_idx"]
    ds = FrameDataset(train_df, y_mean, y_std, train=True, fabric_to_idx=fab, target=args.target,
                      label_col=label_col, aux_stats=aux_stats)
    # every swatch/fabric contributes equally per epoch, regardless of how many frames it has
    n_per = train_df.groupby("swatch_id").image.transform("size").values
    sampler = WeightedRandomSampler(1.0 / n_per, num_samples=len(ds) * args.repeats, replacement=True)
    dl = DataLoader(ds, batch_size=C.BATCH_SIZE, sampler=sampler, num_workers=C.NUM_WORKERS,
                    drop_last=True, pin_memory=dev.type == "cuda")

    model = GSMNet(args.backbone, pretrained=not args.no_pretrained, freeze_upto=args.freeze_upto,
                   n_fabrics=(len(fab) + 1) if fab else 0, n_aux=n_aux).to(dev)
    if ck0 is not None:
        model.load_state_dict(ck0["state_dict"])
        print(f"{log_prefix}continuing from {init}", flush=True)
    opt = torch.optim.AdamW(model.param_groups(C.LR_BACKBONE, C.LR_HEAD), weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.MSELoss() if args.loss == "mse" else torch.nn.HuberLoss(delta=1.0)

    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, f, y, a, m in dl:
            x, f, y, a, m = x.to(dev), f.to(dev), y.to(dev), a.to(dev), m.to(dev)
            pred, aux_pred = model.forward_all(x, f if fab else None)
            loss = loss_fn(pred, y)
            if aux_pred is not None and m.sum() > 0:
                # thread-density loss only on images that have counts (masked)
                per = ((aux_pred - a) ** 2).mean(dim=1)
                loss = loss + args.aux_weight * (per * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        if ep == 0 or (ep + 1) % 5 == 0 or ep + 1 == args.epochs:
            print(f"{log_prefix}epoch {ep + 1:>3}/{args.epochs}  train loss {tot / n:.4f}", flush=True)
    info = dict(y_mean=y_mean, y_std=y_std, fabric_to_idx=fab, target=args.target, label_col=label_col,
                n_aux=n_aux, aux_stats=aux_stats)
    return model, info


@torch.no_grad()
def predict_frames(model, df, info, dev):
    """Predict GSM for every frame (average of 10 TTA views), back-transformed to GSM."""
    model.eval()
    ds = FrameDataset(df, info["y_mean"], info["y_std"], train=False, fabric_to_idx=info["fabric_to_idx"],
                      target=info["target"], label_col=info["label_col"])
    preds = []
    for i in range(len(ds)):
        x, f = ds[i][:2]                                         # x: (10, 3, H, W)
        f = f.repeat(len(x)).to(dev) if info["fabric_to_idx"] else None
        z = model(x.to(dev), f).mean().item()
        preds.append(float(from_target(z * info["y_std"] + info["y_mean"], info["target"])))
    return np.array(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default=C.GROUP_BY, choices=["folder", "gsm"])
    ap.add_argument("--split", default="grouped", choices=["grouped", "random"],
                    help="random = image-wise 5-fold split, ONLY for the leakage study (photos of one swatch leak)")
    add_args(ap)
    args = finish_args(ap.parse_args())

    set_seed(C.SEED)
    dev = device()
    df = load_meta(extra_fabricnet=args.fabricnet)
    df["fold"] = df[f"fold_{args.group}"]                      # FabricNET rows: -1 = always train
    if args.split == "random":
        if args.fabricnet:
            raise SystemExit("the leakage study runs on CoE data only (no --fabricnet)")
        # LEAKAGE STUDY: folds by IMAGE, so photos of the same swatch land in train AND test
        from sklearn.model_selection import KFold
        df["fold"] = -1
        for k, (_, te) in enumerate(KFold(C.N_FOLDS, shuffle=True, random_state=C.SEED).split(df)):
            df.loc[te, "fold"] = k
    tag = f"{run_tag(args)}_{'random' if args.split == 'random' else args.group}"
    n_fn = (df.source == "fabricnet").sum()
    print(f"device={dev} | {tag} | junior frames={(df.source == 'junior').sum()} | "
          f"FabricNET fabrics={n_fn} | epochs={args.epochs}", flush=True)

    df["pred_cnn"] = np.nan
    t0 = time.time()
    folds = sorted(k for k in df.fold.unique() if k >= 0)
    for k in folds:
        tr, te = df[df.fold != k], df[df.fold == k]
        if args.split == "grouped":
            assert not set(tr.swatch_id) & set(te.swatch_id), "swatch leakage!"
        assert (te.source == "junior").all()
        print(f"\n--- fold {k}: train {tr.swatch_id.nunique()} swatches/fabrics / "
              f"test {te.swatch_id.nunique()} junior swatches ---", flush=True)
        model, info = train_model(tr, args, dev, log_prefix=f"[fold {k}] ")
        df.loc[te.index, "pred_cnn"] = predict_frames(model, te, info, dev)

    C.OUT_DIR.mkdir(exist_ok=True)
    jr = df[df.source == "junior"]
    sw = to_swatch_level(jr, "pred_cnn")
    m = report(f"CNN {tag}", sw)
    sw.to_csv(C.OUT_DIR / f"oof_cnn_{tag}.csv", index=False)
    jr[["image", "swatch_id", "gsm", "fold", "pred_cnn"]].to_csv(C.OUT_DIR / f"oof_frames_cnn_{tag}.csv", index=False)
    (C.OUT_DIR / f"metrics_cnn_{tag}.json").write_text(json.dumps(
        {**{k: float(v) for k, v in m.items()}, "args": vars(args)}, indent=2))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> outputs/oof_cnn_{tag}.csv", flush=True)


if __name__ == "__main__":
    main()

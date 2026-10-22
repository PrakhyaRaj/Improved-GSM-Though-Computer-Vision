"""PyTorch dataset: fixed-scale resize, random crops for training, 5-crop TTA for testing."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet stats (pretrained backbone)
_cache = {}
AUX_COLS = ["warp", "weft"]   # thread counts per cm (FabricNET only)


def load_scaled(path, scale=None):
    """Open a frame and resize by a FIXED per-source factor (cached in RAM).
    Juniors' frames use C.SCALE; FabricNET frames use the factor that puts them on the same mm scale."""
    scale = C.SCALE if scale is None else float(scale)
    key = (path, round(scale, 4))
    if key not in _cache:
        im = Image.open(C.ROOT / path).convert("RGB")
        _cache[key] = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    return _cache[key]


def to_target(gsm, target):
    return np.log(gsm) if target == "log" else np.asarray(gsm, float)


def from_target(y, target):
    return np.exp(y) if target == "log" else y


class RandomRot90:
    def __call__(self, img):
        return img.rotate(90 * np.random.randint(4), expand=True)


train_tf = T.Compose([
    T.RandomCrop(C.CROP),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), RandomRot90(),
    T.ColorJitter(brightness=0.15, contrast=0.15),   # microscope lighting varies; scale never does
    T.ToTensor(), T.Normalize(MEAN, STD),
])
to_tensor = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


def tta_crops(img):
    """5 fixed crops (corners + centre) x {original, h-flip} = 10 views of one frame."""
    crops = T.FiveCrop(C.CROP)(img)
    views = list(crops) + [c.transpose(Image.FLIP_LEFT_RIGHT) for c in crops]
    return torch.stack([to_tensor(v) for v in views])


class FrameDataset(Dataset):
    """One item = one microscope frame. Target = z-scored GSM or log(GSM) (linear, unbounded)."""

    def __init__(self, df, y_mean, y_std, train=True, fabric_to_idx=None, target="gsm", label_col="fabric_type",
                 aux_stats=None):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.y = ((to_target(self.df.gsm.values, target) - y_mean) / y_std).astype(np.float32)
        self.fabric_to_idx = fabric_to_idx or {}
        self.fab = np.array([self.fabric_to_idx.get(str(f), 0) for f in self.df[label_col].fillna("")])
        self.scale = self.df["scale"].values if "scale" in self.df else np.full(len(self.df), C.SCALE)
        # multi-task targets: z-scored (warp, weft) where known, mask = 0 where unknown (CoE images)
        n = len(self.df)
        self.aux = np.zeros((n, len(AUX_COLS)), np.float32)
        self.mask = np.zeros(n, np.float32)
        if aux_stats is not None and all(c in self.df for c in AUX_COLS):
            raw = self.df[AUX_COLS].astype(float).values
            ok = ~np.isnan(raw).any(axis=1)
            self.aux[ok] = ((raw[ok] - aux_stats["mean"]) / aux_stats["std"]).astype(np.float32)
            self.mask[ok] = 1.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = load_scaled(self.df.image[i], self.scale[i])
        x = train_tf(img) if self.train else tta_crops(img)
        return (x, torch.tensor(self.fab[i]), torch.tensor(self.y[i]),
                torch.from_numpy(self.aux[i]), torch.tensor(self.mask[i]))

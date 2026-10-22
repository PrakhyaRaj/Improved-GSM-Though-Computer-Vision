"""One unified GSM regressor: pretrained backbone (early layers frozen) + linear regression head.

No sigmoid / clipping: the head outputs a z-scored GSM directly, so predictions are not
squashed near the ends of the range. An optional embedding (fabric type, or which microscope
an image came from) and an optional multi-task thread-density head (n_aux > 0) can be switched on.
"""
import torch
import torch.nn as nn
from torchvision import models


def build_backbone(name, pretrained=True):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        feat_dim = m.fc.in_features
        m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        feat_dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(name)
    return m, feat_dim


def frozen_modules(model, name, upto):
    """Modules to freeze (and keep in eval mode so BatchNorm stats stay ImageNet's)."""
    if name == "resnet18":
        order = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]
        names = order[: order.index(upto) + 1]
        return [getattr(model, n) for n in names]
    # efficientnet_b0: features[0..8]; "upto" = index as string, e.g. "3"
    return list(model.features[: int(upto) + 1])


class GSMNet(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, freeze_upto="layer2", n_fabrics=0, fab_dim=8, n_aux=0):
        super().__init__()
        self.backbone, feat_dim = build_backbone(backbone, pretrained)
        self.frozen = frozen_modules(self.backbone, backbone, freeze_upto)
        for mod in self.frozen:
            for p in mod.parameters():
                p.requires_grad = False
        self.fab_emb = nn.Embedding(n_fabrics, fab_dim) if n_fabrics > 0 else None
        in_dim = feat_dim + (fab_dim if self.fab_emb is not None else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 1),                # linear output - no Sigmoid
        )
        # optional multi-task head: predicts thread density (warp, weft) from the same features
        self.aux = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, n_aux)) if n_aux > 0 else None

    def train(self, mode=True):
        super().train(mode)
        for mod in self.frozen:               # frozen BN layers must not update running stats
            mod.eval()
        return self

    def features(self, x, fabric=None):
        f = self.backbone(x)
        if self.fab_emb is not None and fabric is not None:
            f = torch.cat([f, self.fab_emb(fabric)], dim=1)
        return f

    def forward(self, x, fabric=None):
        return self.head(self.features(x, fabric)).squeeze(1)

    def forward_all(self, x, fabric=None):
        """GSM prediction + auxiliary thread-density prediction (None if no aux head)."""
        f = self.features(x, fabric)
        return self.head(f).squeeze(1), (self.aux(f) if self.aux is not None else None)

    def param_groups(self, lr_backbone, lr_head):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        hd = list(self.head.parameters()) + (list(self.fab_emb.parameters()) if self.fab_emb else []) \
            + (list(self.aux.parameters()) if self.aux is not None else [])
        return [{"params": bb, "lr": lr_backbone}, {"params": hd, "lr": lr_head}]

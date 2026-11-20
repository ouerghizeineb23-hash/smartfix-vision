"""Q4 - Method B: pre-trained CNN features + nearest normal patch (PatchCore-like).

Idea: instead of comparing raw pixel colours (Method A), compare *descriptions*
of small image patches produced by a CNN pre-trained on ImageNet (ResNet18).
These features encode texture and shape, not just colour.

  1. ResNet18 (frozen, no training) -> feature maps of layer2 (128 ch, 32x32)
     and layer3 (256 ch, 16x16, upsampled to 32x32) -> 384-dim vector per patch.
     Each of the 32x32 vectors describes an 8x8-pixel patch of the 256x256 image.
  2. Memory bank = patch vectors of all NORMAL training images (subsampled).
  3. Test: anomaly of a patch = distance to its NEAREST normal patch.
     Normal patch -> a very similar one exists -> small distance.
     Defect patch -> nothing similar in the bank -> large distance.
  4. 32x32 distance map -> upsampled to 256x256 -> Gaussian blur.

Same interface as StatModel (fit / anomaly_map / image_score / calibrate /
save / load), so the pipeline, evaluation and app work with either method.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_BACKBONE = None


def backbone() -> torch.nn.Module:
    """ResNet18 pre-trained on ImageNet, frozen, loaded once (downloads ~45 MB
    of weights the first time, cached in ~/.cache/torch)."""
    global _BACKBONE
    if _BACKBONE is None:
        _BACKBONE = resnet18(weights=ResNet18_Weights.DEFAULT).eval()
        for p in _BACKBONE.parameters():
            p.requires_grad_(False)
    return _BACKBONE


@torch.no_grad()
def extract_features(images: np.ndarray, batch_size: int = 16) -> torch.Tensor:
    """images: N x 256 x 256 x 3 float [0,1] RGB -> N x 384 x 32 x 32 features."""
    net = backbone()
    out = []
    for i in range(0, len(images), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + batch_size]))
        x = x.permute(0, 3, 1, 2).float()
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        f1 = net.layer1(x)
        f2 = net.layer2(f1)                       # 128 x 32 x 32
        f3 = net.layer3(f2)                       # 256 x 16 x 16
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)            # 384 x 32 x 32
        f = F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)  # local context
        out.append(f)
    return torch.cat(out)


def to_patches(feats: torch.Tensor) -> torch.Tensor:
    """N x C x H x W -> (N*H*W) x C"""
    return feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])


@dataclass
class DeepModel:
    bank: torch.Tensor                  # M x 384 normal patch vectors
    mean: np.ndarray                    # mean normal image (for the part mask)
    img_size: int = 256
    blur_sigma: float = 4.0
    image_threshold: float | None = None
    pixel_threshold: float | None = None

    # ---------- training ----------
    @classmethod
    def fit(cls, train: np.ndarray, bank_ratio: float = 0.1, seed: int = 0,
            **kwargs) -> "DeepModel":
        """No network training: we only store normal patch features.
        bank_ratio: random fraction of patches kept (speed / memory)."""
        patches = to_patches(extract_features(train))
        g = torch.Generator().manual_seed(seed)
        n_keep = max(1, int(len(patches) * bank_ratio))
        idx = torch.randperm(len(patches), generator=g)[:n_keep]
        return cls(bank=patches[idx].contiguous(), mean=train.mean(axis=0),
                   img_size=train.shape[1], **kwargs)

    # ---------- inference ----------
    @torch.no_grad()
    def _maps_from_features(self, feats: torch.Tensor) -> np.ndarray:
        n, _, h, w = feats.shape
        maps = []
        for f in feats:
            q = to_patches(f.unsqueeze(0))                     # (h*w) x 384
            d = torch.cdist(q, self.bank).min(dim=1).values    # nearest normal patch
            maps.append(d.view(h, w).numpy())
        out = []
        for m in maps:
            m = cv2.resize(m.astype(np.float32), (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)
            if self.blur_sigma > 0:
                m = cv2.GaussianBlur(m, (0, 0), self.blur_sigma)
            out.append(m)
        return np.stack(out)

    def anomaly_maps(self, images: np.ndarray) -> np.ndarray:
        return self._maps_from_features(extract_features(images))

    def anomaly_map(self, img: np.ndarray) -> np.ndarray:
        return self.anomaly_maps(img[None])[0]

    @staticmethod
    def image_score(amap: np.ndarray, top_ratio: float = 0.01) -> float:
        flat = amap.ravel()
        k = max(1, int(len(flat) * top_ratio))
        return float(np.partition(flat, -k)[-k:].mean())

    # ---------- thresholds (on validation normals only) ----------
    def calibrate(self, val: np.ndarray, image_pct: float = 95.0,
                  pixel_pct: float | None = None) -> None:
        """Same rules as StatModel.calibrate (validation images only)."""
        from .postprocess import pixel_threshold_from_val
        maps = self.anomaly_maps(val)
        scores = [self.image_score(m) for m in maps]
        self.image_threshold = float(np.percentile(scores, image_pct))
        self.pixel_threshold = (pixel_threshold_from_val(maps) if pixel_pct is None
                                else float(np.percentile(maps, pixel_pct)))

    # ---------- save / load ----------
    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"bank": self.bank.half(), "mean": self.mean,
                    "img_size": self.img_size, "blur_sigma": self.blur_sigma,
                    "image_threshold": self.image_threshold,
                    "pixel_threshold": self.pixel_threshold}, path)

    @classmethod
    def load(cls, path: Path) -> "DeepModel":
        d = torch.load(path, weights_only=False)
        return cls(bank=d["bank"].float(), mean=d["mean"], img_size=d["img_size"],
                   blur_sigma=d["blur_sigma"], image_threshold=d["image_threshold"],
                   pixel_threshold=d["pixel_threshold"])

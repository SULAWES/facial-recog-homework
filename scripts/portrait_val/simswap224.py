"""SimSwap 1.0 224 adapter. Use signed official code outside the repository."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adapter import warp
from .protocol import check, read

ASSETS = Path("/root/autodl-tmp/portrait_swap224")
LOCK = Path(__file__).with_name("swap_assets.json")
SIZE = 224
FEATHER = 8


def alignment(points, estimate):
    points = np.asarray(points, np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all() or points[0, 0] >= points[1, 0]:
        raise ValueError("Invalid eye order or points")
    matrix, template = estimate(points, image_size=SIZE, mode="None")
    if (
        np.shape(matrix) != (2, 3)
        or not np.isfinite(matrix).all()
        or np.linalg.det(matrix[:, :2]) <= 0
    ):
        raise ValueError("Invalid SimSwap alignment")
    inverse = cv2.invertAffineTransform(matrix)
    actual = cv2.transform(points[None], matrix)
    np.testing.assert_allclose(cv2.transform(actual, inverse)[0], points, atol=1e-3)
    return dict(forward=matrix.tolist(), inverse=inverse.tolist(), template=int(template))


def crop(rgb, transform):
    return warp(rgb, np.array(transform["forward"]), SIZE)


def alpha_mask(inner, transform):
    if inner.shape != (256, 256) or inner.dtype != np.uint8:
        raise ValueError("Expected original 256 inner_face_mask")
    support = cv2.warpAffine(
        np.full((SIZE, SIZE), 255, np.uint8),
        np.array(transform["inverse"]),
        (256, 256),
        flags=cv2.INTER_LINEAR,
    )
    inside = ((inner >= 128) & (support == 255)).astype(np.uint8)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    t = np.clip(dist / FEATHER, 0, 1)
    if t.max() < 1:
        raise ValueError("Empty swap mask")
    return np.rint(255 * t * t * (3 - 2 * t)).astype(np.uint8)


def compose(target, patch, transform, alpha):
    if patch.shape != (SIZE, SIZE, 3) or not np.isfinite(patch).all():
        raise ValueError("Invalid generated patch")
    layer = warp(patch, np.array(transform["inverse"]), 256, cv2.BORDER_REPLICATE)
    w = alpha[..., None].astype(np.float32) / 255
    out = np.rint(w * layer + (1 - w) * target).clip(0, 255).astype(np.uint8)
    if np.array_equal(out, target):
        raise ValueError("No change in swap")
    return out


def tensor(images):
    return torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).contiguous().float() / 255


class SimSwap224:
    def __init__(self):
        spec = read(LOCK)
        for name, h in spec["files"].items():
            check(ASSETS / name, h)
        sys.path.insert(0, str(ASSETS))
        sys.path.insert(0, str(ASSETS / "vendor"))
        from official.insightface_func.utils.face_align_ffhqandnewarc import estimate_norm
        from official.models import arcface_models as arc
        from official.models.fs_networks import Generator_Adain_Upsample

        self.estimate = estimate_norm
        generator = Generator_Adain_Upsample(
            input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False
        )
        state = torch.load(ASSETS / spec["generator"], weights_only=True, map_location="cpu")
        generator.load_state_dict(state, strict=True)
        self.generator = generator.eval().requires_grad_(False).cuda()
        # The publisher serialized a complete ArcFace. Restrict the old pickle to its layers.
        layers = [
            nn.Sequential,
            nn.Linear,
            nn.Conv2d,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.Dropout,
            nn.PReLU,
            nn.Sigmoid,
            nn.AdaptiveAvgPool2d,
            nn.MaxPool2d,
            set,
        ]
        layers.extend(
            (cls, "models.arcface_models." + cls.__name__)
            for cls in (arc.ResNet, arc.IRBlock, arc.SEBlock)
        )
        with torch.serialization.safe_globals(layers):
            encoder = torch.load(
                ASSETS / "arcface_checkpoint.tar", map_location="cpu", weights_only=True
            )
        if not isinstance(encoder, arc.ResNet):
            raise ValueError("Wrong ArcFace encoder")
        self.encoder = encoder.eval().requires_grad_(False).cuda()

    def identity(self, rgb, transform):
        x = tensor([crop(rgb, transform)])
        mean = x.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = x.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        # Official 224 whole-image demo uses nearest after ImageNet normalization.
        v = self.encoder(F.interpolate((x - mean) / std, size=(112, 112), mode="nearest"))
        if v.shape != (1, 512) or not torch.isfinite(v).all() or v.norm() == 0:
            raise ValueError("Invalid proxy identity")
        return F.normalize(v, p=2, dim=1)

    def swap(self, target, ids):
        # Target is RGB [0,1]. Only proxy identities enter the AdaIN stream.
        out = self.generator(tensor([target] * len(ids)), torch.cat(ids))
        if out.shape != (len(ids), 3, SIZE, SIZE):
            raise ValueError("Wrong SimSwap output")
        return out.permute(0, 2, 3, 1).cpu().numpy() * 255

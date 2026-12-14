"""Batched absolute LivePortrait drive and a low-dimensional learned correction."""

import hashlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..adapter import LivePortrait, eye_map, motion_mask, warp
from ..generate import CACHE
from ..protocol import BANK, FIXED, check, read
from ..selector import detect
from ..subset384 import CACHE_SHA
from .fusion import compose
from .pool import HOME


def bank():
    """Load the pinned, frozen 64-person feature bank without changing the shared cache."""
    check(HOME / CACHE / "cache.json", CACHE_SHA)
    meta = read(HOME / CACHE / "cache.json")
    check(HOME / BANK / "manifest.json", FIXED[BANK / "manifest.json"])
    manifest = read(HOME / BANK / "manifest.json")["items"]
    if len(manifest) != 64:
        raise ValueError("Proxy count changed")
    data = []
    for i, row in enumerate(manifest):
        file = CACHE / f"{i}.pt"
        check(HOME / file, meta["files"][str(file)])
        check(HOME / BANK / f"proxy_{i:03}.png", row["image_sha256"])
        data.append(torch.load(HOME / file, weights_only=True, map_location="cpu"))
    keys = ("features", "kp", "exp", "t", "rotation", "scale")
    proxies = {k: torch.cat([p[k] for p in data]).cuda() for k in keys}
    proxies["forward"] = torch.stack([p["forward"] for p in data]).cuda()
    return proxies


def training_map(raw, five, driver_crop, detector):
    """Map the supersampled output canvas back to the decoded proxy."""
    try:
        eyes = detect(detector, raw).five_points
        return cv2.invertAffineTransform(eye_map(eyes, five)).astype(np.float32), False
    except ValueError:
        # Keep failures in the Train cohort, using the source crop coordinate system.
        return driver_crop.astype(np.float32), True


def locked_map(row, forward):
    mapping = np.asarray(row["A"]["mapping"], np.float64)
    inverse = cv2.invertAffineTransform(mapping)
    return (forward @ np.vstack([inverse, [0, 0, 1]])).astype(np.float32)


def project(rgb, matrix):
    """Matrix maps integer canvas centres to decoder pixel centres. No image round trip."""
    if rgb.ndim != 4 or rgb.shape[1:] != (3, 512, 512) or matrix.shape != (len(rgb), 2, 3):
        raise ValueError("Invalid decoder pixels or geometry")
    linear = matrix.float()[:, :, :2]
    offset = matrix.float()[:, :, 2:] + 127.5 * linear.sum(2, keepdim=True)
    theta = torch.cat([linear * 0.5, (offset - 255.5) / 256], dim=2)
    grid = F.affine_grid(theta, rgb.shape, align_corners=False)
    canvas = F.grid_sample(rgb.float(), grid, padding_mode="border", align_corners=False)
    return F.interpolate(canvas, 256, mode="bilinear", align_corners=False, antialias=True)


def source_crop(lp, image, points):
    matrix = lp.crop(points)[0]
    face = cv2.resize(warp(image, matrix, 512), (256, 256), interpolation=cv2.INTER_AREA)
    return matrix, face


def frozen_digest(modules):
    """Cover buffers too, including normalization and spectral-normalization state."""
    h = hashlib.sha256()
    for module in modules:
        if module.training or any(
            p.requires_grad or p.grad is not None for p in module.parameters()
        ):
            raise ValueError("Unfrozen model or unexpected gradient")
        for name, v in module.state_dict().items():
            h.update(name.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def absolute(source, proxy):
    """Drive 45 absolute components. Retain the other 18 from the proxy."""
    if source.shape != proxy.shape or source.shape[1:] != (21, 3):
        raise ValueError("Expected two batches of 21x3 motion")
    return torch.where(motion_mask().to(source.device), source, proxy)


class Renderer:
    def __init__(self):
        self.lp = LivePortrait()
        self.proxies = bank()
        self.frozen = (self.lp.appearance, self.lp.motion, self.lp.warper, self.lp.decoder)
        for module in self.frozen:
            module.requires_grad_(False).eval()

    @torch.no_grad()
    def drive(self, crops):
        m = self.lp.motion(crops)
        angles = [self.lp.degrees(m[key]) for key in ("pitch", "yaw", "roll")]
        t = m["t"].reshape(-1, 1, 3).clone()
        t[..., 2] = 0
        return dict(exp=m["exp"].view(-1, 21, 3), rotation=self.lp.rotation(*angles), t=t)

    def proxy(self, indices):
        return {k: torch.index_select(v, 0, indices) for k, v in self.proxies.items()}

    def decode(self, batch, proxy, expression):
        """Frozen parameters, with a live autograd path through both W and G."""
        scale, kp = proxy["scale"], proxy["kp"]
        source = scale * (kp @ proxy["rotation"] + proxy["exp"]) + proxy["t"]
        target = scale * (kp @ batch["rotation"] + expression) + batch["t"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            volume = self.lp.warper(proxy["features"], kp_source=source, kp_driving=target)["out"]
            return self.lp.decoder(feature=volume).float()

    def render(self, batch, model=None):
        proxy = self.proxy(batch["proxy"])
        base = absolute(batch["exp"], proxy["exp"])
        if model is None:
            delta = torch.zeros_like(base)
        else:
            delta = model(condition(batch, proxy))
        raw = self.decode(batch, proxy, base + delta)
        return compose(project(raw, batch["map"]), batch, "B2"), delta


def condition(batch, proxy):
    """Driver, proxy and error feedback from one fixed first pass."""
    terms = [
        batch["exp"],
        proxy["exp"],
        proxy["kp"],
        batch["rotation"],
        batch["t"],
        batch["shape"],
        batch["au"],
        batch["logits"],
        batch["au"] - batch["initial_au"],
        batch["logits"] - batch["initial_logits"],
    ]
    return torch.cat([x.flatten(1) for x in terms], dim=1)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.net(x)


class Adapter(nn.Module):
    def __init__(self, mean, std, bound, width):
        super().__init__()
        if mean.ndim != 1 or mean.shape != std.shape or bound.shape != (21, 3):
            raise ValueError("Invalid adapter statistics")
        if not all(torch.isfinite(t).all() for t in (mean, std, bound)) or (std <= 0).any():
            raise ValueError("Invalid normalization")
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("bound", bound)
        self.register_buffer("columns", motion_mask().flatten().nonzero().flatten())
        self.net = nn.Sequential(
            nn.Linear(len(mean), width),
            nn.SiLU(),
            Block(width),
            Block(width),
            nn.LayerNorm(width),
            nn.Linear(width, len(self.columns)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond):
        x = ((cond - self.mean) / self.std).clamp(-5, 5)
        units = self.net(x).tanh()
        full = units.new_zeros(len(x), 63).index_copy(1, self.columns, units)
        return full.view(-1, 21, 3) * self.bound

    def relative(self, delta):
        return (delta / self.bound.clamp_min(1e-9)).flatten(1).index_select(1, self.columns)

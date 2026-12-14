"""Strict training contract and multi-objective supervision of final float canvases."""

import math
from dataclasses import dataclass, fields

from torch.nn import functional as F

from ..protocol import read
from . import contract as c
from .fusion import pixels


@dataclass(frozen=True)
class Config:
    seed: int
    pool: str
    train: int
    internal: int
    batch: int
    width: int
    epochs: int
    patience: int
    lr: float
    weight_decay: float
    bound_sigma: float
    temperature: float
    privacy_margin: float
    semantic: float
    au: float
    privacy: float
    motion: float
    stability: float

    def __post_init__(self):
        c.name(self.pool)
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (type(value) is not int or value < 1):
                raise ValueError(field.name)
            if field.type is float and (
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError(field.name)
        if self.train % self.batch or self.internal % self.batch or self.patience > self.epochs:
            raise ValueError("Expected whole batches and valid patience")
        if self.privacy_margin >= 1 or self.bound_sigma > 3 or self.lr >= 0.1:
            raise ValueError("Invalid margin, step size or learning rate")

    @classmethod
    def load(cls, file):
        return cls(**read(file))


def errors(observed, batch, image, relative, scale, cfg):
    """Each loss is a vector, preserving per-image denominators."""
    t = cfg.temperature
    a = (batch["logits"] / t).softmax(1)
    b = (observed["logits"] / t).log_softmax(1)
    semantic = F.kl_div(b, a, reduction="none").sum(1)
    diff = (observed["au"] - batch["au"]).abs()
    normalized = diff / scale
    robust = (normalized.square() + 0.04).sqrt() - 0.2
    au = 0.5 * (robust[:, :5].mean(1) + robust[:, 5:].mean(1))
    cosine = (observed["id"] * batch["id"]).sum(1)
    privacy = F.relu(cosine - cfg.privacy_margin).square()
    displacement = relative.square().mean(1)
    # The only pixel tether is to the anonymous first pass. Never reconstruct the source.
    support = (batch["alpha"] > 0).sum((1, 2)).clamp_min(1)
    visual = (image - pixels(batch["base"])).abs().mean(1).sum((1, 2)) / support
    terms = dict(
        semantic=semantic * cfg.semantic,
        au=au * cfg.au,
        privacy=privacy * cfg.privacy,
        motion=displacement * cfg.motion,
        stability=visual * cfg.stability,
    )
    label = batch["logits"].argmax(1)
    guess = observed["logits"].argmax(1)
    return dict(
        total=sum(terms.values()),
        **terms,
        au_mae=diff.mean(1),
        cosine=cosine,
        vit=(label == guess).float(),
        rms=displacement.sqrt(),
        saturated=(relative.abs() > 0.95).float().mean(1),
        visual_mae=visual,
    )


def schedule(step, length, lr):
    warm = min(200, max(1, length // 20))
    if step < warm:
        return lr * (0.10 + 0.90 * (step + 1) / warm)
    phase = (step - warm) / max(1, length - warm - 1)
    return lr * (0.55 + 0.45 * math.cos(math.pi * phase))

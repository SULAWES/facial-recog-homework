"""Full-pool fine-tuning of the bounded D residual with local feedback."""

from dataclasses import dataclass
from pathlib import Path

import torch

from ..anon import contract as c
from ..anon import fusion, motion, objective, render
from ..protocol import check
from . import signals
from .response import MODEL

CONFIG = Path("configs/anonymizer/liveportrait_dpp.json")
BASE = 245
TEACHER = ("g", "unknown", "contempt", "h_plus", "js")
EXTRA = 3 * len(signals.NAMES) + len(TEACHER)


@dataclass(frozen=True)
class Config(objective.Config):
    targets: str
    semantic_floor: float
    au_boost: float
    local: float
    local_boost: float
    exponent: float

    def __post_init__(self):
        super().__post_init__()
        c.name(self.targets)
        if (self.train, self.internal, self.width, self.bound_sigma) != (25332, 768, 256, 1.5):
            raise ValueError("Expected the full D++ split and locked D architecture")
        if self.semantic_floor > self.semantic or self.exponent > 0.5:
            raise ValueError("Invalid supervision schedule")
        if self.au_boost > 1 or self.local_boost > 1:
            raise ValueError("Invalid boost")


def feedback(b):
    confidence = torch.stack([b[k] for k in TEACHER], 1)
    action = b["action"]
    return torch.cat([action, action - b["draft_action"], b["visible"], confidence], dim=1)


class LocalAdapter(motion.Adapter):
    def __init__(self, mean, std, bound, width, local_scale):
        super().__init__(mean, std, bound, width)
        if len(mean) != BASE + EXTRA or local_scale.shape != (len(signals.NAMES),):
            raise ValueError("Unexpected D++ input width")
        self.register_buffer("local_scale", local_scale)

    def residual(self, b, proxy):
        # Center first so unreliable measurements tend towards the training
        # mean. Never standardize a near-constant reliability flag without a floor.
        extra = feedback(b)
        n = len(signals.NAMES)
        reliable = b["visible"]
        pair = reliable * b["draft_presence"][:, None]
        gate = torch.cat([reliable, pair], dim=1)
        gated = torch.lerp(self.mean[BASE : BASE + 2 * n], extra[:, : 2 * n], gate)
        x = torch.cat([motion.condition(b, proxy), gated, extra[:, 2 * n :]], dim=1)
        return self(x)


def expand(base, b, width):
    """Exact initialization of the original D function; new columns start at zero."""
    x = feedback(b)
    scale = b["action"].std(0, unbiased=False).maximum(x.new_tensor(signals.FLOORS))
    floor = torch.cat(
        [scale * 0.5, scale * 0.5, scale * 0 + 0.12, x.new_full((len(TEACHER),), 0.04)]
    )
    model = LocalAdapter(
        torch.cat([base.mean, x.mean(0)]),
        torch.cat([base.std, x.std(0, unbiased=False).maximum(floor)]),
        base.bound.clone(), width, scale,
    )
    state = base.net.state_dict()
    state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, EXTRA))
    model.net.load_state_dict(state, strict=True)
    return model


def create(cfg, arrays, start):
    check(c.CKPT / "model_clean/best.pt", MODEL)
    base, _ = render.restore("model_clean")
    train = {k: v[start:] for k, v in arrays.items()}
    model = expand(base.cpu(), train, cfg.width)
    scale = train["au"].std(0, unbiased=False).clamp_min(0.025)
    # Majority classes occur once per epoch. Only expression terms are reweighted.
    arrays["weight"] = signals.class_weights(arrays["vit7"], start, cfg.exponent)
    return model.cuda(), scale.cuda(), base.cuda()


def weighted(terms, local, g, weight, cfg):
    semantic = terms["semantic"] * (1 - g * (1 - cfg.semantic_floor / cfg.semantic))
    au = terms["au"] * (1 + cfg.au_boost * g)
    geometry = cfg.local * local * (1 + cfg.local_boost * g)
    result = dict(terms, semantic=weight * semantic, au=weight * au, geometry=weight * geometry)
    result["total"] = sum(
        result[k] for k in ("semantic", "au", "geometry", "privacy", "motion", "stability")
    )
    return result


def losses(engine, model, teacher, net, b, scale, cfg):
    p = engine.proxy(b["proxy"])
    delta = model.residual(b, p)
    exp = motion.absolute(b["exp"], p["exp"]) + delta
    raw = engine.decode(b, p, exp)
    y = fusion.compose(motion.project(raw, b["map"]), b, "B2")
    terms = objective.errors(teacher(y, b), b, y, model.relative(delta), scale, cfg)
    points, _ = net.measure(y, b["theta"])
    local, groups = signals.local_error(
        signals.describe(points), b["action"], b["visible"], model.local_scale
    )
    result = weighted(terms, local, b["g"], b["weight"], cfg)
    result.update(local=local, **groups)
    return result, y, delta

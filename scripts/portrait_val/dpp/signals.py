"""Local motion in eye-relative coordinates and continuous teacher disagreement."""

import math

import torch
from torch.nn import functional as F

CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
EXTRA = ("contempt", "unknown")
# 'l' and 'r' mean image left/right. All are angles or dimensionless ratios.
GROUPS = {
    "lids": ["ear_l", "ear_r", "upper_l", "upper_r", "lower_l", "lower_r"],
    "iris": ["look_x_l", "look_x_r", "look_y_l", "look_y_r"],
    "brows": ["inner_l", "inner_r", "outer_l", "outer_r", "tilt_l", "tilt_r", "spacing"],
    "nose": ["ala_l", "ala_r"],
    "mouth": ["corner_l", "corner_r", "open", "width", "lift", "press", "asymmetry"],
}
NAMES = [key for group in GROUPS.values() for key in group]
# Floors limit the gain on low-variance, noisy features. Use train-only std above these.
FLOORS = [0.06] * 2 + [0.04] * 4 + [0.045] * 4 + [0.05] * 7 + [0.035] * 2 + [0.05] * 7
GROUP_WEIGHT = (0.28, 0.14, 0.25, 0.05, 0.28)


def entropy(p):
    return -(p * p.clamp_min(1e-8).log()).sum(1)


def kl(p, q):
    return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(1)


def disagreement(vit, vote, vit_names, vote_names):
    """Align by name before any cross-teacher operation. No argmax gate."""
    def ordered(prob, names, expected):
        names = tuple(n.lower() for n in names)
        if (set(names) != set(expected) or len(names) != len(expected)
                or prob.shape[1] != len(names)):
            raise ValueError("Unexpected auxiliary classes")
        return prob[:, [names.index(k) for k in expected]]

    v = ordered(vit, vit_names, CLASSES)
    p = ordered(vote, vote_names, CLASSES + EXTRA)
    mass = p[:, :7].sum(1)
    q = p[:, :7] / mass[:, None].clamp_min(1e-8)
    q = torch.where(mass[:, None] > 1e-8, q, torch.full_like(q, 1 / 7))
    middle = 0.5 * (v + q)
    js = (0.5 * (kl(v, middle) + kl(q, middle))).clamp_min(0)
    hv, hq = entropy(v), entropy(q)
    cv, cq = [(1 - h / math.log(7)).clamp(0, 1) for h in (hv, hq)]
    confidence = (1.6 * (cv * cq).sqrt()).clamp(0, 1)
    g = ((js - 0.035) / 0.36).clamp(0, 1) * mass.clamp(0, 1) * confidence
    return dict(
        vit7=v, plus7=q, mass=mass, contempt=p[:, 7], unknown=p[:, 8],
        h_vit=hv, h_plus=hq, h9=entropy(p), js=js, g=g,
    )


def class_weights(prob, start, exponent):
    """Bounded importance weighting, normalized on the training partition only."""
    freq = prob[start:].mean(0).clamp_min(1e-6)
    factor = (freq.mean() / freq).pow(exponent)
    importance = prob @ factor
    weight = (importance / importance[start:].mean()).clamp(0.68, 2.55)
    return weight / weight[start:].mean()


def coords(pts):
    """Remove scale, roll and translation. y points down. Distances in eye spans."""
    eye_a = (pts[:, 33] + pts[:, 133]) / 2
    eye_b = (pts[:, 362] + pts[:, 263]) / 2
    delta = eye_b - eye_a
    axis = delta / delta.square().sum(1, keepdim=True).clamp_min(4.0)
    p = pts - ((eye_a + eye_b) * 0.5)[:, None]
    xx, yy = p.unbind(-1)
    dx, dy = axis.unbind(-1)
    return xx * dx[:, None] + yy * dy[:, None], yy * dx[:, None] - xx * dy[:, None]


def describe(points):
    """Pure Torch. The differentiable path goes all the way back to the rendered RGB."""
    x, y = coords(points[..., :2])
    outer, inner = [33, 263], [133, 362]
    dx, dy = x[:, inner] - x[:, outer], y[:, inner] - y[:, outer]
    side = x.new_tensor([1, -1])
    # Axis from image left to image right, independently per eye.
    den = (dx.square() + dy.square()).clamp_min(0.025)
    ax, ay = side * dx / den, side * dy / den
    cx, cy = (x[:, outer] + x[:, inner]) * 0.5, (y[:, outer] + y[:, inner]) * 0.5

    def local_y(ix):
        return (y[:, ix] - cy) * ax - (x[:, ix] - cx) * ay

    hi = (local_y([160, 385]) + local_y([159, 386]) + local_y([158, 387])) / 3
    lo = (local_y([144, 380]) + local_y([145, 374]) + local_y([153, 373])) / 3
    iris = [468, 473]
    gx = (x[:, iris] - cx) * ax + (y[:, iris] - cy) * ay
    gy = local_y(iris)
    inner_brow = cy - y[:, [107, 336]]
    outer_brow = cy - y[:, [70, 300]]
    spacing = x[:, 336:337] - x[:, 107:108]
    nose = y[:, 1:2] - y[:, [98, 327]]
    lip = 0.5 * (y[:, 13:14] + y[:, 14:15])
    corner = lip - y[:, [61, 291]]
    width = (x[:, 291:292] - x[:, 61:62]).clamp_min(0.18)
    opening = (y[:, 14:15] - y[:, 13:14]) / width
    lift = y[:, 2:3] - y[:, 0:1]
    press = (y[:, 17:18] - y[:, 0:1] - opening * width) / width
    return torch.cat(
        [lo - hi, -hi, lo, gx, gy, inner_brow, outer_brow, outer_brow - inner_brow,
         spacing, nose, corner, opening, width, lift, press, corner[:, :1] - corner[:, 1:]],
        dim=1,
    )


@torch.no_grad()
def reliability(points, scores, action, rgb, alpha, theta):
    """Fixed source visibility. Never let generated images mask their own loss."""
    p = points[..., :2]
    x, _ = coords(p)
    widths = (x[:, [133, 263]] - x[:, [33, 362]]).clamp_min(0)
    front = ((0.65 - x[:, 1].abs()) / 0.37).clamp(0.05, 1)
    present = scores.sigmoid() * front
    center = torch.stack(
        [p[:, [33, 133]].mean(1), p[:, [362, 263]].mean(1),
         p[:, [107, 70]].mean(1), p[:, [336, 300]].mean(1),
         p[:, 1], p[:, [13, 14]].mean(1)], dim=1,
    )
    # A 29x15 patch per region samples both support and local contrast. The
    # wider eye patch includes protected rims and opaque lenses.
    dy, dx = torch.meshgrid(
        torch.arange(-7, 8, device=x.device), torch.arange(-14, 15, device=x.device), indexing="ij"
    )
    offset = torch.stack((dx, dy), -1).reshape(-1, 2) * 1.35
    grid = (center[:, :, None, :] + offset) / 128 - 1
    grid = torch.einsum("bnki,bji->bnkj", grid, theta[:, :, :2] * 1.12)
    grid = grid + theta[:, None, None, :, 2]
    planes = torch.stack((rgb.mean(1), alpha.float() / 255), dim=1)
    patch = F.grid_sample(planes, grid, align_corners=False)
    intensity = patch[:, 0].view(len(p), 6, 15, 29)
    sharp = intensity.diff(dim=-1).abs().mean((-1, -2))
    coverage = patch[:, 1].mean(-1)
    visible = coverage.square() * (sharp / 0.025).clamp(0.15, 1)
    visible *= present[:, None]
    eyes = visible[:, :2] * ((widths - 0.16) / 0.21).clamp(0, 1)
    # Do not attenuate eyelid closure itself. Suppress inferred iris positions.
    iris = eyes * ((action[:, :2] - 0.09) / 0.14).clamp(0, 1)
    brows = visible[:, 2:4] * ((widths - 0.14) / 0.21).clamp(0, 1)
    return torch.cat(
        [eyes.repeat(1, 3), iris.repeat(1, 2), brows.repeat(1, 3), brows.amin(1, keepdim=True),
         visible[:, 4:5].expand(-1, 2), visible[:, 5:6].expand(-1, 7)], dim=1,
    ).clamp(0, 1)


def local_error(predicted, original, reliability, scale):
    """Robust within-region mean with an absolute reliability penalty on its contribution."""
    delta = (predicted - original) / scale
    element = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=0.5)
    chunks = (element * reliability).split([len(g) for g in GROUPS.values()], dim=1)
    groups = {name: x.mean(1) for name, x in zip(GROUPS, chunks, strict=True)}
    return sum(v * w for v, w in zip(groups.values(), GROUP_WEIGHT, strict=True)), groups

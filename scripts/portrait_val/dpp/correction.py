"""A bounded re-decode using population moments of Train-only motion responses."""

import numpy as np
import torch

from ..adapter import motion_mask
from ..anon import contract as c
from ..protocol import check, digest, read
from . import signals

DEFAULT = "dpp_correction"
PROBE = "dpp_probe63"
SEAL = "5e6302044ff9cbbc18c2b411525b155718fe516e15c56e2747cc07270422bdde"
LIMIT = 0.40
REGULARIZER = 1.10


def sensitivity():
    folder = c.local(c.DATA / PROBE)
    check(folder / "report.json", SEAL)
    check(folder / "jacobian.npz", read(folder / "report.json")["data"])
    with np.load(folder / "jacobian.npz", allow_pickle=False) as archive:
        x, visible, pred, jac, _, position = [archive[f"arr_{i}"].astype(float) for i in range(6)]
        ids = archive["indices"]
    if (jac.shape != (28, 63, len(signals.NAMES)) or len(set(ids)) != 28
            or ids.min() < 768 or ids.max() >= 11008 or not np.isfinite(jac).all()):
        raise ValueError("Expected 28 training images from the historical D pool")
    allowed = motion_mask().flatten().numpy()
    return x, visible, pred, jac[:, allowed], position[:, allowed]


def moments(jacobian, scale):
    """Keep both first and second moments to penalize sensitive, inconsistent controls."""
    count, dims, n = jacobian.shape
    if (not count or dims != 45 or n != len(signals.NAMES) or scale.shape != (n,)
            or not np.isfinite(jacobian).all() or not np.isfinite(scale).all()
            or (scale <= 0).any()):
        raise ValueError("Invalid response bank")
    j = jacobian.astype(float) / scale
    return dict(
        scale=scale.astype(float),
        mean=j.mean(0), second=np.einsum("nap,nbp->pab", j, j) / count,
    )


def adjustment(params, error, visible, position, reg=REGULARIZER):
    """Minimize expected squared residual, then cap the update and project into D bounds."""
    n, p = error.shape
    if (visible.shape != error.shape or position.shape != (n, 45) or p != len(signals.NAMES)
            or not np.isfinite(error).all() or not np.isfinite(visible).all()
            or not np.isfinite(position).all() or (np.abs(position) > 1.00001).any()
            or visible.min() < 0 or visible.max() > 1 or not np.isfinite(reg) or reg <= 0):
        raise ValueError("Invalid residual, visibility or initial position")
    sizes = [len(x) for x in signals.GROUPS.values()]
    ratio = np.repeat(np.asarray(signals.GROUP_WEIGHT) / sizes, sizes) * p
    weight = visible * ratio
    b = (weight * np.clip(error / params["scale"], -2.5, 2.5)) @ params["mean"].T
    h = (weight @ params["second"].reshape(p, -1)).reshape(n, 45, 45)
    h += np.eye(45) * reg ** 2
    step = np.linalg.solve(h, b[:, :, None])[:, :, 0]
    result = np.clip(position + np.clip(step, -LIMIT, LIMIT), -1, 1) - position
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite correction")
    return result


@torch.no_grad()
def refine(params, model, delta, action, target, visible):
    relative = model.relative(delta)
    u = adjustment(
        params, (target - action).cpu().numpy(), visible.cpu().numpy(), relative.cpu().numpy(),
    )
    offset = torch.zeros_like(delta).flatten(1)
    offset[:, model.columns] = torch.as_tensor(u, device=delta.device, dtype=delta.dtype)
    refined = delta + offset.view_as(delta) * model.bound
    if model.relative(refined).abs().max() > 1.00001 or (refined[:, ~motion_mask()] != 0).any():
        raise ValueError("Correction escaped the training constraint")
    return refined


def load(model, name=DEFAULT):
    dest = c.local(c.CKPT / c.name(name))
    info = read(dest / "complete.json")
    check(__file__, info["rule"])
    check(dest / "sensitivity.npz", info["sensitivity"])
    check(c.CKPT / c.name(model) / "complete.json", info["parent"])
    if info["probe"] != SEAL or not info["eligible"]:
        raise ValueError("Correction failed validation")
    with np.load(dest / "sensitivity.npz", allow_pickle=False) as f:
        return dict(f)


def binding():
    return digest(c.local(c.CKPT / DEFAULT / "complete.json"))

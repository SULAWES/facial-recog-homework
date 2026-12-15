"""Train leave-one-image-out diagnostic and actual internal validation of one extra decode."""

import argparse
import time

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from ..anon import fusion, motion, objective, teachers, train
from ..motion_metrics import Paired, estimate
from ..protocol import digest, read, write
from . import ablate, adapter, correction, fit, mesh, signals, targets


def leave_one_out():
    original, visibility, base, j, pos = correction.sensitivity()
    # A common training-only metric for each fold. No held-out Jacobian enters its solver.
    scale = np.maximum(original.std(0), signals.FLOORS)
    residual = original - base
    sections = np.cumsum([len(g) for g in signals.GROUPS.values()])[:-1]

    def measure(error):
        values = visibility * (error / scale) ** 2
        return np.stack([z.mean(1) for z in np.split(values, sections, axis=1)], axis=1)

    before = measure(residual)
    result = {}
    for reg in (0.20, 0.55, 1.10):
        steps = []
        for i in range(len(j)):
            params = correction.moments(np.delete(j, i, axis=0), scale)
            move = correction.adjustment(params, residual[[i]], visibility[[i]], pos[[i]], reg)
            steps.append(move[0])
        after = measure(residual - np.einsum("nap,na->np", j, np.stack(steps)))
        change = after.mean(0) / before.mean(0)
        result[str(reg)] = dict(
            mse_ratio=dict(zip(signals.GROUPS, change.tolist(), strict=True)),
            lower=int((after @ signals.GROUP_WEIGHT < before @ signals.GROUP_WEIGHT).sum()),
            rms=float(np.sqrt(np.square(steps).mean())),
        )
    return result


def compare(before, after, groups):
    boot = Paired(np.arange(len(groups["all"])), np.ones(len(groups["all"])))
    results = {}
    for name, mask in groups.items():
        panel = {}
        for key in ("local", *signals.GROUPS, "cosine", "vit", "au_mae", "total",
                    "rms", "saturated", "visual_mae"):
            a = boot.ratio(before[key], mask)
            b = boot.ratio(after[key], mask)
            panel[key] = dict(before=estimate(a), after=estimate(b), change=estimate(b - a))
        results[name] = dict(n=int(mask.sum()), metrics=panel)
    return results


def eligible(overall):
    local = overall["local"]
    return bool(
        local["change"]["ci95"][1] < 0
        and local["after"]["mean"] < 0.95 * local["before"]["mean"]
        and overall["cosine"]["change"]["mean"] <= 0.005
        and overall["au_mae"]["change"]["mean"] <= 0.0008
        and overall["vit"]["change"]["mean"] >= -0.025
    )


def eyes_only(params):
    """Target 35% of clipped eye error. Keep the Hessian for all other regions.

    The linear term alone encodes the requested motion. Non-eye responses now have
    zero target, so their expected movement is penalized instead of encouraged.
    """
    eyes = signals.GROUPS["lids"] + signals.GROUPS["iris"]
    strength = np.array([0.35 if key in eyes else 0.0 for key in signals.NAMES])
    return {**params, "mean": params["mean"] * strength}


def batch(engine, model, teacher, net, b, scale, cfg, params):
    old, y, delta = fit.step(engine, model, teacher, net, b, scale, cfg)
    measured = targets.local(net, y, b["theta"])
    revised = correction.refine(
        params, model, delta, measured["action"], b["action"], b["visible"]
    )
    p = engine.proxy(b["proxy"])
    drive = motion.absolute(b["exp"], p["exp"]) + revised
    raw = engine.decode(b, p, drive)
    image = fusion.compose(motion.project(raw, b["map"]), b, "B2")
    terms = objective.errors(teacher(image, b), b, image, model.relative(revised), scale, cfg)
    info = targets.local(net, image, b["theta"])
    local, groups = signals.local_error(
        info["action"], b["action"], b["visible"], model.local_scale
    )
    new = adapter.weighted(terms, local, b["g"], b["weight"], cfg)
    new.update(local=local, **groups)
    return old, new


def stacked(records):
    data = {k: torch.cat([x[k] for x in records]) for k in records[0]}
    if not all(torch.isfinite(v).all() for v in data.values()):
        raise FloatingPointError("Invalid validation objective")
    return data


@torch.inference_mode()
def validate(name, source, eyes=False):
    start = time.perf_counter()
    dest = c.local(c.CKPT / name)
    dest.mkdir(exist_ok=False)
    folder = c.local(c.CKPT / source)
    model, seal = fit.restore(source)
    plan = read(folder / "plan.json")
    cfg = adapter.Config(**plan["contract"]["config"])
    arrays = ablate.rows(plan, cfg)
    scale = torch.tensor(plan["au_scale"], device="cuda")
    params = correction.moments(correction.sensitivity()[3], model.local_scale.cpu().numpy())
    if eyes:
        params = eyes_only(params)
    engine, teacher, net = motion.Renderer(), teachers.Teachers(), mesh.load().cuda()
    if fit.frozen(engine, teacher, net) != seal["frozen"]:
        raise ValueError("Frozen models changed")
    before, after = [], []
    for i in range(0, cfg.internal, cfg.batch):
        b = train.batch(arrays, torch.arange(i, i + cfg.batch))
        x, y = batch(engine, model, teacher, net, b, scale, cfg, params)
        before.append(x)
        after.append(y)
        if i % 192 == 0:
            print("Internal correction", i, round(time.perf_counter() - start))
    if fit.frozen(engine, teacher, net) != seal["frozen"]:
        raise ValueError("Frozen models changed after the test")
    a, b = stacked(before), stacked(after)
    history = read(folder / "history.json")[seal["best_epoch"]]["internal"]
    for key, value in train.reduce(a).items():
        np.testing.assert_allclose(value, history[key], rtol=1e-5, atol=1e-6)
    labels = arrays["vit7"].argmax(1).numpy()
    groups = dict(
        all=np.ones(cfg.internal, bool), hard=np.isin(labels, [0, 1, 2, 6]),
        high=arrays["g"].numpy() >= 0.45,
    )
    stats = compare(
        {k: v.cpu().numpy() for k, v in a.items()},
        {k: v.cpu().numpy() for k, v in b.items()}, groups,
    )
    accepted = eligible(stats["all"]["metrics"])
    with (dest / "sensitivity.npz").open("xb") as f:
        np.savez_compressed(f, **params)
    write(dest / "complete.json", dict(
        parent=digest(folder / "complete.json"), probe=correction.SEAL,
        variant="eyes_035" if eyes else "all",
        code=digest(__file__), rule=digest(correction.__file__), eligible=accepted,
        groups=stats, loo=leave_one_out(), sensitivity=digest(dest / "sensitivity.npz"),
        seconds=time.perf_counter() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Correction eligible", accepted, digest(dest / "complete.json"))
    for key, metrics in stats["all"]["metrics"].items():
        print(key, metrics["before"]["mean"], metrics["after"]["mean"], metrics["change"]["ci95"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--source", type=c.name, default="dpp_main")
    parser.add_argument("--eyes", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    validate(args.name, args.source, args.eyes)

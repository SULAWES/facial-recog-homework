"""Internal validation interventions on the locked weights, with no optimization."""

import argparse
import copy
import time

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from ..anon import cache, motion, render, teachers, train
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import adapter, fit, mesh, signals, targets


def rows(plan, cfg):
    """Only read internal image tensors. Frequency weights use training teacher targets."""
    path, pool = cache.inputs(cfg.pool)
    folder, extra = path / cache.FOLDER, path / cfg.targets
    check(folder / "complete.json", plan["cache"])
    check(extra / "complete.json", plan["targets"])
    raw, aux = read(folder / "complete.json"), read(extra / "complete.json")
    blocks, probs = [], []
    for part, record in zip(raw["parts"], aux["parts"], strict=True):
        i = part["start"]
        if targets.verify_part(extra, i, part, aux["config"]) != record:
            raise ValueError("Feedback changed")
        new = train.load(extra / f"{i:05}.pt")
        probs.append(new["vit7"])
        if i < cfg.internal:
            if cache.read_part(folder, i, raw["config"]) != part:
                raise ValueError("Internal data drift")
            if any(r["group"] != "internal" for r in pool["items"][i:i + part["n"]]):
                raise ValueError("Not an internal image")
            old = train.load(folder / f"{i:05}.pt")
            blocks.append(dict(**old, **new))
    result = {k: torch.cat([v[k] for v in blocks]) for k in blocks[0]}
    if len(result["src"]) != cfg.internal:
        raise ValueError("Internal validation split changed")
    result["weight"] = signals.class_weights(torch.cat(probs), cfg.internal, cfg.exponent)[
        :cfg.internal
    ]
    return result


def muted(model, begin, end):
    """Remove standardized input columns, leaving the checkpoint untouched."""
    if not adapter.BASE <= begin < end <= adapter.BASE + adapter.EXTRA:
        raise ValueError("Can only remove new inputs")
    result = copy.deepcopy(model)
    with torch.no_grad():
        result.net[0].weight[:, begin:end].zero_()
    return result


def controls(model):
    n = len(signals.NAMES)
    start = adapter.BASE
    stop = start + adapter.EXTRA
    base, _ = render.restore("model_clean")
    original = copy.deepcopy(model)
    for key in ("mean", "std", "bound"):
        other = getattr(base, key)
        torch.testing.assert_close(getattr(original, key)[: len(other)], other, rtol=0, atol=0)
    state = base.net.state_dict()
    state["0.weight"] = torch.nn.functional.pad(state["0.weight"], (0, adapter.EXTRA))
    original.net.load_state_dict(state, strict=True)
    return dict(
        D=original, Full=model,
        NoFeedback=muted(model, start + n, start + 2 * n),
        NoGeometry=muted(model, start, start + 3 * n),
        NoTeacher=muted(model, start + 3 * n, stop),
        OriginalInputs=muted(model, start, stop),
    )


def summarize(raw, classes, g):
    n = len(classes)
    groups = dict(
        all=np.ones(n, bool), high=g >= 0.45, low=g < 0.1, hard=np.isin(classes, [0, 1, 2, 6]),
    )
    # CelebA-HQ lacks the project identity labels used for Pins cluster resampling.
    boot = Paired(np.arange(n), np.ones(n))
    table = {}
    for group, mask in groups.items():
        metrics = {}
        for k in ("total", "vit", "au_mae", "cosine", "local", *signals.GROUPS):
            vals = {name: boot.ratio(data[k], mask) for name, data in raw.items()}
            diffs = {"Full-" + name: vals["Full"] - x for name, x in vals.items() if name != "Full"}
            metrics[k] = {key: estimate(v) for key, v in {**vals, **diffs}.items()}
        table[group] = dict(n=int(mask.sum()), metrics=metrics)
    return table


@torch.inference_mode()
def run(name, source):
    start = time.perf_counter()
    folder = c.local(c.CKPT / source)
    dest = c.local(c.CKPT / name)
    model, seal = fit.restore(source)
    plan = read(folder / "plan.json")
    cfg = adapter.Config(**plan["contract"]["config"])
    arrays = rows(plan, cfg)
    scale = torch.tensor(plan["au_scale"], device="cuda")
    engine, teacher, net = motion.Renderer(), teachers.Teachers(), mesh.load().cuda()
    if fit.frozen(engine, teacher, net) != seal["frozen"]:
        raise ValueError("Frozen model drift")
    dest.mkdir(exist_ok=False)
    stats = {}
    history = read(folder / "history.json")
    baseline = {"D": history[0], "Full": history[seal["best_epoch"]]}
    for key, arm in controls(model).items():
        values = []
        for j in range(0, cfg.internal, cfg.batch):
            b = train.batch(arrays, torch.arange(j, j + cfg.batch))
            entries, _, _ = fit.step(engine, arm, teacher, net, b, scale, cfg)
            values.append(entries)
        reduced = {k: torch.cat([r[k] for r in values]) for k in values[0]}
        avg = train.reduce(reduced)
        stats[key] = {k: v.cpu().numpy() for k, v in reduced.items()}
        if key in baseline:
            for metric, v in avg.items():
                np.testing.assert_allclose(
                    v, baseline[key]["internal"][metric], rtol=1e-5, atol=1e-6
                )
        print(key, {k: avg[k] for k in ("total", "vit", "au_mae", "local", "cosine")})
    if fit.frozen(engine, teacher, net) != seal["frozen"]:
        raise ValueError("State changed during the ablation")
    classes = arrays["logits"].argmax(1).numpy()
    table = summarize(stats, classes, arrays["g"].numpy())
    write(dest / "complete.json", dict(
        checkpoint=digest(folder / "complete.json"), code=digest(__file__),
        seconds=time.perf_counter() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        groups=table,
    ))
    print("Internal interventions complete", digest(dest / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--source", type=c.name, default="dpp_main")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.name, args.source)

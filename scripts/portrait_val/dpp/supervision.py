"""One-factor control of semantic discounting. No official networks or Pins data."""

import argparse
import time
from dataclasses import replace
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from ..anon import cache, fusion, motion, teachers, train
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import ablate, adapter, fit, mesh, signals, targets

FIXED = Path("configs/anonymizer/liveportrait_dpp_fixed_vit.json")
ACTIVE = ("vit", "vote9", "vote_js", "au_mae", "local", "cosine", "common_loss", *signals.GROUPS)


def configs():
    main, fixed = [adapter.Config.load(p) for p in (adapter.CONFIG, FIXED)]
    if fixed == main or fixed != replace(main, semantic_floor=main.semantic):
        raise ValueError("Only the semantic floor may change")
    return main, fixed


def teacher_profile(cfg, data):
    w = signals.class_weights(data["vit7"], cfg.internal, cfg.exponent)
    y = data["vit7"].argmax(1)
    g = data["g"]
    mismatch = y != data["plus7"].argmax(1)
    gain = 1 - (1 - cfg.semantic_floor / cfg.semantic) * g
    i = torch.arange(len(y))
    if len(y) != cfg.internal + cfg.train:
        raise ValueError("Unexpected auxiliary cohort")
    result = {}
    for name, use in (("train", i >= cfg.internal), ("internal", i < cfg.internal)):
        rows = {}
        for label, value in enumerate(signals.CLASSES):
            take = use & (y == label)
            weight = w[take]
            stats = dict(
                n=int(take.sum()), mismatch=int(mismatch[take].sum()),
                high=int((g[take] >= 0.45).sum()), g=float(g[take].mean()),
                mean_weight=float(weight.mean()), relative_vit=float(gain[take].mean()),
                semantic=float((weight * gain[take]).mean() * cfg.semantic),
                no_discount=float(weight.mean() * cfg.semantic),
            )
            rows[value] = stats
        result[name] = rows
    return result


def profile(name):
    main, _ = configs()
    root = c.local(c.DATA / main.pool)
    target = root / main.targets
    primary = read(root / cache.FOLDER / "complete.json")
    aux = read(target / "complete.json")
    check(root / cache.FOLDER / "complete.json", aux["base"])
    check(target / "config.json", aux["config"])
    blocks = []
    for a, b in zip(primary["parts"], aux["parts"], strict=True):
        i = a["start"]
        if targets.verify_part(target, i, a, aux["config"]) != b:
            raise ValueError("Source target pairing drift")
        blocks.append(train.load(target / f"{i:05}.pt"))
    merged = {k: torch.cat([x[k] for x in blocks]) for k in ("vit7", "plus7", "g")}
    dest = c.local(c.CKPT / name)
    dest.mkdir(exist_ok=False)
    results = teacher_profile(main, merged)
    write(dest / "profile.json", dict(
        results=results, targets=digest(target / "complete.json"),
        code=digest(__file__), configs=[digest(p) for p in (adapter.CONFIG, FIXED)],
    ))
    print("Source classes", results, digest(dest / "profile.json"))


def reference_total(values, g, cfg, main):
    """Score both controls on the exact same adaptive loss scale."""
    adaptive = 1 - (1 - main.semantic_floor / main.semantic) * g
    effective = 1 - (1 - cfg.semantic_floor / cfg.semantic) * g
    return values["total"] + values["semantic"] * (adaptive / effective - 1)


def pairs(a, b, labels, g):
    boot = Paired(np.arange(len(g)), np.ones(len(g)))
    masks = dict(
        all=np.ones(len(g), bool), high=g >= 0.45, low=g < 0.1,
        hard=np.isin(labels, [0, 1, 2, 6]), nonneutral=labels != 4,
    )
    masks.update({k: labels == i for i, k in enumerate(signals.CLASSES)})
    result = {}
    for name, mask in masks.items():
        estimates = {}
        for key in ACTIVE:
            x, y = boot.ratio(a[key], mask), boot.ratio(b[key], mask)
            estimates[key] = dict(
                adaptive=estimate(x), fixed=estimate(y), fixed_minus_adaptive=estimate(y - x),
            )
        result[name] = dict(n=int(mask.sum()), metrics=estimates)
    return result


@torch.inference_mode()
def run(name, left, right):
    start = time.perf_counter()
    cfgs = configs()
    folders = [c.local(c.CKPT / key) for key in (left, right)]
    plans = [read(f / "plan.json") for f in folders]
    for k in ("cache", "targets", "mean_weight", "local_scale", "au_scale", "frozen"):
        if plans[0][k] != plans[1][k]:
            raise ValueError(f"Unmatched {k}")
    main = cfgs[0]
    arrays = ablate.rows(plans[0], main)
    scale = torch.tensor(plans[0]["au_scale"], device="cuda")
    engine, teacher, net = motion.Renderer(), teachers.Teachers(), mesh.load().cuda()
    vote = targets.vote_model()
    data, epochs = [], []
    for run_id, cfg, plan, folder in zip((left, right), cfgs, plans, folders, strict=True):
        model, seal = fit.restore(run_id)
        if (fit.binding(cfg) != plan["contract"]
                or seal["frozen"] != fit.frozen(engine, teacher, net)):
            raise ValueError("Control is not paired with the main fit")
        epochs.append(seal["best_epoch"])
        blocks = []
        for start_ix in range(0, cfg.internal, cfg.batch):
            b = train.batch(arrays, torch.arange(start_ix, start_ix + cfg.batch))
            values, y, _ = fit.step(engine, model, teacher, net, b, scale, cfg)
            candidate = targets.posterior(vote, fusion.quantize(y), b["box"].cpu().numpy())
            original = b["vote"]
            mid = (original + candidate) * 0.5
            values["vote9"] = (candidate.argmax(1) == original.argmax(1)).float()
            values["vote_js"] = (signals.kl(original, mid) + signals.kl(candidate, mid)) * 0.5
            values["common_loss"] = reference_total(values, b["g"], cfg, main)
            blocks.append(values)
        panel = {k: torch.cat([x[k] for x in blocks]) for k in blocks[0]}
        reference = read(folder / "history.json")[seal["best_epoch"]]["internal"]
        for k, v in train.reduce(panel).items():
            if k not in ("vote9", "vote_js", "common_loss"):
                np.testing.assert_allclose(v, reference[k], rtol=1e-5, atol=1e-6)
        print(run_id, {k: float(panel[k].mean()) for k in ACTIVE})
        data.append({k: panel[k].cpu().numpy() for k in ACTIVE})
    if fit.frozen(engine, teacher, net) != plans[0]["frozen"]:
        raise ValueError("Frozen models changed")
    results = pairs(*data, arrays["vit7"].argmax(1).numpy(), arrays["g"].numpy())
    dest = c.local(c.CKPT / name)
    dest.mkdir(exist_ok=False)
    write(dest / "complete.json", dict(
        code=digest(__file__), inputs={f.name: digest(f / "complete.json") for f in folders},
        epochs=epochs, results=results, seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Paired semantic ablation", epochs, digest(dest / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["profile", "compare"])
    parser.add_argument("name", type=c.name)
    parser.add_argument("--main", type=c.name, default="dpp_main")
    parser.add_argument("--fixed", type=c.name, default="dpp_fixed")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    if args.stage == "profile":
        profile(args.name)
    else:
        run(args.name, args.main, args.fixed)

"""Train, resume, audit and restore a D++ adapter. No external evaluation here."""

import argparse
import fcntl
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from ..adapter import motion_mask
from ..anon import cache, motion, objective, teachers, train
from ..protocol import digest, read, write
from . import adapter, mesh, signals, targets


def binding(cfg):
    paths = [__file__, "scripts/portrait_val/run_dpp.sh"]
    paths += [module.__file__ for module in (adapter, mesh, signals, targets)]
    folder = c.DATA / cfg.pool / cfg.targets
    return dict(
        config=asdict(cfg), parent=adapter.MODEL, training=train.contract(cfg),
        code={Path(f).name: digest(f) for f in paths},
        target_config=digest(folder / "config.json"),
    )


def inputs(cfg, smoke):
    root = c.local(c.DATA / cfg.pool)
    dest = c.local(root / cfg.targets)
    expected = targets.contract(root)
    if read(dest / "config.json") != expected:
        raise ValueError("Local targets contract drift")
    sha = digest(dest / "config.json")
    if not smoke:
        seal = read(dest / "complete.json")
        if seal["config"] != sha or seal["base"] != digest(root / cache.FOLDER / "complete.json"):
            raise ValueError("Incomplete target or base cache")
    arrays = train.data(cfg, smoke)
    parts = []
    first = cfg.internal if smoke else 0
    for i in range(first, first + len(arrays["src"]), cache.CHUNK):
        part = read(root / cache.FOLDER / f"{i:05}.json")
        record = targets.verify_part(dest, i, part, sha)
        if not smoke and record != seal["parts"][i // cache.CHUNK]:
            raise ValueError("Changed teacher shard")
        block = train.load(dest / f"{i:05}.pt")
        if any(len(v) != part["n"] or not torch.isfinite(v).all() for v in block.values()):
            raise ValueError("Invalid feedback shard")
        parts.append(block)
    extra = {k: torch.cat([d[k] for d in parts]) for k in parts[0]}
    torch.testing.assert_close(extra["vit7"], arrays["logits"].softmax(1))
    if set(extra).intersection(arrays):
        raise ValueError("Duplicate feature name")
    return dict(**arrays, **extra)


def frozen(engine, teacher, net):
    return motion.frozen_digest((*engine.frozen, teacher, net))


def step(engine, model, teacher, net, batch, scale, cfg):
    values, y, delta = adapter.losses(engine, model, teacher, net, batch, scale, cfg)
    if not torch.isfinite(values["total"]).all():
        raise FloatingPointError("Nonfinite loss")
    return values, y, delta


def probe(cfg, root, arrays, engine, model, teacher, net, scale, base):
    b = train.batch(arrays, torch.arange(cfg.batch))
    with torch.no_grad():
        original, old_delta = engine.render(b, base)
        p = engine.proxy(b["proxy"])
        new_delta = model.residual(b, p)
        initial_drift = float((new_delta - old_delta).abs().max())
        if initial_drift > 1e-6:
            raise ValueError("D warm start drift")
    first = [v.detach().clone() for v in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr * 2, weight_decay=cfg.weight_decay)
    model.train()
    history, sensitivity = [], {}
    for j in range(25):
        values, y, delta = step(engine, model, teacher, net, b, scale, cfg)
        if not j:
            levels = float((original - y.detach()).abs().mean() * 255)
            if levels > 0.3:
                raise ValueError("Expanded model did not preserve D")
            for name in ("semantic", "au", "geometry", "privacy"):
                grad = torch.autograd.grad(values[name].mean(), delta, retain_graph=True)[0]
                sensitivity[name] = float((grad * model.bound)[:, motion_mask()].norm())
            if not all(math.isfinite(v) for v in sensitivity.values()) or min(
                sensitivity[k] for k in ("semantic", "au", "geometry")
            ) <= 0:
                raise ValueError("Geometry or expression path disconnected")
            print("Bounded gradients", sensitivity)
        record = train.reduce(values)
        if j < 24:
            record["grad"] = train.optimize(opt, values["total"].mean(), model)
            if not j:
                diffs = [x.detach() - y for x, y in zip(model.parameters(), first, strict=True)]
                update = float(torch.cat([x.flatten() for x in diffs]).norm())
                if update <= 0 or not model.net[0].weight[:, adapter.BASE:].count_nonzero():
                    raise ValueError("No update to new inputs")
        history.append(record)
        if not j % 6:
            print("Probe", j, record)
        if j < 24:
            del y, delta, values
    model.eval()
    with torch.no_grad():
        _, replay, same_delta = step(engine, model, teacher, net, b, scale, cfg)
    if same_delta[:, ~motion_mask()].count_nonzero() or not torch.equal(same_delta, delta):
        raise ValueError("Locked component or inference drift")
    if (replay - y.detach()).abs().max() > 1e-5:
        raise ValueError("Rendering changed outside training")
    if history[-1]["total"] >= 0.95 * history[0]["total"]:
        raise ValueError("No same-batch progress")
    train.preview(root, b, replay, 24)
    return dict(
        history=history, grad=sensitivity, initial_drift=initial_drift, levels=levels,
        update=update, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


@torch.no_grad()
def validation(cfg, root, epoch, arrays, engine, model, teacher, net, scale):
    model.eval()
    records = []
    y = arrays["logits"][:cfg.internal].argmax(1)
    sample = [int((y == k).nonzero()[0]) for k in range(7)]
    sample = list(dict.fromkeys([*sample, *range(cfg.internal)]))[:12]
    preview = {}
    for i in range(0, cfg.internal, cfg.batch):
        b = train.batch(arrays, torch.arange(i, i + cfg.batch))
        values, image, _ = step(engine, model, teacher, net, b, scale, cfg)
        records.append(values)
        for k in sample:
            if i <= k < i + cfg.batch:
                preview[k] = image[k - i].clone()
    train.preview(
        root, train.batch(arrays, torch.tensor(sample)), torch.stack([preview[k] for k in sample]),
        epoch,
    )
    values = {k: torch.cat([r[k] for r in records]) for k in records[0]}
    result = train.reduce(values)
    vit = values["vit"].cpu()
    result["vit_non_neutral"] = float(vit[y != 4].mean())
    by_class = {name: float(vit[y == j].mean()) for j, name in enumerate(signals.CLASSES)}
    result["vit_macro"] = float(np.mean(list(by_class.values())))
    result.update(by_class)
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("Invalid internal validation")
    return result


def audit(root):
    last, best = [train.load(root / f"{k}.pt") for k in ("last", "best")]
    history = read(root / "history.json")
    cfg = adapter.Config(**best["plan"]["contract"]["config"])
    epochs = [r["epoch"] for r in history]
    if last["history"] != history or epochs != list(range(last["epoch"] + 1)):
        raise ValueError("Incomplete training history")
    chosen = min(history[1:], key=lambda r: r["internal"]["total"])
    if not (
        best["epoch"] == chosen["epoch"] == last["best_epoch"] == best["best_epoch"]
        and best["score"] == chosen["internal"]["total"] == last["score"]
        and best["history"] == history[:1 + chosen["epoch"]]
        and last["plan"] == best["plan"] == read(root / "plan.json")
        and (last["epoch"] == cfg.epochs or last["epoch"] - chosen["epoch"] >= cfg.patience)
    ):
        raise ValueError("Best/last or early stopping mismatch")
    for obj in (last, best):
        if obj["cursor"] or obj["partial"] or obj["steps"] * cfg.batch != cfg.train * obj["epoch"]:
            raise ValueError("Incomplete optimizer pass")
        if not all(torch.isfinite(v).all() for v in obj["model"].values()):
            raise ValueError("Nonfinite state")
        moments = obj["optimizer"]["state"]
        if not moments or any(
            int(v["step"]) != obj["steps"] or not torch.isfinite(v["exp_avg"]).all()
            or not torch.isfinite(v["exp_avg_sq"]).all() for v in moments.values()
        ):
            raise ValueError("Optimizer state mismatch")
    return dict(
        best_epoch=best["epoch"], last_epoch=last["epoch"], score=best["score"],
        frozen=last["plan"]["frozen"], commit=last["plan"]["commit"],
        steps=last["steps"], peak_mib=last["peak_mib"], seconds=last["seconds"],
        parameters=last["plan"]["parameters"],
        sha256={k: digest(root / k) for k in ("plan.json", "history.json", "best.pt", "last.pt")},
    )


def restore(run):
    root = c.local(c.CKPT / c.name(run))
    seal = read(root / "complete.json")
    if audit(root) != seal:
        raise ValueError("D++ training seal drift")
    best = train.load(root / "best.pt")
    cfg = adapter.Config(**best["plan"]["contract"]["config"])
    if binding(cfg) != best["plan"]["contract"]:
        raise ValueError("Changed D++ implementation")
    params = best["model"]
    model = adapter.LocalAdapter(
        params["mean"], params["std"], params["bound"], cfg.width, params["local_scale"]
    )
    model.load_state_dict(params, strict=True)
    return model.eval().requires_grad_(False).cuda(), seal


def optimize(cfg, root, plan, arrays, engine, model, teacher, net, scale, resume):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    state = dict(
        plan=plan, steps=0, epoch=0, cursor=0, partial=[], history=[], seconds=0.0,
        peak_mib=0.0, score=1e12, best_epoch=0,
    )
    if resume:
        state = train.load(root / "last.pt")
        if read(root / "plan.json") != state["plan"] or state["plan"] != plan:
            raise ValueError("Resume mismatch")
        model.load_state_dict(state.pop("model"))
        opt.load_state_dict(state.pop("optimizer"))
    else:
        write(root / "plan.json", plan)
    start, prior = time.perf_counter(), state["seconds"]

    def save(improved=False):
        state["seconds"] = time.perf_counter() - start + prior
        state["peak_mib"] = max(state["peak_mib"], torch.cuda.max_memory_allocated() / 2**20)
        snapshot = dict(**state, model=model.state_dict(), optimizer=opt.state_dict())
        if improved:
            cache.atomic_save(root / "best.pt", snapshot)
        cache.atomic_save(root / "last.pt", snapshot)
        tmp = root / ".history.tmp"
        tmp.write_text(json.dumps(state["history"], allow_nan=False, indent=1) + "\n")
        tmp.replace(root / "history.json")

    def validate(epoch):
        result = validation(cfg, root, epoch, arrays, engine, model, teacher, net, scale)
        if frozen(engine, teacher, net) != plan["frozen"]:
            raise ValueError("Changed frozen layer or buffer")
        return result

    if not state["history"]:
        initial = validate(0)
        state["history"].append(dict(epoch=0, internal=initial))
        print("Initial D", initial)
        save()
    steps = cfg.train // cfg.batch
    while state["epoch"] < cfg.epochs:
        if state["best_epoch"] and state["epoch"] - state["best_epoch"] >= cfg.patience:
            break
        epoch = state["epoch"] + 1
        order = epoch_indices(cfg, epoch)
        model.train()
        boundary = time.perf_counter()
        for j in range(state["cursor"], steps):
            batch = train.batch(arrays, order[j])
            lr = objective.schedule(state["steps"], steps * cfg.epochs, cfg.lr)
            opt.param_groups[0]["lr"] = lr
            values, _, _ = step(engine, model, teacher, net, batch, scale, cfg)
            grad = train.optimize(opt, values["total"].mean(), model)
            state["partial"].append(dict(**train.reduce(values), grad=grad))
            del values
            state.update(steps=state["steps"] + 1, cursor=j + 1)
            if (j + 1) % 100 == 0 or j == 0 or j + 1 == steps:
                records = state["partial"][-100:]
                avg = {k: round(float(np.mean([r[k] for r in records])), 5) for k in records[0]}
                print("Train", epoch, j + 1, steps, round(time.perf_counter() - boundary, 1), avg)
                if (j + 1) % 400 == 0:
                    save()
        records = state["partial"]
        means = {k: float(np.mean([r[k] for r in records])) for k in records[0]}
        internal = validate(epoch)
        improved = internal["total"] < state["score"]
        if improved:
            state.update(score=internal["total"], best_epoch=epoch)
        state.update(epoch=epoch, cursor=0, partial=[])
        state["history"].append(dict(
            epoch=epoch, train=means, internal=internal, seconds=time.perf_counter() - start + prior
        ))
        print("Internal", epoch, internal, "best", state["best_epoch"])
        save(improved)
    result = audit(root)
    write(root / "complete.json", result)
    print("Complete", result)


def epoch_indices(cfg, epoch):
    gen = torch.Generator().manual_seed(cfg.seed + epoch)
    return torch.randperm(cfg.train, generator=gen).reshape(-1, cfg.batch) + cfg.internal


def main(args):
    cfg = adapter.Config.load(args.config)
    smoke, resume = args.mode == "smoke", args.mode == "resume"
    if smoke == bool(args.probe):
        raise ValueError("Only fit/resume require --probe")
    root = c.local(c.CKPT / args.run)
    print("D++ training", args.mode, asdict(cfg), train.commit(), root)
    if not resume:
        root.mkdir(exist_ok=False)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (root / "complete.json").exists():
        raise FileExistsError("Already sealed")
    arrays = inputs(cfg, smoke)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    engine, teacher, net = motion.Renderer(), teachers.Teachers(), mesh.load().cuda()
    model, scale, base = adapter.create(cfg, arrays, 0 if smoke else cfg.internal)
    spec = dict(
        contract=binding(cfg), frozen=frozen(engine, teacher, net),
        parameters=train.parameter_count(model),
    )
    print("Frozen", spec["frozen"], "parameters", spec["parameters"])
    torch.cuda.reset_peak_memory_stats()
    if smoke:
        result = probe(cfg, root, arrays, engine, model, teacher, net, scale, base)
        if frozen(engine, teacher, net) != spec["frozen"]:
            raise ValueError("Changed frozen layer during smoke")
        write(root / "smoke.json", dict(**spec, **result, commit=train.commit()))
        print("Smoke passed", {k: v for k, v in result.items() if k != "history"})
        return
    path = c.local(c.CKPT / args.probe / "smoke.json")
    probe_data = read(path)
    if any(probe_data[k] != v for k, v in spec.items()):
        raise ValueError("Unmatched training probe")
    previous = read(root / "plan.json") if resume else None
    train_y = arrays["vit7"][cfg.internal:].argmax(1)
    weights = arrays["weight"][cfg.internal:]
    plan = dict(
        **spec, commit=previous["commit"] if resume else train.commit(), probe=digest(path),
        cache=digest(c.DATA / cfg.pool / cache.FOLDER / "complete.json"),
        targets=digest(c.DATA / cfg.pool / cfg.targets / "complete.json"),
        mean_weight=[float(weights[train_y == i].mean()) for i in range(7)],
        local_scale=model.local_scale.tolist(), au_scale=scale.tolist(),
    )
    optimize(cfg, root, plan, arrays, engine, model, teacher, net, scale, resume)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "fit", "resume"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("--config", type=Path, default=adapter.CONFIG)
    ap.add_argument("--probe", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main(ap.parse_args())

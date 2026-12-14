"""Train the 45-component residual using only a sealed CelebA-HQ Train cache."""

import argparse
import fcntl
import json
import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from ..adapter import motion_mask
from ..protocol import digest, read, write
from . import cache, content, fusion, motion, objective, pool, teachers
from .objective import Config

DEFAULT = Path("configs/anonymizer/liveportrait_anon_d.json")
PREVIEW = 12


def contract(cfg):
    files = [
        __file__,
        teachers.__file__,
        motion.__file__,
        objective.__file__,
        fusion.__file__,
        cache.__file__,
        content.__file__,
        pool.__file__,
        c.__file__,
        "scripts/portrait_val/run_anon.sh",
    ]
    return dict(
        config=asdict(cfg),
        hashes={Path(f).name: digest(f) for f in files},
        cache=digest(c.DATA / cfg.pool / cache.FOLDER / "config.json"),
    )


def commit():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def load(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def data(cfg, smoke):
    root, plan = cache.inputs(cfg.pool)
    content.verify(plan)
    if any(
        plan["code"][Path(file).name] != digest(file)
        for file in (pool.__file__, content.__file__, teachers.__file__)
    ):
        raise ValueError("Pool generation code drift")
    folder = root / cache.FOLDER
    if (plan["train"], plan["internal"], plan["pilot"]) != (cfg.train, cfg.internal, False):
        raise ValueError("Training split or pilot mismatch")
    if read(folder / "config.json") != cache.signature(root):
        raise ValueError("Training cache contract changed")
    sha = digest(folder / "config.json")
    if smoke:
        # An early probe may run while other shards are building. Never optimize validation.
        first = (cfg.internal + cache.CHUNK - 1) // cache.CHUNK * cache.CHUNK
        n = cache.CHUNK
    else:
        complete = read(folder / "complete.json")
        if complete["config"] != sha:
            raise ValueError("Cache not sealed")
        first, n = 0, cfg.internal + cfg.train
    result = {}
    for offset in range(0, n, cache.CHUNK):
        i = offset + first
        part = cache.read_part(folder, i, sha)
        if not smoke and part != complete["parts"][i // cache.CHUNK]:
            raise ValueError("Cache shard changed since seal")
        records = plan["items"][i : i + part["n"]]
        if smoke and not all(r["group"] == "train" for r in records):
            raise ValueError("Unexpected validation row in probe")
        block = load(folder / f"{i:05}.pt")
        content.verify_canvases(block["src"].numpy(), records)
        if block["proxy"].tolist() != [r["proxy"] for r in records]:
            raise ValueError("Partner mismatch")
        if part["n"] != min(cache.CHUNK, n - offset):
            raise ValueError("Incomplete batch")
        for k, x in block.items():
            if not offset:
                result[k] = torch.empty((n, *x.shape[1:]), dtype=x.dtype)
            result[k][offset : offset + part["n"]].copy_(x)
    return result


def batch(arrays, ix):
    return {k: v.index_select(0, ix).cuda(non_blocking=True) for k, v in arrays.items()}


def create(cfg, renderer, arrays, start):
    keys = ("exp", "rotation", "t", "shape", "au", "logits", "initial_au", "initial_logits")
    d = {k: arrays[k][start:] for k in keys}
    p = {k: renderer.proxies[k].cpu()[arrays["proxy"][start:]] for k in ("exp", "kp")}
    x = motion.condition(d, p)
    bound = d["exp"].std(0, unbiased=False) * cfg.bound_sigma
    model = motion.Adapter(x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6), bound, cfg.width)
    scale = d["au"].std(0, unbiased=False).clamp_min(0.025)
    return model.cuda(), scale.cuda()


def losses(renderer, model, teacher, b, scale, cfg):
    y, delta = renderer.render(b, model)
    obs = teacher(y, b)
    values = objective.errors(obs, b, y, model.relative(delta), scale, cfg)
    return values, y, delta


def reduce(values):
    return {k: float(v.detach().mean()) for k, v in values.items()}


def optimize(opt, loss, model):
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite objective")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(norm)


def preview(root, batch, images, epoch):
    n = len(images)
    labels = ["Source", "Frozen D0", "Learned"]
    tile = 192
    img = Image.new("RGB", (6 * tile, math.ceil(n / 2) * (tile + 24)), "#121c25")
    pen = ImageDraw.Draw(img)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    cols = (batch["src"].cpu().numpy(), batch["base"].cpu().numpy(), fusion.quantize(images))
    for i in range(n):
        y = i // 2 * (tile + 24)
        for j, (label, values) in enumerate(zip(labels, cols, strict=True)):
            x = (3 * (i % 2) + j) * tile
            pen.text((x + 5, y + 3), f"{i:02}   {label}   e{epoch}", fill="#97e2d1", font=font)
            img.paste(
                Image.fromarray(values[i]).resize((tile, tile), Image.Resampling.LANCZOS),
                (x, y + 24),
            )
    img.save(root / f"epoch_{epoch:02}.jpg", quality=94, subsampling=0)


def check_step(cfg, root, arrays, renderer, teacher, model, scale, frozen):
    b = batch(arrays, torch.arange(cfg.batch))
    model.train()
    with torch.no_grad():
        baseline, _ = renderer.render(b)
        init, d0 = renderer.render(b, model)
        if not torch.equal(baseline, init) or d0.count_nonzero():
            raise ValueError("Zero residual differs from frozen drive")
        saved = (init - fusion.pixels(b["base"])).abs() * 255
        if saved.mean() > 0.6:
            raise ValueError("Initial rendering drift")
        # Independent historical uint8 implementation at full precision, before alignment.
        p = renderer.proxy(b["proxy"][:1])
        e = motion.absolute(b["exp"][:1], p["exp"])
        driver = {k: b[k][:1] for k in ("rotation", "t")}
        gold = renderer.lp.render(p, driver, e)
        replay = fusion.quantize(renderer.decode(driver, p, e))[0]
        diff = np.abs(replay.astype(float) - gold)
        if diff.mean() > 3.0:
            raise ValueError("Renderer drift")
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr * 2, weight_decay=cfg.weight_decay)
    history = []
    for j in range(33):
        values, y, delta = losses(renderer, model, teacher, b, scale, cfg)
        if j == 0:
            sensitivity = {}
            for k in ("semantic", "au", "privacy"):
                grad = torch.autograd.grad(values[k].mean(), delta, retain_graph=True)[0]
                sensitivity[k] = float((grad * model.bound).norm())
            if min(sensitivity["semantic"], sensitivity["au"]) <= 0:
                raise ValueError("No final-image gradient")
            print("weighted gradient norms w.r.t. bounded motion", sensitivity)
        record = reduce(values)
        if j < 32:
            record["grad"] = optimize(opt, values["total"].mean(), model)
            if j == 0:
                change = sum(
                    (a - p).square().sum() for a, p in zip(before, model.parameters(), strict=True)
                )
                update = float(change.detach().sqrt())
                if not (record["grad"] > 0 and update > 0):
                    raise ValueError("No optimizer update")
        history.append(record)
        if j % 8 == 0:
            print("overfit", j, record, flush=True)
    preview(root, b, y.detach(), 32)
    model.eval()
    with torch.no_grad():
        infer, _ = renderer.render(b, model)
    deviation = float((infer - y.detach()).abs().max())
    if deviation > 1e-5 or (delta.detach()[:, ~motion_mask()] != 0).any():
        raise ValueError("Inference mismatch or changed locked motion")
    if history[-1]["total"] >= 0.95 * history[0]["total"]:
        raise ValueError("No meaningful overfit")
    if frozen != motion.frozen_digest((*renderer.frozen, teacher)):
        raise ValueError("Frozen state changed")
    return dict(
        mode="smoke",
        commit=commit(),
        contract=contract(cfg),
        zero_max=float((init - baseline).abs().max()),
        cache_mae_levels=float(saved.mean()),
        reference_mae_levels=float(diff.mean()),
        reference_p99_levels=float(np.percentile(diff, 99)),
        first_update_l2=update,
        grad=sensitivity,
        inference_max=deviation,
        frozen=frozen,
        history=history,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )


@torch.no_grad()
def validate(cfg, root, epoch, arrays, renderer, teacher, model, scale):
    model.eval()
    chunks = []
    picks = arrays["logits"][: cfg.internal].argmax(1)
    indices = [int((picks == k).nonzero()[0]) for k in range(7) if (picks == k).any()]
    indices = list(dict.fromkeys([*indices, *range(cfg.internal)]))[:PREVIEW]
    images = {}
    for start in range(0, cfg.internal, cfg.batch):
        b = batch(arrays, torch.arange(start, start + cfg.batch))
        values, y, _ = losses(renderer, model, teacher, b, scale, cfg)
        chunks.append(values)
        for j in indices:
            if start <= j < start + cfg.batch:
                images[j] = y[j - start].clone()
    preview(
        root, batch(arrays, torch.tensor(indices)), torch.stack([images[j] for j in indices]), epoch
    )
    values = {k: torch.cat([m[k] for m in chunks]) for k in chunks[0]}
    summary = reduce(values)
    hits = values["vit"].cpu()
    summary["vit_non_neutral"] = float(hits[picks != 4].mean())
    summary["vit_macro"] = float(
        torch.stack([hits[picks == k].mean() for k in picks.unique()]).mean()
    )
    if not all(math.isfinite(v) for v in summary.values()):
        raise FloatingPointError("Nonfinite internal validation")
    return summary


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def state_audit(root):
    best = load(root / "best.pt")
    last = load(root / "last.pt")
    history = read(root / "history.json")
    cfg = Config(**best["contract"]["config"])
    if (
        last["history"] != history
        or len(history) != 1 + last["epoch"]
        or len(history) < 2
        or any(item["epoch"] != i for i, item in enumerate(history))
    ):
        raise ValueError("Incomplete history")
    chosen = min(history[1:], key=lambda r: r["internal"]["total"])
    if not (
        best["epoch"] == best["best_epoch"] == chosen["epoch"] == last["best_epoch"]
        and best["history"] == history[: 1 + best["epoch"]]
        and best["score"] == chosen["internal"]["total"] == last["score"]
        and last["contract"] == best["contract"]
        and best["frozen"] == last["frozen"]
        and last["commit"] == best["commit"]
        and best["parameters"] == last["parameters"]
        and all(
            math.isfinite(value)
            for item in history
            for group in ("internal", "train")
            for value in item.get(group, {}).values()
        )
        and (last["epoch"] == cfg.epochs or last["epoch"] - last["best_epoch"] >= cfg.patience)
    ):
        raise ValueError("Invalid best or last checkpoint")
    for obj in (best, last):
        if (
            obj["cursor"] != 0
            or obj["partial"]
            or obj["steps"] * cfg.batch != obj["epoch"] * cfg.train
        ):
            raise ValueError("Interrupted epoch")
        if not all(torch.isfinite(x).all() for x in obj["model"].values()):
            raise ValueError("Nonfinite weights")
        moments = obj["optimizer"]["state"]
        if not moments or any(
            int(v["step"]) != obj["steps"]
            or not torch.isfinite(v["exp_avg"]).all()
            or not torch.isfinite(v["exp_avg_sq"]).all()
            for v in moments.values()
        ):
            raise ValueError("Invalid AdamW state")
    return dict(
        best_epoch=best["epoch"],
        last_epoch=last["epoch"],
        score=best["score"],
        frozen=best["frozen"],
        seconds=last["seconds"],
        steps=last["steps"],
        parameters=last["parameters"],
        commit=last["commit"],
        peak_mib=last["peak_mib"],
        sha256={k: digest(root / k) for k in ("best.pt", "last.pt", "history.json", "plan.json")},
    )


def fit(cfg, root, arrays, renderer, teacher, model, scale, frozen, resume):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.train // cfg.batch
    spec = contract(cfg)
    if resume:
        saved = load(root / "last.pt")
        if saved["contract"] != spec or saved["frozen"] != frozen:
            raise ValueError("Resume mismatch")
        model.load_state_dict(saved.pop("model"))
        opt.load_state_dict(saved.pop("optimizer"))
        state = saved
    else:
        state = dict(
            contract=spec,
            frozen=frozen,
            commit=commit(),
            parameters=parameter_count(model),
            history=[],
            seconds=0.0,
            peak_mib=0.0,
            epoch=0,
            best_epoch=0,
            score=1e12,
            steps=0,
            cursor=0,
            partial=[],
        )
    start = time.perf_counter()
    prior = state["seconds"]

    def save(improved=False):
        state["seconds"] = time.perf_counter() - start + prior
        state["peak_mib"] = max(state["peak_mib"], torch.cuda.max_memory_allocated() / 2**20)
        snapshot = dict(**state, model=model.state_dict(), optimizer=opt.state_dict())
        if improved:
            cache.atomic_save(root / "best.pt", snapshot)
        cache.atomic_save(root / "last.pt", snapshot)
        tmp = root / ".history.tmp"
        tmp.write_text(json.dumps(state["history"], allow_nan=False, indent=2) + "\n")
        tmp.replace(root / "history.json")

    if not state["history"]:
        initial = validate(cfg, root, 0, arrays, renderer, teacher, model, scale)
        state["history"].append(dict(epoch=0, internal=initial))
        print("baseline", initial, flush=True)
        save()
    while state["epoch"] < cfg.epochs:
        if state["best_epoch"] and state["epoch"] - state["best_epoch"] >= cfg.patience:
            break
        epoch = state["epoch"] + 1
        generator = torch.Generator().manual_seed(cfg.seed + epoch)
        order = (
            torch.randperm(cfg.train, generator=generator).reshape(steps, cfg.batch) + cfg.internal
        )
        model.train()
        boundary = time.perf_counter()
        for j in range(state["cursor"], steps):
            b = batch(arrays, order[j])
            lr = objective.schedule(state["steps"], steps * cfg.epochs, cfg.lr)
            opt.param_groups[0]["lr"] = lr
            values, _, _ = losses(renderer, model, teacher, b, scale, cfg)
            grad = optimize(opt, values["total"].mean(), model)
            state["partial"].append(dict(**reduce(values), grad=grad))
            del values
            state["steps"] += 1
            state["cursor"] = j + 1
            if not (j + 1) % 100 or j == 0 or j + 1 == steps:
                rows = state["partial"][-100:]
                avg = {k: round(sum(r[k] for r in rows) / len(rows), 6) for k in rows[0]}
                print(
                    "train",
                    epoch,
                    j + 1,
                    steps,
                    round(lr, 7),
                    round(time.perf_counter() - boundary, 2),
                    avg,
                    flush=True,
                )
                if not (j + 1) % 400:
                    save()
        train = {k: sum(r[k] for r in state["partial"]) / steps for k in state["partial"][0]}
        internal = validate(cfg, root, epoch, arrays, renderer, teacher, model, scale)
        if motion.frozen_digest((*renderer.frozen, teacher)) != frozen:
            raise ValueError("Frozen weights or buffers changed")
        improved = internal["total"] < state["score"]
        if improved:
            state.update(score=internal["total"], best_epoch=epoch)
        state.update(epoch=epoch, partial=[], cursor=0)
        state["history"].append(
            dict(
                epoch=epoch,
                train=train,
                internal=internal,
                seconds=time.perf_counter() - start + prior,
            )
        )
        print("internal", epoch, internal, "best", state["best_epoch"], flush=True)
        save(improved)
    audit = state_audit(root)
    write(root / "complete.json", audit)
    print("complete", audit, flush=True)


def main(args):
    cfg = Config.load(args.config)
    root = c.local(c.CKPT / args.exp)
    smoke = args.mode == "smoke"
    resume = args.mode == "resume"
    print("Training contract", asdict(cfg), commit(), root, flush=True)
    if smoke and args.probe or not smoke and not args.probe:
        raise ValueError("Require --probe for training only")
    if not smoke:
        probe = c.local(c.CKPT / args.probe / "smoke.json")
        result = read(probe)
        if result["contract"] != contract(cfg) or result["mode"] != "smoke":
            raise ValueError("Probe mismatch")
    if not resume:
        root.mkdir(exist_ok=False, parents=True)
    if (root / "complete.json").exists():
        raise FileExistsError("Run sealed")
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    arrays = data(cfg, smoke)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    renderer, teacher = motion.Renderer(), teachers.Teachers()
    frozen = motion.frozen_digest((*renderer.frozen, teacher))
    model, scale = create(cfg, renderer, arrays, 0 if smoke else cfg.internal)
    print(
        "Frozen SHA256", frozen, "trainable", parameter_count(model), "AU scale", scale, flush=True
    )
    torch.cuda.reset_peak_memory_stats()
    if smoke:
        out = check_step(cfg, root, arrays, renderer, teacher, model, scale, frozen)
        write(root / "smoke.json", out)
        print("Smoke passed", {k: v for k, v in out.items() if k not in ("contract", "history")})
        return
    if result["frozen"] != frozen:
        raise ValueError("Teacher mismatch")
    plan = dict(
        contract=contract(cfg),
        seal=digest(c.DATA / cfg.pool / cache.FOLDER / "complete.json"),
        probe=digest(probe),
        frozen=frozen,
    )
    if resume:
        if read(root / "plan.json") != plan:
            raise ValueError("Training contract drift")
    else:
        write(root / "plan.json", plan)
    fit(cfg, root, arrays, renderer, teacher, model, scale, frozen, resume)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "fit", "resume"])
    ap.add_argument("exp", type=c.name)
    ap.add_argument("--config", type=Path, default=DEFAULT)
    ap.add_argument("--probe", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main(ap.parse_args())

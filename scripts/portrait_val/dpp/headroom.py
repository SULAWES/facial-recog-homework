"""Revisit bounded motion on matched training examples using only the CPU MLP."""

import argparse

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import numpy as np
import torch

from ..adapter import motion_mask
from ..anon import cache, motion, train
from ..protocol import check, digest, read, write
from . import adapter, bank, correction, fit, response, signals, targets


def restore(name):
    root = c.local(c.CKPT / name)
    seal = read(root / "complete.json")
    if seal != fit.audit(root):
        raise ValueError("Adapter audit changed")
    best = train.load(root / "best.pt")
    plan = best["plan"]
    cfg = adapter.Config(**plan["contract"]["config"])
    if fit.binding(cfg) != plan["contract"]:
        raise ValueError("Mismatched implementation")
    params = best["model"]
    current = adapter.LocalAdapter(
        params["mean"], params["std"], params["bound"], cfg.width, params["local_scale"]
    )
    current.load_state_dict(params)
    return cfg, plan, current.eval()


def saturation(deltas, labels):
    active = motion_mask().flatten().numpy()
    if (deltas.shape != (len(labels), 63) or (deltas[:, ~active] != 0).any()
            or not np.isfinite(deltas).all() or np.max(np.abs(deltas)) > 1.00001
            or set(labels) != set(range(len(signals.CLASSES)))):
        raise ValueError("Invalid residuals or missing classes")
    summary = response.saturation(deltas, labels, active)
    for j, k in enumerate(signals.CLASSES):
        values = deltas[labels == j]
        summary[k]["rate"] = (np.abs(values) > 0.95).mean(0).tolist()
        summary[k]["rms"] = float(np.sqrt(np.square(values[:, active]).mean()))
    return summary


@torch.inference_mode()
def main(name, model):
    cfg, plan, current = restore(model)
    reference = c.local(c.CKPT / "model_clean/best.pt")
    check(reference, response.MODEL)
    d = train.load(reference)["model"]
    old = motion.Adapter(d["mean"], d["std"], d["bound"], cfg.width)
    old.load_state_dict(d)
    old.eval()
    torch.testing.assert_close(old.bound, current.bound, rtol=0, atol=0)
    ref = bank.load()
    root, records = cache.inputs(cfg.pool)
    directory, feedback = root / cache.FOLDER, root / cfg.targets
    check(directory / "complete.json", plan["cache"])
    check(feedback / "complete.json", plan["targets"])
    raw, aux = read(directory / "complete.json"), read(feedback / "complete.json")
    before, after, y = [], [], []
    for left, right in zip(raw["parts"], aux["parts"], strict=True):
        i = left["start"]
        if i < cfg.internal:
            continue
        if (cache.read_part(directory, i, raw["config"]) != left
                or targets.verify_part(feedback, i, left, aux["config"]) != right):
            raise ValueError("Different inputs")
        subset = records["items"][i : i + left["n"]]
        if any(r["group"] != "train" for r in subset):
            raise ValueError("Internal data in saturation audit")
        b = train.load(directory / f"{i:05}.pt")
        b.update(train.load(feedback / f"{i:05}.pt"))
        ids = b["proxy"].numpy()
        np.testing.assert_array_equal(ids, [r["proxy"] for r in subset])
        p = {
            k: torch.from_numpy(ref[key][ids]).reshape(-1, 21, 3)
            for k, key in (("exp", "motion"), ("kp", "canonical"))
        }
        for store, delta in (
            (before, old(motion.condition(b, p))),
            (after, current.residual(b, p)),
        ):
            store.append((delta / old.bound.clamp_min(1e-9)).flatten(1).numpy())
        y.append(b["logits"].argmax(1).numpy())
        if not (i - cfg.internal) % 4096:
            print("Checked training rows", i - cfg.internal)
    labels = np.concatenate(y)
    if len(labels) != cfg.train:
        raise ValueError("Mismatched training population")
    results = {}
    for key, size in (("historical", 10240), ("all_train", cfg.train)):
        results[key] = {
            k: saturation(np.concatenate(v)[:size], labels[:size])
            for k, v in (("D", before), ("current", after))
        }
    probe = c.DATA / correction.PROBE / "report.json"
    check(probe, correction.SEAL)
    for k, v in read(probe)["saturation"].items():
        now = results["historical"]["D"][k]
        if now["n"] != v["n"] or abs(now["mean"] - v["mean"]) > 0.0001:
            raise ValueError("Historical saturation mismatch")
    dest = c.local(c.CKPT / name)
    dest.mkdir(exist_ok=False)
    write(dest / "saturation.json", dict(
        code=digest(__file__), reference=response.MODEL, parent=digest(c.CKPT / model / "best.pt"),
        groups=results,
    ))
    print("Matched motion", digest(dest / "saturation.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--model", type=c.name, default="dpp_main")
    args = parser.parse_args()
    torch.set_num_threads(2)
    main(args.name, args.model)

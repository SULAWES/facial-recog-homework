"""Pre-training control experiments. Only D's original deduplicated Train rows."""

import argparse
import time

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr

from facial_recog.preprocessing.face_geometry import source_to_canvas_points

from ..adapter import motion_mask
from ..anon import cache, fusion, motion, pool, render
from ..protocol import check, digest, read, write
from ..subset384 import DETECTOR
from . import extend, mesh, signals, targets

MODEL = "0bb748920fcaebfe677ae519e445a94cd4256dc44c2a4d56970182510b66842b"
STEP = 0.50


def saturation(deltas, labels, mask):
    result = {}
    for j, name in enumerate(signals.CLASSES):
        sample = deltas[labels == j][:, mask]
        rate = (np.abs(sample) > 0.95).mean(axis=0)
        result[name] = dict(
            n=len(sample), mean=float(rate.mean()),
            most=[(int(np.where(mask)[0][i]), float(rate[i])) for i in np.argsort(-rate)[:5]],
        )
    return result


def controls(engine, model, records, root):
    directory = root / cache.FOLDER
    check(directory / "complete.json", extend.OLD_CACHE)
    labels, deltas, selected = [], [], {}
    for part in read(directory / "complete.json")["parts"]:
        start = part["start"]
        if start < 768:
            continue
        block = directory / f"{start:05}.pt"
        check(block, part["sha256"])
        data = torch.load(block, map_location="cpu", weights_only=True, mmap=True)
        b = {k: v.cuda() for k, v in data.items() if v.ndim <= 3 and v.numel() < 100000}
        proxy = {k: engine.proxies[k][b["proxy"]] for k in ("exp", "kp")}
        residual = model(motion.condition(b, proxy)) / model.bound.clamp_min(1e-9)
        deltas.append(residual.flatten(1).cpu().numpy())
        label = b["logits"].argmax(1).tolist()
        labels.extend(label)
        for i, k in enumerate(label):
            group = selected.setdefault(k, [])
            if len(group) >= 4:
                continue
            row = records[start + i]
            if row["group"] != "train":
                raise ValueError("Unexpected validation sample")
            if b["proxy"][i].item() != row["proxy"]:
                raise ValueError("Wrong partner")
            if np.abs(data["shape"][i, 2:4].mean().item()) > 0.3:
                continue
            group.append((start + i, {k: v[i].clone() for k, v in data.items()}))
    if len(labels) != 10240 or any(len(selected[k]) != 4 for k in range(7)):
        raise ValueError("Insufficient Train rows")
    samples = [v for k in range(7) for v in selected[k]]
    mask = motion_mask().flatten().numpy()
    return samples, saturation(np.concatenate(deltas), np.array(labels), mask)


def blendshapes(samples, records):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(DETECTOR)),
        num_faces=1, output_face_blendshapes=True,
    )
    points, blend = [], []
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for i, b in samples:
            x, _, g, signature = pool.source(records[i]["path"])
            if signature != records[i]["signature"]:
                raise ValueError("Training image drift")
            np.testing.assert_array_equal(x, b["src"].numpy())
            p = source_to_canvas_points(g.landmarks[:, :2], g)
            if p.shape != (478, 2):
                raise ValueError("Iris points missing")
            points.append(p)
            out = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=x))
            if out.face_blendshapes:
                blend.append({a.category_name: a.score for a in out.face_blendshapes[0]})
    original = signals.describe(torch.from_numpy(np.stack(points))).numpy()
    return original, dict(
        detected=len(blend), channels=sorted(blend[0]) if blend else [],
        varying=int(sum(np.std([d[k] for d in blend]) > 0.01 for k in blend[0])) if blend else 0,
    )


def probe(engine, model, net, row):
    b = cache.stack([row])
    p = engine.proxy(b["proxy"])
    drive = motion.absolute(b["exp"], p["exp"])
    delta = model(motion.condition(b, p))
    src = targets.local(net, fusion.pixels(b["src"]), b["theta"], b["alpha"])
    # Central differences around the actual learned operating point. Pad the
    # control to batch size eight, avoiding batch-shape changes in BF16 kernels.
    h = torch.eye(63, device="cuda").reshape(63, 21, 3) * model.bound * STEP
    offsets = torch.cat([h, -h, torch.zeros_like(h[:2])])
    out, images = [], []
    for dx in offsets.split(8):
        info = {k: v.expand(len(dx), *v.shape[1:]) for k, v in b.items()}
        raw = engine.decode(info, engine.proxy(info["proxy"]), drive + delta + dx)
        y = fusion.compose(motion.project(raw, info["map"]), info, "B2")
        z = targets.local(net, y, info["theta"])
        out.append(z["action"])
        images.append(y)
    a = torch.cat(out)
    rgb = torch.cat(images)
    diff = (a[:63] - a[63:126]) / (2 * STEP)
    change = (rgb[:63] - rgb[63:126]).abs().mean((1, 2, 3)) * (255 / (2 * STEP))
    return [v.cpu().numpy() for v in (
        src["action"][0], src["visible"][0], a[-1], diff, change,
        (delta / model.bound.clamp_min(1e-9)).flatten(),
    )]


def linear_fit(jac, residual, enabled, radius, position):
    """Linearized local ceiling, constrained to actual remaining headroom."""
    from scipy.optimize import lsq_linear

    errors = []
    for a, b, d in zip(jac, residual, position, strict=True):
        design = a[enabled].T
        n = design.shape[1]
        out = lsq_linear(
            np.vstack([design, 0.55 * np.eye(n)]), np.r_[b, np.zeros(n)],
            bounds=(-radius - d[enabled], radius - d[enabled]), method="bvls",
        )
        errors.append(np.mean((b - design @ out.x) ** 2))
    return float(np.mean(errors))


def summarize(values, archived):
    source, visible, pred, jac, pixel, position = values
    allowed = motion_mask().flatten().numpy()
    scale = np.maximum(source.std(0), signals.FLOORS)
    j = jac * visible[:, None].clip(0, 1) ** 0.5 / scale
    err = (source - pred) * visible.clip(0, 1) ** 0.5 / scale
    reports = {}
    for name, keys in signals.GROUPS.items():
        ix = [signals.NAMES.index(key) for key in keys]
        response = np.sqrt(np.mean(j[:, :, ix] ** 2, axis=(0, 2)))
        correlations = [
            float(spearmanr(archived[:, i], source[:, i]).statistic) for i in ix
        ]
        result = dict(
            source_spearman=correlations, visibility=visible[:, ix].mean(0).tolist(),
            response=response.tolist(),
        )
        for k, mask in (("open", allowed), ("closed", ~allowed)):
            best = np.where(mask)[0][np.argsort(-response[mask])[:4]]
            result[k] = [[int(i), float(response[i]), float(pixel[:, i].mean())] for i in best]
        reports[name] = result
    selection = [
        ("open", allowed, 1.0), ("wider", allowed, 1.4),
        ("all", np.ones(63, dtype=bool), 1.0),
    ]
    linear = {k: linear_fit(j, err, m, r, position) for k, m, r in selection}
    linear["original"] = float(np.mean(err**2))
    return reports, linear


@torch.no_grad()
def run(name):
    start = time.perf_counter()
    dest = c.local(c.DATA / name)
    dest.mkdir(exist_ok=False)
    root = c.DATA / "train_clean"
    check(root / "pool.json", extend.OLD_POOL)
    records = read(root / "pool.json")["items"]
    check(c.CKPT / "model_clean/best.pt", MODEL)
    engine, net = motion.Renderer(), mesh.load().cuda()
    model, _ = render.restore("model_clean")
    samples, sat = controls(engine, model, records, root)
    print("D saturation", sat)
    archived, blend = blendshapes(samples, records)
    print("Blendshapes", blend["detected"], len(blend["channels"]))
    probes = []
    for j, (_, row) in enumerate(samples):
        probes.append(probe(engine, model, net, row))
        print("Train probe", j + 1, "elapsed", round(time.perf_counter() - start, 2))
    values = [np.stack(x) for x in zip(*probes, strict=True)]
    result, linear = summarize(values, archived)
    with (dest / "jacobian.npz").open("xb") as f:
        np.savez_compressed(f, *values, archived=archived, indices=[i for i, _ in samples])
    write(dest / "report.json", dict(
        code=digest(__file__), model=MODEL, data=digest(dest / "jacobian.npz"),
        step=STEP, saturation=sat, blend=blend, response=result, linear=linear,
        seconds=time.perf_counter() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Linearized local errors", linear)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args().name)

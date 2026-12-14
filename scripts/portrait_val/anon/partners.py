"""D+ selection on rounded RGB using only independent, frozen auxiliary models."""

import numpy as np
import torch

from facial_recog.datasets.anonymizer import affine_theta_from_five_points

from ..generate import CACHE
from ..protocol import SEED, check, draw, read
from ..selector import VIEWS, detect, signals
from ..subset384 import CACHE_SHA
from . import auxiliary, cache, fusion, votes
from .pool import HOME

SIZE = 16


def partners(index):
    """An ordered, fixed budget. The first four are the historical random draw."""
    base = draw(index)
    rng = np.random.default_rng([SEED, index, 12])
    rest = np.setdiff1d(np.arange(64), base)
    return base + rng.choice(rest, SIZE - len(base), replace=False).tolist()


def references():
    root = HOME / CACHE
    check(root / "cache.json", CACHE_SHA)
    check(root / "calibration.npz", read(root / "cache.json")["sha256"])
    with np.load(root / "calibration.npz") as f:
        refs, scales = f["references"], f["scales"]
        if tuple(f["views"]) != VIEWS or refs.shape != (512, 4) or scales.shape != (6,):
            raise ValueError("Wrong independent calibration cohort")
    return refs.mean(0), refs.std(0), np.quantile(refs, 0.99, axis=0), scales


def penalty(e):
    """Soft constraints avoid an all-rejected pool of high-risk composites.

    Standard deviation units for identity, and square-root JS distance for
    expression. The scales are fixed constants, not learned from evaluation.
    """
    z = np.asarray(e["z"])
    identity = 0.65 * z[:2] + 0.35 * z[2:]
    privacy = 0.4 * identity[0] + 0.6 * identity[1]
    privacy += 0.2 * max(0, max(z) - 2)
    expression = (
        0.46 * np.sqrt(e["vote_js"] / 0.08)
        + 0.26 * np.sqrt(e["vit_js"] / 0.08)
        + 0.17 * e["au"] / 0.025
        + 0.11 * e["shape"] / 0.7
    )
    quality = 1.25 * e["gap"] + 0.75 * e["fallback"]
    total = privacy + 1.45 * expression + quality
    if not np.isfinite(total):
        raise ValueError("Nonfinite auxiliary risk")
    return dict(
        privacy=float(privacy),
        expression=float(expression),
        quality=float(quality),
        total=float(total),
    )


def choose(items, index):
    if [r["proxy"] for r in items] != partners(index):
        raise ValueError("Partner order or count mismatch")
    for r in items:
        if r["cost"] != penalty(r["independent"]):
            raise ValueError("Ranking trace mismatch")
    slot = min(range(len(items)), key=lambda i: (items[i]["cost"]["total"], i))
    return dict(
        slot=slot,
        proxy=items[slot]["proxy"],
        donor_landmarks=sum(int(t["independent"]["tracked"]) for t in items),
        within_reference=items[slot]["independent"]["within_reference"],
    )


def landmarks(detector, img, sample, scales):
    try:
        g = detect(detector, img)
        shape = signals(g.landmarks[:, :2])
        theta = affine_theta_from_five_points(g.five_points, (256, 256), 160)
        d = abs(shape - sample["shape"]) / scales
        gap = (d[:2].mean() + d[2:4].mean() + d[4] + d[5]) / 4
        return g.five_points, theta, float(gap), True
    except ValueError:
        # Keep even a completely failed row, with its original geometry.
        return sample["five"], sample["theta"], 3.0, False


def buffalo_pair(network, img, fixed, donor):
    a = network(img, fixed)
    return np.stack((a, network(img, donor)))


@torch.no_grad()
def assess(images, projected, info, sample, pipeline, detector, workers):
    """Measure quantized RGB. Use donor-only landmarks before adding source occluders."""
    mu, std, limits, scales = pipeline.references
    face = sample["five"]
    # Never call the final redetection check on the composited candidates.
    pts = [landmarks(detector, x, sample, scales) for x in projected]
    jobs = [workers.submit(pipeline.buffalo, sample["src"], face)]
    for im, (five, *_) in zip(images, pts, strict=True):
        jobs.append(workers.submit(buffalo_pair, pipeline.buffalo, im, face, five))
    all_rgb = [sample["src"], *images]
    batch = cache.stack([sample] * len(all_rgb), ("box", "quad", "theta"))
    rgb = fusion.pixels(torch.from_numpy(np.stack(all_rgb)).cuda())
    pred = pipeline.teacher(rgb, batch)
    theta = torch.from_numpy(np.stack([x[1] for x in pts])).cuda()
    aligned = pipeline.teacher.identity(rgb[1:], theta)
    f = pred["id"]
    ids = torch.stack((f[1:] @ f[0], aligned @ f[0]), dim=1).cpu().numpy()
    vit = pred["logits"].softmax(1).cpu().numpy().astype(float)
    vote = votes.posterior(pipeline.vote, all_rgb, sample["box"])
    if vote.shape != (len(all_rgb), 9) or not np.allclose(vote.sum(1), 1):
        raise ValueError("Unexpected vote distribution")
    vj = auxiliary.js(vit[1:], vit[:1])
    pj = auxiliary.js(vote[1:], vote[:1])
    dist = abs(pred["au"][1:] - pred["au"][:1]).cpu().numpy()
    error = 0.5 * (dist[:, :5].mean(1) + dist[:, 5:].mean(1))
    buff = np.stack([job.result() for job in jobs[1:]]) @ jobs[0].result()
    cos = np.stack([buff[:, 0], ids[:, 0], buff[:, 1], ids[:, 1]], axis=1)
    z = (cos - mu) / std
    for j, (item, (_, _, gap, found)) in enumerate(zip(info, pts, strict=True)):
        entry = dict(
            vit_js=float(max(vj[j], 0)),
            vote_js=float(max(pj[j], 0)),
            au=float(error[j]),
            shape=gap,
            tracked=found,
            z=z[j].tolist(),
            cosine=cos[j].tolist(),
            within_reference=bool((cos[j] < limits).all()),
            gap=item["gap"],
            fallback=bool(item["map_fallback"] or item["repair"]),
        )
        item.update(independent=entry, cost=penalty(entry))

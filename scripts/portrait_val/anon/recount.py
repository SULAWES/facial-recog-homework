"""Recompute held-out estimates using dense per-image bootstrap multiplicities.

Deliberately independent of the identity-sum and top-k implementations used by
the official evaluator. Only the sealed embeddings and predictions are read.
"""

import argparse
from itertools import combinations

import numpy as np

from ..protocol import digest, read


def weights(labels, sample_weights):
    ids, groups = np.unique(labels, return_inverse=True)
    z = np.random.default_rng(42).integers(len(ids), size=(5000, len(ids)))
    multiplicity = np.zeros((5001, len(ids)), np.uint16)
    multiplicity[0] = 1
    np.add.at(multiplicity, (np.arange(1, 5001)[:, None], z), 1)
    return multiplicity[:, groups] * np.asarray(sample_weights, float)


def normalized(v):
    x = np.asarray(v, float)
    norm = np.sqrt(np.sum(x**2, axis=-1, keepdims=True))
    if not np.isfinite(norm).all() or (norm <= 1e-12).any():
        raise ValueError("Invalid identity embeddings")
    return x / norm


def observations(data, detections, report):
    # Full sort instead of partial partition. Independently rebuild recognition
    # and verification outcomes for the exact same frozen gallery and labels.
    probes = normalized(data["features"])
    gallery = normalized(data["gallery"])
    reference = normalized(data["original_features"])
    labels = data["labels"][:, None, None]
    order = np.argsort(-(probes @ gallery.T), axis=-1)
    top = order[:, :, :5] == labels
    np.testing.assert_array_equal(top[:, :, 0], data["top1_hit"])
    np.testing.assert_array_equal(top.any(-1), data["top5_hit"])
    cosine = np.sum(probes * reference[:, None, :], axis=-1)
    np.testing.assert_allclose(cosine, data["cosine"], atol=2e-7, rtol=0)
    tau = float(data["threshold"])
    if tau != report["threshold"]:
        raise ValueError("Verification threshold drift")
    np.testing.assert_array_equal(cosine >= tau, data["cosine"] >= tau)
    official = report["models"]
    preds = np.stack([data[k].argmax(-1) for k in official], axis=2)
    np.testing.assert_array_equal(preds, data["pred_cls"])
    retained = preds == data["original_classes"][:, None, :]
    detected = np.zeros(cosine.shape, bool)
    realigned = np.zeros(cosine.shape, bool)
    for j, det in enumerate(detections):
        idx = np.asarray(det["indices"], int)
        detected[idx, j] = True
        realigned[idx, j] = np.asarray(det["cosine"]) >= tau
        if det["attempted"] != len(labels) or detected[:, j].sum() != det["detected"]:
            raise ValueError("Detector rows changed")
    np.testing.assert_array_equal(detected.sum(0), report["detected"])
    values = dict(
        top1=top[:, :, 0],
        top5=top.any(-1),
        tar=cosine >= tau,
        cosine=cosine,
        detected=detected,
        mean_ecr=retained.mean(-1),
        pyfeat_au=np.abs(data["au"] - data["original_au"][:, None]).mean(-1),
    )
    for j, name in enumerate(official):
        values[name] = retained[:, :, j]
    return values, realigned


def verify(data, detections, report):
    names = report["columns"]
    if report["n"] != len(data["labels"]) or len(names) != len(detections):
        raise ValueError("Incomplete population")
    raw, realigned = observations(data, detections, report)
    mass = weights(data["labels"], data["weights"])

    def fraction(num, den):
        a, b = mass @ num, mass @ den
        return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)

    complete = np.ones((mass.shape[1], 1), bool)
    draws = {k: fraction(v, complete) for k, v in raw.items()}
    draws["realigned_tar"] = fraction(realigned, raw["detected"])
    y = data["original_classes"][:, 0, None]
    classes = report["classes"]
    groups = {k: y == j for j, k in enumerate(classes)}
    groups["nonneutral"] = ~groups["neutral"]
    for k, mask in groups.items():
        draws[k] = fraction(raw["scratch"] & mask, mask)
    draws["scratch_macro"] = np.mean([draws[k] for k in classes], axis=0)
    if set(draws) != set(report["metrics"]):
        raise ValueError("Unexpected metric list")

    count, worst = 0, 0.0
    for key, matrix in draws.items():
        samples = {k: matrix[:, j] for j, k in enumerate(names)}
        for left, right in combinations(names, 2):
            samples[f"{right}-{left}"] = samples[right] - samples[left]
        if set(samples) != set(report["metrics"][key]):
            raise ValueError("Missing comparison")
        for k, vals in samples.items():
            recorded = report["metrics"][key][k]
            valid = vals[1:][np.isfinite(vals[1:])]
            if len(valid) != recorded["valid_draws"]:
                raise ValueError(f"Invalid denominator in {key}/{k}")
            got = np.r_[vals[0], np.quantile(valid, [0.025, 0.975])]
            want = np.r_[recorded["mean"], recorded["ci95"]]
            np.testing.assert_allclose(got, want, rtol=0, atol=1e-10, err_msg=f"{key} {k}")
            worst = max(worst, float(abs(got - want).max()))
            count += 1
    return dict(code=digest(__file__), checked=count, max_abs_error=worst)


if __name__ == "__main__":
    from .. import score_direct384 as past
    from . import contract as c
    from . import score

    parser = argparse.ArgumentParser(description="Recount all archived 384-image comparisons")
    parser.add_argument("runs", type=c.name, nargs="+", metavar="RUN")
    runs = parser.parse_args().runs
    _, rows, items, previous, _, original = past.sealed()
    data, detections = score.historical(rows, original, items, previous)
    for run in runs:
        data = score.append_previous(data, detections, run, rows)
    stats = read(c.BASE / runs[-1] / "evaluation/results.json")
    print("Recount", verify(data, detections, stats))

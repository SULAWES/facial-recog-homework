"""A Train-only, low-rank pre-render predictor. No generated Val images or scores."""

import argparse
import time

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import numpy as np
from scipy.stats import spearmanr

from ..anon import partners, train
from ..protocol import check, digest, read, write
from . import bank, priors

DEFAULT = "dpp_forecast"
DATA = "dpp_risk_train"
L2 = 256.0
SIZE = 768
OUTPUT = ["privacy", "expression", "gap"]


def load_rows(name=DATA):
    path = c.local(c.DATA / c.name(name))
    meta = read(path / "complete.json")
    if meta["config"] != priors.binding():
        raise ValueError("Unexpected independent cache")
    parts = []
    for j, v in enumerate(meta["parts"]):
        i = v["start"]
        if i != j * 64 or read(path / f"{i:05}.json") != v:
            raise ValueError("Bad predictor row order")
        file = path / f"{i:05}.pt"
        check(file, v["sha256"])
        parts.append(train.load(file))
    data = {k: np.concatenate([d[k].numpy() for d in parts]) for k in parts[0]}
    if any(len(x) != 26100 or not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Incomplete predictor data")
    return data


def targets(data):
    mean, std, _, _ = partners.references()
    privacy = (data["fixed"] - mean[:2]) / std[:2]
    utility = data["utility"]
    return np.column_stack([
        privacy @ [0.4, 0.6], utility[:, :3] @ [0.4, 0.3, 0.3], utility[:, 3],
    ])


def normalize(x, fit):
    selected = x[fit]
    return selected.mean(0), selected.std(0).clip(1e-6)


def center(x, mu, sd):
    return ((x - mu) / sd).clip(-5, 5)


def relative(affinity):
    return (affinity - affinity.mean(1, keepdims=True)) / affinity.std(1, keepdims=True).clip(0.025)


def source(src, affinity):
    # Most terms are source nuisance effects learned jointly to avoid attributing
    # an intrinsically difficult pose or expression to its random training proxy.
    return np.column_stack([
        src, affinity.mean(1), affinity.std(1), relative(affinity).reshape(len(src), -1)
    ]).astype(np.float64)


def rotations(train_x, references):
    # Use only covariance subspaces, not raw identity templates, in the saved model.
    _, axes = np.linalg.eigh(train_x.T @ train_x / len(train_x))
    canonical = references["canonical"].astype(float)
    standardized = center(canonical, *normalize(canonical, slice(None)))
    ids = references["identity"][:, :2].reshape(64, -1)
    gram = ids @ ids.T + standardized @ standardized.T / standardized.shape[1]
    projector = np.eye(64) - 1 / 64
    _, proxy_axes = np.linalg.eigh(projector @ gram @ projector)
    return axes[:, -20:], proxy_axes[:, -12:]


def design(params, x, affinity, proxies, variant="pair"):
    z = center(x, params["src_mean"], params["src_sd"])
    if variant == "source":
        return z
    ix = np.arange(len(proxies))
    raw, rel = affinity[ix, proxies], relative(affinity)[ix, proxies]
    features = [z, raw, rel, raw ** 2, rel ** 2]
    if variant == "pair":
        pc = z @ params["axes"]
        latent = params["proxy_axes"][proxies]
        product = (pc[:, :, None] * latent[:, None, :]).reshape(len(z), -1)
        features += [np.eye(64)[proxies], product]
    elif variant != "raw":
        raise ValueError("Invalid predictor baseline")
    return np.column_stack(features)


def fit(src, aff, proxy, y, refs, split, variant="pair"):
    train_ix = slice(split, None)
    x = source(src, aff)
    mu, sd = normalize(x, train_ix)
    axes, latent = rotations(center(x[train_ix], mu, sd), refs)
    params = dict(src_mean=mu, src_sd=sd, axes=axes, proxy_axes=latent)
    features = design(params, x, aff, proxy, variant)
    a, b = normalize(features, train_ix)
    z = center(features, a, b)
    offset = z[train_ix].mean(0)
    tx = z[train_ix] - offset
    ty = y[train_ix]
    w = np.linalg.solve(tx.T @ tx + L2 * np.eye(tx.shape[1]), tx.T @ (ty - ty.mean(0)))
    params.update(mu=a, sd=b, weights=w, bias=ty.mean(0) - offset @ w)
    return params, z[:split] @ w + params["bias"]


def predict(params, src, aff):
    """One source, all 64 candidates, with no access to rendered outcome or labels."""
    if aff.shape != (64, 2) or src.ndim != 1:
        raise ValueError("Expected one source and the proxy bank")
    x = np.repeat(source(src[None], aff[None]), 64, axis=0)
    a = np.broadcast_to(aff, (64, 64, 2))
    features = design(params, x, a, np.arange(64))
    predicted = center(features, params["mu"], params["sd"]) @ params["weights"] + params["bias"]
    if predicted.shape != (64, 3) or not np.isfinite(predicted).all():
        raise ValueError("Invalid pre-render predictions")
    return predicted


def compare(truth, source_only, raw, paired):
    """Predeclared eligibility: improve raw-plus-source MSE by 1% with positive lower bound."""
    draws = np.random.default_rng(42).integers(len(truth), size=(5000, len(truth)))
    result = {}
    for j, name in enumerate(OUTPUT):
        y = truth[:, j]
        estimates = {}
        for key, prediction in (("source", source_only), ("raw", raw), ("pair", paired)):
            z = prediction[:, j]
            mse = (z - y) ** 2
            estimates[key] = dict(
                mse=float(mse.mean()), r2=float(1 - mse.mean() / y.var()),
                rho=float(spearmanr(y, z).statistic),
            )
        baseline = (y - raw[:, j]) ** 2
        benefit = baseline - (y - paired[:, j]) ** 2
        gain = float(benefit.mean() / baseline.mean())
        sample = benefit[draws].mean(1) / baseline[draws].mean(1)
        interval = np.quantile(sample, [0.025, 0.975]).tolist()
        result[name] = dict(
            validation=estimates, relative_mse_reduction=gain, ci95=interval,
            eligible=bool(gain > 0.01 and interval[0] > 0),
        )
    return result


def build(name):
    start = time.perf_counter()
    root = c.local(c.CKPT / name)
    root.mkdir(exist_ok=False)
    data = load_rows()
    refs = bank.load()
    y = targets(data)
    args = (data["src"], data["affinity"], data["proxy"], y, refs, SIZE)
    _, nuisance = fit(*args, "source")
    _, raw = fit(*args, "raw")
    params, pair = fit(*args, "pair")
    for i in range(16):
        z = predict(params, data["src"][i], data["affinity"][i])
        np.testing.assert_allclose(z[data["proxy"][i]], pair[i], atol=1e-6, rtol=1e-6)
    results = compare(y[:SIZE], nuisance, raw, pair)
    with (root / "ridge.npz").open("xb") as f:
        np.savez_compressed(f, **params)
    write(root / "complete.json", dict(
        features=digest(c.DATA / DATA / "complete.json"), sha256=digest(root / "ridge.npz"),
        code=digest(__file__), priors=digest(priors.__file__), bank=bank.binding(),
        train=len(y) - SIZE, internal=SIZE, penalty=L2, outputs=OUTPUT, results=results,
        commit=train.commit(), seconds=time.perf_counter()-start,
    ))
    print("Relative reductions", {k: (r["relative_mse_reduction"], r["ci95"], r["eligible"])
                                  for k, r in results.items()})
    print("Predictor sealed", digest(root / "complete.json"))


def load(name=DEFAULT):
    root = c.local(c.CKPT / c.name(name))
    info = read(root / "complete.json")
    check(root / "ridge.npz", info["sha256"])
    check(__file__, info["code"])
    check(priors.__file__, info["priors"])
    if (info["bank"] != bank.binding() or info["penalty"] != L2 or info["internal"] != SIZE
            or info["train"] != 25332 or info["outputs"] != OUTPUT):
        raise ValueError("Prior or calibration data changed")
    with np.load(root / "ridge.npz", allow_pickle=False) as f:
        return dict(f), info["results"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    build(parser.parse_args().name)

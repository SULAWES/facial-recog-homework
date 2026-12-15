"""One-time independent proxy descriptors and reference calibration. No Pins inputs."""

import argparse
import importlib.util
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from facial_recog.datasets.transforms import align_five_points
from facial_recog.models.anonymizer.cgan import AuxiliaryFaceEncoder
from facial_recog.preprocessing.face_geometry import source_to_canvas_points

from ..adapter import eye_map, warp
from ..anon import auxiliary, pool
from ..generate import CACHE
from ..protocol import BANK, FIXED, LOCK, check, digest, read, write
from ..subset384 import CACHE_SHA

ROOT = Path("/root/autodl-tmp/geoanon")
IMPL = ROOT / "Face-Adapter/third_party/insightface_backbone_conv.py"
CHECKPOINT = ROOT / "adapter/third_party/insightface_glint360k.pth"
NETWORK = "40c1680b66b2501dbc532865f3fafabbf6ca8148c79cc7f5e22d95f6a3103133"
WEIGHT = "5f631718e783448b41631e15073bdc622eaeef56509bbad4e5085f23bd32db83"
DEFAULT = "dpp_bank"


def glint_model():
    """The existing independent iResNet100, with its own original 512-dimensional head."""
    check(IMPL, NETWORK)
    check(CHECKPOINT, WEIGHT)
    spec = importlib.util.spec_from_file_location("glint_backbone", IMPL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.iresnet100()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location="cpu"))
    return model.eval().requires_grad_(False).cuda()


@torch.no_grad()
def glint(model, chips):
    x = torch.from_numpy(np.stack(chips)).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
    vectors = model(x, return_id512=True)
    return F.normalize(vectors, dim=1).cpu().numpy()


def binding():
    return dict(
        code=digest(__file__), implementation=NETWORK, identity=WEIGHT, assets=digest(LOCK),
        bank=FIXED[BANK / "manifest.json"], cache=CACHE_SHA,
    )


def calibrate(model, proxies, pairs):
    """Only use the historical 512 calibration pairs, excluded from all optimization."""
    chips = []
    for row in pairs:
        x, _, geom, signature = pool.source(row["path"])
        if signature != row["source"] + row["geometry"]:
            raise ValueError("Calibration source changed")
        if "failure" in row:
            continue
        five = source_to_canvas_points(geom.five_points, geom)
        rgb, eyes = proxies[row["proxy"]]
        y = warp(rgb, eye_map(eyes, five), 256, cv2.BORDER_REPLICATE)
        chips.extend([align_five_points(x, five, 112), align_five_points(y, five, 112)])
    if len(chips) != 1024:
        raise ValueError("Changed independent calibration cohort")
    z = np.concatenate([glint(model, chips[i:i + 32]) for i in range(0, len(chips), 32)])
    refs = (z[::2] * z[1::2]).sum(1)
    return np.array([refs.mean(), refs.std(), np.quantile(refs, 0.99)])


@torch.no_grad()
def build(name):
    base = pool.HOME
    check(base / CACHE / "cache.json", CACHE_SHA)
    meta = read(base / CACHE / "cache.json")
    check(base / BANK / "manifest.json", FIXED[BANK / "manifest.json"])
    manifest = read(base / BANK / "manifest.json")["items"]
    if len(manifest) != 64:
        raise ValueError("Expected 64 proxies")
    for f, sha in read(LOCK)["files"].items():
        if f.endswith("casia-webface.pt"):
            check(f, sha)
    net = glint_model()
    casia = AuxiliaryFaceEncoder().requires_grad_(False).eval().cuda()
    buffalo = auxiliary.Buffalo()
    proxies, chips, large, small, kp, exp = [], [], [], [], [], []
    for i, r in enumerate(manifest):
        path = base / BANK / f"proxy_{i:03}.png"
        check(path, r["image_sha256"])
        rgb = np.array(Image.open(path).convert("RGB"))
        weights = CACHE / f"{i}.pt"
        check(base / weights, meta["files"][str(weights)])
        b = torch.load(base / weights, map_location="cpu", weights_only=True)
        five = b["eyes"].numpy()
        proxies.append((rgb, five))
        chips.append(align_five_points(rgb, five, 112))
        large.append(align_five_points(rgb, five, 160))
        small.append(buffalo(rgb, five))
        kp.append(b["kp"].flatten().numpy())
        exp.append(b["exp"].flatten().numpy())
    aligned = torch.from_numpy(np.stack(large)).cuda().permute(0, 3, 1, 2).float()
    cas = F.normalize(casia.encoder((aligned - 127.5) / 128), dim=1).cpu().numpy()
    arc = glint(net, chips)
    references = calibrate(net, proxies, meta["pairs"])
    if not np.isfinite(references).all() or references[1] < 0.001:
        raise ValueError("Invalid reference scale")
    ids = np.stack((small, cas, arc), axis=1)
    np.testing.assert_allclose(np.linalg.norm(ids, axis=-1), 1.0, atol=1e-5, rtol=0)
    root = c.local(c.DATA / name)
    root.mkdir(exist_ok=False)
    with (root / "bank.npz").open("xb") as f:
        np.savez_compressed(f, identity=ids, references=references, canonical=kp, motion=exp)
    write(root / "complete.json", dict(
        binding=binding(), sha256=digest(root / "bank.npz"), calibration=references.tolist(),
    ))
    print("Frozen proxy descriptors", ids.shape, references)


def load(name=DEFAULT):
    root = c.local(c.DATA / c.name(name))
    seal = read(root / "complete.json")
    if seal["binding"] != binding():
        raise ValueError("Bank contract drift")
    check(root / "bank.npz", seal["sha256"])
    with np.load(root / "bank.npz") as f:
        return dict(f)


def shortlist(data, identity, count):
    """Prefer low source affinity. Discourage repeatedly trying nearly identical faces."""
    ref = data["identity"]
    if not 1 <= count <= len(ref) or ref.shape[1:] != identity.shape:
        raise ValueError("Invalid screening dimensions")
    cos = np.einsum("bkd,kd->bk", ref, identity)
    affinity = (cos - cos.mean(0)) / cos.std(0).clip(0.025)
    risk = affinity @ [0.25, 0.45, 0.30]
    if not np.isfinite(risk).all():
        raise ValueError("Invalid source affinities")
    position = data["canonical"]
    canonical = (position - position.mean(0)) / position.std(0).clip(1e-6)
    canonical /= np.linalg.norm(canonical, axis=1, keepdims=True).clip(1e-6)
    diversity = np.zeros(len(ref))
    chosen = []
    for _ in range(count):
        cost = risk + diversity
        cost[chosen] = np.inf
        k = int(cost.argmin())
        chosen.append(k)
        similarity = np.einsum("bkd,kd->bk", ref, ref[k]).mean(1)
        penalty = 1.4 * similarity + 0.25 * (canonical @ canonical[k])
        diversity = np.maximum(diversity, penalty)
    return chosen, risk


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    build(ap.parse_args().name)

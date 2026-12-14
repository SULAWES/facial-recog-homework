"""Isolate the nine-output, FER+ soft-label model from every formal evaluator.

The one-time asset conversion only accepts the published M3+ v1 checkpoint.
No Pins data, generation, training or scoring code runs during conversion.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet34

from facial_recog.datasets.transforms import clahe_gray

from ..protocol import check, digest, read, write
from . import contract as c

ORIGINAL = Path("/root/autodl-tmp/facial-recog-homework/checkpoints/fer/m3_plus_v1/best.pt")
HASH = "6fa21f8d88da1d698876a145f70884403d90bbc66bf3198f93d100128a48f1cd"
CLASSES = "angry disgust fear happy neutral sad surprise contempt unknown".split()


def backbone():
    network = resnet34(weights=None, num_classes=9)
    network.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    return network.eval().requires_grad_(False)


def export(name):
    """Export only M3+ tensors. The optimizer and training metadata stay in the archive."""
    check(ORIGINAL, HASH)
    state = torch.load(ORIGINAL, weights_only=True, map_location="cpu", mmap=True)
    meta = state["metadata"]
    if (
        meta["experiment"] != "M3+ v1"
        or list(meta["classes"]) != CLASSES
        or state["epoch"] != 15
        or meta["config"]["model"]["num_classes"] != 9
    ):
        raise ValueError("Wrong auxiliary vote model")
    weights = {
        k.removeprefix("backbone.").replace("classifier.", "fc."): v
        for k, v in state["model"].items()
    }
    network = backbone()
    network.load_state_dict(weights, strict=True)
    dest = c.local(c.CKPT / c.name(name))
    dest.mkdir(exist_ok=False, parents=True)
    path = dest / "votes.pt"
    with path.open("xb") as f:
        torch.save(network.state_dict(), f)
    write(dest / "votes.json", dict(source=HASH, weights=digest(path), classes=CLASSES, epoch=15))
    print("FER+ v1 | nine classes | independent", name, digest(path))


def load(name):
    root = c.local(c.CKPT / c.name(name))
    meta = read(root / "votes.json")
    if meta["source"] != HASH or meta["classes"] != CLASSES or meta["epoch"] != 15:
        raise ValueError("Invalid auxiliary model binding")
    path = root / "votes.pt"
    check(path, meta["weights"])
    net = backbone()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return net.cuda()


@torch.no_grad()
def posterior(model, images, box):
    """Fixed face box. Retain contempt and unknown when comparing vote distributions."""
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256):
        raise ValueError("Invalid expression box")
    gray = np.stack([clahe_gray(im[y0:y1, x0:x1], size=(112, 112)) for im in images])
    inputs = torch.from_numpy(gray[:, None]).float().cuda() / 127.5 - 1
    p = model(torch.cat([inputs, inputs.flip(-1)])).softmax(1)
    a, b = p.chunk(2)
    return ((a + b) * 0.5).cpu().numpy().astype(float)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("name", type=c.name)
    torch.set_num_threads(2)
    export(args.parse_args().name)

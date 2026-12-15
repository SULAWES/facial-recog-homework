"""Differentiable landmark head from the locked Face Landmarker task.

Run the actual 478-point model in Torch, on a fixed five-point crop. The graph
reader is deliberately specific to one constant-weight, floating point model.
LiteRT is only required during export and numerical verification.
"""

import argparse
import hashlib
import zipfile
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..anon import cache, fusion
from ..protocol import FIXED, check, digest, read, write
from ..subset384 import DETECTOR

HEAD = "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"
VENDOR = c.DATA / "dpp_tools/vendor"
DEFAULT = "dpp_mesh"


def head_bytes():
    check(DETECTOR, FIXED[Path(DETECTOR)])
    with zipfile.ZipFile(DETECTOR) as task:
        buf = task.read("face_landmarks_detector.tflite")
    if hashlib.sha256(buf).hexdigest() != HEAD:
        raise ValueError("Unexpected landmark weights")
    return buf


def translate(buf):
    """Translate constants to OIHW, static pads to LRTB. Keep the presence logit."""
    import tflite as t

    model = t.Model.GetRootAsModel(buf, 0)
    graph = model.Subgraphs(0)
    names = {v: k for k, v in vars(t.BuiltinOperator).items() if isinstance(v, int)}
    weights, ops = {}, []

    def values(i, kind):
        tensor = graph.Tensors(i)
        raw = model.Buffers(tensor.Buffer()).DataAsNumpy()
        return np.frombuffer(raw, dtype=kind).reshape(tensor.ShapeAsNumpy()).copy()

    for j in range(graph.OperatorsLength()):
        op = graph.Operators(j)
        key = names[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
        a, *rest = map(int, op.InputsAsNumpy())
        out = int(op.Outputs(0))
        if key == "DEQUANTIZE":
            weights[out] = torch.from_numpy(values(a, "<f2")).float()
            continue
        if key in ("LOGISTIC", "RESHAPE"):  # unused third output
            continue
        params = ()
        if key in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            depthwise = key == "DEPTHWISE_CONV_2D"
            opts = t.DepthwiseConv2DOptions() if depthwise else t.Conv2DOptions()
            opts.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            if opts.StrideW() != opts.StrideH() or opts.FusedActivationFunction():
                raise ValueError("Unsupported convolution")
            w = weights[rest[0]]
            w = w.permute(3, 0, 1, 2) if depthwise else w.permute(0, 3, 1, 2)
            weights[rest[0]] = w.contiguous()
            stride = int(opts.StrideH())
            # SAME padding can be asymmetric for stride 2 with odd kernels.
            size = int(graph.Tensors(a).Shape(1))
            target = int(graph.Tensors(out).Shape(1))
            pad = (target - 1) * stride + w.shape[2] - size
            if pad < 0 or (opts.Padding() == t.Padding.VALID and pad):
                raise ValueError("Unexpected padding")
            params = (stride, w.shape[0] if depthwise else 1, pad)
        elif key == "PRELU":
            weights[rest[0]] = weights[rest[0]].flatten()
        elif key == "PAD":
            pad = values(rest[0], "<i4")
            if np.count_nonzero(pad) != 1 or pad[3, 1] <= 0:
                raise ValueError("Expected zero channel extension")
            params = (int(pad[3, 1]),)
            rest = []
        elif key not in ("MAX_POOL_2D", "ADD"):
            raise ValueError(key)
        ops.append((key, out, a, rest, params))
    if graph.Inputs(0) != 0 or list(graph.OutputsAsNumpy()) != [473, 472, 475]:
        raise ValueError("Unexpected input or output")
    return dict(weights=weights, ops=ops, source=HEAD)


class Mesh(nn.Module):
    def __init__(self, spec):
        super().__init__()
        if spec["source"] != HEAD or len(spec["ops"]) != 218:
            raise ValueError("Bad landmark export")
        self.ops = spec["ops"]
        for j, value in spec["weights"].items():
            self.register_buffer(str(j), value)

    def forward(self, rgb):
        """Return points in crop pixels and the unthresholded presence logit."""
        if rgb.shape[1:] != (3, 256, 256):
            raise ValueError("Expected a 256 crop")
        # TF32 on the small depthwise convolutions changes the landmark
        # head measurably. Restore the previous renderer settings on exit.
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            return self._run(rgb)

    def _run(self, rgb):
        weights = self._buffers
        acts = {0: rgb}
        for key, out, a, rest, params in self.ops:
            x = acts[a]
            if key in ("CONV_2D", "DEPTHWISE_CONV_2D"):
                stride, groups, pad = params
                if pad % 2:
                    x = F.pad(x, (0, 1, 0, 1))
                y = F.conv2d(
                    x, weights[str(rest[0])], weights[str(rest[1])], stride, pad // 2, groups=groups
                )
            elif key == "PRELU":
                y = F.prelu(x, weights[str(rest[0])])
            elif key == "ADD":
                y = x + acts[rest[0]]
            elif key == "PAD":
                y = F.pad(x, (0, 0, 0, 0, 0, params[0]))
            elif key == "MAX_POOL_2D":
                y = F.max_pool2d(x, 2)
            else:
                raise ValueError(key)
            acts[out] = y
        return acts[473].reshape(-1, 478, 3), acts[472].flatten()

    def measure(self, image, theta):
        return self(crop(image, theta))


def crop(image, theta):
    """The same fixed ROI for source, initial feedback and final gradients."""
    if image.shape[1:] != (3, 256, 256) or theta.shape != (len(image), 2, 3):
        raise ValueError("Invalid crop contract")
    # 2x supersampling before antialiased reduction even on large faces.
    transform = theta.float().clone()
    transform[:, :, :2] *= 1.12
    grid = F.affine_grid(transform, (len(image), 3, 512, 512), align_corners=False)
    x = F.grid_sample(image.float(), grid, padding_mode="border", align_corners=False)
    return F.interpolate(x, 256, mode="bilinear", align_corners=False, antialias=True)


def load(name=DEFAULT):
    root = c.local(c.CKPT / c.name(name))
    audit = read(root / "complete.json")
    check(root / "mesh.pt", audit["weights"])
    if audit["source"] != HEAD or audit["task"] != FIXED[Path(DETECTOR)]:
        raise ValueError("Wrong geometry source")
    spec = torch.load(root / "mesh.pt", map_location="cpu", weights_only=True)
    return Mesh(spec).eval().requires_grad_(False)


def export(name):
    import sys

    sys.path.append(str(c.local(VENDOR)))
    from ai_edge_litert.interpreter import Interpreter

    buf = head_bytes()
    spec = translate(buf)
    net = Mesh(spec).eval().requires_grad_(False)
    ref = Interpreter(model_content=buf, num_threads=2)
    ref.allocate_tensors()
    # First Train shard, never fit or check against Pins.
    root = c.DATA / "train_clean" / cache.FOLDER
    seal = read(root / "complete.json")
    check(root / "00768.pt", seal["parts"][12]["sha256"])
    batch = torch.load(root / "00768.pt", weights_only=True, map_location="cpu")
    x = crop(fusion.pixels(batch["src"][:16]), batch["theta"][:16])
    target = []
    for rgb in x.permute(0, 2, 3, 1).numpy():
        ref.set_tensor(0, rgb[None].copy())
        ref.invoke()
        target.append((ref.get_tensor(473).reshape(478, 3), ref.get_tensor(472).item()))
    points, scores = map(np.asarray, zip(*target, strict=True))
    limits = {}
    for device in ("cpu", "cuda"):
        net.to(device)
        inp = x.to(device).requires_grad_(True)
        pred, logits = net(inp)
        err = np.abs(pred.detach().cpu().numpy() - points)
        logit_err = np.abs(logits.detach().cpu().numpy() - scores)
        delta = pred[:, 145, 1] - pred[:, 159, 1]
        grad = torch.autograd.grad(delta.sum(), inp)[0].flatten(1).norm(dim=1)
        valid_grad = torch.all(grad.isfinite() & (grad > 0))
        if err.max() > 0.025 or logit_err.max() > 0.01 or not valid_grad:
            raise ValueError(f"Translation drift: {err.max()}, {logit_err.max()}, {grad}")
        limits[device] = dict(
            maximum=float(err.max()), mean=float(err.mean()),
            presence_max=float(logit_err.max()), min_grad=float(grad.min()),
        )
        print(device, limits[device], flush=True)
    folder = c.local(c.CKPT / name)
    folder.mkdir(exist_ok=False)
    cache.atomic_save(folder / "mesh.pt", spec)
    write(
        folder / "complete.json",
        dict(
            task=FIXED[Path(DETECTOR)], source=HEAD, code=digest(__file__),
            weights=digest(folder / "mesh.pt"), checks=limits, samples=len(x),
            presence=[float(scores.min()), float(scores.mean()), float(scores.max())],
        ),
    )
    print("Landmark head verified", read(folder / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    torch.set_num_threads(2)
    export(parser.parse_args().name)

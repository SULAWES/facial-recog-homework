"""Warm, fixed-shape CUDA graphs. Check real rerenders against a sealed staged run."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..protocol import digest, write
from ..subset384 import DETECTOR
from . import generate, latency, mesh, pipeline, rank, sources


def layout(x):
    if not (torch.is_tensor(x) and x.is_cuda and x.is_floating_point() and not x.requires_grad):
        raise ValueError("Expected frozen CUDA input")
    if torch.is_grad_enabled() or any(i <= 0 for i in x.stride()):
        raise ValueError("Unsupported execution mode or expanded view")
    return (
        x.device, x.dtype, x.shape, x.stride(), torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda"), torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32, torch.is_inference_mode_enabled(),
    )


class Captured:
    """A graph owns its staging buffers. Never return a tensor that a replay overwrites."""

    def __init__(self, call, example):
        self.key = layout(example)
        self.stream = torch.cuda.current_stream()
        self.buffer = torch.empty_strided(
            example.shape, example.stride(), device=example.device, dtype=example.dtype,
        )
        self.buffer.copy_(example)
        side = torch.cuda.Stream()
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                eager = call(self.buffer)
        self.stream.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.out = call(self.buffer)
        actual = self(example)
        if not all(torch.equal(a, b) for a, b in zip(eager, actual, strict=True)):
            raise ValueError("First graph invocation differs from eager output")

    def __call__(self, x):
        if layout(x) != self.key or self.stream != torch.cuda.current_stream():
            raise ValueError("Changed tensor or stream")
        self.buffer.copy_(x)
        self.graph.replay()
        return tuple(v.clone() for v in self.out)


class Replay(torch.nn.Module):
    """Limited to the one-input forward passes called by a single frozen pipeline."""

    def __init__(self, module, kind="tensor"):
        super().__init__()
        if module.training or any(p.requires_grad for p in module.parameters()):
            raise ValueError("Capture is for frozen inference only")
        if kind not in ("tensor", "vit", "glint", "mesh", "decoder"):
            raise ValueError("Unsupported graph")
        self.module = module
        self.kind = kind
        self.entries = {}
        self.locked = False
        self.eval()

    def call(self, x):
        if self.kind == "vit":
            return (self.module(pixel_values=x).logits,)
        if self.kind == "glint":
            return (self.module(x, return_id512=True),)
        if self.kind == "mesh":
            return self.module(x)
        if self.kind == "decoder":
            return (self.module(feature=x),)
        return (self.module(x),)

    def forward(self, x=None, **kwargs):
        if self.kind == "vit" and x is None:
            x = kwargs.pop("pixel_values")
        elif self.kind == "decoder" and x is None:
            x = kwargs.pop("feature")
        elif self.kind == "glint" and kwargs.pop("return_id512", False) is not True:
            raise ValueError("Unsupported embedding")
        if kwargs or self.training or self.module.training:
            raise ValueError("Unsupported call")
        key = layout(x)
        if key not in self.entries:
            if self.locked:
                raise ValueError("New layout after warm-up")
            self.entries[key] = Captured(self.call, x)
        out = self.entries[key](x)
        if self.kind == "vit":
            return SimpleNamespace(logits=out[0])
        return out if self.kind == "mesh" else out[0]

    def measure(self, image, theta):
        if self.kind != "mesh":
            raise ValueError("Wrong graph")
        return self(mesh.crop(image, theta))


def accelerate(pipe):
    """Leave I/O, alignment, all decisions, thresholds and CPU fallbacks unchanged."""
    wrappers = {}

    def install(parent, attribute, kind="tensor"):
        wrapper = Replay(getattr(parent, attribute), kind)
        setattr(parent, attribute, wrapper)
        wrappers[attribute] = wrapper

    install(pipe.teacher, "vit", "vit")
    install(pipe.teacher.au, "model")
    install(pipe.teacher.identity, "encoder")
    install(pipe, "glint", "glint")
    install(pipe, "net", "mesh")
    install(pipe, "vote")
    install(pipe.engine.lp, "decoder", "decoder")
    return wrappers


def same(record, expected):
    return bool(
        record["same_slot"] and record["same_result"]
        and record["same_candidates"] == record["adapted"] == expected["adapted"]
        and record["attempted"] == expected["attempted"]
        and record["expanded"] == expected["expanded"]
    )


def run(args):
    _, all_rows = sources.rows()
    archive, seals, models = {}, {}, set()
    for name in args.runs:
        plan, entries = generate.reopen(name, all_rows)
        mode = plan["recipe"]["mode"]
        if mode not in rank.STAGED or mode in archive or plan["n"] != 384:
            raise ValueError("Require different sealed staged dev runs")
        archive[mode] = entries
        seals[name] = digest(c.BASE / name / "frozen.json")
        models.add(plan["recipe"]["model"])
    if len(models) != 1:
        raise ValueError("Different adapters")
    if args.more:
        if args.smoke or len(args.more) != len(args.runs):
            raise ValueError("Expected a complement per dev run")
        for dev, extra in zip(args.runs, args.more, strict=True):
            plan, entries = generate.reopen(extra, all_rows)
            if plan["prior_run"] != dev or plan["prior"] != seals[dev]:
                raise ValueError("Inconsistent complement")
            seals[extra] = digest(c.BASE / extra / "frozen.json")
            archive[plan["recipe"]["mode"]].extend(entries)
    dest = c.local(c.BASE / args.name)
    dest.mkdir(exist_ok=False)
    indices = generate.SMOKE if args.smoke else direct.RANDOM
    if args.more:
        indices = list(range(len(all_rows)))
    control = next(i for i in range(384) if i not in direct.RANDOM + generate.SMOKE)
    write(dest / "plan.json", dict(
        code=digest(__file__), latency=digest(latency.__file__), source=seals,
        control=control, indices=indices, modes=list(archive),
    ))
    start = time.perf_counter()
    pipe = pipeline.Pipeline(models.pop(), learned="scout" in archive)
    graphs = accelerate(pipe)
    records = {k: [] for k in archive}
    modes = list(archive)
    init = time.perf_counter() - start
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([control, *indices]):
            k = j % len(modes)
            for mode in modes[k:] + modes[:k]:
                expected = archive[mode][i]
                item = latency.trial(pipe, all_rows[i], mode, expected, detector, pool)
                item["identical"] = same(item, expected)
                if j:
                    records[mode].append(item)
                elif not item["identical"]:
                    raise ValueError("Warm-up differs from archive")
            if not j:
                for wrapper in graphs.values():
                    wrapper.locked = True
                warm = time.perf_counter() - start - init
                print("Graph counts", {k: len(v.entries) for k, v in graphs.items()}, warm)
            elif args.smoke or not j % 64:
                print(j, "of", len(indices), [records[m][-1]["identical"] for m in modes])
    summary = {m: dict(**latency.stats(r), identical=sum(t["identical"] for t in r))
               for m, r in records.items()}
    write(dest / "latency.json", dict(
        plan=digest(dest / "plan.json"), gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), load_s=init, warmup_s=warm, summary=summary, rows=records,
        graphs={k: len(v.entries) for k, v in graphs.items()},
    ))
    print(summary, digest(dest / "latency.json"))
    if not all(t["identical"] == len(indices) for t in summary.values()):
        raise ValueError("Graph run did not reproduce every sealed budget and pixel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("runs", type=c.name, nargs="+")
    parser.add_argument("--more", type=c.name, nargs="+")
    parser.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(parser.parse_args())

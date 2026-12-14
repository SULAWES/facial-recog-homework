"""One locked D0/D pair per historical proxy, with no score-dependent acceptance."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.datasets.anonymizer import affine_theta_from_five_points
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import load_geometry

from .. import direct384 as direct
from ..adapter import motion_mask
from ..direct_composite import FaceParser
from ..protocol import GEOM, check, digest, load_png, read, write
from ..selector import signals
from ..subset384 import CAND
from . import bplus, cache, fusion, motion, teachers, train

ARMS = ("D0", "D")


class ReplayRenderer(motion.Renderer):
    """Match the single-image driver layout used by the archived lp.encode."""

    def drive(self, crops):
        if crops.shape != (1, 3, 256, 256):
            raise ValueError("Historical replay requires one driver")
        # A stacked NHWC batch has a different leading stride even for one row.
        # Restoring the original unsqueeze avoids a different FP32 convolution path.
        return super().drive(crops[0].unsqueeze(0))


def restore(run):
    root = c.local(c.CKPT / run)
    audit = read(root / "complete.json")
    for k, sha in audit["sha256"].items():
        check(root / k, sha)
    if train.state_audit(root) != audit:
        raise ValueError("Checkpoint audit failed")
    best = train.load(root / "best.pt")
    params = best["model"]
    cfg = train.Config(**best["contract"]["config"])
    for file in (cache.__file__, motion.__file__, fusion.__file__, teachers.__file__):
        check(file, best["contract"]["hashes"][Path(file).name])
    model = motion.Adapter(params["mean"], params["std"], params["bound"], cfg.width)
    model.load_state_dict(params, strict=True)
    return model.eval().requires_grad_(False).cuda(), audit


def source(r):
    x, points, five = direct.canvas(r)
    geometry = load_geometry(GEOM / Path(r["input"]).with_suffix(".npz"))
    return dict(
        src=x,
        points=points,
        five=five,
        inner=geometry.inner_face_mask,
        box=np.asarray(r["box"], np.int32),
        proxy=r["A"]["proxy"],
        shape=signals(points).astype(np.float32),
        quad=libreface_alignment_quad(points),
        theta=affine_theta_from_five_points(five, (256, 256), 160),
    )


def binding(batch, r, donor, proxy):
    a = r["A"]
    draft = r["candidates"][a["slot"]]
    if draft["mapping"] != a["mapping"] or draft["proxy"] != int(batch["proxy"][0]):
        raise ValueError("Reassigned driver or proxy")
    exp = motion.absolute(batch["exp"], proxy["exp"])
    reference = np.array(draft["expression"], np.float32).reshape(1, 21, 3)
    np.testing.assert_array_equal(batch["exp"].cpu().numpy().ravel(), r["target"])
    np.testing.assert_array_equal(exp.cpu().numpy(), reference)
    old = load_png(direct.ARCHIVE / CAND / draft["png"], draft["sha256"])
    core = ((batch["alpha"] == 255) & (batch["mix"] == 255))[0].cpu().numpy()
    error = np.abs(donor.astype(float) - old)
    if not core.any() or not np.isfinite(error).all():
        raise ValueError("Missing donor core")
    return dict(
        draft=draft["sha256"],
        draft_mae=float(error[core].mean()),
        draft_p99=float(np.percentile(error[core], 99)),
    )


def pair(i, r, engine, teacher, parser, workers, model, root, images):
    sample = source(r)
    np.testing.assert_array_equal(engine.lp.crop(sample["points"])[0], r["crop"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    batch, audits, donor = cache.initial([sample], engine, teacher, parser, None, workers, rows=[r])
    baseline = batch["base"][0].cpu().numpy()
    torch.cuda.synchronize()
    frozen_time = time.perf_counter() - start
    frozen_peak = torch.cuda.max_memory_allocated()
    result, residual = engine.render(batch, model)
    y = fusion.quantize(result)[0]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    relative = model.relative(residual)
    if (residual[:, ~motion_mask()] != 0).any() or relative.abs().max() > 1.000001:
        raise ValueError("Unlocked expression")
    alpha = batch["alpha"][0].cpu().numpy()
    for output in (baseline, y):
        if not np.array_equal(sample["src"][alpha == 0], output[alpha == 0]):
            raise ValueError("Changed scene outside support")
    if i in bplus.SMOKE:
        # The control must be the exact result of disabling the learned module.
        check_y, zero = engine.render(batch)
        if zero.any() or not np.array_equal(fusion.quantize(check_y)[0], baseline):
            raise ValueError("Disabled residual differs from D0")
    audit = audits[0]
    audit.update(binding(batch, r, fusion.quantize(donor)[0], engine.proxy(batch["proxy"])))
    audit.update(
        rms=float(relative.square().mean().sqrt()),
        delta=residual[0].flatten().tolist(),
        changed=int((y != baseline).any(2).sum()),
    )
    rec = dict(
        index=i,
        input=r["input"],
        full_index=r["full_index"],
        A=r["A"],
        audit=audit,
        mask=direct.save(root / "masks" / f"{i:03}.png", Image.fromarray(alpha)),
    )
    for key, pix, seconds, mem in (
        ("D0", baseline, frozen_time, frozen_peak),
        ("D", y, elapsed, peak),
    ):
        info = direct.save(images / key / f"{i:03}.png", Image.fromarray(pix))
        rec[key] = dict(**info, seconds=seconds, peak_bytes=mem)
    return rec


def preview(rows, items, root, bp):
    previous = c.sealed(bp, rows)[1]
    for j in range(0, len(bplus.SMOKE), 6):
        lines = []
        for i in bplus.SMOKE[j : j + 6]:
            t = items[i]
            frames = [direct.canvas(rows[i])[0]]
            for entry in (t["A"], previous[i]["B2"], t["D0"], t["D"]):
                frames.append(load_png(entry["png"], entry["sha256"]))
            lines.append((i, frames))
        bplus.panel(root / f"inspect_{j:02}.jpg", lines, ["Source", "A", "B2", "D0", "D"], tile=232)


@torch.no_grad()
def run(args):
    root = c.local(c.BASE / args.run)
    images = c.local(c.IMAGES / args.run)
    _, _, rows = direct.inputs()
    model, audit = restore(args.model)
    plan = dict(
        arms=list(ARMS),
        split="val",
        source=direct.FINAL,
        model=args.model,
        best=audit["sha256"]["best.pt"],
        epoch=audit["best_epoch"],
        code=digest(__file__),
        smoke=bplus.SMOKE,
        compositor="B2",
        bplus=args.bplus,
    )
    if args.stage == "smoke":
        root.mkdir(parents=True, exist_ok=False)
        (root / "masks").mkdir()
        for k in ARMS:
            (images / k).mkdir(parents=True, exist_ok=False)
        write(root / "plan.json", plan)
        indices = bplus.SMOKE
        items = {}
    else:
        if (root / "frozen.json").exists() or read(root / "plan.json") != plan:
            raise ValueError("Already sealed or plan drift")
        first = read(root / "smoke.json")
        check(root / "plan.json", first["plan"])
        items = {t["index"]: t for t in first["items"]}
        if list(items) != bplus.SMOKE:
            raise ValueError("Incorrect smoke sample")
        indices = [i for i in range(len(rows)) if i not in items]
    engine = ReplayRenderer()
    teacher = teachers.Teachers()
    parser = FaceParser()
    if motion.frozen_digest((*engine.frozen, teacher)) != audit["frozen"]:
        raise ValueError("Wrong frozen components")
    print("Verified training seal, selected epoch", plan["epoch"], "checkpoint", plan["best"])
    with ThreadPoolExecutor(max_workers=2) as workers:
        for j, i in enumerate(indices):
            items[i] = pair(i, rows[i], engine, teacher, parser, workers, model, root, images)
            if not j % 32 or args.stage == "smoke":
                print(
                    i,
                    items[i]["D"]["seconds"],
                    items[i]["audit"]["draft_mae"],
                    items[i]["audit"]["rms"],
                    flush=True,
                )
    if args.stage == "smoke":
        preview(rows, items, root, args.bplus)
        write(
            root / "smoke.json", dict(plan=digest(root / "plan.json"), items=list(items.values()))
        )
    else:
        ordered = [items[i] for i in range(len(rows))]
        c.check_selection(rows, ordered, ARMS)
        write(root / "selection.json", dict(items=ordered))
        keys = ("plan.json", "smoke.json", "selection.json")
        write(root / "frozen.json", {k: digest(root / k) for k in keys})
        print("sealed", digest(root / "frozen.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "rest"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("--model", type=c.name, required=True)
    ap.add_argument("--bplus", type=c.name, required=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())

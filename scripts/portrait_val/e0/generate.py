"""Separate CLI stages. The single forward is journalled before any derived images."""

import argparse
import fcntl
import io
import os
import time
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import PIL
import torch
from PIL import Image

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..direct_composite import SHA, FaceParser
from ..protocol import FIXED, check, digest, read, write
from ..selector import detect
from ..subset384 import DETECTOR
from . import archive as a
from . import compose, files, model, recovery


def code():
    base = Path("scripts/portrait_val")
    paths = [model.CONFIG, Path("src/facial_recog/preprocessing/face_geometry.py")]
    for folder, modules in (
        ("", "protocol selector direct384 direct_composite isolation subset384"),
        ("anon", "fusion rim cache contract"),
        ("e0", "archive compose files model generate recovery"),
    ):
        paths.extend(base / folder / (m + ".py") for m in modules.split())
    return {str(path): digest(path) for path in paths}


def encoder_input(row, detector):
    p = Path(row["partner_png"])
    with Image.open(io.BytesIO(a.checked(p, row["partner_sha"]))) as im:
        rgb = np.asarray(im.convert("RGB"))
    if rgb.shape != (1024, 1024, 3):
        raise ValueError("Unexpected partner size")
    five = detect(detector, rgb).five_points
    crop, affine = model.align(rgb, five, 112)
    return crop, five, affine


def encode(root, row, detector, identity):
    d = root / "partners" / f"{row['partner']:03}"
    d.mkdir(parents=True)
    record = dict(directory=str(d), partner_sha=row["partner_sha"])
    try:
        crop, five, affine = encoder_input(row, detector)
        files.png(d / "crop.png", crop)
        emb = identity.run(["output"], {"input": model.tensor(crop)})[0]
        vector = model.normalized(emb)
        with (d / "embedding.npy").open("xb") as f:
            np.save(f, emb, allow_pickle=False)
        record.update(
            ok=True,
            five=five.tolist(),
            affine=affine.tolist(),
            source=a.fingerprint(vector.tobytes()),
            l2=float(np.linalg.norm(vector)),
        )
    except ValueError as e:
        record.update(ok=False, reason=f"partner: {e}")
    record["files"] = files.fingerprints(d)
    return record


def source(out, row, parser):
    d = out / f"{row['index']:03}"
    d.mkdir()
    x, points, five = direct.canvas(row)
    files.png(d / "source.png", x)
    entry = dict(row=row, index=row["index"])
    try:
        crop, affine = model.align(x, five, 256)
        support = compose.support(row)
        compose.check_mask(compose.sample(row, x, points), parser(x, x)[0], support)
        files.png(d / "target.png", crop)
        entry.update(
            ok=True,
            affine=affine.tolist(),
            clipped=int(((support > 0) & ~compose.bounds(affine)).sum()),
        )
    except ValueError as e:
        entry.update(ok=False, reason=f"target: {e}")
    entry["inputs"] = files.fingerprints(d)
    return entry


def prepare(name):
    root, out = files.folders(name)
    if root.exists() or out.exists():
        raise FileExistsError("Use a fresh folder. Do not replace a run.")
    locked = a.locked()
    check(DETECTOR, FIXED[Path(DETECTOR)])
    models, trace = model.sessions()
    trace.update(
        torch=str(torch.__version__),
        pillow=PIL.__version__,
        parser=SHA,
        detector=FIXED[Path(DETECTOR)],
    )
    parser = FaceParser()
    plan = dict(
        version=files.VERSION,
        sample=a.SAMPLE,
        dp=a.FROZEN,
        split="val",
        run=name,
        code=code(),
        models=trace,
        items=[],
        partners={},
    )
    (root / "records").mkdir(parents=True)
    out.mkdir(parents=True)
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for row, _ in locked:
            key = str(row["partner"])
            if key not in plan["partners"]:
                plan["partners"][key] = encode(root, row, detector, models["identity"])
            p = source(out, row, parser)
            plan["items"].append(p)
            print(
                "prepared",
                p["index"],
                p.get("reason", "ok"),
                plan["partners"][key].get("reason", "ok"),
                flush=True,
            )
    write(root / "plan.json", plan)
    files.preparation(name)
    print("plan", digest(root / "plan.json"), len(locked), len(plan["partners"]))


def inputs(p, rec, directory):
    row = p["row"]
    if rec["partner_sha"] != row["partner_sha"]:
        raise ValueError("Wrong partner in plan")
    src, points, five = direct.canvas(row)
    crop, affine = model.align(src, five, 256)
    with Image.open(directory / "target.png") as im:
        np.testing.assert_array_equal(crop, np.asarray(im))
    np.testing.assert_array_equal(affine, p["affine"])
    emb = np.load(Path(rec["directory"]) / "embedding.npy", allow_pickle=False)
    if a.fingerprint(model.normalized(emb).tobytes()) != rec["source"]:
        raise ValueError("Source vector changed")
    return emb, crop, compose.sample(row, src, points), affine


def once(directory, attempt, swap, emb, crop):
    journal = directory / "attempt.json"
    dest = directory / "forward.npz"
    if journal.exists():
        if read(journal) != attempt or not dest.is_file():
            raise ValueError("Attempt without a complete matching forward. No retry.")
    else:
        if dest.exists():
            raise ValueError("Unjournalled forward")
        write(journal, attempt)
        values = model.infer(swap, emb, crop)
        tmp = directory / ".forward.part"
        with tmp.open("xb") as f:
            np.savez(f, **values)
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(dest)
    with np.load(dest, allow_pickle=False) as saved:
        return dict(saved)


def derive(p, values, sample, affine, parser):
    native = dict(
        raw=model.byte_image(model.as_rgb(values["unmixed"])),
        native_mask=model.byte_image(values["mask"][0, 0]),
        network=model.byte_image(model.as_rgb(values["output"])),
    )
    images, stats = compose.finish(p["row"], sample, values, affine, parser)
    if stats["clipped_samples"] != p["clipped"]:
        raise ValueError("Support changed after inference")
    return {**native, **images}, stats


def emit(path, pixels):
    if path.exists():
        with Image.open(path) as im:
            np.testing.assert_array_equal(np.asarray(im), pixels)
    else:
        files.png(path, pixels)


def attempt_id(t, p):
    ref = {k: t[k] for k in ("plan", "index", "partner", "group")}
    if "carried" in p:
        ref["plan"] = recovery.PLAN
    return ref


def render(name):
    root, out = files.folders(name)
    plan = files.preparation(name)
    for (row, _), p in zip(a.locked(), plan["items"], strict=True):
        if p["row"] != row or p["index"] != row["index"]:
            raise ValueError("Changed historical source")
    models, trace = model.sessions()
    if any(plan["models"][k] != v for k, v in trace.items()):
        raise ValueError("Changed inference settings")
    parser = FaceParser()
    plan_sha = digest(root / "plan.json")
    for p in plan["items"]:
        i, row = p["index"], p["row"]
        d, log = out / f"{i:03}", root / "records" / f"{i:03}.json"
        if log.exists():
            if read(log)["files"] != files.fingerprints(d):
                raise ValueError("Changed completed row")
            continue
        rec = plan["partners"][str(row["partner"])]
        t = dict(plan=plan_sha, index=i, partner=row["partner"], group=row["group"], ok=False)
        start = time.monotonic()
        if not p["ok"] or not rec["ok"]:
            t["reason"] = p.get("reason") or rec["reason"]
        else:
            emb, crop, sample, affine = inputs(p, rec, d)
            try:
                if "carried" in p:
                    with np.load(d / "forward.npz", allow_pickle=False) as saved:
                        values = dict(saved)
                else:
                    values = once(d, attempt_id(t, p), models["swap"], emb, crop)
                t["audit"] = recovery.audit(p, values, emb, crop)
                images, t["stats"] = derive(p, values, sample, affine, parser)
            except (ValueError, AssertionError, RuntimeError) as e:
                t["reason"] = f"{type(e).__name__}: {str(e)[:500]}"
            else:
                for key, pixels in images.items():
                    emit(d / (key + ".png"), pixels)
                t["ok"] = True
        t.update(
            seconds=time.monotonic() - start,
            calls=int((d / "attempt.json").exists()),
            files=files.fingerprints(d),
        )
        write(log, t)
        print(i, t["calls"], t.get("reason", "ok"), round(t["seconds"], 3), flush=True)


def seal(name):
    root, out = files.folders(name)
    plan = files.preparation(name)
    plan_sha = digest(root / "plan.json")
    parser = FaceParser()
    items = []
    for (row, _), p in zip(a.locked(), plan["items"], strict=True):
        i = row["index"]
        d = out / f"{i:03}"
        t = read(root / "records" / f"{i:03}.json")
        if (
            p["row"] != row
            or t["index"] != i
            or t["plan"] != plan_sha
            or t["group"] != row["group"]
            or t["partner"] != row["partner"]
            or t["files"] != files.fingerprints(d)
            or t["calls"] != int((d / "attempt.json").exists())
        ):
            raise ValueError("Changed trial")
        if t["calls"] and read(d / "attempt.json") != attempt_id(t, p):
            raise ValueError("Wrong journal")
        if t["ok"]:
            rec = plan["partners"][str(t["partner"])]
            emb, crop, sample, affine = inputs(p, rec, d)
            # Replay only the compositor from the saved tensors. No ONNX call here.
            with np.load(d / "forward.npz", allow_pickle=False) as saved:
                values = dict(saved)
            if recovery.audit(p, values, emb, crop) != t["audit"] or t["calls"] != 1:
                raise ValueError("Inconsistent audit")
            images, _ = derive(p, values, sample, affine, parser)
            for key, pixels in images.items():
                with Image.open(d / (key + ".png")) as image:
                    np.testing.assert_array_equal(np.asarray(image), pixels)
        elif not t.get("reason") or (d / "final.png").exists():
            raise ValueError("Failure may not have a fallback")
        items.append(t)
    result = dict(plan=plan_sha, n=len(items), success=sum(t["ok"] for t in items), items=items)
    if not (root / "selection.json").exists():
        write(root / "selection.json", result)
    elif result != read(root / "selection.json"):
        raise ValueError("Different in-progress selection")
    write(
        root / "frozen.json",
        {"plan.json": plan_sha, "selection.json": digest(root / "selection.json")},
    )
    files.verified(name)
    print("sealed", digest(root / "frozen.json"), result["success"], "/", len(items))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "adopt", "render", "seal"])
    cli.add_argument("run", type=c.name)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root, _ = files.folders(args.run)
    if (root / "frozen.json").exists():
        raise FileExistsError("Already frozen")
    with torch.inference_mode():
        if args.stage == "prepare":
            prepare(args.run)
            return
        if args.stage == "adopt":
            recovery.adopt(args.run, code())
            return
        with (root / "plan.json").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (root / "frozen.json").exists():
                raise FileExistsError("Already frozen")
            {"render": render, "seal": seal}[args.stage](args.run)


if __name__ == "__main__":
    main()

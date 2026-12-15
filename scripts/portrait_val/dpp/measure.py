"""Post-seal local action audit, using fixed ROIs and a separate native detector pass."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.datasets.anonymizer import affine_theta_from_five_points

from .. import direct384 as direct
from ..anon import boundary, four, fusion
from ..anon import contract as c
from ..protocol import FIXED, check, digest, load_png, read, write
from ..subset384 import DETECTOR
from . import mesh, report, signals, sources

REFERENCE = ("Original", "Dplus")


def native():
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    check(DETECTOR, FIXED[Path(DETECTOR)])
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(DETECTOR)),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        output_face_blendshapes=True,
    )
    return mp, vision.FaceLandmarker.create_from_options(options)


def scan(mp, detector, pixels, labels):
    """Missing native faces are explicit. The fixed-ROI measurement still covers each image."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(pixels))
    out = detector.detect(image)
    if not out.face_landmarks or not out.face_blendshapes:
        return np.zeros((478, 2), "f"), np.zeros(52, "f"), False
    points = np.asarray([(p.x, p.y) for p in out.face_landmarks[0]], "f") * 256
    blend = {a.category_name: a.score for a in out.face_blendshapes[0]}
    if not labels:
        labels.extend(sorted(blend))
    if points.shape != (478, 2) or len(labels) != 52 or labels != sorted(blend):
        raise ValueError("Native MediaPipe output drift")
    return points, np.array([blend[k] for k in labels], "f"), True


def panel(run):
    """Load only hash-checked files from completed experiments, in dev/complement order."""
    _, rows = sources.rows()
    if run is None:
        return rows, list(REFERENCE), [{"Dplus": t["Dplus"]} for t in rows], sources.ARCHIVES
    data, _ = report.verified(run)
    lock = read(c.BASE / run / "frozen.json")
    rows = rows[384:] if lock["prior"] else rows[:384]
    np.testing.assert_array_equal(data["full_index"], [t["full_index"] for t in rows])
    np.testing.assert_array_equal(data["columns"], ["Dplus", *lock["arms"]])
    records = [{} for _ in rows]
    for exp in lock["runs"]:
        for r, t, dst in zip(rows, four.rows(exp), records, strict=True):
            if r["input"] != t["input"] or t["full_index"] != r["full_index"]:
                raise ValueError("Changed evaluation order")
            for k, slot in t["choices"].items():
                if k in dst:
                    raise ValueError("Repeated variant")
                dst[k] = t[k]
                if k in ("Balanced", "Expression", "Private", "Fast", "Scout", "Refined"):
                    dst[k + "_layer"] = t["proposals"][slot]["layer"]
    for j, k in enumerate(lock["arms"], 1):
        np.testing.assert_array_equal(data["png_sha256"][:, j], [r[k]["sha256"] for r in records])
    names = [*lock["arms"], *(k for k in records[0] if k.endswith("_layer"))]
    return rows, names, records, {run: digest(c.BASE / run / "evaluation/completion.json")}


def mat(row):
    check(row["mask"]["png"], row["mask"]["sha256"])
    with Image.open(row["mask"]["png"]) as im:
        return np.asarray(im).copy()


def block(items, names, net, detector, mp, labels):
    source = names[0] == "Original"
    frames, transforms, indices, native_pts, blends, tracked = [], [], [], [], [], []
    masks, edges = [], []
    for row, values in items:
        image, _, five = direct.canvas(row)
        theta = affine_theta_from_five_points(five, (256, 256), 160)
        alpha = mat(row)
        border = boundary.crossing(alpha)
        seen, ix, contrast = {}, [], []
        for key in names:
            sha = values[key]["sha256"] if key != "Original" else "source"
            if sha not in seen:
                frame = image if key == "Original" else load_png(values[key]["png"], sha)
                pts, blend, found = scan(mp, detector, frame, labels)
                seen[sha] = len(frames)
                frames.append(frame)
                transforms.append(theta)
                native_pts.append(pts)
                blends.append(blend)
                tracked.append(found)
            ix.append(seen[sha])
            contrast.append(boundary.contrast(frames[ix[-1]], border))
        indices.append(ix)
        edges.append(contrast)
        masks.append(alpha)
    pixels = fusion.pixels(torch.from_numpy(np.stack(frames)))
    theta = torch.from_numpy(np.stack(transforms))
    ix = np.asarray(indices)
    points, presence = net.measure(pixels, theta)
    act = signals.describe(points)
    result = dict(
        fixed=act.numpy()[ix], presence=presence.sigmoid().numpy()[ix],
        native=signals.describe(torch.from_numpy(np.stack(native_pts))).numpy()[ix],
        blend=np.stack(blends)[ix], tracked=np.asarray(tracked)[ix], contrast=np.asarray(edges),
    )
    if source:
        a = ix[:, 0]
        result["visible"] = signals.reliability(
            points[a], presence[a], act[a], pixels[a], torch.from_numpy(np.stack(masks)), theta[a]
        ).numpy()
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite local measurement")
    return result


@torch.inference_mode()
def measure(name, run):
    root = c.local(c.BASE / name / "evaluation")
    rows, names, files, binding = panel(run)
    root.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    net = mesh.load()
    labels, parts = [], []
    mp, detector = native()
    with detector:
        for i in range(0, len(rows), 8):
            items = list(zip(rows[i:i + 8], files[i:i + 8], strict=True))
            parts.append(block(items, names, net, detector, mp, labels))
            if not i % 256:
                print("Native + fixed measurements", i, len(rows), round(time.perf_counter()-start))
    archive = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    if len(labels) != 52:
        raise ValueError("Missing Blendshape head")
    with (root / "local.npz").open("xb") as f:
        np.savez_compressed(
            f, **archive, full_index=[t["full_index"] for t in rows],
            columns=names, blend_labels=labels, actions=signals.NAMES,
        )
    info = dict(
        run=run, columns=names, seal=binding, n=len(rows), code=digest(__file__),
        detector=FIXED[Path(DETECTOR)], mesh=mesh.HEAD, signals=digest(signals.__file__),
        tracked=archive["tracked"].sum(0).tolist(), seconds=time.perf_counter() - start,
        sha256=digest(root / "local.npz"),
    )
    write(root / "complete.json", info)
    print(info)


def load(name):
    root = c.local(c.BASE / c.name(name) / "evaluation")
    meta = read(root / "complete.json")
    check(root / "local.npz", meta["sha256"])
    check(signals.__file__, meta["signals"])
    if meta["run"]:
        for run, sha in meta["seal"].items():
            check(c.BASE / c.name(run) / "evaluation/completion.json", sha)
    elif meta["seal"] != sources.ARCHIVES:
        raise ValueError("Changed historical sources")
    with np.load(root / "local.npz", allow_pickle=False) as f:
        data = dict(f)
    np.testing.assert_array_equal(data["columns"], meta["columns"])
    np.testing.assert_array_equal(data["actions"], signals.NAMES)
    np.testing.assert_array_equal(data["tracked"].sum(0), meta["tracked"])
    return data, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("--run", type=c.name)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    measure(args.name, args.run)

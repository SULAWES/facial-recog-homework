"""Post-seal only. Rescore the three on-disk views of exactly the 52 original rows."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ..anon import contract as c
from ..protocol import FIXED, check, digest, load_png, read, write
from . import archive as a
from . import files

ARMS = ("original", "Dplus", "E0")
SOURCES = ("labels", "weights", "original_features", "original_classes", "original_au")


def references(refs, models, threshold):
    folder = a.DP / "evaluation"
    check(folder / "completion.json", a.EVALUATED)
    seal = read(folder / "completion.json")
    if seal["frozen"] != a.FROZEN:
        raise ValueError("Different D+ seal")
    for p in ("predictions.npz", "Dplus/redetection.json"):
        check(folder / p, seal["sha256"][p])
    indices = np.asarray([row["index"] for row, _ in refs])
    det = read(folder / "Dplus/redetection.json")
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        j = z["columns"].tolist().index("Dplus")
        for actual, expected in (
            (z["models"], models),
            (z["threshold"], threshold),
            (z["paths"][indices], [r.path for _, r in refs]),
            (z["labels"][indices], [r.label for _, r in refs]),
            (z["png_sha256"][indices, j], [r["Dplus"]["sha256"] for r, _ in refs]),
        ):
            np.testing.assert_array_equal(actual, expected)
        original = {k: z[k][indices] for k in SOURCES}
        previous = {k: z[k][indices, j] for k in ("cosine", "top1_hit", "pred_cls")}
        previous.update(gallery=z["gallery"], detected=np.isin(indices, det["indices"]))
    return original, previous


def views(items, refs, out):
    def png(d, t, filename):
        return dict(png=str(d / filename), sha256=t["files"][filename])

    result = []
    for t, (row, _) in zip(items, refs, strict=True):
        d = out / f"{row['index']:03}"
        opts = [png(d, t, "source.png"), row["Dplus"], png(d, t, "final.png") if t["ok"] else {}]
        result.append(dict(five=row["five"], box=row["box"], candidates=opts))
    return result


def detection(rows, refs, detector):
    from ..anon.boundary import contrast, crossing

    detected = np.zeros((len(rows), len(ARMS)), bool)
    steps = np.full((*detected.shape, 2), np.nan)
    for i, r in enumerate(rows):
        with Image.open(refs[i][0]["support"]["png"]) as im:
            edges = crossing(np.asarray(im))
        for j, v in enumerate(r["candidates"]):
            if v:
                image = load_png(v["png"], v["sha256"])
                detected[i, j] = detector.detect(image) is not None
                steps[i, j] = contrast(image, edges)
    return detected, steps


def tail64(rows, pred, origin, m1, gallery, threshold):
    """Match the historical D+ full-batch M1 path, discarding all pad locations."""
    import torch

    from facial_recog.datasets.transforms import align_five_points
    from facial_recog.evaluation.privacy import l2_normalize, paired_cosine

    order = [(i, j) for i, r in enumerate(rows) for j, v in enumerate(r["candidates"]) if v]
    n = len(order) % 64
    result = dict(n=n, max_cosine_difference=0.0, padded=0)
    if not n:
        return result
    batch = np.zeros((64, 112, 112, 3), np.uint8)
    for k, (i, j) in enumerate(order[-n:]):
        v = rows[i]["candidates"][j]
        rgb = load_png(v["png"], v["sha256"])
        batch[k] = align_five_points(rgb, rows[i]["five"], 112)
    x = torch.from_numpy(batch).permute(0, 3, 1, 2).cuda().float()
    features = m1.embed(x.div_(255).sub_(0.5).div_(0.5)).cpu().numpy()[:n]
    ix, col = np.array(order[-n:]).T
    take = ix, col
    hits = (l2_normalize(features) @ l2_normalize(gallery).T).argmax(1) == origin["labels"][ix]
    cosine = paired_cosine(origin["features"][ix], features)
    np.testing.assert_array_equal(hits, pred["top1_hit"][take])
    np.testing.assert_array_equal(cosine >= threshold, pred["cosine"][take] >= threshold)
    result.update(
        padded=64 - n, max_cosine_difference=float(np.abs(cosine - pred["cosine"][take]).max())
    )
    pred["features"][take] = features
    pred["cosine"][take] = cosine
    return result


def compare(base, prior, pred, gallery, detected, threshold):
    if gallery.shape != (105, 512):
        raise ValueError("Not the 105-way M1 gallery")
    np.testing.assert_array_equal(gallery, prior["gallery"])
    np.testing.assert_array_equal(detected[:, 1], prior["detected"])
    np.testing.assert_array_equal(pred["top1_hit"][:, 1], prior["top1_hit"])
    np.testing.assert_array_equal(pred["cosine"][:, 1] >= threshold, prior["cosine"] >= threshold)
    np.testing.assert_array_equal(pred["pred_cls"][:, 1, 0], prior["pred_cls"][:, 0])
    np.testing.assert_array_equal(pred["pred_cls"][:, 0, 0], base["original_classes"][:, 0])
    np.testing.assert_allclose(pred["cosine"][:, 0], 1, atol=0.00001)
    np.testing.assert_allclose(pred["cosine"][:, 1], prior["cosine"], atol=0.00001)
    return dict(
        gallery_size=len(gallery),
        dp_max_cosine_error=float(abs(pred["cosine"][:, 1] - prior["cosine"]).max()),
        self_max_cosine_error=float(abs(pred["cosine"][:, 0] - 1).max()),
        dp_class_changes=(pred["pred_cls"][:, 1] != prior["pred_cls"]).sum(0).tolist(),
        self_class_changes=(pred["pred_cls"][:, 0] != base["original_classes"]).sum(0).tolist(),
    )


def measure(name):
    root, out = files.folders(name)
    frozen = digest(root / "frozen.json")
    _, items, refs = files.verified(name)
    rows = views(items, refs, out)
    if len(rows) != 52 or len(items) != 52:
        raise ValueError("Incomplete E0")
    directory = c.local(root / "evaluation")
    if directory.exists():
        raise FileExistsError(directory)
    print("Verified frozen pairs", frozen, flush=True)
    # The generation CLI installs the project's isolation hook. The evaluator
    # can only be loaded in a new process after checking the complete seal.
    import torch

    from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

    from .. import direct384 as direct
    from ..evaluate import CLASSES, HISTORY, MODELS, TAU, predictions
    from ..score_direct384 import M3_LOCK
    from ..subset384 import DETECTOR

    history = direct.ARCHIVE / HISTORY
    check(history / "completion.json", M3_LOCK)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    if MODELS[0] != "scratch" or TAU != 0.3777791306581295:
        raise ValueError("M1/M3 primary contract changed")
    base, prior = references(refs, MODELS, TAU)
    origin = dict(features=base["original_features"], labels=base["labels"])
    with torch.inference_mode():
        pred, m1, gallery = predictions(rows, origin, candidates=Path("."), history=history)
        delta = np.abs(pred["cosine"][:, 1] - prior["cosine"])
        tail = tail64(rows, pred, origin, m1, gallery, TAU)
        tail.update(raw_dp_max=float(delta.max()), raw_dp_outside=int((delta > 1e-5).sum()))
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        seen, edges = detection(rows, refs, detector)
    audit = compare(base, prior, pred, gallery, seen, TAU)
    audit["tail64"] = tail
    print("reference checks", audit, flush=True)
    check(root / "frozen.json", frozen)
    files.verified(name)
    hashes = np.asarray([[p.get("sha256", "") for p in r["candidates"]] for r in rows])
    directory.mkdir()
    with (directory / "predictions.npz").open("xb") as f:
        np.savez_compressed(
            f,
            **base,
            **pred,
            detected=seen,
            edges=edges,
            columns=ARMS,
            models=MODELS,
            classes=CLASSES,
            threshold=TAU,
            gallery=gallery,
            index=[row["index"] for row, _ in refs],
            valid=hashes != "",
            png_sha256=hashes,
        )
    write(
        directory / "measured.json",
        dict(
            frozen=frozen,
            history=M3_LOCK,
            dp=a.EVALUATED,
            detector=FIXED[Path(DETECTOR)],
            audit=audit,
            code=digest(__file__),
            predictions=digest(directory / "predictions.npz"),
        ),
    )
    print("measured", digest(directory / "measured.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=c.name)
    measure(parser.parse_args().run)

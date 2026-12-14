"""Offline only. Evaluate a previously sealed selection, never search for assignments."""

from pathlib import Path

import numpy as np
import torch

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.transforms import align_five_points, clip_box
from facial_recog.evaluation.external_models import CLASSES, build_evaluator
from facial_recog.evaluation.privacy import closed_set_topk, l2_normalize, paired_cosine
from facial_recog.evaluation.utility import expression_consistency
from facial_recog.models.face_id import FaceIdentityArcFaceModel
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    load_geometry,
    source_to_canvas_box,
    source_to_canvas_points,
)
from scripts.geoanon.evaluate import redetect

from .geoanon_ceiling import MODELS, TAU, bounds
from .protocol import (
    ARMS,
    GEOM,
    OUT,
    PINS,
    REPORT,
    ROOT,
    accounting,
    check,
    digest,
    inputs,
    load_png,
    read,
    verify_row,
    write,
)

EVAL = REPORT / "evaluation"
CAND = OUT / "candidates"
HISTORY = ROOT / "m3_external_v2"
PAIRED = ROOT / "geoanon_v2/paired"


def sealed():
    seal = read(REPORT / "frozen.json")
    check(REPORT / "selection.json", seal["selection_sha256"])
    check(REPORT / "ten.json", seal["smoke_sha256"])
    check(REPORT / "comparison.png", seal["panel_sha256"])
    data = read(REPORT / "selection.json")
    cache = Path("data/processed/portrait_val/cache.json")
    check(cache, data["cache"])
    if data["split"] != "val" or data["canvas_size"] != [256, 256]:
        raise ValueError("Not Pins Val")
    full, ten, fifty = inputs()
    rows = data["items"]
    plans = read(ROOT / "geoanon_v2/plan50.json")
    check(
        ROOT / "geoanon_v2/plan50.json",
        "f8204ce62fdcb61cbbd97a3efa8edcef0f3aa8ec882c5cb845e986c8a827b31b",
    )
    for r, i, p in zip(rows, fifty, plans["items"], strict=True):
        path = full[i].path
        verify_row(r, i, path)
        gp = GEOM / Path(path).with_suffix(".npz")
        signature = digest(Path(PINS["root"]) / path) + digest(gp)
        if (
            r["source_geometry_digest"] != signature
            or p["input"] != path
            or not p["source_geometry_digest"].startswith(signature)
            or p["random_proxy"] != f"proxy_{r['proxies'][0]:03}"
        ):
            raise ValueError("v2 input/geometry or B mismatch")
        g = load_geometry(gp)
        np.testing.assert_array_equal(
            r["box"], clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
        )
        np.testing.assert_array_equal(r["five"], source_to_canvas_points(g.five_points, g))
        if r["self"].get("png") and r["self"]["png"] != f"{i}/self.png":
            raise ValueError("Invalid self control")
        for item in [*r["candidates"], r["self"]]:
            if item.get("png"):
                load_png(CAND / item["png"], item["sha256"])
    if read(REPORT / "ten.json")["items"] != [rows[fifty.index(i)] for i in ten]:
        raise ValueError("Smoke outputs not reused exactly")
    for k in ARMS[1:]:
        if data["counts"][k] != accounting(rows, k):
            raise ValueError("Failure denominator differs")
    return data, full, fifty


def load_identity(*, history=HISTORY):
    check(history / "assets.json", read(history / "completion.json")["lock"])
    assets = read(history / "assets.json")["files"]
    rt = load_runtime_config("configs/eval/joint_geoanon_v1.yaml", "joint_eval")["models"][
        "identity"
    ]
    for path in (rt["config"], rt["checkpoint"], "configs/eval/external_val.yaml"):
        check(path, assets[path])
    identity = load_runtime_config(rt["config"], "face_id")
    c = identity["model"]
    if c["normalization"] != "arcface" or c["input_size"] != [112, 112]:
        raise ValueError("M1 protocol differs")
    m1 = FaceIdentityArcFaceModel(
        embedding_dim=c["embedding_dim"],
        num_classes=c["num_classes"],
        scale=identity["loss"]["scale"],
        margin=identity["loss"]["margin"],
    )
    m1.load_state_dict(
        torch.load(rt["checkpoint"], map_location="cpu", weights_only=False)["model"]
    )
    return m1.eval().cuda().requires_grad_(False)


def load_models(*, history=HISTORY):
    m1 = load_identity(history=history)
    cfg = load_runtime_config("configs/eval/external_val.yaml", "external_eval")
    models = {n: build_evaluator(n, cfg["evaluators"][n]) for n in MODELS}
    return m1, models, cfg["evaluators"]


def reference(rows, full, ix):
    lock = read(PAIRED / "completion.json")
    if lock["threshold"] != TAU or lock["samples"] != len(rows):
        raise ValueError("Frozen Val threshold/cohort mismatch")
    check(PAIRED / "summary.csv", lock["summary_sha256"])
    check(PAIRED / "joint.npz", "76b10f5842ef40e2a40495b3cd9c05ee4aaee804e5da8719027cf3eeba32c7f9")
    path = HISTORY / "predictions/pins_val.npz"
    check(path, read(HISTORY / "completion.json")["product_sha256"]["predictions/pins_val.npz"])
    with np.load(path) as f, np.load(PAIRED / "joint.npz") as j:
        np.testing.assert_array_equal(f["paths"], [r.path for r in full])
        np.testing.assert_array_equal(f["labels"], [r.label for r in full])
        np.testing.assert_array_equal(j["paths"], f["paths"][ix])
        np.testing.assert_array_equal(j["labels"], f["labels"][ix])
        np.testing.assert_array_equal(f["boxes"][ix], [r["box"] for r in rows])
        return dict(
            features=j["original_features"],
            labels=j["labels"],
            probabilities=np.stack([f[n + "_fer"][ix] for n in MODELS], axis=1),
            au=f["pyfeat_au"][ix],
        )


def predictions(rows, original, *, candidates=CAND, history=HISTORY):
    width = len(rows[0]["candidates"]) + int("self" in rows[0])
    m1, models, specs = load_models(history=history)
    entries = []
    batch = []
    chips = []
    for i, row in enumerate(rows):
        files = row["candidates"] + ([row["self"]] if "self" in row else [])
        if len(files) != width:
            raise ValueError("Inconsistent candidate width")
        for j, r in enumerate(files):
            if "png" not in r:
                continue
            rgb = load_png(candidates / r["png"], r["sha256"])
            batch.append((rgb, tuple(row["box"])))
            chips.append(align_five_points(rgb, row["five"], 112))
            entries.append((i, j))
    ix, slot = np.array(entries).T
    ids = []
    for start in range(0, len(batch), 64):
        x = torch.from_numpy(np.stack(chips[start : start + 64])).permute(0, 3, 1, 2).cuda().float()
        ids.append(m1.embed(x.div_(255).sub_(0.5).div_(0.5)).cpu().numpy())
    probes = np.concatenate(ids)
    gallery = m1.head.weight.detach().cpu().numpy()
    cos = paired_cosine(original["features"][ix], probes)
    hits = (l2_normalize(probes) @ l2_normalize(gallery).T).argmax(1) == original["labels"][ix]
    values = dict(cosine=cos, top1_hit=hits, features=probes)
    for name, model in models.items():
        torch.backends.cudnn.allow_tf32 = name in ("scratch", "pretrained")
        size = specs[name]["batch_size"]
        outputs = [model.predict(batch[i : i + size]) for i in range(0, len(batch), size)]
        values[name] = np.concatenate([o["fer"] for o in outputs])
        if name == "pyfeat":
            values["au"] = np.concatenate([o["au"] for o in outputs])
    torch.backends.cudnn.allow_tf32 = True
    result = {}
    for key, v in values.items():
        if not np.isfinite(v).all() or len(v) != len(entries):
            raise ValueError("Invalid evaluator output")
        result[key] = np.zeros((len(rows), width, *v.shape[1:]), dtype=v.dtype)
        result[key][ix, slot] = v
    result["pred_cls"] = np.stack([result[m].argmax(-1) for m in MODELS], axis=-1)
    return result, m1, gallery


def pilot(rows, pred):
    ok = np.array([[r["valid"] for r in row["candidates"]] for row in rows])
    passed = np.array([[r.get("passed", False) for r in row["candidates"]] for row in rows])
    width = ok.shape[1]
    out = dict(
        paths=np.array([row["input"] for row in rows]),
        threshold=TAU,
        models=np.array(MODELS),
        valid=ok,
        passed=passed,
        proxy=np.array([row["proxies"] * (width // 4) for row in rows]),
        png_sha256=np.array([[r.get("sha256", "") for r in row["candidates"]] for row in rows]),
    )
    for k in ("top1_hit", "cosine", "pred_cls"):
        out[k] = pred[k][:, :width].copy()
        out[k][~ok] = 0
    return out


def ceilings(packet, orig):
    match = packet["pred_cls"] == orig[:, None, :]
    results = {}
    for name, k, mask in [("drafts", 4, "valid"), ("all", 8, "valid"), ("passed", 8, "passed")]:
        valid = packet[mask][:, :k]
        missing = int((~valid.any(1)).sum())
        if missing:
            results[name] = dict(n=len(valid), k=k, missing=missing, infeasible=True)
        else:
            results[name] = bounds(
                packet["cosine"][:, :k] >= TAU, match[:, :k], valid, packet["top1_hit"][:, :k]
            )
    return results


def interval(values, labels):
    keys, groups = np.unique(labels, return_inverse=True)
    draws = np.random.default_rng(42).integers(len(keys), size=(5000, len(keys)))
    total = np.bincount(groups, weights=values)[draws].sum(1)
    sample = total / np.bincount(groups)[draws].sum(1)
    return dict(mean=float(np.mean(values)), ci95=np.percentile(sample, [2.5, 97.5]).tolist())


def per_image_metrics(pred, original, take):
    hit = pred["top1_hit"][take]
    tar = pred["cosine"][take] >= TAU
    agree = pred["pred_cls"][take] == original["probabilities"].argmax(-1)
    return dict(
        top1=hit,
        tar=tar,
        scratch=agree[:, 0],
        mean_ecr=agree.mean(1),
        private_and_retained=~hit & ~tar & agree[:, 0],
        pyfeat_au=np.abs(pred["au"][take] - original["au"]).mean(-1),
    )


def arm(key, rows, records, pred, original, m1, gallery, detector, *, candidates=CAND, output=EVAL):
    indices = np.arange(len(rows))
    slots = np.array([8 if key == "self" else r["choices"][key]["slot"] for r in rows])
    folder = output / key
    items = []
    for row, slot in zip(rows, slots, strict=True):
        r = row["self"] if slot == 8 else row["candidates"][slot]
        dest = folder / Path(row["input"]).with_suffix(".png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to((candidates / r["png"]).resolve())
        check(dest, r["sha256"])
        items.append(dict(input=row["input"], slot=int(slot), sha256=r["sha256"]))
    write(folder / "manifest.json", dict(split="val", items=items))
    aligned = redetect(folder, records, original["features"], TAU, m1, 112, detector)
    if aligned["detected"] + len(aligned["failures"]) != len(rows):
        raise ValueError("Redetection coverage mismatch")
    labels = original["labels"]
    take = (indices, slots)
    top = closed_set_topk(pred["features"][take], labels, gallery, np.arange(len(gallery)))
    metrics = per_image_metrics(pred, original, take)
    np.testing.assert_allclose(metrics["top1"].mean(), top["top1"])
    m3 = {}
    for j, n in enumerate(MODELS):
        info = expression_consistency(original["probabilities"][:, j], pred[n][take])
        m3[n] = {k: info[k] for k in ("ecr", "macro_ecr", "transition_matrix")}
    return dict(
        metrics={k: interval(v, labels) for k, v in metrics.items()},
        joint_hits=metrics["private_and_retained"].astype(int).tolist(),
        top5=top["top5"],
        redetection=aligned,
        m3=m3,
    ), metrics


@torch.inference_mode()
def main():
    data, full, ix = sealed()
    rows = data["items"]
    original = reference(rows, full, ix)
    EVAL.mkdir(exist_ok=False)
    write(EVAL / "coverage.json", data["counts"])
    pred, m1, gallery = predictions(rows, original)
    packet = pilot(rows, pred)
    truth = original["probabilities"].argmax(-1)
    file = EVAL / "val_candidates.npz"
    np.savez_compressed(file, **packet)
    np.savez_compressed(
        EVAL / "predictions.npz",
        paths=packet["paths"],
        labels=original["labels"],
        original_classes=truth,
        **pred,
    )
    upper = ceilings(packet, truth)
    write(EVAL / "ceilings.json", upper)
    if any(c["failed"] for c in data["counts"].values()):
        raise ValueError("Incomplete method coverage. See coverage.json, cannot publish.")
    records = [full[i] for i in ix]
    result = {}
    vectors = {}
    with MediaPipeFaceLandmarker("checkpoints/external/mediapipe/face_landmarker.task") as detector:
        for key in ARMS:
            result[key], vectors[key] = arm(
                key, rows, records, pred, original, m1, gallery, detector
            )
            print(key, {k: v["mean"] for k, v in result[key]["metrics"].items()}, flush=True)
    deltas = {}
    for left, right in [("eight", "four"), ("four", "first"), ("eight", "first")]:
        deltas[left + "-" + right] = {
            k: interval(a.astype(float) - vectors[right][k], original["labels"])
            for k, a in vectors[left].items()
        }
    report = dict(
        arms=result,
        paired=deltas,
        threshold=TAU,
        classes=CLASSES,
        counts=data["counts"],
        identities=len(set(original["labels"])),
        order=packet["paths"].tolist(),
        seed=42,
        peak_mib=data["peak_mib"],
        mean_ms=float(np.mean([r["ms"] for r in rows])),
    )
    write(EVAL / "results.json", report)
    write(
        EVAL / "completion.json",
        dict(
            selection=digest(REPORT / "selection.json"),
            samples=len(rows),
            threshold=TAU,
            order_sha256=read(PAIRED / "completion.json")["sample_order_sha256"],
            sha256={p.name: digest(p) for p in EVAL.iterdir() if p.is_file()},
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()

"""Extract ViT distributions, calibrate without Val, then seal all three choices."""

import argparse
import time
from pathlib import Path

from .adaptive_guard import isolate_selection

if __name__ == "__main__":
    isolate_selection()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import clip_box
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)

from .adapter import eye_map, warp
from .adaptive import (
    CLASSES,
    POOL_SHA,
    REPORT,
    SELECTION,
    STAGES,
    code_hashes,
    evidence,
    js,
    scales,
)
from .protocol import ASSETS, BANK, LOCK, check, digest, draw, inputs, load_png, read, write
from .selector import pixels
from .subset384 import CACHE, CACHE_SHA, CAND, metadata, source


class Teacher:
    def __init__(self):
        from transformers import ViTForImageClassification, ViTImageProcessor

        for name, sha in read(LOCK)["files"].items():
            if name.startswith("vit/"):
                check(ASSETS / "validated" / name, sha)
        folder = ASSETS / "validated/vit"
        self.model = (
            ViTForImageClassification.from_pretrained(folder, local_files_only=True).cuda().eval()
        )
        if self.model.config.id2label != dict(enumerate(CLASSES)):
            raise ValueError("Unexpected independent ViT class mapping")
        self.pre = ViTImageProcessor.from_pretrained(folder, local_files_only=True)

    def __call__(self, img, box):
        a, b, c, d = box
        batch = self.pre(images=Image.fromarray(img[b:d, a:c]), return_tensors="pt")
        return (
            self.model(batch.pixel_values.cuda()).logits.softmax(1)[0].cpu().numpy().astype(float)
        )


def reference_pairs(teacher, cache, limit):
    """Replay locked independent CelebA-HQ Train/proxy pairs with the original alignment."""
    cfg = load_runtime_config("configs/data.yaml", "data")["celebahq"]
    check(cfg["manifest"], "417b0c991c8a320c4d5cc1975c191f9ceb1be0f068a5f532685263d56d88b81e")
    train = {r.path for r in read_manifest(cfg["manifest"], "train")}
    pairs = [r for r in cache["pairs"] if "failure" not in r]
    if len(pairs) != 512 or len({r["path"] for r in pairs} & train) != 512:
        raise ValueError("Invalid independent Train calibration split")
    spec = load_runtime_config("configs/anonymizer/cgan_alpha_v6_contour_decay.yaml", "cgan")[
        "aux_au"
    ]
    au = LibreFaceAUTeacher(spec["checkpoint"], spec["checkpoint_sha256"]).cuda().eval()
    if au.metadata != cache["au"]:
        raise ValueError("LibreFace protocol changed")
    bank = read(BANK / "manifest.json")["items"]
    proxies = {}
    errors = []
    for pair in pairs[:limit]:
        i = pair["proxy"]
        if i not in proxies:
            file = BANK / f"proxy_{i:03}.png"
            check(file, bank[i]["image_sha256"])
            eyes = torch.load(CACHE / f"{i}.pt", map_location="cpu", weights_only=True)["eyes"]
            proxies[i] = np.array(Image.open(file).convert("RGB")), eyes.numpy()
        rgb, eyes = proxies[i]
        path = Path(pair["path"])
        src = Path(cfg["root"]) / path
        gp = Path("data/processed/celebahq/geometry") / path.with_suffix(".npz")
        check(src, pair["source"])
        check(gp, pair["geometry"])
        g = load_geometry(gp)
        x = source_image_to_canvas(Image.open(src).convert("RGB"), g)
        five = source_to_canvas_points(g.five_points, g)
        points = source_to_canvas_points(g.landmarks[:, :2], g)
        box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
        y = warp(rgb, eye_map(eyes, five), 256, cv2.BORDER_REPLICATE)
        quad = torch.from_numpy(libreface_alignment_quad(points)[None]).cuda()
        u, v = [au(pixels([img]), quad)[0].cpu().numpy() for img in (x, y)]
        delta = np.abs(u - v)
        errors.append(
            [js(teacher(x, box), teacher(y, box)), (delta[:5].mean() + delta[5:].mean()) / 2]
        )
    return np.asarray(errors)


def extract(teacher, row, full):
    i = row["full_index"]
    if full[i].path != row["input"] or row["proxies"] != draw(i):
        raise ValueError("Source or proxy mismatch")
    x, _, five, box, signature = source(row["input"])
    if signature != row["source_geometry_digest"] or list(box) != row["box"]:
        raise ValueError("Changed source geometry")
    np.testing.assert_array_equal(five, row["five"])
    probs = [teacher(x, box)]
    for j, c in enumerate(row["candidates"]):
        if c["png"] != f"{i}/{j}.png" or c["proxy"] != row["proxies"][j]:
            raise ValueError("Candidate out of order")
        probs.append(teacher(load_png(CAND / c["png"], c["sha256"]), box))
    return np.array(probs)


@torch.inference_mode()
def run(smoke):
    check(SELECTION, POOL_SHA)
    cache = metadata()
    full, _, _ = inputs()
    rows = read(SELECTION)["items"]
    if len(rows) != 384:
        raise ValueError("Incomplete draft archive")
    out = REPORT / "smoke" if smoke else REPORT
    code = code_hashes()
    if not smoke:
        if read(REPORT / "smoke/complete.json")["code"] != code:
            raise ValueError("Run smoke with matching code first")
    out.mkdir(parents=True, exist_ok=not smoke)
    if (out / "selection.json").exists() or (out / "teacher.npz").exists():
        raise FileExistsError("Selection already exists")
    start = time.perf_counter()
    teacher = Teacher()
    train = reference_pairs(teacher, cache, 1 if smoke else 512)
    scale = np.ones(2) if smoke else scales(train)
    if not smoke:
        print("Train P75", scale, flush=True)
    probabilities, items = [], []
    for row in rows[:1] if smoke else rows:
        prob = extract(teacher, row, full)
        items.append(evidence(row, prob, scale))
        probabilities.append(prob)
    stats = dict(
        code=code,
        seconds=time.perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    if smoke:
        write(out / "complete.json", stats)
        print(stats)
        return
    with (out / "teacher.npz").open("xb") as f:
        np.savez_compressed(
            f,
            train=train,
            prob=probabilities,
            classes=CLASSES,
            paths=[r["input"] for r in rows],
            png_sha256=[r["png_sha256"] for r in items],
        )
    data = dict(
        split="val",
        pool=POOL_SHA,
        cache=CACHE_SHA,
        classes=CLASSES,
        stages=STAGES,
        scales=scale.tolist(),
        items=items,
    )
    write(out / "selection.json", data)
    write(
        out / "frozen.json",
        dict(
            **stats, selection=digest(out / "selection.json"), teacher=digest(out / "teacher.npz")
        ),
    )
    print("Sealed", len(items), stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "select"])
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    run(ap.parse_args().stage == "smoke")

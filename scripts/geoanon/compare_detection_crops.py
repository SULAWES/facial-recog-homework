"""Measure the published Face-Adapter detection crop separately from the six diffusion calls."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from facial_recog.cli.generate_geoanon import digest, save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.geoanon_geometry import warp
from facial_recog.preprocessing.face_geometry import load_geometry

DETECTOR_SHA = "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"
DECODER_SHA = "945597b54141a892419e0edfba464eb84fa2ec10ba800265c06ee274edc534ee"


def official_detector(assets):
    model, decoder = assets / "scrfd.verified.onnx", assets / "retinaface.py"
    if digest(model) != DETECTOR_SHA or digest(decoder) != DECODER_SHA:
        raise ValueError("Official detector or decoder differs")
    spec = importlib.util.spec_from_file_location("insightface_retinaface", decoder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    detector = module.RetinaFace(model_file=str(model), session=session)
    detector.prepare(0, input_size=(640, 640), det_thresh=0.5)
    return detector


def detect(model, rgb):
    boxes, kps = model.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not len(boxes):
        return None, None, 0
    # Exact sort expression in upstream infer.py, including its operator precedence.
    i = sorted(
        range(len(boxes)), key=lambda i: (boxes[i, 2] - boxes[i, 0]) * boxes[i, 3] - boxes[i, 1]
    )[-1]
    return boxes[i], kps[i], len(boxes)


def run(output):
    replay = json.loads((output / "replay.json").read_text())
    cfg = replay["config"]
    assets = Path(cfg["asset_root"])
    sys.path.insert(0, str(assets / "Face-Adapter"))
    from data import datasets_faceswap as alignment

    detector = official_detector(assets / "diagnostic_assets")
    data = load_runtime_config("configs/data.yaml", "data")["pins"]
    records = []
    sheet = Image.new("RGB", (5 * 215, 3 * 238), "white")
    draw = ImageDraw.Draw(sheet)
    for n, item in enumerate(i for i in replay["items"] if i["arm"] == "assigned"):
        rel = Path(item["input"])
        with Image.open(Path(data["root"]) / rel) as im:
            rgb = np.asarray(im.convert("RGB"))
        geo = load_geometry(Path("data/processed/pins/geometry") / rel.with_suffix(".npz"))
        box, _, count = detect(detector, rgb)
        default_detected = box is not None
        pad = [0, 0]
        if not default_detected:
            # This is a separate diagnostic measurement after the default detector abstains.
            h, w = rgb.shape[:2]
            dy, dx = h // 2, w // 2
            padded = cv2.copyMakeBorder(rgb, dy, dy, dx, dx, cv2.BORDER_CONSTANT)
            box, _, count = detect(detector, padded)
            if box is None:
                raise ValueError(f"No comparison box after diagnostic padding on row {item['row']}")
            box = box.copy()
            box[:4] -= [dx, dy, dx, dy]
            pad = [dx, dy]
        label = "Default" if default_detected else "Padded"
        centre = (box[:2] + box[2:4]) / 2
        half = 0.81 * (box[2] - box[0])  # The upstream crop uses the box width on both axes.
        square = (centre + half * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])).astype(np.float32)
        crop = alignment.transformation_from_points(square, alignment.mean_box_lm4p_512)
        official = cv2.warpAffine(rgb, crop, (512, 512), flags=cv2.INTER_LINEAR)
        _, pts, count2 = detect(detector, official)
        if pts is None:
            raise ValueError(f"No official five-point fit on row {item['row']}")
        align = alignment.get_affine_transform(pts, alignment.mean_face_lm5p_256)
        official_fit = cv2.warpAffine(official, align, (256, 256), flags=cv2.INTER_LINEAR)
        with np.load(Path(cfg["geometry_cache"]) / rel.with_suffix(".npz")) as f:
            current, current_align = f["crop"], f["align"]
        prod = warp(rgb, current, 512)
        origin = rgb.copy()
        for bounds, color in [(geo.face_box, (0, 255, 255)), (box[:4], (255, 175, 0))]:
            b = np.rint(bounds).astype(int)
            cv2.rectangle(origin, tuple(b[:2]), tuple(b[2:]), color, 2)
        for i, (title, img) in enumerate(
            [
                (f"Organ / {label} box", origin),
                ("Current 512", prod),
                (f"{label} box 512", official),
                ("Current fit 256", warp(prod, current_align, 256)),
                (f"{label} fit 256", official_fit),
            ]
        ):
            tile = Image.fromarray(img)
            tile.thumbnail((215, 215), Image.Resampling.LANCZOS)
            sheet.paste(tile, (i * 215 + (215 - tile.width) // 2, n * 238 + 23))
            draw.text((i * 215 + 3, n * 238 + 3), f"Row {item['row']}  {title}", fill="black")
        footprints = []
        for m in (current, crop):
            corners = cv2.transform(
                np.array([[[0.0, 0.0], [512.0, 512.0]]]), cv2.invertAffineTransform(m)
            )[0]
            footprints.append(corners)
        a, b = footprints
        ratio = (b[1, 0] - b[0, 0]) / (a[1, 0] - a[0, 0])
        centre_delta = b.mean(0) - a.mean(0)
        official_points = cv2.transform(pts[None], cv2.invertAffineTransform(crop))[0]
        records.append(
            dict(
                row=item["row"],
                source_size=geo.source_size.tolist(),
                organ_box=geo.face_box.tolist(),
                default_detected=default_detected,
                default_bbox=box[:4].tolist() if default_detected else None,
                comparison_bbox=box[:4].tolist(),
                comparison_mode=label.lower(),
                extra_border_xy_each_side=pad,
                score=float(box[4]),
                candidate_counts=[count, count2],
                crop_footprints_xyxy=[a.flatten().tolist(), b.flatten().tolist()],
                comparison_over_current_side=float(ratio),
                centre_delta_source_px=centre_delta.tolist(),
                five_point_distance_px=np.linalg.norm(
                    official_points - geo.five_points, axis=1
                ).tolist(),
                official_crop=crop.tolist(),
                official_align=align.tolist(),
            )
        )
    sheet.save(output / "crops.jpg", quality=95)
    save_json(
        output / "crops.json",
        dict(
            detector_sha256=DETECTOR_SHA,
            decoder_sha256=DECODER_SHA,
            runtime=ort.__version__,
            items=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/reports/val/geoanon_v1/expression_diagnostic")
    )
    run(parser.parse_args().output)

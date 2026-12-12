"""Compare BFM contours, final-pixel landmarks and the effect of the production blend."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from diagnose_expression import DIAGNOSTIC, png
from PIL import Image, ImageDraw

from facial_recog.cli.generate_geoanon import save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.geoanon_geometry import affine_chain, warp
from facial_recog.preprocessing.face_geometry import (
    BROW_CONTOURS,
    EYE_CONTOURS,
    MOUTH_CONTOURS,
    MediaPipeFaceLandmarker,
    load_geometry,
)

# Mouth, brow and eye measurements use corresponding anatomical anchors within each topology.
BFM_LINES = (
    tuple(range(17)),
    tuple(range(27, 31)),
    tuple(range(31, 36)),
    tuple(range(17, 22)),
    tuple(range(22, 27)),
    (*range(36, 42), 36),
    (*range(42, 48), 42),
    (*range(48, 60), 48),
    (*range(60, 68), 60),
)
MP_LINES = BROW_CONTOURS + EYE_CONTOURS + MOUTH_CONTOURS
BFM = (
    (36, 39),
    (42, 45),
    (37, 38),
    (43, 44),
    (40, 41),
    (46, 47),
    (19,),
    (24,),
    (62,),
    (66,),
    (48,),
    (54,),
    (17,),
    (21,),
    (26,),
    (22,),
)
MP = (
    (33, 133),
    (362, 263),
    (159,),
    (386,),
    (145,),
    (374,),
    (105,),
    (334,),
    (13,),
    (14,),
    (61,),
    (291,),
    (70,),
    (107,),
    (300,),
    (336,),
)


def measures(xy, anchors):
    left, right, tl, tr, bl, br, brow_l, brow_r, upper, lower, cl, cr, ol, il, ore, ir = [
        xy[list(group)].mean(axis=0) for group in anchors
    ]
    direction = right - left
    span = np.linalg.norm(direction)
    if not span > 1:
        raise ValueError("Degenerate eye span")
    u = direction / span
    down = np.array([-u[1], u[0]])
    values = [
        ((lower - upper) @ down),
        ((upper + lower - cl - cr) / 2 @ down),
        ((cr - cl) @ u),
        ((bl - tl) @ down),
        ((br - tr) @ down),
        ((tl - brow_l) @ down),
        ((tr - brow_r) @ down),
        ((ol - il) @ down),
        ((ore - ir) @ down),
    ]
    keys = (
        "lip_gap",
        "corner_lift",
        "mouth_width",
        "eye_L",
        "eye_R",
        "brow_L",
        "brow_R",
        "inner_brow_lift_L",
        "inner_brow_lift_R",
    )
    return {k: float(v / span) for k, v in zip(keys, values, strict=True)}


def overlay(image, *sets):
    out = image.copy()
    for xy, lines, color in sets:
        if xy is not None:
            cv2.polylines(
                out,
                [np.rint(xy[list(s)] * 16).astype(np.int32) for s in lines],
                False,
                color,
                thickness=1,
                lineType=cv2.LINE_AA,
                shift=4,
            )
    return out


def detected(detector, image):
    p = detector.detect(image)
    if p is not None:
        return (p[:, :2] * [image.shape[1], image.shape[0]]).astype(np.float32)
    return None


def transform(xy, affine):
    return cv2.transform(xy[None], affine)[0] if xy is not None else None


def organ_pixels(unblended, final, alpha256, xy):
    delta = np.abs(unblended.astype(int) - final)
    result = {}
    for name, lines in (
        ("brows", BROW_CONTOURS),
        ("eyes", EYE_CONTOURS),
        ("mouth", MOUTH_CONTOURS),
    ):
        mask = np.zeros(final.shape[:2], np.uint8)
        groups = [lines[:2], lines[2:]] if name != "mouth" else [lines]
        for g in groups:
            ids = list(sum(g, ()))
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(xy[ids]).astype(np.int32)), 1)
        region = mask.astype(bool)
        result[name] = dict(
            pixels=int(region.sum()),
            changed_pixels=int(np.any(delta[region] != 0, axis=-1).sum()),
            min_alpha=float(alpha256[region].min()),
            max_abs=int(delta[region].max()),
            mae=float(delta[region].mean()),
        )
    return result


def sheet(path, columns, rows):
    tile, label = 184, 19
    page = Image.new("RGB", (tile * len(columns), label + (tile + label) * len(rows)), "white")
    d = ImageDraw.Draw(page)
    for i, c in enumerate(columns):
        d.text((i * tile + 4, 2), c, fill="black")
    for j, (caption, images) in enumerate(rows):
        y = label + j * (tile + label)
        d.text((4, y + 1), caption, fill="black")
        for i, array in enumerate(images):
            page.paste(
                Image.fromarray(array).resize((tile, tile), Image.Resampling.LANCZOS),
                (tile * i, y + label),
            )
    page.save(path, quality=95)


def load(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def inspect(output):
    replay = json.loads((output / "replay.json").read_text())
    if replay["calls"] != 6 or len(replay["items"]) != 6:
        raise ValueError("Incomplete replay")
    rows, metrics = [], []
    cfg = replay["config"]
    det_cfg = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    with MediaPipeFaceLandmarker(
        det_cfg["model_asset"],
        min_face_detection_confidence=det_cfg["min_face_detection_confidence"],
        min_face_presence_confidence=det_cfg["min_face_presence_confidence"],
    ) as detector:
        for item in replay["items"]:
            row, arm = item["row"], item["arm"]
            rel = Path(item["input"]).with_suffix(".npz")
            folder = output / f"row{row}"
            dest = folder / arm
            geo = load_geometry(Path("data/processed/pins/geometry") / rel)
            with np.load(Path(cfg["geometry_cache"]) / rel) as cache:
                crop = cache["crop"]
            sx, sy = geo.source_size / geo.canvas_size
            to_crop = affine_chain([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]], crop)
            to_canvas = cv2.invertAffineTransform(to_crop)
            source, raw, final = (
                load(folder / "source512.png"),
                load(dest / "raw512.png"),
                load(dest / "final256.png"),
            )
            alpha = np.load(dest / "alpha512.npy")
            original = transform(geo.landmarks[:, :2], crop)
            own = np.load(folder / "self_bfm68.npy")
            mix = np.load(dest / "mixed_bfm68.npy")
            generated = detected(detector, raw)
            pasted = transform(detected(detector, final), to_crop)
            cyan = (0, 255, 255)
            gold = (255, 180, 0)
            self_overlay = overlay(source, (original, MP_LINES, cyan), (own, BFM_LINES, gold))
            mixed_overlay = overlay(source, (own, BFM_LINES, cyan), (mix, BFM_LINES, gold))
            raw_overlay = overlay(raw, (generated, MP_LINES, cyan), (mix, BFM_LINES, gold))
            final_view = warp(final, to_crop, 512)
            final_overlay = overlay(final_view, (pasted, MP_LINES, cyan), (mix, BFM_LINES, gold))
            unblended = (
                warp(raw.astype(np.float32), to_canvas, 256).round().clip(0, 255).astype(np.uint8)
            )
            alpha256 = warp(alpha, to_canvas, 256).clip(0, 1)
            for path, name, img in [
                (folder, "self_projection", self_overlay),
                (dest, "mixed_projection", mixed_overlay),
                (dest, "raw_overlay", raw_overlay),
                (dest, "final_overlay", final_overlay),
                (dest, "before_blend256", unblended),
            ]:
                png(path, name, img)
            results = {}
            for name, xy, anchors in [
                ("source_mp", original, MP),
                ("self_bfm", own, BFM),
                ("mixed_bfm", mix, BFM),
                ("raw_mp", generated, MP),
                ("unblended256_mp", transform(detected(detector, unblended), to_crop), MP),
                ("final_mp", pasted, MP),
            ]:
                results[name] = measures(xy, anchors) if xy is not None else None
            metrics.append(
                dict(
                    row=row,
                    arm=arm,
                    metrics=results,
                    blend=organ_pixels(unblended, final, alpha256, transform(original, to_canvas)),
                    blend_generated=organ_pixels(
                        unblended, final, alpha256, transform(generated, to_canvas)
                    )
                    if generated is not None
                    else None,
                )
            )
            proxy = load(Path(cfg["proxy_bank"]) / (item["proxy"] + ".png"))
            rows.append(
                (
                    f"Row {row}  |  {arm}  {item['proxy']}  |  seed {item['seed']}",
                    [
                        source,
                        proxy,
                        self_overlay,
                        mixed_overlay,
                        load(dest / "control512.png"),
                        raw,
                        raw_overlay,
                        final_view,
                        final,
                    ],
                )
            )
    sheet(
        output / "comparison.jpg",
        [
            "Source crop",
            "Proxy",
            "Source MP / self BFM",
            "Self / mixed BFM",
            "Actual control",
            "Raw 512",
            "Raw MP / mixed BFM",
            "Final in crop view",
            "Final canvas 256",
        ],
        rows,
    )
    save_json(
        output / "stage_metrics.json",
        dict(units="interocular distance, image-left/right", items=metrics),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIAGNOSTIC)
    inspect(parser.parse_args().output)

"""Measure row 1 on the frozen source geometry and on independently detected final PNGs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from diagnose_expression import DIAGNOSTIC, REPORT
from inspect_expression import BFM, MP, detected, load, measures, sheet, transform
from PIL import Image, ImageDraw
from row1_appearance import ARMS, INPUT, OUTPUT, PROXY_SEED, check_pair, read

from facial_recog.cli.generate_geoanon import digest, save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.transforms import align_five_points
from facial_recog.models.anonymizer.au import AU_ORDER, LibreFaceAUTeacher
from facial_recog.models.anonymizer.geoanon_geometry import affine_chain, warp
from facial_recog.models.face_id import FaceIdentityArcFaceModel
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    BROW_CONTOURS,
    EYE_CONTOURS,
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
    load_geometry,
    source_to_canvas_points,
)


def pair_errors(observed, reference):
    if observed is None:
        return None
    return {
        name: float(
            np.mean(
                [
                    abs(observed[name + "_" + side] - reference[name + "_" + side])
                    for side in ("L", "R")
                ]
            )
        )
        for name in ("inner_brow_lift", "brow", "eye")
    }


@torch.inference_mode()
def frozen_scores(images, points, geo):
    joint = load_runtime_config("configs/eval/joint_geoanon_v1.yaml", "joint_eval")
    ident = joint["models"]["identity"]
    c = load_runtime_config(ident["config"], "face_id")
    model = FaceIdentityArcFaceModel(
        embedding_dim=c["model"]["embedding_dim"],
        num_classes=c["model"]["num_classes"],
        scale=c["loss"]["scale"],
        margin=c["loss"]["margin"],
    )
    model.load_state_dict(
        torch.load(ident["checkpoint"], map_location="cpu", weights_only=False)["model"]
    )
    model.cuda().eval()
    fixed = source_to_canvas_points(geo.five_points, geo)

    def features(ims, pts):
        chips = [
            align_five_points(im, p, c["model"]["input_size"][0])
            for im, p in zip(ims, pts, strict=True)
        ]
        x = torch.from_numpy(np.stack(chips)).cuda().permute(0, 3, 1, 2).float() / 255
        return torch.nn.functional.normalize(model.embed((x - 0.5) / 0.5))

    vec = features(images, [fixed] * len(images))
    cos = (vec @ vec[0]).cpu().tolist()
    valid = [i for i in range(1, len(images)) if points[i] is not None]
    recos = (
        dict(
            zip(
                valid,
                (features([images[i] for i in valid], [points[i] for i in valid]) @ vec[0])
                .cpu()
                .tolist(),
                strict=True,
            )
        )
        if valid
        else {}
    )
    aux = load_runtime_config("configs/anonymizer/cgan_alpha_v6_contour_decay.yaml", "cgan")[
        "aux_au"
    ]
    teacher = LibreFaceAUTeacher(aux["checkpoint"], aux["checkpoint_sha256"]).cuda().eval()
    quad = libreface_alignment_quad(source_to_canvas_points(geo.landmarks, geo))
    q = torch.from_numpy(quad).cuda()[None].expand(len(images), -1, -1)
    x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
    au = teacher(x, q).cpu().numpy()
    return cos, recos, au, dict(m1_sha256=digest(ident["checkpoint"]), au=teacher.metadata)


def eye_strip(path, images, labels, geo):
    xy = source_to_canvas_points(geo.landmarks[:, :2], geo)
    region = xy[list(sum(BROW_CONTOURS + EYE_CONTOURS, ()))]
    lo = np.maximum(0, np.floor(region.min(axis=0) - [10, 15]).astype(int))
    hi = np.minimum(geo.canvas_size, np.ceil(region.max(axis=0) + [10, 12]).astype(int))
    width, height = 2 * (hi - lo)
    page = Image.new("RGB", (len(images) * width, height + 22), "white")
    draw = ImageDraw.Draw(page)
    for i, (im, label) in enumerate(zip(images, labels, strict=True)):
        crop = Image.fromarray(im[lo[1] : hi[1], lo[0] : hi[0]])
        page.paste(crop.resize((width, height), Image.Resampling.LANCZOS), (i * width, 22))
        draw.text((i * width + 5, 4), label, fill="black")
    page.save(path, quality=96)


def score(output):
    dest = output / "pair"
    gen = read(dest / "generation.json")
    check_pair(gen["calls"])
    if gen["input"] != INPUT or gen["proxy_seed"] != PROXY_SEED:
        raise ValueError("Unexpected generated sample or proxy")
    cfg = gen["config"]
    old = DIAGNOSTIC / "row1"
    canvas = load(old / "source256.png")
    source = load(old / "source512.png")
    rel = Path(INPUT).with_suffix(".npz")
    geo = load_geometry(Path("data/processed/pins/geometry") / rel)
    with np.load(Path(cfg["geometry_cache"]) / rel) as f:
        crop = f["crop"]
    sx, sy = geo.source_size / geo.canvas_size
    to_crop = affine_chain([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]], crop)
    orig = measures(transform(geo.landmarks[:, :2], crop), MP)
    bank = Path(cfg["proxy_bank"])
    arms = [
        ("assigned_004", old / "assigned", bank / "proxy_004.png"),
        ("clean_027", old / "clean", bank / "proxy_027.png"),
    ]
    candidate = output / "candidates_74_138" / f"{PROXY_SEED}.png"
    if digest(candidate) != gen["proxy"]["image_sha256"]:
        raise ValueError("Proxy image has changed")
    arms.extend((mode, dest / mode, candidate) for mode in ARMS)
    results, visual, images, pts = {}, [], [canvas], [None]
    det_cfg = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    with MediaPipeFaceLandmarker(
        det_cfg["model_asset"],
        min_face_detection_confidence=det_cfg["min_face_detection_confidence"],
        min_face_presence_confidence=det_cfg["min_face_presence_confidence"],
    ) as detector:
        for name, folder, proxy_path in arms:
            final_path = folder / "final256.png"
            if name in ARMS and digest(final_path) != gen["items"][name]["final"]:
                raise ValueError("Final PNG changed")
            raw = load(folder / "raw512.png")
            final = load(final_path)
            r, f = detected(detector, raw), detected(detector, final)
            mix_path = dest / "mixed68.npy" if name in ARMS else folder / "mixed_bfm68.npy"
            stages = dict(
                mixed=measures(np.load(mix_path), BFM),
                raw=measures(r, MP) if r is not None else None,
                final=measures(transform(f, to_crop), MP) if f is not None else None,
            )
            results[name] = dict(
                stages=stages, errors={k: pair_errors(v, orig) for k, v in stages.items()}
            )
            images.append(final)
            pts.append(
                geometry_from_landmarks(f, (256, 256)).five_points if f is not None else None
            )
            visual.append(
                (
                    name + "  |  seed 117",
                    [
                        source,
                        load(proxy_path),
                        load(folder / "control512.png"),
                        raw,
                        warp(final, to_crop, 512),
                        final,
                    ],
                )
            )
    cos, recos, au, models = frozen_scores(images, pts, geo)
    paired = REPORT / "paired"
    threshold = read(paired / "joint.json")["far_calibration"]["threshold"]
    with np.load(paired / "au.npz") as ref:
        (idx,) = np.where(ref["paths"] == INPUT)[0]
        np.testing.assert_allclose(au[0], ref["target_au"][idx], atol=5e-4)
        np.testing.assert_allclose(au[1], ref["geoanon_null_prediction"][idx], atol=5e-4)
    with np.load(paired / "joint.npz") as ref:
        (idx,) = np.where(ref["paths"] == INPUT)[0]
        np.testing.assert_allclose(cos[1], ref["geoanon_null_cosine"][idx], atol=1e-3)
    for i, (name, _, _) in enumerate(arms, 1):
        delta = np.abs(au[i] - au[0])
        results[name].update(
            m1=cos[i],
            m1_redetected=recos.get(i),
            au=au[i].tolist(),
            au_mae=float(delta.mean()),
            upper_au_mae=float(delta[:5].mean()),
        )
    sheet(
        output / "comparison.jpg",
        [
            "Row 1 source crop",
            "Synthetic proxy",
            "Actual control 512",
            "Raw 512",
            "Final in crop view",
            "Final 256",
        ],
        visual,
    )
    eye_strip(
        output / "eyes.jpg",
        images,
        ["Source", "004 / null", "027 / null", "84 / null", "84 / official target"],
        geo,
    )
    save_json(
        output / "scores.json",
        dict(
            input=INPUT,
            threshold=threshold,
            source=orig,
            au_order=AU_ORDER,
            source_au=au[0].tolist(),
            models=models,
            results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    score(parser.parse_args().output)

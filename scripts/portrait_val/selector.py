"""Independent final-pixel screening. No access to the formal models or their outputs."""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.special import rel_entr

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.anonymizer import affine_theta_from_five_points
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import align_five_points
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import AuxiliaryFaceEncoder
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    geometry_from_landmarks,
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_points,
)

from .adapter import eye_map, warp
from .protocol import ASSETS, SEED, check, digest

VIEWS = ("buffalo_fixed", "casia_fixed", "buffalo_redetected", "casia_redetected")


def detect(detector, image):
    lm = detector.detect(image)
    if lm is None:
        raise ValueError("no_face")
    return geometry_from_landmarks(lm, image.shape[1::-1])


def signals(points):
    left, right = points[[33, 133]].mean(0), points[[362, 263]].mean(0)
    v = right - left
    if v @ v < 4:
        raise ValueError("Degenerate eye axis")
    y = points @ np.array([-v[1], v[0]]) / (v @ v)
    return np.array(
        [
            y[70] - y[107],
            y[300] - y[336],
            y[145] - y[159],
            y[374] - y[386],
            (y[13] + y[14] - y[61] - y[291]) / 2,
            y[14] - y[13],
        ]
    )


def pixels(images):
    return torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255


class Selector:
    def __init__(self, detector):
        sys.path.append(
            "/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/lib/python3.12/site-packages"
        )
        import onnxruntime as ort
        from transformers import ViTForImageClassification, ViTImageProcessor

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.buffalo = ort.InferenceSession(
            "/root/autodl-tmp/geoanon/selector/buffalo_s.onnx",
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.casia = AuxiliaryFaceEncoder().cuda().eval()
        folder = ASSETS / "validated/vit"
        self.vit = (
            ViTForImageClassification.from_pretrained(folder, local_files_only=True).cuda().eval()
        )
        self.pre = ViTImageProcessor.from_pretrained(folder, local_files_only=True)
        spec = load_runtime_config("configs/anonymizer/cgan_alpha_v6_contour_decay.yaml", "cgan")[
            "aux_au"
        ]
        self.au = LibreFaceAUTeacher(spec["checkpoint"], spec["checkpoint_sha256"]).cuda().eval()
        self.detector = detector

    def identities(self, rgb, five):
        aligned = align_five_points(rgb, five, 112)
        x = (aligned.transpose(2, 0, 1)[None].astype(np.float32) - 127.5) / 127.5
        raw = self.buffalo.run(None, {self.buffalo.get_inputs()[0].name: x})[0][0]
        theta = affine_theta_from_five_points(five, (256, 256), 160)
        casia = self.casia(pixels([rgb]), torch.from_numpy(theta[None]).cuda())[0].cpu().numpy()
        return raw / np.linalg.norm(raw), casia

    def risk_features(self, rgb, five):
        redetected = detect(self.detector, rgb)
        return self.identities(rgb, five) + self.identities(rgb, redetected.five_points), redetected

    def calibrate(self, lp, proxies, output):
        data = load_runtime_config("configs/data.yaml", "data")["celebahq"]
        geom = Path("data/processed/celebahq/geometry")
        check(data["manifest"], "417b0c991c8a320c4d5cc1975c191f9ceb1be0f068a5f532685263d56d88b81e")
        train = read_manifest(data["manifest"], "train")
        rng = np.random.default_rng([SEED, 2])
        references, shapes, motions, rows = [], [], [], []
        for i in rng.permutation(len(train)):
            path = Path(train[i].path)
            gid = geom / path.with_suffix(".npz")
            if not gid.is_file():
                continue
            g = load_geometry(gid)
            src = Path(data["root"]) / path
            x = source_image_to_canvas(Image.open(src).convert("RGB"), g)
            five = source_to_canvas_points(g.five_points, g)
            points = source_to_canvas_points(g.landmarks[:, :2], g)
            index = int(rng.integers(64))
            proxy = proxies[index]
            y = warp(proxy["rgb"], eye_map(proxy["eyes"], five), 256, cv2.BORDER_REPLICATE)
            row = dict(path=str(path), proxy=index, source=digest(src), geometry=digest(gid))
            rows.append(row)
            try:
                a, _ = self.risk_features(x, five)
                b, _ = self.risk_features(y, five)
            except ValueError as exc:
                row["failure"] = str(exc)
                continue
            references.append([u @ v for u, v in zip(a, b, strict=True)])
            motions.append(lp.encode(x, lp.crop(points)[0])["exp"][0].cpu().numpy())
            shapes.append(signals(points))
            if len(references) == 512:
                break
        if len(references) != 512:
            raise ValueError("Insufficient independent calibration pairs")
        refs = np.array(references)
        scales = np.std(shapes, axis=0)
        bound = 0.5 * np.std(motions, axis=0)
        if not all(np.isfinite(v).all() for v in (refs, scales, bound)) or np.any(scales <= 0):
            raise ValueError("Invalid reference statistics")
        with output.open("xb") as f:
            np.savez_compressed(f, references=refs, scales=scales, bound=bound, views=VIEWS)
        return dict(
            pairs=rows,
            views=VIEWS,
            thresholds=np.quantile(refs, 0.99, axis=0).tolist(),
            sha256=digest(output),
            au=self.au.metadata,
        )

    def restore(self, path, sha):
        check(path, sha)
        with np.load(path) as d:
            self.references = d["references"]
            self.scales = d["scales"]
            self.bound = torch.from_numpy(d["bound"]).cuda()
        self.thresholds = np.quantile(self.references, 0.99, axis=0)

    def measure(self, img, five, box, points):
        features, g = self.risk_features(img, five)
        a, b, c, d = box
        batch = self.pre(images=Image.fromarray(img[b:d, a:c]), return_tensors="pt")
        prob = self.vit(batch.pixel_values.cuda()).logits.softmax(1)[0].cpu().numpy().astype(float)
        quad = torch.from_numpy(libreface_alignment_quad(points)[None]).cuda()
        au = self.au(pixels([img]), quad)[0].cpu().numpy()
        return features, prob, au, signals(g.landmarks[:, :2])

    def score(self, x, y):
        cos = np.array([u @ v for u, v in zip(x[0], y[0], strict=True)])
        mean = (x[1] + y[1]) / 2
        js = 0.5 * (rel_entr(x[1], mean) + rel_entr(y[1], mean)).sum()
        au = np.abs(x[2] - y[2])
        delta = np.abs(x[3] - y[3]) / self.scales
        errors = np.array(
            [
                js,
                (au[:5].mean() + au[5:].mean()) / 2,
                (delta[:2].mean() + delta[2:4].mean() + delta[4] + delta[5]) / 4,
            ]
        )
        if not np.isfinite(np.r_[cos, errors]).all():
            raise ValueError("Nonfinite selector evidence")
        return dict(
            valid=True,
            passed=bool((cos < self.thresholds).all()),
            risk=float((self.references <= cos).mean(0).max()),
            cosine=cos.tolist(),
            errors=errors.tolist(),
            landmarks=y[3].tolist(),
            au_mae=float(au.mean()),
        )

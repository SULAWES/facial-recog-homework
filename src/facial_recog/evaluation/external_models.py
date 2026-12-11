"""Frozen FER inference on RGB frames and caller-supplied locked face boxes."""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.transforms import clahe_gray
from facial_recog.models.fer import build_fer_model

CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
ALIASES = {"anger": "angry", "happiness": "happy", "sadness": "sad"}
AUS = tuple(
    f"AU{i:02d}" for i in (1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 20, 23, 24, 25, 26, 28, 43)
)
Face = tuple[np.ndarray, tuple[int, int, int, int]]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(probabilities, names, count):
    names = [ALIASES.get(n.lower(), n.lower()) for n in names]
    if len(names) != 7 or set(names) != set(CLASSES):
        raise ValueError(f"Invalid expression order {names}")
    p = np.asarray(probabilities)
    if (
        p.shape != (count, 7)
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0)
    ):
        raise ValueError("Invalid seven-class probability batch")
    return p[:, [names.index(n) for n in CLASSES]]


def crops(batch):
    return [rgb[y1:y2, x1:x2] for rgb, (x1, y1, x2, y2) in batch]


class Evaluator(Protocol):
    def predict(self, batch: Sequence[Face]) -> dict[str, np.ndarray]: ...


class Internal:
    def __init__(self, spec, device):
        cfg = load_runtime_config(spec["config"], "fer")
        self.size = tuple(cfg["model"]["input_size"])
        self.pre = cfg["preprocessing"]
        self.device = device
        self.model = build_fer_model(cfg["model"])
        state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def predict(self, batch):
        images = [
            clahe_gray(
                img,
                size=self.size,
                clip_limit=self.pre["clahe_clip_limit"],
                tile_grid_size=tuple(self.pre["clahe_tile_grid_size"]),
            )
            for img in crops(batch)
        ]
        # Match JointImageDataset and FER2013Dataset bit-for-bit before the device transfer.
        x = torch.from_numpy(np.stack(images)[:, None]).float().div_(127.5).sub_(1)
        x = x.to(self.device)
        p = (self.model(x).softmax(1) + self.model(x.flip((3,))).softmax(1)) * 0.5
        return {"fer": canonical(p.cpu().numpy(), CLASSES, len(batch))}


class EmotiEff:
    def __init__(self, spec, device):
        from emotiefflib import facial_analysis as official

        # The upstream loader otherwise downloads from mutable main into the home directory.
        with patch.object(official, "get_model_path_torch", return_value=spec["checkpoint"]):
            self.engine = official.EmotiEffLibRecognizerTorch("enet_b2_7", device)
        self.engine.model.requires_grad_(False)
        self.names = list(self.engine.idx_to_emotion_class.values())

    @torch.inference_mode()
    def predict(self, batch):
        _, p = self.engine.predict_emotions(crops(batch), logits=False)
        return {"fer": canonical(p, self.names, len(batch))}


class Poster:
    # Mao et al., Appendix Fig. 7(b), AffectNet-7 axes; audited against labelled Train probes.
    names = ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger")

    def __init__(self, spec, device):
        from poster_v2.PosterV2_7cls import pyramid_trans_expr2
        from poster_v2.recorders import RecorderMeter, RecorderMeter1

        for key in ("ir50", "landmarks"):
            if digest(spec[key]) != spec[key + "_sha256"]:
                raise ValueError(f"Wrong POSTER auxiliary weights: {key}")
        self.model = pyramid_trans_expr2(
            img_size=224, num_classes=7, ir50_path=spec["ir50"], landmark_path=spec["landmarks"]
        )
        # The verified official file pickles both meters under its training entry point.
        with (
            patch.object(sys.modules["__main__"], "RecorderMeter", RecorderMeter, create=True),
            patch.object(sys.modules["__main__"], "RecorderMeter1", RecorderMeter1, create=True),
        ):
            state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
        weights = {k.removeprefix("module."): v for k, v in state["state_dict"].items()}
        if weights.keys() != self.model.state_dict().keys():
            raise ValueError("POSTER head/backbone state is incomplete")
        self.model.load_state_dict(weights, strict=True)
        self.device = device
        self.model.to(device).eval().requires_grad_(False)
        self.preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    @torch.inference_mode()
    def predict(self, batch):
        x = torch.stack([self.preprocess(Image.fromarray(img)) for img in crops(batch)])
        return {
            "fer": canonical(
                self.model(x.to(self.device)).softmax(1).cpu().numpy(), self.names, len(batch)
            )
        }


class PyFeat:
    def __init__(self, spec, device):
        from feat.multitask.inference import MultitaskModel

        self.engine = MultitaskModel(weights_path=spec["checkpoint"], device=device, amp=False)
        self.engine.model.requires_grad_(False)
        self.device = device

    def chips(self, batch):
        from feat.utils.image_operations import extract_face_square_pad_torch

        frames = torch.from_numpy(np.stack([f for f, _ in batch])).permute(0, 3, 1, 2)
        boxes = torch.tensor([box for _, box in batch], device=self.device)
        chips, _ = extract_face_square_pad_torch(frames.to(self.device).float().div_(255), boxes)
        return chips

    @torch.inference_mode()
    def predict(self, batch):
        out = self.engine(self.chips(batch))
        p = canonical(out.emotion, out.emotion_names, len(batch))
        va = np.column_stack((out.valence, out.arousal))
        if (
            tuple(out.au_names) != AUS
            or out.au.shape != (len(batch), len(AUS))
            or not np.isfinite(out.au).all()
            or np.any((out.au < 0) | (out.au > 1))
            or va.shape != (len(batch), 2)
            or not np.isfinite(va).all()
            or np.any(np.abs(va) > 1)
        ):
            raise ValueError("Invalid Py-Feat AU/V-A output")
        return {"fer": p, "au": out.au, "va": va}


def build_evaluator(name, spec, device="cuda") -> Evaluator:
    if digest(spec["checkpoint"]) != spec["sha256"]:
        raise ValueError(f"Wrong checkpoint for {name}")
    constructors = {
        "scratch": Internal,
        "pretrained": Internal,
        "emotieff": EmotiEff,
        "pyfeat": PyFeat,
        "poster": Poster,
    }
    return constructors[name](spec, device)

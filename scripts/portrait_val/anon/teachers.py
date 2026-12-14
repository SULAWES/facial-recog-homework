"""Frozen training signals. No formal evaluator is imported here."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import AuxiliaryFaceEncoder

from ..protocol import ASSETS, LOCK, check, read


def crop_box(image, box, size=224):
    """Half-open canvas boxes, pixel-centred sampling with 2x supersampling."""
    x0, y0, x1, y1 = box.float().unbind(-1)
    unit = (torch.arange(2 * size, device=image.device) + 0.5) / (2 * size)
    x = x0[:, None] + (x1 - x0)[:, None] * unit
    y = y0[:, None] + (y1 - y0)[:, None] * unit
    grid = torch.stack(torch.broadcast_tensors(x[:, None, :], y[:, :, None]), -1)
    grid = grid * (2 / 256) - 1
    large = F.grid_sample(image, grid, padding_mode="border", align_corners=False)
    return F.interpolate(large, size, mode="bilinear", align_corners=False, antialias=True)


def vit_teacher():
    from transformers import ViTForImageClassification

    base = ASSETS / "validated"
    for file, sha in read(LOCK)["files"].items():
        if file.startswith("vit/"):
            check(base / file, sha)
    m = ViTForImageClassification.from_pretrained(base / "vit", local_files_only=True)
    if m.config.num_labels != 7 or m.config.id2label[4] != "neutral":
        raise ValueError("Unexpected class order")
    return m.eval().requires_grad_(False).cuda()


def logits(vit, image, box):
    x = crop_box(image.float(), box)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return vit(pixel_values=2 * x - 1).logits.float()


class Teachers(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = vit_teacher()
        spec = load_runtime_config("configs/anonymizer/cgan_alpha_v6_contour_decay.yaml", "cgan")[
            "aux_au"
        ]
        self.au = LibreFaceAUTeacher(spec["checkpoint"], spec["checkpoint_sha256"])
        for file, sha in read(LOCK)["files"].items():
            if Path(file).name.endswith("casia-webface.pt"):
                check(file, sha)
        self.identity = AuxiliaryFaceEncoder()
        self.requires_grad_(False).eval().cuda()

    def forward(self, image, batch, identity=True):
        values = dict(
            logits=logits(self.vit, image, batch["box"]), au=self.au(image, batch["quad"])
        )
        if identity:
            values["id"] = self.identity(image, batch["theta"])
        return values

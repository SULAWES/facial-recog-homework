"""E0 uses the inverse 256 crop followed by the existing D+ rim and compositor."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from facial_recog.preprocessing.face_geometry import load_geometry

from ..anon import cache, fusion, rim
from ..protocol import GEOM
from . import model


def project(data, matrix):
    """Same 2x canvas supersampling as D+ with a 256, not 512 pixel, input."""
    n, channels, h, w = data.shape
    if n != 1 or (h, w) != (256, 256) or matrix.shape != (2, 3):
        raise ValueError("Expected one native E0 crop")
    transform = torch.as_tensor(matrix, device=data.device, dtype=torch.float32)
    linear = transform[:, :2]
    offset = transform[:, 2:] + 127.5 * linear.sum(1, keepdim=True) - 127.5
    theta = torch.cat([linear, offset / 128], dim=1).unsqueeze(0)
    grid = F.affine_grid(theta, (1, channels, 512, 512), align_corners=False)
    image = F.grid_sample(data, grid, padding_mode="border", align_corners=False)
    return F.interpolate(image, 256, mode="bilinear", align_corners=False, antialias=True)


def bounds(matrix):
    y, x = np.indices((256, 256))
    coords = matrix @ np.stack((x, y, np.ones_like(x))).reshape(3, -1)
    return ((coords.min(0) >= 0) & (coords.max(0) <= 255)).reshape(256, 256)


def support(row):
    with Image.open(row["support"]["png"]) as im:
        return np.array(im)


def sample(row, rgb, points):
    g = load_geometry(GEOM / Path(row["input"]).with_suffix(".npz"))
    return dict(
        src=rgb, points=points, five=np.asarray(row["five"], np.float32), inner=g.inner_face_mask
    )


def check_mask(sample, source_labels, mask):
    """Verify that the original parser still yields the exact allowed region, pre-swap."""
    src = sample["src"]
    fixed, _ = cache.mask((sample, src, np.stack([source_labels, source_labels])))
    np.testing.assert_array_equal(rim.support(sample, source_labels, fixed["alpha"]), mask)


@torch.inference_mode()
def finish(row, sample, values, matrix, parser):
    native = model.as_rgb(values["output"])
    # Project colour and the network mask on an identical pixel-centre grid.
    channels = np.concatenate([native, values["mask"][0].transpose(1, 2, 0)], axis=2)
    projected = project(torch.from_numpy(channels).permute(2, 0, 1)[None].cuda(), matrix)
    layer = projected[:, :3]
    alpha_native = projected[0, 3].cpu().numpy().clip(0, 1)
    image = fusion.quantize(layer)[0]
    labels = parser(sample["src"], image)
    valid = bounds(matrix)
    # Out-of-crop values are not donor detail. The same D+ skin padding handles gaps.
    labels[1, ~valid] = 0
    fixed, stats = cache.mask((sample, image, labels))
    matte, detail = rim.edges(sample, labels, fixed)
    alpha = matte["alpha"]
    np.testing.assert_array_equal(alpha, support(row))
    if np.any(matte["mix"][~valid]):
        raise ValueError("Invalid warp border given foreground weight")
    result = fusion.quantize(rim.blend(layer, cache.stack([matte])))[0]
    src = sample["src"]
    np.testing.assert_array_equal(src[alpha == 0], result[alpha == 0])
    if np.array_equal(src, result):
        raise ValueError("No edited pixels")
    # A direct-detail footprint, not the total transfer through padding and filtering.
    direct = alpha_native * (alpha / 255) * (matte["mix"] / 255)
    if not np.isfinite(direct).all() or not np.any(direct > 0):
        raise ValueError("Empty effective support")
    active = alpha > 0
    stats.update(
        **detail,
        outside=int((~active).sum()),
        opaque=int((alpha == 255).sum()),
        clipped_samples=int((active & ~valid).sum()),
        changed=int((src != result).any(2).sum()),
        direct_sum=float(direct.sum()),
        interior_native=float(alpha_native[alpha == 255].mean()),
        valid_sum=int(valid.sum()),
        alpha_sum=float(alpha.sum() / 255),
    )
    images = dict(
        projected=image,
        alpha=alpha,
        valid=valid.astype(np.uint8) * 255,
        projected_mask=model.byte_image(alpha_native),
        mix=matte["mix"],
        direct_detail=model.byte_image(direct),
        final=result,
    )
    return images, stats

"""One-pass, canvas-space compositing. The only learned operation is face parsing."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F
from torchvision.models import resnet18

from facial_recog.preprocessing.face_geometry import (
    BROW_CONTOURS,
    EYE_CONTOURS,
    MOUTH_CONTOURS,
)

from .protocol import check

WEIGHT = Path("/root/autodl-tmp/geoanon/adapter/third_party/79999_iter.pth")
SHA = "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"
FACE = [1, 2, 3, 4, 5, 10, 11, 12, 13]  # CelebAMask-HQ, exclude hair/accessories/ears


class FaceParser:
    """Standalone BiSeNet inference from the frozen state dict, without auxiliary heads."""

    def __init__(self):
        check(WEIGHT, SHA)
        state = torch.load(WEIGHT, weights_only=True, map_location="cpu")
        trunk = resnet18(weights=None)
        trunk.fc = torch.nn.Identity()
        prefix = "cp.resnet."
        trunk.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        )
        self.trunk = trunk.eval().requires_grad_(False).cuda()
        self.weights = {k: v.cuda() for k, v in state.items() if not k.startswith(prefix)}

    @torch.inference_mode()
    def __call__(self, source, portrait):
        s = self.weights

        def conv(x, key):
            weight = s[key + ".weight"]
            return F.conv2d(x, weight, padding=weight.shape[-1] // 2)

        def bn(x, key):
            return F.batch_norm(
                x, *(s[key + "." + n] for n in ("running_mean", "running_var", "weight", "bias"))
            )

        def block(x, key):
            return F.relu(bn(conv(x, key + ".conv"), key + ".bn"))

        x = torch.from_numpy(np.stack([source, portrait])).cuda().permute(0, 3, 1, 2).float()
        x = F.interpolate(x / 255, 512, mode="bilinear", align_corners=False)
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        t = self.trunk
        f8 = t.layer2(t.layer1(t.maxpool(t.relu(t.bn1(t.conv1(x))))))
        f16 = t.layer3(f8)
        f32 = t.layer4(f16)
        context = block(F.adaptive_avg_pool2d(f32, 1), "cp.conv_avg")
        for scale, features in (("32", f32), ("16", f16)):
            key = "cp.arm" + scale
            local = block(features, key + ".conv")
            attn = conv(F.adaptive_avg_pool2d(local, 1), key + ".conv_atten")
            refined = context + local * bn(attn, key + ".bn_atten").sigmoid()
            context = block(F.interpolate(refined, scale_factor=2), "cp.conv_head" + scale)
        fused = block(torch.cat([f8, context], dim=1), "ffm.convblk")
        gate = F.relu(conv(F.adaptive_avg_pool2d(fused, 1), "ffm.conv1"))
        fused = fused * (1 + conv(gate, "ffm.conv2").sigmoid())
        logits = conv(block(fused, "conv_out.conv"), "conv_out.conv_out")
        out = F.interpolate(logits, 256, mode="bilinear", align_corners=True)
        return out.argmax(1).cpu().numpy()


def features(points, span, source):
    """Replace eyes and mouth unconditionally. Clip brow extensions at opaque occluders."""

    def regions(groups):
        mask = np.zeros((256, 256), np.uint8)
        for lines in groups:
            hull = cv2.convexHull(np.rint(points[np.concatenate(lines)]).astype(np.int32))
            cv2.fillConvexPoly(mask, hull, 1)
        return distance_transform_edt(mask == 0) <= max(1.0, 0.02 * span)

    mandatory = regions((EYE_CONTOURS[:2], EYE_CONTOURS[2:], MOUTH_CONTOURS))
    other = regions((BROW_CONTOURS[:2], BROW_CONTOURS[2:], ((168, 98, 2, 327, 1),)))
    return mandatory | (other & np.isin(source, FACE))


def smooth(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def skin_shift(src, face, common):
    """Robust shared-skin offset, attenuated at black and white."""
    valid = common & (src.min(2) > 8) & (face.min(2) > 8)
    valid &= (src.max(2) < 248) & (face.max(2) < 248)
    diff = np.zeros(3)
    if valid.sum() >= 64:
        diff = np.median(src[valid].astype(float) - face[valid], axis=0)
    luma = diff @ [0.299, 0.587, 0.114]
    shift = np.clip(0.8 * luma, -22, 22) + np.clip(0.75 * (diff - luma), -8, 8)
    return shift, int(valid.sum())


def composite(src, face, inner, points, five, labels):
    """All arrays already share the original 256 canvas. Never warp the portrait again."""
    if any(v.shape != (256, 256, 3) or v.dtype != np.uint8 for v in (src, face)):
        raise ValueError("Expected RGB uint8 canvases")
    if inner.shape != (256, 256) or labels.shape != (2, 256, 256):
        raise ValueError("Canvas mismatch")
    span = np.linalg.norm(five[0] - five[1])
    if not np.isfinite(points).all() or not np.isfinite(span) or span < 2 or not inner.any():
        raise ValueError("Invalid geometry")
    source, donor = labels
    core = features(points, span, source)
    glasses = source == 6
    visible = (np.isin(source, FACE) | glasses) & (inner >= 128)
    allowed = np.isin(donor, FACE)
    skin = (donor == 1) & allowed
    if not skin.any() or not visible.any() or not core.any():
        raise ValueError("Empty face parsing or geometry")
    width = np.clip(0.115 * span, 5, 13)
    # Extend only clean donor skin across uncovered slivers. Never sample its hair or scene.
    inside = distance_transform_edt(allowed)
    safe = skin & (inside > 2)
    if not safe.any():
        safe = skin
    nearest = distance_transform_edt(~safe, return_distances=False, return_indices=True)
    pad = cv2.GaussianBlur(face[tuple(nearest)].astype(np.float32), (0, 0), 2.5)
    mix = smooth((inside - 0.5) / 2.5)[..., None]
    layer = mix * face + (1 - mix) * pad
    shift, n = skin_shift(src, face, visible & (source == 1) & safe & ~core)
    u = layer / 255
    layer += 4 * u * (1 - u) * shift
    # Fade inward at scene boundaries and where the donor face ends. Core wins over both.
    edge = smooth((distance_transform_edt(visible) - 0.5) / width)
    donor_edge = smooth((inside - distance_transform_edt(~allowed) + width) / (1.4 * width))
    opaque = 1 - smooth(distance_transform_edt(~core) / (0.6 * width))
    # Class 6 includes the entire transparent lens. Keep its rim, not its contents.
    rim = glasses * (1 - smooth((distance_transform_edt(glasses) - 0.027 * span) / 2))
    opacity = np.maximum(edge * donor_edge, opaque) * (1 - rim)
    opacity[~visible] = 0
    opacity = cv2.GaussianBlur(opacity, (0, 0), 1.0)
    opacity[~visible] = 0
    opacity[core] = 1
    alpha = np.rint(255 * opacity).astype(np.uint8)
    w = alpha[..., None].astype(np.float32) / 255
    rgb = np.rint(src * (1 - w) + layer * w).clip(0, 255).astype(np.uint8)
    outside = alpha == 0
    if not (alpha[core] == 255).all() or not np.array_equal(rgb[outside], src[outside]):
        raise ValueError("Feature leak or external pixel change")
    if not np.isfinite(layer).all() or layer.min() < -1e-4 or layer.max() > 255.0001:
        raise ValueError("Color range error")
    audit = dict(
        shift=shift.tolist(),
        skin=n,
        core=int(core.sum()),
        opaque=int((alpha == 255).sum()),
        changed=int((alpha > 0).sum()),
        outside=int(outside.sum()),
        black=int(((rgb.max(2) == 0) & ~outside & (src.max(2) > 0)).sum()),
        coverage=float(w[visible].mean()),
        donor_fill=int((~allowed & ~outside).sum()),
    )
    return rgb, alpha, audit

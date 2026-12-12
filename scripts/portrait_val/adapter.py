"""LivePortrait single-image absolute drive, without video, retargeting or native paste-back."""

import hashlib
import sys

import cv2
import numpy as np
import torch
import yaml

from .protocol import ASSETS, LOCK, check, digest, read

# MediaPipe -> anatomical 68-point order for the upstream roll-normalized crop.
LM68 = [
    127,
    234,
    93,
    132,
    58,
    172,
    136,
    150,
    152,
    379,
    365,
    397,
    288,
    361,
    323,
    454,
    356,
    70,
    63,
    105,
    66,
    107,
    336,
    296,
    334,
    293,
    300,
    168,
    6,
    197,
    195,
    98,
    97,
    2,
    326,
    327,
    33,
    160,
    158,
    133,
    153,
    144,
    362,
    385,
    387,
    263,
    373,
    380,
    61,
    40,
    37,
    0,
    267,
    270,
    291,
    321,
    314,
    17,
    84,
    91,
    78,
    81,
    13,
    311,
    308,
    402,
    14,
    178,
]


def motion_mask():
    p = torch.zeros(21, 3, dtype=torch.bool)
    p[[1, 2, 6, *range(11, 21)]] = True
    p[3:5, 1] = True
    p[[5, 8], 2] = True
    p[9, 1:] = True
    return p


def corrected(initial, target, observed, bound):
    delta = torch.where(motion_mask().to(initial.device), 0.5 * (target - observed), 0.0)
    return initial + torch.clamp(delta, -bound, bound)


def eye_map(source, destination):
    """Forward positive-determinant similarity from rendered eyes to the locked canvas."""
    a, b = np.asarray(source[:2], float), np.asarray(destination[:2], float)
    u, v = a[1] - a[0], b[1] - b[0]
    if min(u @ u, v @ v) < 4:
        raise ValueError("Degenerate eye span")
    x, y = (u @ v) / (u @ u), (u[0] * v[1] - u[1] * v[0]) / (u @ u)
    rot = np.array([[x, -y], [y, x]])
    return np.column_stack((rot, b.mean(0) - rot @ a.mean(0)))


def warp(rgb, matrix, n, border=cv2.BORDER_CONSTANT):
    scale = np.linalg.norm(matrix[0, :2])
    if scale < 1:
        sigma = 0.5 * np.sqrt(1 / scale**2 - 1)
        rgb = cv2.GaussianBlur(rgb, (0, 0), max(sigma, 0.01))
    return cv2.warpAffine(rgb, matrix[:2], (n, n), flags=cv2.INTER_LINEAR, borderMode=border)


def place(render, inverse, proxy):
    """Restore the decoded patch to the proxy only. Self uses no photo background."""
    if render.shape != (512, 512, 3) or proxy.shape[0] != proxy.shape[1]:
        raise ValueError("Expected square proxy and 512 decoder")
    size = len(proxy)
    field = warp(render, inverse, size, cv2.BORDER_REPLICATE)
    distance = np.minimum(np.arange(512), np.arange(512)[::-1])
    alpha = np.clip(np.minimum.outer(distance, distance).astype(np.float32) / 40, 0, 1)
    weight = warp(alpha, inverse, size)[..., None]
    return (weight * field + (1 - weight) * proxy).round().clip(0, 255).astype(np.uint8)


def verify_weights():
    info = read(LOCK)
    code = ASSETS / "upstream"
    files = [
        *code.glob("src/modules/*.py"),
        code / "src/utils/camera.py",
        code / "src/utils/crop.py",
        code / "src/config/models.yaml",
    ]
    data = "".join(f"{digest(p)}  {p.relative_to(code)}\n" for p in sorted(files))
    if hashlib.sha256(data.encode()).hexdigest() != info["upstream_sha256"]:
        raise ValueError("LivePortrait code/config mismatch")
    for path, sha in info["files"].items():
        check(ASSETS / "validated" / path, sha)
    return code


class LivePortrait:
    def __init__(self):
        root = verify_weights()
        sys.path.insert(0, str(root))
        from src.modules.appearance_feature_extractor import AppearanceFeatureExtractor
        from src.modules.motion_extractor import MotionExtractor
        from src.modules.spade_generator import SPADEDecoder
        from src.modules.warping_network import WarpingNetwork
        from src.utils.camera import get_rotation_matrix, headpose_pred_to_degree
        from src.utils.crop import _estimate_similar_transform_from_pts

        self.native = _estimate_similar_transform_from_pts
        self.rotation = get_rotation_matrix
        self.degrees = headpose_pred_to_degree
        params = yaml.safe_load((root / "src/config/models.yaml").read_text())["model_params"]

        def load(name, cls):
            module = cls(**params[name + "_params"])
            state = torch.load(
                ASSETS / "validated" / (name + ".pth"), map_location="cpu", weights_only=True
            )
            module.load_state_dict(state, strict=True)
            return module.cuda().eval().requires_grad_(False)

        self.appearance = load("appearance_feature_extractor", AppearanceFeatureExtractor)
        self.motion = load("motion_extractor", MotionExtractor)
        self.warper = load("warping_module", WarpingNetwork)
        self.decoder = load("spade_generator", SPADEDecoder)

    def crop(self, points):
        return self.native(
            points[LM68, :2].astype(np.float32),
            dsize=512,
            scale=2.3,
            vy_ratio=-0.125,
            flag_do_rot=True,
        )

    def encode(self, rgb, matrix, appearance=False):
        crop = warp(rgb, matrix, 512)
        small = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        batch = torch.from_numpy(small).cuda().permute(2, 0, 1)[None].float() / 255
        m = self.motion(batch)
        angles = [self.degrees(m[key]) for key in ("pitch", "yaw", "roll")]
        t = m["t"].reshape(1, 1, 3).clone()
        t[..., 2] = 0
        result = dict(
            kp=m["kp"].view(1, 21, 3),
            exp=m["exp"].view(1, 21, 3),
            t=t,
            rotation=self.rotation(*angles),
            scale=m["scale"].view(1, 1, 1),
        )
        if appearance:
            result["features"] = self.appearance(batch)
        return result

    def render(self, proxy, driver, exp):
        scale = proxy["scale"]
        source = scale * (proxy["kp"] @ proxy["rotation"] + proxy["exp"]) + proxy["t"]
        target = scale * (proxy["kp"] @ driver["rotation"] + exp) + driver["t"]
        features = self.warper(proxy["features"], kp_source=source, kp_driving=target)["out"]
        rgb = self.decoder(feature=features)[0].permute(1, 2, 0)
        if not torch.isfinite(rgb).all():
            raise ValueError("Nonfinite decoder output")
        return (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()

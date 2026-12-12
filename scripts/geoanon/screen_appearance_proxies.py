"""Screen new StyleGAN2 seeds for neutral closed-mouth proxies before a paired replay."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from diagnose_expression import CONFIG, REPORT
from inspect_expression import MP, measures
from PIL import Image, ImageDraw

from facial_recog.cli.generate_geoanon import asset_version, digest, save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.geoanon import frozen
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
)

OUTPUT = REPORT / "row1_appearance"


@torch.inference_mode()
def screen(output, start, stop):
    cfg = load_runtime_config(CONFIG, "geoanon")
    assets = Path(cfg["asset_root"])
    version = asset_version(cfg)
    sys.path.insert(0, str(assets / "stylegan2-ada-pytorch"))
    import legacy

    with (assets / "ffhq.pkl").open("rb") as f:
        gen = frozen(legacy.load_network_pkl(f)["G_ema"])
    folder = output / f"candidates_{start}_{stop}"
    folder.mkdir(exist_ok=False, parents=True)
    records, accepted = [], []
    det_cfg = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    with MediaPipeFaceLandmarker(det_cfg["model_asset"]) as detector:
        for seed in range(start, stop):
            z = torch.from_numpy(np.random.RandomState(seed).randn(1, gen.z_dim)).cuda()
            x = gen(z, None, truncation_psi=0.7, noise_mode="const", force_fp32=True)[0]
            rgb = (x.permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).byte().cpu().numpy()
            lm = detector.detect(rgb)
            record = dict(seed=seed, accepted=False)
            records.append(record)
            if lm is None:
                record["reason"] = "no_face"
                continue
            g = geometry_from_landmarks(lm, (rgb.shape[1], rgb.shape[0]))
            m = measures(g.landmarks[:, :2], MP)
            record.update(lip_gap=m["lip_gap"], corner_lift=m["corner_lift"])
            if abs(m["lip_gap"]) > 0.025 or abs(m["corner_lift"]) > 0.09:
                record["reason"] = "mouth_geometry"
                continue
            image = Image.fromarray(rgb)
            file = folder / f"{seed}.png"
            image.save(file)
            record.update(accepted=True, image_sha256=digest(file))
            accepted.append((seed, image.resize((134, 134), Image.Resampling.LANCZOS)))
    if accepted:
        sheet = Image.new("RGB", (134 * 8, 153 * ((len(accepted) + 7) // 8)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (seed, thumb) in enumerate(accepted):
            x, y = 134 * (i % 8), 153 * (i // 8)
            sheet.paste(thumb, (x, y))
            draw.text((x + 4, y + 135), str(seed), fill="black")
        sheet.save(folder / "candidates.jpg", quality=92)
    save_json(folder / "screen.json", dict(assets=version, items=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--start", type=int, default=74)
    p.add_argument("--stop", type=int, default=138)
    args = p.parse_args()
    screen(args.output, args.start, args.stop)

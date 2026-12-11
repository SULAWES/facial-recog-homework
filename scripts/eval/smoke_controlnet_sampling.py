"""Validate sampling ablations at batch 8 without altering the existing Val baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from facial_recog.cli.generate_controlnet import generate
from facial_recog.core.utils import write_json

VARIANTS = ("negative", "prompt_negative", "cfg2", "cfg4p5", "end0p75", "align_color")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    code = Path(__file__).resolve().parents[2]
    destination = root / "outputs/smoke/controlnet_sampling"
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(8)
    rows = []
    for name in ("baseline", *VARIANTS):
        config = ("controlnet_v1" if name == "baseline" else "controlnet_sampling_" + name)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        manifests = generate(argparse.Namespace(
            project_root=str(root), config=str(code / "configs/anonymizer" / (config + ".yaml")),
            checkpoint="checkpoints/anonymizer/controlnet_v1/best", input=None, manifest=None,
            geometry_root="data/processed/pins/geometry", split="val", missing_geometry="skip",
            output=str(destination / name), strengths=[.8], conditioning_scale=None,
            batch_size=8, workers=8, limit=8, device="cuda", overwrite=False,
        ))
        different = 0
        for item in manifests[0]["items"]:
            path = Path(item["input"]).with_suffix(".png")
            with Image.open(destination / name / "controlnet_strength0p8" / path) as image:
                actual = np.asarray(image)
            with Image.open(root / "outputs/val/anonymized/controlnet_v1/controlnet_strength0p8"
                            / path) as image:
                baseline = np.asarray(image)
            different += int(not np.array_equal(actual, baseline))
        if (name == "baseline" and different != 0) or (name != "baseline" and different == 0):
            raise ValueError(f"Unexpected image change count: {name} {different}")
        rows.append(dict(variant=name, images=8, changed_images=different,
                         allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                         reserved_gib=torch.cuda.max_memory_reserved()/1024**3))
    report = dict(status="passed", samples=8, batch_size=8, strength=.8,
                  baseline_pixel_identical=True, variants=rows)
    write_json(destination / "verification.json", report)
    print("CONTROLNET_SAMPLING_SMOKE_OK", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

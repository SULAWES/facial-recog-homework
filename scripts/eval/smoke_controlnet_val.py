"""Exercise the native ControlNet/AU/joint/FID paths at their formal batch sizes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from facial_recog.cli import eval_au, eval_joint, eval_quality, generate_controlnet
from facial_recog.core.utils import write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output", default="outputs/smoke/controlnet_val_v1")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    code_root = Path(__file__).resolve().parents[2]
    destination = root / args.output
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    torch.set_num_threads(8)
    stages = {}

    def measure(label, function):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        result = function()
        stages[label] = dict(allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                             reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
        return result

    measure("generation_batch8", lambda: generate_controlnet.generate(argparse.Namespace(
        project_root=str(root), config="configs/anonymizer/controlnet_v1.yaml",
        checkpoint="checkpoints/anonymizer/controlnet_v1/best", input=None, manifest=None,
        geometry_root="data/processed/pins/geometry", split="val", missing_geometry="skip",
        output=str(destination / "images"), strengths=[0, .75, 1], conditioning_scale=None,
        batch_size=8, workers=8, limit=288, device="cuda", overwrite=False,
    )))
    config = yaml.safe_load((code_root / "configs/eval/joint_controlnet_val_baseline.yaml")
                            .read_text())
    config["anonymized"] = dict(root=str(destination / "images"), runs=[
        "controlnet_strength0", "controlnet_strength0p75", "controlnet_strength1"])
    config["output"] = {kind: str(destination / ("joint." + extension))
                        for kind, extension in (("report", "json"), ("table", "csv"),
                                                 ("plot", "png"))}
    config_path = destination / "joint.yaml"
    config_path.write_text(yaml.safe_dump(config))
    joint = measure("joint_batch256", lambda: eval_joint.evaluate(argparse.Namespace(
        project_root=str(root), config=str(config_path), limit=288, device="cuda",
        predictions=str(destination / "joint.npz"))))
    au = measure("au_batch96", lambda: eval_au.evaluate(argparse.Namespace(
        project_root=str(root), config=str(config_path), limit=288, device="cuda",
        teacher_config="configs/anonymizer/cgan_alpha_v6_contour_decay.yaml",
        output=str(destination / "au.json"), batch_size=96, workers=8,
        reference_report="outputs/reports/val/cgan_paired/pins_au_comparison.json",
        reference_arrays="outputs/reports/val/cgan_paired/paired_predictions.npz")))
    from cleanfid import fid

    def fid_features():
        model = fid.build_feature_extractor("clean", torch.device("cuda"),
                                             use_dataparallel=False)
        mean, covariance = eval_quality._fid_folder_statistics(
            destination / "images/controlnet_strength1", model, device=torch.device("cuda"),
            batch_size=64, workers=8, mode="clean")
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("Nonfinite FID features")
    measure("fid_batch64", fid_features)
    dataset = AnonymizationDataset(root / config["data"]["original_root"],
                                   root / config["data"]["manifest"], "val",
                                   geometry_root=root / config["data"]["geometry_root"],
                                   missing_geometry="skip", augment=False,
                                   horizontal_flip_probability=0, limit=288)
    for sample in dataset:
        with Image.open(destination / "images/controlnet_strength0" /
                        Path(sample["path"]).with_suffix(".png")) as image:
            expected = sample["image"].mul(255).round().byte().permute(1, 2, 0).numpy()
            if not np.array_equal(expected, np.asarray(image)):
                raise ValueError("Original bypass pixels changed")
    # Match the existing cGAN protocol: CPU-normalized source versus GPU-normalized PNG.
    # Pixel-identical images can have a small FP32 normalization/inference noise floor.
    zero_au_mae = au["runs"]["controlnet_strength0"]["raw_au_mae"]
    if zero_au_mae > 1e-4:
        raise ValueError("Original bypass AU exceeds the numerical noise tolerance")
    report = dict(status="passed", samples=288, strengths=[0, .75, 1], images=864,
                  stages=stages, original_bypass_pixel_identical=True,
                  original_bypass_raw_au_mae=zero_au_mae,
                  au_reference_max_error=au["reference_target_max_abs_error"],
                  calibration=joint["far_calibration"])
    write_json(destination / "verification.json", report)
    print("CONTROLNET_VAL_SMOKE_OK", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

"""Measure frozen LibreFace raw AU consistency on final, reloaded PNGs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from facial_recog.cli.eval_joint import _validate_run
from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.manifest import selected_indices
from facial_recog.models.anonymizer.au import AU_ORDER, LibreFaceAUTeacher


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_reference(paths, target, reference_paths, reference_target, *, tolerance=1e-6):
    if list(paths) != list(reference_paths):
        raise ValueError("AU reference sample paths/order differ")
    if target.shape != reference_target.shape or not np.isfinite(reference_target).all():
        raise ValueError("Invalid AU reference shape/values")
    maximum = float(np.max(np.abs(target - reference_target)))
    if not np.isfinite(target).all() or maximum > tolerance:
        raise ValueError(f"AU reference targets differ: max error={maximum}")
    return maximum


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> dict:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "joint_eval")
    teacher_config = load_runtime_config(project_path(args.teacher_config, root), "cgan")
    output = project_path(args.output, root)
    arrays_path = output.with_suffix(".npz")
    if output.exists() or arrays_path.exists():
        raise FileExistsError(f"AU output already exists: {output}")
    if bool(args.reference_report) != bool(args.reference_arrays):
        raise ValueError("Reference report and arrays must be provided together")
    data = config["data"]
    dataset = AnonymizationDataset(
        project_path(data["original_root"], root),
        project_path(data["manifest"], root),
        data["split"],
        geometry_root=project_path(data["geometry_root"], root),
        canvas_size=tuple(data["canvas_size"]),
        missing_geometry=data["missing_geometry"],
        augment=False,
        horizontal_flip_probability=0,
        include_au_geometry=True,
        limit=args.limit,
    )
    if selection := getattr(args, "selection", None):
        indices = selected_indices(project_path(selection, root), dataset.records)
        dataset.records = [dataset.records[i] for i in indices]
    runs = config["anonymized"]["runs"]
    image_root = project_path(config["anonymized"]["root"], root)
    for run in runs:
        _validate_run(image_root / run, dataset.records,
                      require_exact_subset=args.limit is None,
                      canvas_size=tuple(data["canvas_size"]))
    device = torch.device(args.device)
    aux = teacher_config["aux_au"]
    teacher = LibreFaceAUTeacher(
        project_path(aux["checkpoint"], root), aux["checkpoint_sha256"]
    ).to(device).eval()
    reference = None
    if args.reference_report:
        reference_report = json.loads(project_path(args.reference_report, root).read_text())
        reference_path = project_path(args.reference_arrays, root)
        if reference_report["teacher"] != teacher.metadata:
            raise ValueError("AU teacher protocol differs from reference")
        if reference_report["split"] != data["split"]:
            raise ValueError("AU reference split differs")
        if file_sha256(reference_path) != reference_report["arrays_sha256"]:
            raise ValueError("AU reference arrays hash mismatch")
        with np.load(reference_path, allow_pickle=False) as source:
            reference = (source["paths"].copy(), source["target_au"].copy())
            if selection:
                reference = (reference[0][indices], reference[1][indices])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    paths, targets = [], []
    predictions = {run: [] for run in runs}
    for batch in loader:
        quad = batch["au_quad"].to(device)
        target = teacher(batch["image"].to(device), quad).cpu().numpy()
        targets.append(target)
        batch_paths = list(batch["path"])
        paths.extend(batch_paths)
        for run in runs:
            pixels = []
            for path in batch_paths:
                with Image.open(image_root / run / Path(path).with_suffix(".png")) as saved:
                    if saved.format != "PNG" or saved.size != tuple(data["canvas_size"]):
                        raise ValueError(f"Invalid final PNG: {run}/{path}")
                    pixels.append(torch.from_numpy(np.asarray(saved.convert("RGB")).copy())
                                  .permute(2, 0, 1))
            images = torch.stack(pixels).to(device).float().div_(255)
            prediction = teacher(images, quad).cpu().numpy()
            if not np.isfinite(prediction).all():
                raise ValueError(f"Non-finite AU predictions: {run}")
            predictions[run].append(prediction)
        print(f"AU {len(paths)}/{len(dataset)} runs={len(runs)}", flush=True)
    target = np.concatenate(targets)
    if not np.isfinite(target).all():
        raise ValueError("Non-finite AU targets")
    maximum = None
    if reference is not None:
        maximum = validate_reference(paths, target, reference[0][:len(paths)],
                                     reference[1][:len(paths)])
        if args.limit is None and len(paths) != len(reference[0]):
            raise ValueError("AU reference sample count differs")
    arrays = {"paths": np.asarray(paths), "target_au": target}
    summaries = {}
    for run in runs:
        prediction = np.concatenate(predictions[run])
        error = np.abs(prediction - target)
        arrays[run + "_prediction"] = prediction
        arrays[run + "_error"] = error
        summaries[run] = {"raw_au_mae": float(error.mean()),
                          "per_au_mae": error.mean(axis=0).tolist()}
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays_path, **arrays)
    report = dict(split=data["split"], samples=len(paths), teacher=teacher.metadata,
                  au_order=list(AU_ORDER), runs=summaries,
                  scope="frozen-teacher raw AU L1 on reloaded final PNGs; not AU ground truth",
                  sample_order_sha256=hashlib.sha256("\n".join(paths).encode()).hexdigest(),
                  arrays_sha256=file_sha256(arrays_path),
                  reference_target_max_abs_error=maximum)
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--teacher-config",
                        default="configs/anonymizer/cgan_alpha_v6_contour_decay.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-report", default=None)
    parser.add_argument("--reference-arrays", default=None)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=None)
    subset.add_argument("--selection", help="Ordered subset of the geometry-valid split")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        parser.error("batch-size must be positive and workers non-negative")
    torch.set_num_threads(8)
    evaluate(args)


if __name__ == "__main__":
    main()

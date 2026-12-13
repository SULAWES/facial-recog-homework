from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from facial_recog.datasets.manifest import ImageRecord, read_manifest
from facial_recog.datasets.transforms import CANONICAL_FIVE_POINTS_112, clip_box
from facial_recog.preprocessing.au import flip_alignment_quad, libreface_alignment_quad
from facial_recog.preprocessing.au_regions import au_region_maps
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    organ_condition,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)


def affine_theta_from_five_points(
    five_points: np.ndarray,
    canvas_size: tuple[int, int],
    output_size: int,
) -> np.ndarray:
    """Return affine_grid theta mapping an aligned output back to the input canvas."""
    source = np.asarray(five_points, dtype=np.float32)
    if source.shape != (5, 2):
        raise ValueError(f"Expected five points with shape (5, 2); got {source.shape}")
    destination = CANONICAL_FIVE_POINTS_112 * (output_size / 112.0)
    source_to_output, _ = cv2.estimateAffinePartial2D(source, destination, method=cv2.LMEDS)
    if source_to_output is None:
        raise ValueError("Could not estimate auxiliary face alignment")
    homogeneous = np.eye(3, dtype=np.float64)
    homogeneous[:2] = source_to_output
    output_to_source = np.linalg.inv(homogeneous)
    canvas_width, canvas_height = canvas_size
    output_normalized_to_pixel = np.asarray(
        (
            (output_size / 2.0, 0.0, (output_size - 1.0) / 2.0),
            (0.0, output_size / 2.0, (output_size - 1.0) / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    source_pixel_to_normalized = np.asarray(
        (
            (2.0 / canvas_width, 0.0, 1.0 / canvas_width - 1.0),
            (0.0, 2.0 / canvas_height, 1.0 / canvas_height - 1.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    theta = source_pixel_to_normalized @ output_to_source @ output_normalized_to_pixel
    return theta[:2].astype(np.float32)


def _soft_mask(mask: np.ndarray, feather_radius: float) -> np.ndarray:
    normalized = np.asarray(mask, dtype=np.float32) / 255.0
    if feather_radius <= 0:
        return normalized
    kernel = max(3, int(round(feather_radius * 4)) | 1)
    return cv2.GaussianBlur(normalized, (kernel, kernel), feather_radius)


def _expression_region(contour: np.ndarray, dilation: int) -> np.ndarray:
    binary = (np.asarray(contour) > 0).astype(np.uint8)
    if dilation > 0:
        size = dilation * 2 + 1
        binary = cv2.dilate(binary, np.ones((size, size), dtype=np.uint8))
    return binary.astype(np.float32)


class AnonymizationDataset(Dataset[dict[str, Tensor | str]]):
    """Geometry-locked 256px samples shared by calibration, GAN training and inference."""

    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        split: str,
        *,
        geometry_root: str | Path,
        canvas_size: tuple[int, int] = (256, 256),
        auxiliary_input_size: int = 160,
        missing_geometry: Literal["skip", "error"] = "skip",
        augment: bool = False,
        horizontal_flip_probability: float = 0.5,
        mask_feather_radius: float = 5.0,
        contour_dilation: int = 3,
        organ_condition_size: tuple[int, int] | None = None,
        limit: int | None = None,
        include_au_geometry: bool = False,
        include_au_regions: bool = False,
        include_expression_guidance: bool = False,
    ) -> None:
        self.root = Path(root)
        self.geometry_root = Path(geometry_root)
        self.canvas_size = canvas_size
        self.auxiliary_input_size = auxiliary_input_size
        self.augment = augment
        self.horizontal_flip_probability = horizontal_flip_probability
        self.mask_feather_radius = mask_feather_radius
        self.contour_dilation = contour_dilation
        self.organ_condition_size = organ_condition_size
        self.include_au_geometry = include_au_geometry
        self.include_au_regions = include_au_regions
        if include_expression_guidance and organ_condition_size is not None:
            raise ValueError("Expression guidance needs the original single-channel contour")
        self.include_expression_guidance = include_expression_guidance
        if missing_geometry not in ("skip", "error"):
            raise ValueError(f"Unsupported missing-geometry policy: {missing_geometry}")
        if not 0 <= horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be within [0, 1]")
        if mask_feather_radius < 0 or contour_dilation < 0:
            raise ValueError("mask feather and contour dilation must be non-negative")
        records = read_manifest(manifest, split=split)
        available: list[ImageRecord] = []
        missing: list[ImageRecord] = []
        for record in records:
            geometry_path = self.geometry_root / Path(record.path).with_suffix(".npz")
            (available if geometry_path.is_file() else missing).append(record)
        self.missing_geometry_count = len(missing)
        if missing and missing_geometry == "error":
            raise FileNotFoundError(f"Missing geometry for {len(missing)} {split} samples")
        self.records = available
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError(f"No geometry-valid {split!r} samples")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        record = self.records[index]
        relative = Path(record.path)
        geometry = load_geometry(self.geometry_root / relative.with_suffix(".npz"))
        geometry_canvas = tuple(int(value) for value in geometry.canvas_size)
        if geometry_canvas != self.canvas_size:
            raise ValueError(
                f"Geometry canvas {geometry_canvas} does not match {self.canvas_size}: {relative}"
            )
        with Image.open(self.root / relative) as image:
            canvas = source_image_to_canvas(image, geometry)
        hard_mask = (geometry.inner_face_mask > 0).astype(np.float32)
        soft_mask = _soft_mask(geometry.inner_face_mask, self.mask_feather_radius)
        contour = (
            organ_condition(geometry, self.organ_condition_size)
            if self.organ_condition_size is not None
            else _expression_region(geometry.expression_contour, self.contour_dilation)[None]
        )
        regions = au_region_maps(geometry) if self.include_au_regions else None
        if self.include_expression_guidance:
            # Preserve the dilated contour for the per-pixel Sobel loss. The three
            # undilated maps drive the generator and optional eye/mouth supervision.
            organs = organ_condition(geometry, self.canvas_size)
            box = clip_box(source_to_canvas_box(geometry.face_box, geometry), self.canvas_size)
        five_points = source_to_canvas_points(geometry.five_points, geometry)
        au_quad = (
            libreface_alignment_quad(source_to_canvas_points(geometry.landmarks, geometry))
            if self.include_au_geometry
            else None
        )
        if self.augment and torch.rand(()) < self.horizontal_flip_probability:
            canvas = np.ascontiguousarray(np.flip(canvas, axis=1))
            hard_mask = np.ascontiguousarray(np.flip(hard_mask, axis=1))
            soft_mask = np.ascontiguousarray(np.flip(soft_mask, axis=1))
            contour = np.ascontiguousarray(np.flip(contour, axis=2))
            if regions is not None:
                regions = np.ascontiguousarray(np.flip(regions, axis=2))
            if self.include_expression_guidance:
                organs = np.ascontiguousarray(np.flip(organs, axis=2))
                left, top, right, bottom = box
                box = (self.canvas_size[0] - right, top, self.canvas_size[0] - left, bottom)
            five_points = five_points.copy()
            five_points[:, 0] = self.canvas_size[0] - 1 - five_points[:, 0]
            five_points = five_points[[1, 0, 2, 4, 3]]
            if au_quad is not None:
                au_quad = flip_alignment_quad(au_quad, self.canvas_size[0])
        theta = affine_theta_from_five_points(
            five_points,
            self.canvas_size,
            self.auxiliary_input_size,
        )
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(canvas.transpose(2, 0, 1))
        ).float().div_(255.0)
        sample: dict[str, Tensor | str] = {
            "image": image_tensor,
            "mask": torch.from_numpy(hard_mask[None]),
            "soft_mask": torch.from_numpy(soft_mask[None]),
            "contour": torch.from_numpy(contour),
            "aux_theta": torch.from_numpy(theta),
            "path": record.path,
        }
        if au_quad is not None:
            sample["au_quad"] = torch.from_numpy(au_quad)
        if regions is not None:
            sample["au_regions"] = torch.from_numpy(regions)
        if self.include_expression_guidance:
            sample["organs"] = torch.from_numpy(organs)
            sample["face_box"] = torch.tensor(box, dtype=torch.float32)
        return sample

"""Method-specific evidence required before a generated run can enter paired evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def successful_paths(manifest, run_root):
    items = manifest["items"]
    inputs = [item["input"] for item in items]
    if len(inputs) != len(set(inputs)):
        raise ValueError("Duplicate sample in anonymization manifest")
    if manifest.get("method") != "geoanon":
        return {
            i["input"]
            for i in items
            if i["status"] == "ok" and i.get("mask_source") == "cached_inner_face_mask"
        }
    if (
        manifest.get("strength") != 1
        or manifest.get("action") != "generate"
        or manifest.get("appearance_mode") not in {"null", "donor"}
        or manifest.get("count") != len(items)
        or manifest.get("selected_count") != len(items)
        or not items
        or manifest.get("failed") != 0
    ):
        raise ValueError("Incomplete GeoAnon replacement manifest")
    previous = -1
    for item in items:
        relative = Path(item["input"]).with_suffix(".png")
        index = item["full_index"]
        if (
            item["status"] != "ok"
            or item.get("mask_source") != "geoanon_projected_union"
            or relative.is_absolute()
            or ".." in relative.parts
            or item["output"] != relative.as_posix()
            or type(index) is not int
            or index <= previous
            or item["seed"] != manifest["seed"] + index
            or not item["proxy"]
            or type(item["proxy_seed"]) is not int
        ):
            raise ValueError("Invalid GeoAnon sample or output mapping")
        path = run_root / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["png_sha256"]:
            raise ValueError(f"Final GeoAnon PNG changed: {relative}")
        with Image.open(path) as im:
            if im.format != "PNG" or im.mode != "RGB" or im.size != (256, 256):
                raise ValueError("GeoAnon requires a lossless 256px RGB PNG")
        previous = index
    if {p.relative_to(run_root).as_posix() for p in run_root.rglob("*.png")} != {
        i["output"] for i in items
    }:
        raise ValueError("GeoAnon PNG inventory differs from manifest")
    return set(inputs)

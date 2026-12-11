"""Create a side-by-side review sheet on the compute disk for the fixed representative images."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from facial_recog.core.config import load_runtime_config
from facial_recog.preprocessing.face_geometry import load_geometry, source_image_to_canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--pilot",
        type=Path,
        default=Path("outputs/reports/val/geoanon_v1/selections/selection10.json"),
    )
    args = parser.parse_args()
    joint = load_runtime_config(args.report / "joint.yaml", "joint_eval")
    rows = json.loads(args.pilot.read_text())["items"]
    data = joint["data"]
    runs = joint["anonymized"]["runs"]
    width = 160
    labels = ["Original", "Synthetic proxy", *runs]
    sheet = Image.new("RGB", (len(labels) * width, 24 + len(rows) * width), "white")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        draw.text((6 + col * width, 5), label, fill="black")
    inputs = Path(joint["anonymized"]["root"])
    proxies = {
        s["input"]: s["proxy"]
        for s in json.loads((inputs / runs[0] / "manifest.json").read_text())["items"]
    }
    bank = Path(load_runtime_config("configs/anonymizer/geoanon_v1.yaml", "geoanon")["proxy_bank"])
    for row, item in enumerate(rows):
        rel = Path(item["input"])
        g = load_geometry(Path(data["geometry_root"]) / rel.with_suffix(".npz"))
        with Image.open(Path(data["original_root"]) / rel) as im:
            canvas = Image.fromarray(source_image_to_canvas(im, g))
        y = 24 + row * width
        sheet.paste(canvas.resize((width, width), Image.Resampling.LANCZOS), (0, y))
        paths = [
            bank / (proxies[str(rel)] + ".png"),
            *(inputs / run / rel.with_suffix(".png") for run in runs),
        ]
        for col, path in enumerate(paths, 1):
            with Image.open(path) as im:
                sheet.paste(
                    im.convert("RGB").resize((width, width), Image.Resampling.LANCZOS),
                    (col * width, y),
                )
    sheet.save(args.report / "comparison.jpg", quality=94)


if __name__ == "__main__":
    main()

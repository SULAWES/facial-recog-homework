"""Stage isolation, fixed row order and immutable PNG manifests."""

import os
import re
import sys
from pathlib import Path

from ..isolation import isolate

CASES = [30, 34, 72, 167, 263, 268, 278, 287, 294, 311, 312, 355]
NAME = "liveportrait_anon"
BASE = Path("outputs/reports/val") / NAME
IMAGES = Path("outputs/val/anonymized") / NAME
LOGS = Path("outputs/logs") / NAME
DATA = Path("data/processed") / NAME
CKPT = Path("checkpoints/anonymizer") / NAME


def name(value):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,48}", value):
        raise ValueError("Invalid run name")
    return value


def local(path):
    if path.is_absolute() or ".." in path.parts or path.resolve() != Path.cwd() / path:
        raise ValueError(f"Expected an independent local destination: {path}")
    return path


def protect(training=False):
    isolate()

    def guard(event, args):
        if event == "import" and args[0].startswith(
            ("scripts.portrait_val.score", "scripts.portrait_val.anon.score")
        ):
            raise PermissionError("Offline evaluation only")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if (
            "evaluation" in p.parts
            or "predictions" in p.name
            or (
                training and ("pins" in str(p).lower() or "val" in p.parts and "outputs" in p.parts)
            )
        ):
            raise PermissionError(f"Out-of-stage input: {p}")
        if "facial-recog-homework" in p.parts and args[2] & (
            os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND
        ):
            raise PermissionError(f"Read-only archive: {p}")

    sys.addaudithook(guard)


def check_selection(rows, items, arms):
    import numpy as np
    from PIL import Image

    from .. import direct384 as direct
    from ..protocol import check, load_png

    if len(rows) != 384:
        raise ValueError("Incomplete cohort")
    for i, (r, t) in enumerate(zip(rows, items, strict=True)):
        if (
            t["index"] != i
            or t["input"] != r["input"]
            or r["A"] != t["A"]
            or t["full_index"] != r["full_index"]
        ):
            raise ValueError("Pairing changed")
        x = direct.canvas(r)[0]
        mask = t["mask"]
        check(mask["png"], mask["sha256"])
        alpha = np.asarray(Image.open(mask["png"]))
        if alpha.shape != (256, 256) or alpha.dtype != np.uint8 or not alpha.any():
            raise ValueError("Invalid support")
        for k in arms:
            y = load_png(t[k]["png"], t[k]["sha256"])
            if not np.array_equal(x[alpha == 0], y[alpha == 0]):
                raise ValueError("Change outside mask")


def sealed(run, rows):
    from ..protocol import check, read

    folder = local(BASE / name(run))
    seal = read(folder / "frozen.json")
    if set(seal) != {"plan.json", "selection.json", "smoke.json"}:
        raise ValueError("Invalid freeze record")
    for file, sha in seal.items():
        check(folder / file, sha)
    plan = read(folder / "plan.json")
    items = read(folder / "selection.json")["items"]
    check_selection(rows, items, plan["arms"])
    for item in read(folder / "smoke.json")["items"]:
        if item != items[item["index"]]:
            raise ValueError("Smoke rows changed")
    return plan, items

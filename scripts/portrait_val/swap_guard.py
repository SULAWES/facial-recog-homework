"""Permit the signed L drafts and this run only. No formal labels during selection."""

import os
import sys
from pathlib import Path

from .isolation import isolate


def isolate_swap():
    isolate()
    banned = (
        "scripts.portrait_val.score",
        "scripts.portrait_val.diagnos",
        "scripts.portrait_val.swap_blind",
        "scripts.portrait_val.geoanon_ceiling",
        "scripts.geoanon.evaluate",
    )
    if any(k.startswith(banned) for k in sys.modules):
        raise PermissionError("Formal code already loaded")
    root = Path("outputs").resolve()
    val = root / "reports/val"
    images = root / "val/anonymized"
    own = val / "portrait_val384_swap224"
    files = {
        "plan.json",
        "selection.json",
        "frozen.json",
        "check10.json",
        "comparison.png",
        "check_crops.png",
        *(
            f"{stage}_{part}.{ext}"
            for stage in ("ten", "rest")
            for part in ("render", "screen")
            for ext in ("jsonl", "json")
        ),
    }

    def protect(event, args):
        if event == "import" and args[0].startswith(banned):
            raise PermissionError("Offline module")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if not path.is_relative_to(root):
            return
        if path.parent == own and path.name in files:
            return
        if path.is_relative_to(images / "portrait_val384_swap224") and path.suffix == ".png":
            return
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND):
            raise PermissionError("Read-only archive")
        if path == val / "portrait_val384/selection.json" or (
            path.is_relative_to(images / "portrait_val384/candidates") and path.suffix == ".png"
        ):
            return
        raise PermissionError(f"Disallowed experiment data: {path}")

    sys.addaudithook(protect)

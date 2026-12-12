"""Restrict C+ to sealed generation evidence and its own pre-evaluation files."""

import os
import sys
from pathlib import Path

from .isolation import isolate


def isolate_cplus():
    isolate()
    denied = (
        "scripts.portrait_val.score",
        "scripts.portrait_val.diagnos",
        "scripts.portrait_val.geoanon_ceiling",
        "scripts.geoanon.evaluate",
    )
    if any(n.startswith(denied) for n in sys.modules):
        raise PermissionError("Offline metrics already loaded")
    outputs = Path("outputs").resolve()
    val = outputs / "reports/val"
    old = val / "portrait_val384_motion"
    own = val / "portrait_val384_cplus"
    allowed = {
        val / "portrait_val384/selection.json",
        *(
            old / n
            for n in ("frozen.json", "plan.json", "selection.json", "train.npz", "check10.json")
        ),
    }
    generated = {
        own / n
        for n in (
            "plan.json",
            "ten.json",
            "ten.jsonl",
            "raw10.png",
            "comparison.png",
            "check10.json",
            "remaining.json",
            "remaining.jsonl",
            "selection.json",
            "frozen.json",
        )
    }
    images = outputs / "val/anonymized"

    def protect(event, args):
        if event == "import" and args[0].startswith(denied):
            raise PermissionError("Formal import in C+")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        f = Path(os.fsdecode(args[0])).resolve()
        if not f.is_relative_to(outputs) or f in generated:
            return
        if f.suffix == ".png" and f.is_relative_to(images / "portrait_val384_cplus"):
            return
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND):
            raise PermissionError("Archive is read-only")
        if f in allowed or (
            f.suffix == ".png"
            and (
                f.is_relative_to(images / "portrait_val384/candidates")
                or (f.is_relative_to(images / "portrait_val384_motion") and f.name == "C.png")
            )
        ):
            return
        raise PermissionError(f"Non-generation evidence during C+: {f}")

    sys.addaudithook(protect)

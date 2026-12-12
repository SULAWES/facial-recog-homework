"""Permit the draft pool, motion logs and generated PNGs, never evaluator outputs."""

import os
import sys
from pathlib import Path

from .isolation import isolate


def isolate_motion():
    isolate()
    denied = (
        "scripts.portrait_val.score",
        "scripts.portrait_val.diagnos",
        "scripts.portrait_val.geoanon_ceiling",
        "scripts.geoanon.evaluate",
    )
    if any(n.startswith(denied) for n in sys.modules):
        raise PermissionError("Formal modules already loaded")
    outputs = Path("outputs").resolve()
    val = outputs / "reports/val"
    own = val / "portrait_val384_motion"
    roots = [
        outputs / "val/anonymized" / d
        for d in ("portrait_val384/candidates", "portrait_val384_motion")
    ]

    def protect(event, args):
        if event == "import" and args[0].startswith(denied):
            raise PermissionError("Evaluation import in motion experiment")
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        f = Path(os.fsdecode(args[0])).resolve()
        if not f.is_relative_to(outputs) or f == val / "portrait_val384/selection.json":
            return
        if f.parent == own or (f.suffix == ".png" and any(f.is_relative_to(r) for r in roots)):
            return
        raise PermissionError(f"Disallowed output during generation: {f}")

    sys.addaudithook(protect)
